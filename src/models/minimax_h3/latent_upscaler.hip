// MiniMax H3 latent upscaler, HIP forward (see latent_upscaler.hpp).
//
// Layout: activations are channels-last per latent frame, [frame][pixel][C].
// The residual stream x and the ResBlock's middle h are FP32; GroupNorm +
// modulation + SiLU write FP16 operands for the convolutions, which run as
// an implicit GEMM with FP16 WMMA and FP32 accumulation (the kernel of
// src/models/realesrgan/upscaler.hip, batched over frames, 1x1 or 3x3 taps,
// FP32 store or accumulate epilogue). The scale/tier embedding and the
// folded out_norm modulation are computed on the host per call
// (LatentUpscalerModulation).
//
// Written with AI assistance (Claude Code).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/latent_upscaler.hpp"

namespace gufo::minimax_h3 {
namespace {

using Half = _Float16;
using Half16 = __attribute__((ext_vector_type(16))) _Float16;
using Acc8 = __attribute__((ext_vector_type(8))) float;
using Clock = std::chrono::steady_clock;

constexpr int kThreads = 256;
constexpr int kInputPad = 32;  // conv_in channels (24 padded for the WMMA loads)

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool Check(hipError_t status, const char* what, std::string* error) {
  if (status == hipSuccess) {
    return true;
  }
  SetError(error, std::string("H3 latent upscaler ") + what + ": " +
                      hipGetErrorString(status));
  return false;
}

unsigned Grid(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

struct DeviceBuffer {
  void* data{nullptr};
  std::size_t bytes{0};
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data(std::exchange(other.data, nullptr)),
        bytes(std::exchange(other.bytes, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Release();
      data = std::exchange(other.data, nullptr);
      bytes = std::exchange(other.bytes, 0);
    }
    return *this;
  }
  ~DeviceBuffer() { Release(); }
  void Release() {
    if (data != nullptr) {
      (void)hipFree(data);
      data = nullptr;
      bytes = 0;
    }
  }
  bool Allocate(std::size_t size, const char* what, std::string* error) {
    Release();
    if (size == 0) {
      return true;
    }
    if (!Check(hipMalloc(&data, size), what, error)) {
      data = nullptr;
      return false;
    }
    bytes = size;
    return true;
  }
  bool Upload(const void* source, std::size_t size, const char* what,
              std::string* error) {
    return Allocate(size, what, error) &&
           Check(hipMemcpy(data, source, size, hipMemcpyHostToDevice), what,
                 error);
  }
  template <typename T>
  T* As() const {
    return static_cast<T*>(data);
  }
};

// ---------------------------------------------------------------- kernels --

struct ConvArgs {
  const Half* in;  // [frames][pixels][cin]
  int h, w, cin;
  int taps;         // 9 (3x3, zero padding 1) or 1 (1x1)
  int rows;         // output channels (multiple of 8)
  int k_pad;        // weight row stride, multiple of 32
  const Half* weight;  // [rows padded to 64][k_pad], k = tap * cin + channel
  const float* bias;
  int accumulate;   // 1: out += conv + bias; 0: out = conv + bias
  float* out;       // [frames][pixels][rows]
};

constexpr int kTileM = 64, kTileN = 64, kTileK = 32, kLdsK = kTileK + 8;
constexpr int kOutStride = kTileN + 4;

__device__ __forceinline__ Half16 LoadFrag(const Half* p) {
  union {
    Half16 f;
    uint4 v[2];
  } u;
  u.v[0] = *reinterpret_cast<const uint4*>(p);
  u.v[1] = *reinterpret_cast<const uint4*>(p + 8);
  return u.f;
}

// A block computes 64 output pixels x 64 output channels of one frame
// (blockIdx.z) with four waves (2 x 2, each 32 x 32); K advances 32 per
// stage through LDS while the next stage is fetched into registers. cin is
// a multiple of 16, so a group of 8 channels never straddles a tap.
__launch_bounds__(128) __global__ void WmmaConvKernel(ConvArgs a) {
  __shared__ __align__(16) Half as[kTileM * kLdsK];
  __shared__ __align__(16) Half bs[kTileN * kLdsK];
  __shared__ __align__(16) float cs[kTileM * kOutStride];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int sl = lane & 15, wm = wave >> 1, wn = wave & 1;
  const int pixels = a.h * a.w;
  const int p0 = blockIdx.x * kTileM, r0 = blockIdx.y * kTileN;
  const std::size_t frame = blockIdx.z;
  const int group = tid & 3, line = tid >> 2;
  int oy[2], ox[2];
  bool valid[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int p = p0 + line + 32 * i;
    valid[i] = p < pixels;
    oy[i] = p / a.w;
    ox[i] = p % a.w;
  }
  const Half* in = a.in + frame * pixels * a.cin;
  const int k_total = a.taps * a.cin;
  const int stages = a.k_pad / kTileK;
  const int center = a.taps == 9 ? 1 : 0;
  uint4 av[2], bv[2];
  const auto fetch = [&](int s) {
    const int k = s * kTileK + group * 8;
    const int tap = k / a.cin, c = k - tap * a.cin;
    const int ky = a.taps == 9 ? tap / 3 : 0;
    const int kx = a.taps == 9 ? tap - ky * 3 : 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint4 v = make_uint4(0, 0, 0, 0);
      const int iy = oy[i] - center + ky;
      const int ix = ox[i] - center + kx;
      if (valid[i] && k < k_total && iy >= 0 && iy < a.h && ix >= 0 &&
          ix < a.w)
        v = *reinterpret_cast<const uint4*>(
            in + (static_cast<std::size_t>(iy) * a.w + ix) * a.cin + c);
      av[i] = v;
      bv[i] = *reinterpret_cast<const uint4*>(
          a.weight + static_cast<std::size_t>(r0 + line + 32 * i) * a.k_pad +
          k);
    }
  };
  Acc8 acc[2][2] = {};
  fetch(0);
  for (int s = 0; s < stages; ++s) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      *reinterpret_cast<uint4*>(as + (line + 32 * i) * kLdsK + group * 8) =
          av[i];
      *reinterpret_cast<uint4*>(bs + (line + 32 * i) * kLdsK + group * 8) =
          bv[i];
    }
    __syncthreads();
    if (s + 1 < stages)
      fetch(s + 1);
#pragma unroll
    for (int kk = 0; kk < kTileK; kk += 16) {
      Half16 fa[2], fb[2];
#pragma unroll
      for (int i = 0; i < 2; ++i)
        fa[i] = LoadFrag(as + (wm * 32 + i * 16 + sl) * kLdsK + kk);
#pragma unroll
      for (int j = 0; j < 2; ++j)
        fb[j] = LoadFrag(bs + (wn * 32 + j * 16 + sl) * kLdsK + kk);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[i], fb[j],
                                                                 acc[i][j]);
    }
  }
  // D[m = pixel][n = row]: lane holds n = lane % 16, m = 2 z + lane / 16.
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int z = 0; z < 8; ++z)
        cs[(wm * 32 + i * 16 + 2 * z + (lane >> 4)) * kOutStride + wn * 32 +
           j * 16 + sl] = acc[i][j][z];
  __syncthreads();
  float* out = a.out + frame * pixels * a.rows;
  for (int index = tid; index < kTileM * kTileN / 8; index += 128) {
    const int m = index / (kTileN / 8), g = index % (kTileN / 8);
    const int p = p0 + m, row = r0 + g * 8;
    if (p >= pixels || row >= a.rows)
      continue;
    float* target = out + static_cast<std::size_t>(p) * a.rows + row;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v = cs[m * kOutStride + g * 8 + e] + a.bias[row + e];
      target[e] = a.accumulate != 0 ? target[e] + v : v;
    }
  }
}

// GroupNorm statistics per (frame, group): mean and 1/sqrt(var + eps) of
// [pixels][channels / 32] FP32 values, two passes. One block each.
__global__ void GroupStatsKernel(const float* x, int pixels, int channels,
                                 float epsilon, float* stats) {
  __shared__ float partial[kThreads];
  const int frame = blockIdx.y, group = blockIdx.x;
  const int per_group = channels / kLatentUpscalerGroups;
  const float* base = x + static_cast<std::size_t>(frame) * pixels * channels +
                      group * per_group;
  const int count = pixels * per_group;
  float sum = 0.0F;
  for (int i = threadIdx.x; i < count; i += kThreads) {
    const int p = i / per_group, c = i - p * per_group;
    sum += base[static_cast<std::size_t>(p) * channels + c];
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (static_cast<int>(threadIdx.x) < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = partial[0] / static_cast<float>(count);
  __syncthreads();
  float squares = 0.0F;
  for (int i = threadIdx.x; i < count; i += kThreads) {
    const int p = i / per_group, c = i - p * per_group;
    const float d = base[static_cast<std::size_t>(p) * channels + c] - mean;
    squares += d * d;
  }
  partial[threadIdx.x] = squares;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (static_cast<int>(threadIdx.x) < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float variance = partial[0] / static_cast<float>(count);
    float* out = stats + (static_cast<std::size_t>(frame) *
                              kLatentUpscalerGroups +
                          group) *
                             2;
    out[0] = mean;
    out[1] = rsqrtf(variance + epsilon);
  }
}

// a = FP16(SiLU((x - mean) * rstd * weight[c] + bias[c])).
__global__ void NormSiluKernel(const float* x, const float* stats,
                               const float* weight, const float* bias,
                               int pixels, int channels, std::size_t total,
                               Half* out) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total)
    return;
  const int c = static_cast<int>(index % channels);
  const std::size_t frame = index / (static_cast<std::size_t>(pixels) * channels);
  const int group = c / (channels / kLatentUpscalerGroups);
  const float* s = stats + (frame * kLatentUpscalerGroups + group) * 2;
  const float v = (x[index] - s[0]) * s[1] * weight[c] + bias[c];
  out[index] = static_cast<Half>(v / (1.0F + __expf(-v)));
}

// Depthwise temporal conv (kernel k, zero padding in time) + bias.
__global__ void TemporalDepthwiseKernel(const Half* a, const float* weight,
                                        const float* bias, int frames,
                                        int pixels, int channels, int kernel,
                                        Half* out) {
  const std::size_t plane = static_cast<std::size_t>(pixels) * channels;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= plane * frames)
    return;
  const int c = static_cast<int>(index % channels);
  const int frame = static_cast<int>(index / plane);
  const std::size_t offset = index - static_cast<std::size_t>(frame) * plane;
  float sum = bias[c];
  const int half = kernel / 2;
  for (int k = 0; k < kernel; ++k) {
    const int source = frame + k - half;
    if (source < 0 || source >= frames)
      continue;
    sum += weight[c * kernel + k] *
           static_cast<float>(a[static_cast<std::size_t>(source) * plane +
                                offset]);
  }
  out[index] = static_cast<Half>(sum);
}

// [24][T][H][W] FP32 -> FP16 [T][H*W][32], second normalization, zero pad.
__global__ void PrepareInputKernel(const float* latent, const float* mean,
                                   const float* deviation, std::size_t cells,
                                   Half* out) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= cells * kInputPad)
    return;
  const int c = static_cast<int>(index % kInputPad);
  const std::size_t cell = index / kInputPad;
  float v = 0.0F;
  if (c < kLatentUpscalerLatentChannels)
    v = (latent[static_cast<std::size_t>(c) * cells + cell] - mean[c]) /
        deviation[c];
  out[index] = static_cast<Half>(v);
}

// Bilinear resize per frame with host taps (PyTorch align_corners false).
__global__ void BilinearKernel(const float* x, int height, int width,
                               int target_height, int target_width,
                               int channels, int frames, const int* yi0,
                               const int* yi1, const float* yl, const int* xi0,
                               const int* xi1, const float* xl, float* out) {
  const std::size_t total = static_cast<std::size_t>(frames) * target_height *
                            target_width * channels;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total)
    return;
  const int c = static_cast<int>(index % channels);
  std::size_t rest = index / channels;
  const int ox = static_cast<int>(rest % target_width);
  rest /= target_width;
  const int oy = static_cast<int>(rest % target_height);
  const std::size_t frame = rest / target_height;
  const float* f = x + frame * height * width * channels;
  const auto at = [&](int y, int xx) {
    return f[(static_cast<std::size_t>(y) * width + xx) * channels + c];
  };
  const float ly = yl[oy], lx = xl[ox];
  out[index] = (1.0F - ly) * ((1.0F - lx) * at(yi0[oy], xi0[ox]) +
                              lx * at(yi0[oy], xi1[ox])) +
               ly * ((1.0F - lx) * at(yi1[oy], xi0[ox]) +
                     lx * at(yi1[oy], xi1[ox]));
}

// [T][P][24] FP32 -> [24][T][P] * std + mean.
__global__ void FinishKernel(const float* raw, const float* mean,
                             const float* deviation, std::size_t cells,
                             float* out) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= cells * kLatentUpscalerLatentChannels)
    return;
  const int c = static_cast<int>(index / cells);
  const std::size_t cell = index - static_cast<std::size_t>(c) * cells;
  out[index] = raw[cell * kLatentUpscalerLatentChannels + c] * deviation[c] +
               mean[c];
}

std::uint16_t FloatToHalfBits(float value) {
  const Half half = static_cast<Half>(value);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &half, 2);
  return bits;
}

// [out][in][taps] FP32 -> FP16 [out padded to 64][k_pad], k = tap * cin_pad
// + channel (channels past `in` zero).
std::vector<std::uint16_t> PackConv(const std::vector<float>& weight, int out,
                                    int in, int cin_pad, int taps,
                                    int* k_pad) {
  const int k = taps * cin_pad;
  *k_pad = (k + kTileK - 1) / kTileK * kTileK;
  const int rows = (out + kTileN - 1) / kTileN * kTileN;
  std::vector<std::uint16_t> packed(static_cast<std::size_t>(rows) * *k_pad,
                                    0);
  for (int o = 0; o < out; ++o) {
    for (int i = 0; i < in; ++i) {
      for (int t = 0; t < taps; ++t) {
        packed[static_cast<std::size_t>(o) * *k_pad + t * cin_pad + i] =
            FloatToHalfBits(
                weight[(static_cast<std::size_t>(o) * in + i) * taps + t]);
      }
    }
  }
  return packed;
}

struct DeviceConv {
  DeviceBuffer weight;
  DeviceBuffer bias;
  int rows{0};
  int cin{0};
  int taps{0};
  int k_pad{0};
  bool Upload(const std::vector<float>& w, const std::vector<float>& b, int out,
              int in, int cin_pad, int tap_count, std::string* error) {
    rows = out;
    cin = cin_pad;
    taps = tap_count;
    const std::vector<std::uint16_t> packed =
        PackConv(w, out, in, cin_pad, tap_count, &k_pad);
    return weight.Upload(packed.data(), packed.size() * 2, "conv weight",
                         error) &&
           bias.Upload(b.data(), b.size() * 4, "conv bias", error);
  }
  std::uint64_t bytes() const { return weight.bytes + bias.bytes; }
};

struct DeviceVector {
  DeviceBuffer buffer;
  bool Upload(const std::vector<float>& values, std::string* error) {
    return buffer.Upload(values.data(), values.size() * 4, "vector", error);
  }
  const float* get() const { return buffer.As<float>(); }
};

struct DeviceResBlock {
  DeviceVector norm1_weight, norm1_bias;
  DeviceConv conv1, conv2;
};

struct DeviceTemporal {
  DeviceVector norm_weight, norm_bias, dw_weight, dw_bias;
  DeviceConv pw;
};

}  // namespace

struct LatentUpscalerSession::Impl {
  LatentUpscalerWeights host;  // embedding / modulation inputs (small parts)
  LatentUpscalerConfig config;
  DeviceConv conv_in, conv_out;
  std::vector<DeviceResBlock> blocks;  // in blocks, then out blocks
  DeviceTemporal temporal[2];
  DeviceVector norm_out_weight, norm_out_bias, mean, deviation;
  std::uint64_t weight_bytes{0};

  bool Conv(const DeviceConv& conv, const Half* in, int frames, int height,
            int width, bool accumulate, float* out, std::string* error) const {
    ConvArgs args{in,        height,
                  width,     conv.cin,
                  conv.taps, conv.rows,
                  conv.k_pad, conv.weight.As<Half>(),
                  conv.bias.As<float>(), accumulate ? 1 : 0,
                  out};
    const int pixels = height * width;
    const dim3 grid((pixels + kTileM - 1) / kTileM,
                    (conv.rows + kTileN - 1) / kTileN, frames);
    hipLaunchKernelGGL(WmmaConvKernel, grid, dim3(128), 0, nullptr, args);
    return Check(hipGetLastError(), "conv launch", error);
  }

  bool NormSilu(const float* x, const float* weight, const float* bias,
                int frames, int pixels, float* stats, Half* out,
                std::string* error) const {
    const int channels = config.channels;
    hipLaunchKernelGGL(GroupStatsKernel,
                       dim3(kLatentUpscalerGroups, frames), dim3(kThreads), 0,
                       nullptr, x, pixels, channels, kLatentUpscalerEpsilon,
                       stats);
    const std::size_t total =
        static_cast<std::size_t>(frames) * pixels * channels;
    hipLaunchKernelGGL(NormSiluKernel, dim3(Grid(total)), dim3(kThreads), 0,
                       nullptr, x, stats, weight, bias, pixels, channels, total,
                       out);
    return Check(hipGetLastError(), "norm launch", error);
  }
};

LatentUpscalerSession::LatentUpscalerSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
LatentUpscalerSession::~LatentUpscalerSession() = default;

std::unique_ptr<LatentUpscalerSession> LatentUpscalerSession::Create(
    const LatentUpscalerWeights& weights, LatentUpscalerTelemetry* telemetry,
    std::string* error) {
  const auto begin = Clock::now();
  const LatentUpscalerConfig& config = weights.config;
  if (config.channels % 64 != 0 ||
      weights.in_blocks.size() != static_cast<std::size_t>(config.in_blocks) ||
      weights.out_blocks.size() !=
          static_cast<std::size_t>(config.out_blocks)) {
    SetError(error, "H3 latent upscaler: invalid weights");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->config = config;
  // Keep only what the host side of a call needs.
  impl->host.config = config;
  impl->host.embed0_weight = weights.embed0_weight;
  impl->host.embed0_bias = weights.embed0_bias;
  impl->host.embed2_weight = weights.embed2_weight;
  impl->host.embed2_bias = weights.embed2_bias;
  impl->host.in_blocks.resize(weights.in_blocks.size());
  impl->host.out_blocks.resize(weights.out_blocks.size());
  const int c = config.channels;
  std::string* e = error;
  if (!impl->conv_in.Upload(weights.conv_in_weight, weights.conv_in_bias, c,
                            kLatentUpscalerLatentChannels, kInputPad, 9, e) ||
      !impl->conv_out.Upload(weights.conv_out_weight, weights.conv_out_bias,
                             kLatentUpscalerLatentChannels, c, c, 9, e) ||
      !impl->norm_out_weight.Upload(weights.norm_out_weight, e) ||
      !impl->norm_out_bias.Upload(weights.norm_out_bias, e)) {
    return nullptr;
  }
  const std::vector<float> mean(kLatentUpscalerMean.begin(),
                                kLatentUpscalerMean.end());
  const std::vector<float> deviation(kLatentUpscalerStd.begin(),
                                     kLatentUpscalerStd.end());
  if (!impl->mean.Upload(mean, e) || !impl->deviation.Upload(deviation, e)) {
    return nullptr;
  }
  const auto upload_block = [&](const LatentUpscalerResBlock& source,
                                LatentUpscalerResBlock* host_copy) {
    DeviceResBlock block;
    host_copy->emb_weight = source.emb_weight;
    host_copy->emb_bias = source.emb_bias;
    host_copy->norm2_weight = source.norm2_weight;
    host_copy->norm2_bias = source.norm2_bias;
    if (!block.norm1_weight.Upload(source.norm1_weight, e) ||
        !block.norm1_bias.Upload(source.norm1_bias, e) ||
        !block.conv1.Upload(source.conv1_weight, source.conv1_bias, c, c, c, 9,
                            e) ||
        !block.conv2.Upload(source.conv2_weight, source.conv2_bias, c, c, c, 9,
                            e)) {
      return false;
    }
    impl->blocks.push_back(std::move(block));
    return true;
  };
  for (std::size_t i = 0; i < weights.in_blocks.size(); ++i) {
    if (!upload_block(weights.in_blocks[i], &impl->host.in_blocks[i])) {
      return nullptr;
    }
  }
  for (std::size_t i = 0; i < weights.out_blocks.size(); ++i) {
    if (!upload_block(weights.out_blocks[i], &impl->host.out_blocks[i])) {
      return nullptr;
    }
  }
  for (int t = 0; t < 2; ++t) {
    const LatentUpscalerTemporalBlock& source = weights.temporal[t];
    DeviceTemporal& target = impl->temporal[t];
    if (!target.norm_weight.Upload(source.norm_weight, e) ||
        !target.norm_bias.Upload(source.norm_bias, e) ||
        !target.dw_weight.Upload(source.dw_weight, e) ||
        !target.dw_bias.Upload(source.dw_bias, e) ||
        !target.pw.Upload(source.pw_weight, source.pw_bias, c, c, c, 1, e)) {
      return nullptr;
    }
  }
  std::uint64_t bytes = impl->conv_in.bytes() + impl->conv_out.bytes();
  for (const DeviceResBlock& block : impl->blocks) {
    bytes += block.conv1.bytes() + block.conv2.bytes() +
             block.norm1_weight.buffer.bytes + block.norm1_bias.buffer.bytes;
  }
  for (const DeviceTemporal& t : impl->temporal) {
    bytes += t.pw.bytes() + t.dw_weight.buffer.bytes;
  }
  impl->weight_bytes = bytes;
  if (!Check(hipDeviceSynchronize(), "weight upload", error)) {
    return nullptr;
  }
  if (telemetry != nullptr) {
    telemetry->upload_ms = Milliseconds(begin, Clock::now());
    telemetry->weight_bytes = bytes;
  }
  return std::unique_ptr<LatentUpscalerSession>(
      new LatentUpscalerSession(std::move(impl)));
}

std::uint64_t LatentUpscalerSession::ActivationBytes(
    const LatentUpscalerConfig& config, int frames, int height, int width,
    int target_height, int target_width) {
  const std::uint64_t cells = static_cast<std::uint64_t>(frames) *
                              std::max(height * width,
                                       target_height * target_width);
  const std::uint64_t c = static_cast<std::uint64_t>(config.channels);
  // x, h (FP32), two FP16 operands, input/output latents and the conv_out
  // result, statistics.
  return cells * c * (4 + 4 + 2 + 2) +
         static_cast<std::uint64_t>(frames) * height * width *
             (kLatentUpscalerLatentChannels * 4 + kInputPad * 2) +
         static_cast<std::uint64_t>(frames) * target_height * target_width *
             kLatentUpscalerLatentChannels * 8 +
         static_cast<std::uint64_t>(frames) * kLatentUpscalerGroups * 8 +
         (1ULL << 20U);
}

bool LatentUpscalerSession::Upscale(std::span<const float> latent, int frames,
                                    int height, int width, int target_height,
                                    int target_width, int tier,
                                    std::vector<float>* output,
                                    LatentUpscalerTelemetry* telemetry,
                                    std::string* error) {
  const Impl& m = *impl_;
  const std::size_t cells = static_cast<std::size_t>(frames) * height * width;
  if (frames < 1 || height < 1 || width < 1 ||
      latent.size() != cells * kLatentUpscalerLatentChannels ||
      target_height < height || target_width < width ||
      target_height > 4 * height || target_width > 4 * width ||
      tier < kLatentUpscalerMinimumTier || tier > kLatentUpscalerMaximumTier) {
    SetError(error, "H3 latent upscale: invalid shape, scale or tier");
    return false;
  }
  const auto begin = Clock::now();
  const int c = m.config.channels;
  const std::vector<float> embedding = LatentUpscalerEmbedding(
      m.host, static_cast<double>(target_height) / height,
      static_cast<double>(target_width) / width, tier);
  const std::vector<std::vector<float>> modulation =
      LatentUpscalerModulation(m.host, embedding);
  std::vector<float> affine;
  for (const std::vector<float>& block : modulation) {
    affine.insert(affine.end(), block.begin(), block.end());
  }
  const BilinearAxis ys = ResolveBilinearAxis(height, target_height);
  const BilinearAxis xs = ResolveBilinearAxis(width, target_width);

  const int low = height * width;
  const int high = target_height * target_width;
  const std::size_t big = static_cast<std::size_t>(frames) * high * c;
  const std::size_t target_cells = static_cast<std::size_t>(frames) * high;
  DeviceBuffer x, h, a, b, input, raw, result, stats, mod;
  DeviceBuffer yi0, yi1, yl, xi0, xi1, xl;
  if (!x.Allocate(big * 4, "x", error) || !h.Allocate(big * 4, "h", error) ||
      !a.Allocate(big * 2, "a", error) || !b.Allocate(big * 2, "b", error) ||
      !input.Upload(latent.data(), latent.size() * 4, "latent", error) ||
      !raw.Allocate(target_cells * kLatentUpscalerLatentChannels * 4, "raw",
                    error) ||
      !result.Allocate(target_cells * kLatentUpscalerLatentChannels * 4,
                       "result", error) ||
      !stats.Allocate(static_cast<std::size_t>(frames) *
                          kLatentUpscalerGroups * 8,
                      "stats", error) ||
      !mod.Upload(affine.data(), affine.size() * 4, "modulation", error) ||
      !yi0.Upload(ys.i0.data(), ys.i0.size() * 4, "taps", error) ||
      !yi1.Upload(ys.i1.data(), ys.i1.size() * 4, "taps", error) ||
      !yl.Upload(ys.lambda.data(), ys.lambda.size() * 4, "taps", error) ||
      !xi0.Upload(xs.i0.data(), xs.i0.size() * 4, "taps", error) ||
      !xi1.Upload(xs.i1.data(), xs.i1.size() * 4, "taps", error) ||
      !xl.Upload(xs.lambda.data(), xs.lambda.size() * 4, "taps", error)) {
    return false;
  }
  float* xp = x.As<float>();
  float* hp = h.As<float>();
  Half* ap = a.As<Half>();
  Half* bp = b.As<Half>();
  float* sp = stats.As<float>();

  // u (FP16, 32 channels, reusing `a`) -> conv_in -> x.
  hipLaunchKernelGGL(PrepareInputKernel, dim3(Grid(cells * kInputPad)),
                     dim3(kThreads), 0, nullptr, input.As<float>(), m.mean.get(),
                     m.deviation.get(), cells, ap);
  if (!Check(hipGetLastError(), "input launch", error) ||
      !m.Conv(m.conv_in, ap, frames, height, width, false, xp, error)) {
    return false;
  }
  std::size_t block_index = 0;
  for (int half = 0; half < 2; ++half) {
    int fh = height, fw = width;
    if (half == 1) {
      const std::size_t total = big;
      hipLaunchKernelGGL(BilinearKernel, dim3(Grid(total)), dim3(kThreads), 0,
                         nullptr, xp, height, width, target_height,
                         target_width, c, frames, yi0.As<int>(), yi1.As<int>(),
                         yl.As<float>(), xi0.As<int>(), xi1.As<int>(),
                         xl.As<float>(), hp);
      if (!Check(hipGetLastError(), "bilinear launch", error)) {
        return false;
      }
      std::swap(xp, hp);
      fh = target_height;
      fw = target_width;
    }
    const int pixels = fh * fw;
    const int count = half == 0 ? m.config.in_blocks : m.config.out_blocks;
    const DeviceTemporal& temporal = m.temporal[half];
    for (int index = 0; index < count; ++index) {
      const DeviceResBlock& block = m.blocks[block_index];
      const float* affine_weight =
          mod.As<float>() + block_index * static_cast<std::size_t>(2 * c);
      ++block_index;
      if (!m.NormSilu(xp, block.norm1_weight.get(), block.norm1_bias.get(),
                      frames, pixels, sp, ap, error) ||
          !m.Conv(block.conv1, ap, frames, fh, fw, false, hp, error) ||
          !m.NormSilu(hp, affine_weight, affine_weight + c, frames, pixels, sp,
                      ap, error) ||
          !m.Conv(block.conv2, ap, frames, fh, fw, true, xp, error)) {
        return false;
      }
      if (index % 2 == 0) {
        if (!m.NormSilu(xp, temporal.norm_weight.get(),
                        temporal.norm_bias.get(), frames, pixels, sp, ap,
                        error)) {
          return false;
        }
        const std::size_t total =
            static_cast<std::size_t>(frames) * pixels * c;
        hipLaunchKernelGGL(TemporalDepthwiseKernel, dim3(Grid(total)),
                           dim3(kThreads), 0, nullptr, ap,
                           temporal.dw_weight.get(), temporal.dw_bias.get(),
                           frames, pixels, c, m.config.temporal_kernel, bp);
        if (!Check(hipGetLastError(), "temporal launch", error) ||
            !m.Conv(temporal.pw, bp, frames, fh, fw, true, xp, error)) {
          return false;
        }
      }
    }
  }
  if (!m.NormSilu(xp, m.norm_out_weight.get(), m.norm_out_bias.get(), frames,
                  high, sp, ap, error) ||
      !m.Conv(m.conv_out, ap, frames, target_height, target_width, false,
              raw.As<float>(), error)) {
    return false;
  }
  hipLaunchKernelGGL(FinishKernel,
                     dim3(Grid(target_cells * kLatentUpscalerLatentChannels)),
                     dim3(kThreads), 0, nullptr, raw.As<float>(), m.mean.get(),
                     m.deviation.get(), target_cells, result.As<float>());
  output->resize(target_cells * kLatentUpscalerLatentChannels);
  if (!Check(hipGetLastError(), "finish launch", error) ||
      !Check(hipMemcpy(output->data(), result.data, output->size() * 4,
                       hipMemcpyDeviceToHost),
             "download", error)) {
    return false;
  }
  if (telemetry != nullptr) {
    telemetry->forward_ms = Milliseconds(begin, Clock::now());
    telemetry->weight_bytes = m.weight_bytes;
    telemetry->activation_bytes = x.bytes + h.bytes + a.bytes + b.bytes +
                                  input.bytes + raw.bytes + result.bytes;
  }
  (void)low;
  return true;
}

}  // namespace gufo::minimax_h3
