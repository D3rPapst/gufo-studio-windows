// Written with AI assistance (Claude Code).
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include "src/models/wan22/attention.hip.hpp"
#include "src/models/wan22/gemm.hpp"
#include "src/models/wan22/longcat_dit.hpp"
#include "src/models/wan22/parallel_read.hpp"

// LongCat-Video-Avatar 1.6 DiT; see longcat_dit.hpp. Kernels follow
// transformer21.hip (Wan 2.1 14B) at width 4096.

namespace gufo::models::wan22 {
namespace {

constexpr int kW = LongCatDit::kWidth;
constexpr int kHeads = 32;
constexpr int kHeadDim = 128;
constexpr int kFfn = 11008;
constexpr int kFfnChunk = 8192;
constexpr int kTemb = 512;
constexpr int kFreq = 256;
constexpr int kPatchIn = 16 * 4;
constexpr int kPatchOut = 16 * 4;
constexpr int kRopePairs = kHeadDim / 2;
constexpr int kRopeTimePairs = 22;
constexpr int kRopeSpacePairs = 21;
constexpr int kAudioTokens = LongCatDit::kAudioTokens;
constexpr int kAudioWidth = LongCatDit::kAudioWidth;
constexpr int kAudioFirst = 5 * 5 * 1280;        // proj1 input
constexpr int kAudioLater = 8 * 5 * 1280;        // proj1_vf input
constexpr int kAudioHidden = 512;
constexpr int kThreads = 256;
constexpr int kRowValues = kW / kThreads;  // 16
constexpr std::size_t kStagingBytes = 32U << 20U;
constexpr std::size_t kSector = 4096;

__device__ __forceinline__ float FromBf16(std::uint16_t v) {
  return __uint_as_float(static_cast<unsigned int>(v) << 16U);
}
__device__ __forceinline__ std::uint16_t ToBf16(float value) {
  const unsigned int bits = __float_as_uint(value);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16U) | 0x40U);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >>
                                    16U);
}
__device__ __forceinline__ float RoundBf16(float v) {
  return FromBf16(ToBf16(v));
}
__device__ __forceinline__ float Silu(float x) { return x / (1.0F + expf(-x)); }

__device__ __forceinline__ float BlockSum(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride)
      shared[tid] += shared[tid + stride];
    __syncthreads();
  }
  const float r = shared[0];
  __syncthreads();
  return r;
}

// out = bf16(int8 * bf16(scale[row])), four values a thread.
__global__ void UnpackI8Kernel(const std::uint32_t* weight, const float* scale,
                               int columns, std::size_t quads,
                               std::uint16_t* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= quads)
    return;
  const std::size_t row = (4 * i) / static_cast<std::size_t>(columns);
  const float s = RoundBf16(scale[row]);
  const std::uint32_t w = weight[i];
  ushort4 v;
  v.x = ToBf16(static_cast<float>(static_cast<std::int8_t>(w & 0xFFU)) * s);
  v.y = ToBf16(static_cast<float>(static_cast<std::int8_t>((w >> 8U) & 0xFFU)) * s);
  v.z = ToBf16(static_cast<float>(static_cast<std::int8_t>((w >> 16U) & 0xFFU)) * s);
  v.w = ToBf16(static_cast<float>(static_cast<std::int8_t>(w >> 24U)) * s);
  reinterpret_cast<ushort4*>(out)[i] = v;
}

// out[f, r] = sum_c (int8[r, c] * scale[r]) * act(in[f, c]) + bias[r], FP32.
template<bool kSilu>
__global__ void MatVecI8Kernel(const std::int8_t* weight, const float* scale,
                               const float* bias, const float* in, int columns,
                               int rows, float* out) {
  __shared__ float shared[kThreads];
  const int r = blockIdx.x, f = blockIdx.y;
  const std::int8_t* w = weight + static_cast<std::size_t>(r) * columns;
  const float* x = in + static_cast<std::size_t>(f) * columns;
  const float s = scale[r];
  float sum = 0;
  for (int c = threadIdx.x; c < columns; c += kThreads) {
    float v = x[c];
    if constexpr (kSilu)
      v = Silu(v);
    sum += (static_cast<float>(w[c]) * s) * v;
  }
  sum = BlockSum(sum, shared);
  if (threadIdx.x == 0)
    out[static_cast<std::size_t>(f) * rows + r] = sum + bias[r];
}

__global__ void SinusoidKernel(float timestep, int cond, float* out) {
  const int f = blockIdx.x, i = threadIdx.x;  // 0..127
  const float t = f < cond ? 0.0F : timestep;
  const float freq = expf(-9.210340371976184F * static_cast<float>(i) / 128.0F);
  const float a = t * freq;
  out[f * kFreq + i] = cosf(a);
  out[f * kFreq + 128 + i] = sinf(a);
}

// patches[t, c * 4 + kh * 2 + kw] = bf16(x[c, f, 2h + kh, 2w + kw]).
__global__ void PatchKernel(const float* latent, int frames, int height,
                            int width, std::uint16_t* patches) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int ph = height / 2, pw = width / 2;
  const std::size_t tokens = static_cast<std::size_t>(frames) * ph * pw;
  if (index >= tokens * kPatchIn)
    return;
  const std::size_t token = index / kPatchIn;
  const int column = static_cast<int>(index % kPatchIn);
  const int c = column / 4, kh = (column / 2) % 2, kw = column % 2;
  const int w = static_cast<int>(token % pw);
  const int h = static_cast<int>((token / pw) % ph);
  const int f = static_cast<int>(token / (static_cast<std::size_t>(pw) * ph));
  patches[index] = ToBf16(
      latent[((static_cast<std::size_t>(c) * frames + f) * height + 2 * h +
              kh) * width + 2 * w + kw]);
}

__global__ void Bf16ToF32Kernel(const std::uint16_t* in, std::size_t count,
                                float* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = FromBf16(in[i]);
}

// Layer norm (FP32, eps 1e-6) of rows of width 4096 (FP32 or BF16 input),
// then affine (weight, bias) or per-frame modulation y * (1 + scale) + shift
// (frame = row / frame_rows + frame_offset, tables [frames][stride]); BF16 out.
struct NormArgs {
  const float* weight{nullptr};
  const float* bias{nullptr};
  const float* shift{nullptr};
  const float* scale{nullptr};
  int stride{0};
  int frame_rows{1};
  int frame_offset{0};
};
template<typename In>
__global__ void LayerNormKernel(const In* hidden, NormArgs a,
                                std::uint16_t* out) {
  __shared__ float shared[kThreads];
  const std::size_t row = blockIdx.x;
  const In* x = hidden + row * kW;
  float v[kRowValues];
  float sum = 0;
#pragma unroll
  for (int i = 0; i < kRowValues; ++i) {
    if constexpr (sizeof(In) == 2)
      v[i] = FromBf16(x[threadIdx.x + i * kThreads]);
    else
      v[i] = x[threadIdx.x + i * kThreads];
    sum += v[i];
  }
  const float mean = BlockSum(sum, shared) / kW;
  float sq = 0;
#pragma unroll
  for (int i = 0; i < kRowValues; ++i) {
    v[i] -= mean;
    sq += v[i] * v[i];
  }
  const float rstd = rsqrtf(BlockSum(sq, shared) / kW + 1e-6F);
  const int frame = static_cast<int>(row) / a.frame_rows + a.frame_offset;
  std::uint16_t* target = out + row * kW;
#pragma unroll
  for (int i = 0; i < kRowValues; ++i) {
    const int c = threadIdx.x + i * kThreads;
    float y = v[i] * rstd;
    if (a.scale != nullptr) {
      const std::size_t m = static_cast<std::size_t>(frame) * a.stride + c;
      y = y * (a.scale[m] + 1.0F) + a.shift[m];
    } else if (a.weight != nullptr) {
      y = y * a.weight[c] + a.bias[c];
    }
    target[c] = ToBf16(y);
  }
}

// Layer norm with affine of BF16 rows of any width (audio tokens, eps 1e-5).
__global__ void LayerNormAnyKernel(const std::uint16_t* x, int width,
                                   const float* weight, const float* bias,
                                   float epsilon, std::uint16_t* out) {
  __shared__ float shared[kThreads];
  const std::uint16_t* row = x + static_cast<std::size_t>(blockIdx.x) * width;
  float sum = 0;
  for (int c = threadIdx.x; c < width; c += kThreads)
    sum += FromBf16(row[c]);
  const float mean = BlockSum(sum, shared) / width;
  float sq = 0;
  for (int c = threadIdx.x; c < width; c += kThreads) {
    const float d = FromBf16(row[c]) - mean;
    sq += d * d;
  }
  const float rstd = rsqrtf(BlockSum(sq, shared) / width + epsilon);
  std::uint16_t* target = out + static_cast<std::size_t>(blockIdx.x) * width;
  for (int c = threadIdx.x; c < width; c += kThreads)
    target[c] = ToBf16((FromBf16(row[c]) - mean) * rstd * weight[c] + bias[c]);
}

// One head of one row of a BF16 linear output: optional RMS norm over the
// head (y = bf16(x * rstd), then bf16(y * w), as RMSNorm_FP32), optional
// RoPE (FP32 on the BF16 values), written head-major to `full`
// [heads][rows][128] and/or split at `split` into `low` [heads][split][128]
// and `high` [heads][rows - split][128]. Grid (rows, heads), 64 threads.
struct HeadArgs {
  const std::uint16_t* linear{nullptr};
  int stride{0};
  int rows{0};
  const float* norm{nullptr};
  const float2* rope{nullptr};
  std::uint16_t* full{nullptr};
  std::uint16_t* low{nullptr};   // rows [0, split)
  std::uint16_t* mid{nullptr};   // rows [split, split2)
  std::uint16_t* high{nullptr};  // rows [split2, rows)
  int split{0};
  int split2{0};
};
__global__ void HeadKernel(HeadArgs a) {
  __shared__ float shared[64];
  const int row = blockIdx.x, head = blockIdx.y, p = threadIdx.x;
  const std::uint16_t* x =
      a.linear + static_cast<std::size_t>(row) * a.stride + head * kHeadDim;
  float v0 = FromBf16(x[2 * p]), v1 = FromBf16(x[2 * p + 1]);
  if (a.norm != nullptr) {
    shared[p] = v0 * v0 + v1 * v1;
    __syncthreads();
    for (int s = 32; s > 0; s /= 2) {
      if (p < s)
        shared[p] += shared[p + s];
      __syncthreads();
    }
    const float rstd = rsqrtf(shared[0] / kHeadDim + 1e-6F);
    v0 = RoundBf16(RoundBf16(v0 * rstd) * a.norm[2 * p]);
    v1 = RoundBf16(RoundBf16(v1 * rstd) * a.norm[2 * p + 1]);
  }
  if (a.rope != nullptr) {
    const float2 cs = a.rope[static_cast<std::size_t>(row) * kRopePairs + p];
    const float r0 = v0 * cs.x - v1 * cs.y;
    const float r1 = v1 * cs.x + v0 * cs.y;
    v0 = r0;
    v1 = r1;
  }
  const std::uint16_t b0 = ToBf16(v0), b1 = ToBf16(v1);
  const auto put = [&](std::uint16_t* out, int rows, int r) {
    std::uint16_t* t =
        out + (static_cast<std::size_t>(head) * rows + r) * kHeadDim + 2 * p;
    t[0] = b0;
    t[1] = b1;
  };
  if (a.full != nullptr)
    put(a.full, a.rows, row);
  if (a.low != nullptr && row < a.split)
    put(a.low, a.split, row);
  if (a.mid != nullptr && row >= a.split && row < a.split2)
    put(a.mid, a.split2 - a.split, row - a.split);
  if (a.high != nullptr && row >= a.split2)
    put(a.high, a.rows - a.split2, row - a.split2);
}

// In-place head RMS norm of row-major BF16 data (columns [offset, offset +
// 4096) of rows of `stride`). Grid (rows, heads), 64 threads.
__global__ void HeadNormInPlaceKernel(std::uint16_t* data, int stride,
                                      int offset, const float* norm) {
  __shared__ float shared[64];
  const int row = blockIdx.x, head = blockIdx.y, p = threadIdx.x;
  std::uint16_t* x = data + static_cast<std::size_t>(row) * stride + offset +
                     head * kHeadDim;
  const float v0 = FromBf16(x[2 * p]), v1 = FromBf16(x[2 * p + 1]);
  shared[p] = v0 * v0 + v1 * v1;
  __syncthreads();
  for (int s = 32; s > 0; s /= 2) {
    if (p < s)
      shared[p] += shared[p + s];
    __syncthreads();
  }
  const float rstd = rsqrtf(shared[0] / kHeadDim + 1e-6F);
  x[2 * p] = ToBf16(RoundBf16(v0 * rstd) * norm[2 * p]);
  x[2 * p + 1] = ToBf16(RoundBf16(v1 * rstd) * norm[2 * p + 1]);
}

// hidden[row0 + i] = bf16(hidden + gate * y) for the rows of y (gate per
// frame: frame = (row0 + i / W) / frame_rows; null = 1).
__global__ void ResidualKernel(const std::uint16_t* y, const float* gate,
                               int stride, int frame_rows, std::size_t row0,
                               std::size_t count, float* hidden) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const std::size_t row = row0 + i / kW;
  const int c = static_cast<int>(i % kW);
  float g = 1.0F;
  if (gate != nullptr)
    g = gate[static_cast<std::size_t>(row / frame_rows) * stride + c];
  float* h = hidden + row0 * kW + i;
  *h = RoundBf16(*h + g * FromBf16(y[i]));
}

// Residual stream from the patch embedding (BF16 values).
__global__ void SetKernel(const std::uint16_t* y, std::size_t count,
                          float* hidden) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    hidden[i] = FromBf16(y[i]);
}

__global__ void SwiGluKernel(std::uint16_t* a, const std::uint16_t* b,
                             std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    a[i] = ToBf16(RoundBf16(Silu(FromBf16(a[i]))) * FromBf16(b[i]));
}

__global__ void GeluTanhKernel(std::uint16_t* x, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float v = FromBf16(x[i]);
  const float inner = 0.7978845608028654F * (v + 0.044715F * v * v * v);
  x[i] = ToBf16(0.5F * v * (1.0F + tanhf(inner)));
}

__global__ void ReluKernel(std::uint16_t* x, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count && FromBf16(x[i]) < 0.0F)
    x[i] = 0;
}

__global__ void ZeroRowsKernel(std::uint16_t* x, std::size_t from,
                               std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    x[from + i] = 0;
}

// Audio cross-attention of one noise token (one block, 256 threads):
// queries row-major [rows][4096] (RMS-normed), kv [frames][32][8192] (keys
// RMS-normed), the token's frame = row / frame_tokens. 32 heads x 32 keys.
__global__ void AudioAttentionKernel(const std::uint16_t* query,
                                     const std::uint16_t* kv,
                                     int frame_tokens, std::uint16_t* out) {
  __shared__ float q[kW];
  __shared__ float scores[kHeads * kAudioTokens];
  const std::size_t token = blockIdx.x;
  const int frame = static_cast<int>(token / frame_tokens);
  const std::uint16_t* x = query + token * kW;
  for (int c = threadIdx.x; c < kW; c += kThreads)
    q[c] = FromBf16(x[c]);
  __syncthreads();
  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  const std::uint16_t* fkv =
      kv + static_cast<std::size_t>(frame) * kAudioTokens * 2 * kW;
  for (int index = threadIdx.x; index < kHeads * kAudioTokens;
       index += kThreads) {
    const int head = index / kAudioTokens, j = index % kAudioTokens;
    const std::uint16_t* k =
        fkv + static_cast<std::size_t>(j) * 2 * kW + head * kHeadDim;
    const float* qh = q + head * kHeadDim;
    float dot = 0;
#pragma unroll 8
    for (int d = 0; d < kHeadDim; ++d)
      dot += qh[d] * FromBf16(k[d]);
    scores[index] = dot * scale;
  }
  __syncthreads();
  if (threadIdx.x < kHeads) {
    float* row = scores + threadIdx.x * kAudioTokens;
    float m = -INFINITY;
    for (int j = 0; j < kAudioTokens; ++j)
      m = fmaxf(m, row[j]);
    float sum = 0;
    for (int j = 0; j < kAudioTokens; ++j) {
      row[j] = expf(row[j] - m);
      sum += row[j];
    }
    for (int j = 0; j < kAudioTokens; ++j)
      row[j] /= sum;
  }
  __syncthreads();
  for (int c = threadIdx.x; c < kW; c += kThreads) {
    const float* p = scores + (c / kHeadDim) * kAudioTokens;
    const std::uint16_t* v = fkv + kW + c;
    float sum = 0;
    for (int j = 0; j < kAudioTokens; ++j)
      sum += p[j] * FromBf16(v[static_cast<std::size_t>(j) * 2 * kW]);
    out[token * kW + c] = ToBf16(sum);
  }
}

// FP32 final projection out[t, o] = x[t] . w[o] + b[o] (64 outputs).
__global__ void FinalLinearKernel(const std::uint16_t* x, const float* w,
                                  const float* b, float* out) {
  __shared__ float row[kW];
  __shared__ float part[kThreads];
  const std::size_t t = blockIdx.x;
  for (int c = threadIdx.x; c < kW; c += kThreads)
    row[c] = FromBf16(x[t * kW + c]);
  __syncthreads();
  const int o = threadIdx.x / 4, q = threadIdx.x % 4;
  const float* wo = w + static_cast<std::size_t>(o) * kW + q * (kW / 4);
  const float* xr = row + q * (kW / 4);
  float sum = 0;
  for (int c = 0; c < kW / 4; ++c)
    sum += xr[c] * wo[c];
  part[threadIdx.x] = sum;
  __syncthreads();
  if (q == 0)
    out[t * kPatchOut + o] = part[threadIdx.x] + part[threadIdx.x + 1] +
                             part[threadIdx.x + 2] + part[threadIdx.x + 3] +
                             b[o];
}

// noise[c, f, 2h + kh, 2w + kw] = linear[t, (kh * 2 + kw) * 16 + c].
__global__ void UnpatchKernel(const float* linear, int frames, int height,
                              int width, float* noise) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int ph = height / 2, pw = width / 2;
  const std::size_t tokens = static_cast<std::size_t>(frames) * ph * pw;
  if (index >= tokens * kPatchOut)
    return;
  const std::size_t token = index / kPatchOut;
  const int column = static_cast<int>(index % kPatchOut);
  const int kh = column / 32, kw = (column / 16) % 2, c = column % 16;
  const int w = static_cast<int>(token % pw);
  const int h = static_cast<int>((token / pw) % ph);
  const int f = static_cast<int>(token / (static_cast<std::size_t>(pw) * ph));
  noise[((static_cast<std::size_t>(c) * frames + f) * height + 2 * h + kh) *
            width + 2 * w + kw] = linear[index];
}

unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + 255) / 256);
}
void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}
bool Check(hipError_t status, const char* what, std::string* error) {
  if (status == hipSuccess)
    return true;
  SetError(error, std::string("LongCat DiT ") + what + ": " +
                      hipGetErrorString(status));
  return false;
}
float HostBf16ToFloat(std::uint16_t h) {
  const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16U;
  float v;
  std::memcpy(&v, &bits, 4);
  return v;
}
float HalfToFloat(std::uint16_t h) {
  const int sign = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float value;
  if (e == 0)
    value = std::ldexp(static_cast<float>(m), -24);
  else if (e == 31)
    value = m != 0 ? NAN : INFINITY;
  else
    value = std::ldexp(static_cast<float>(1024 + m), e - 25);
  return sign != 0 ? -value : value;
}
std::uint16_t HostBf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16U) | 0x40U);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >>
                                    16U);
}

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : data_(std::exchange(o.data_, nullptr)) {}
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      Release();
      data_ = std::exchange(o.data_, nullptr);
    }
    return *this;
  }
  ~DeviceBuffer() { Release(); }
  bool Allocate(std::size_t bytes, std::string* error) {
    Release();
    return Check(hipMalloc(&data_, std::max<std::size_t>(bytes, 256)),
                 "device allocation", error);
  }
  void Release() {
    if (data_ != nullptr)
      (void)hipFree(data_);
    data_ = nullptr;
  }
  std::uint16_t* get() const { return static_cast<std::uint16_t*>(data_); }
  float* f32() const { return static_cast<float*>(data_); }
  void* raw() const { return data_; }

private:
  void* data_{nullptr};
};

enum class DType { kI8, kF16, kBF16, kF32 };

struct TensorLocation {
  int file{0};
  std::uint64_t offset{0}, bytes{0}, count{0};
  DType dtype{DType::kF32};
  std::vector<std::size_t> shape;
};

struct Int8Linear {
  DeviceBuffer weight;  // int8 [rows, columns]
  DeviceBuffer scale;   // FP32 [rows]
  int rows{0}, columns{0};
  DeviceBuffer up[LongCatDit::kLoraSets], down[LongCatDit::kLoraSets];  // BF16
  int rank[LongCatDit::kLoraSets]{};
};

struct Block {
  Int8Linear qkv, proj, cross_q, cross_kv, cross_proj, audio_q, audio_kv,
      audio_proj, w1, w2, w3, adaln, audio_adaln;
  DeviceBuffer qkv_b, proj_b, cross_q_b, cross_kv_b, cross_proj_b, audio_q_b,
      audio_kv_b, audio_proj_b;  // BF16
  DeviceBuffer adaln_b, audio_adaln_b;  // FP32
  DeviceBuffer q_norm, k_norm, cross_q_norm, cross_k_norm, audio_q_norm,
      audio_k_norm;  // FP32 [128]
  DeviceBuffer cross_norm_w, cross_norm_b, video_norm_w, video_norm_b;  // FP32
};

bool AddLowRank(rocblas_handle blas, const void* up, const void* down,
                int rank, int rows, int columns, float strength, void* target,
                std::string* error) {
  const float beta = 1.0F;
  if (rocblas_gemm_ex(blas, rocblas_operation_none, rocblas_operation_none,
                      columns, rows, rank, &strength, down,
                      rocblas_datatype_bf16_r, columns, up,
                      rocblas_datatype_bf16_r, rank, &beta, target,
                      rocblas_datatype_bf16_r, columns, target,
                      rocblas_datatype_bf16_r, columns, rocblas_datatype_f32_r,
                      rocblas_gemm_algo_standard, 0, 0) !=
      rocblas_status_success) {
    SetError(error, "LongCat DiT: LoRA GEMM failed");
    return false;
  }
  return true;
}

// "lora___lorahyphen___blocks___lorahyphen___0___lorahyphen___attn..." ->
// "blocks.0.attn...".
std::string LoraModuleName(const std::string& key) {
  static const std::string kHead = "lora___lorahyphen___";
  static const std::string kSep = "___lorahyphen___";
  std::string s = key.rfind(kHead, 0) == 0 ? key.substr(kHead.size()) : key;
  for (std::size_t at; (at = s.find(kSep)) != std::string::npos;)
    s.replace(at, kSep.size(), ".");
  return s;
}

}  // namespace

struct LongCatDit::Impl {
  ~Impl() {
    for (auto file : files)
      if (platform::FileValid(file))
        platform::CloseFile(file);
    for (void* b : staging)
      if (b != nullptr)
        (void)hipHostFree(b);
    for (hipEvent_t e : staged)
      if (e != nullptr)
        (void)hipEventDestroy(e);
    if (blas != nullptr)
      (void)rocblas_destroy_handle(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  bool Index(const std::filesystem::path& path, const std::string& tag,
             bool lora, std::string* error);
  const TensorLocation* Find(const std::string& name) const {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
  }
  bool ReadF32(const std::string& name, std::size_t count,
               std::vector<float>* out, std::string* error);
  bool UploadRaw(const TensorLocation& l, void* target, std::string* error);
  bool UploadF32(DeviceBuffer& b, const std::vector<float>& host,
                 std::string* error);
  bool UploadBf16(DeviceBuffer& b, const std::vector<float>& host,
                  std::string* error);
  bool Vector(DeviceBuffer& b, const std::string& name, std::size_t count,
              bool bf16, std::string* error) {
    std::vector<float> host;
    return ReadF32(name, count, &host, error) &&
           (bf16 ? UploadBf16(b, host, error) : UploadF32(b, host, error));
  }
  bool LoadLinear(Int8Linear& l, const std::string& base, int rows,
                  int columns, std::string* error);
  bool LoadLora(Int8Linear& l, const std::string& base, int set,
                std::string* error);
  bool Unpack(const Int8Linear& l, std::uint16_t* target, float dmd,
              float opsd, std::string* error);
  bool Gemm(const std::uint16_t* w, const DeviceBuffer& bias,
            const std::uint16_t* in, std::uint16_t* out, int tokens, int rows,
            int columns, std::string* error) {
    return gemm.Run(w, bias.get(), in, out, tokens, rows, columns, error);
  }
  bool LinearGemmUnpacked(const Int8Linear& l, const DeviceBuffer& bias,
                          const std::uint16_t* in, std::uint16_t* out,
                          int tokens, float dmd, float opsd,
                          std::string* error) {
    return Unpack(l, scratch.get(), dmd, opsd, error) &&
           Gemm(scratch.get(), bias, in, out, tokens, l.rows, l.columns,
                error);
  }
  void MatVec(const Int8Linear& l, const DeviceBuffer& bias, const float* in,
              int frames, bool silu, float* out) {
    const dim3 grid(static_cast<unsigned>(l.rows), static_cast<unsigned>(frames));
    if (silu)
      MatVecI8Kernel<true><<<grid, kThreads, 0, stream>>>(
          static_cast<const std::int8_t*>(l.weight.raw()), l.scale.f32(),
          bias.f32(), in, l.columns, l.rows, out);
    else
      MatVecI8Kernel<false><<<grid, kThreads, 0, stream>>>(
          static_cast<const std::int8_t*>(l.weight.raw()), l.scale.f32(),
          bias.f32(), in, l.columns, l.rows, out);
  }
  bool Reserve(int tokens, int frames, std::string* error);
  bool PrepareContext(float dmd, float opsd, std::string* error);
  bool Download(const void* device, bool bf16, std::size_t count,
                std::vector<float>* out, std::string* error);

  std::vector<platform::PlatformFile> files;
  std::map<std::string, TensorLocation, std::less<>> tensors;
  int layers{kLayers};
  bool has_lora[kLoraSets]{};
  std::vector<Block> blocks;
  DeviceBuffer x_w, x_b;                       // BF16 [4096, 64], [4096]
  Int8Linear t0, t2, y0, y2, a1, a1vf, a2, a3, final_adaln;
  DeviceBuffer t0_b, t2_b, final_adaln_b;      // FP32
  DeviceBuffer y0_b, y2_b, a1_b, a1vf_b, a2_b, a3_b;  // BF16
  DeviceBuffer audio_norm_w, audio_norm_b;     // FP32 [768]
  DeviceBuffer final_w, final_b;               // FP32 [64, 4096], [64]

  // Text: embedded [512, 4096] BF16; per LoRA pair the keys/values.
  DeviceBuffer text_states;
  int text_rows{0};
  struct Context {
    float dmd{-1}, opsd{-1};
    DeviceBuffer key, packed;  // [layers] x [32][512][128], [32][128][512]
  };
  Context contexts[2];
  int next_context{0};

  // Audio tokens [latent frames][32][768] BF16.
  DeviceBuffer audio_tokens;
  int audio_frames{0};

  // Activations.
  int reserved_tokens{0}, reserved_frames{0};
  DeviceBuffer latent, patches, hidden, normed, linear, query_lo, query_mid,
      query_hi, key_full, key_lo, key_mid, value_full, value_lo, value_mid,
      packed_full, packed_lo, packed_mid,
      attention, ffn_a, ffn_b, rope, out_linear, noise, audio_kv;
  DeviceBuffer scratch;  // unpacked BF16 weights (3 x FFN matrix)
  int rope_frames{0}, rope_height{0}, rope_width{0};
  DeviceBuffer sinusoid, temb_hidden, temb, mod, audio_mod, final_mod;  // FP32
  std::size_t activation_bytes{0}, weight_bytes{0};

  hipStream_t stream{nullptr};
  rocblas_handle blas{nullptr};
  LinearGemm gemm;
  void* staging[2]{};
  hipEvent_t staged[2]{};
  int next_slot{0};
};

bool LongCatDit::Impl::Index(const std::filesystem::path& path,
                             const std::string& tag, bool lora,
                             std::string* error) {
  std::string open_error;
  files.push_back(platform::OpenReadFile(path, &open_error));
  const int file = static_cast<int>(files.size()) - 1;
  if (!platform::FileValid(files.back())) {
    SetError(error, "cannot open " + path.string() + ": " + open_error);
    return false;
  }
  const auto size = platform::FileSizeBytes(files.back());
  std::uint64_t header = 0;
  if (!size || platform::ReadFileAt(files.back(), &header, 8, 0) != 8 ||
      header == 0 || header > (64U << 20U) || header > *size - 8) {
    SetError(error, "invalid safetensors header in " + path.string());
    return false;
  }
  std::string text(static_cast<std::size_t>(header), '\0');
  if (platform::ReadFileAt(files.back(), text.data(), text.size(), 8) !=
      text.size()) {
    SetError(error, "short read of " + path.string());
    return false;
  }
  try {
    const json::Value root = json::parse(text);
    for (const auto& [name, entry] : root.members()) {
      if (name == "__metadata__")
        continue;
      const std::string dtype = entry.member_str("dtype");
      TensorLocation l;
      l.file = file;
      std::uint64_t element;
      if (dtype == "I8") {
        l.dtype = DType::kI8;
        element = 1;
      } else if (dtype == "F16") {
        l.dtype = DType::kF16;
        element = 2;
      } else if (dtype == "BF16") {
        l.dtype = DType::kBF16;
        element = 2;
      } else if (dtype == "F32") {
        l.dtype = DType::kF32;
        element = 4;
      } else {
        SetError(error, "unsupported tensor type " + dtype + " of " + name);
        return false;
      }
      const json::Value* shape = entry.find("shape");
      const json::Value* offsets = entry.find("data_offsets");
      if (shape == nullptr || offsets == nullptr || offsets->size() != 2) {
        SetError(error, "invalid tensor entry " + name);
        return false;
      }
      l.count = 1;
      for (const auto& d : shape->items()) {
        l.shape.push_back(d.as_size());
        l.count *= l.shape.back();
      }
      const std::uint64_t begin = offsets->items()[0].as_size();
      const std::uint64_t end = offsets->items()[1].as_size();
      if (end < begin || end - begin != l.count * element ||
          8 + header + end > *size) {
        SetError(error, "invalid tensor extent " + name);
        return false;
      }
      l.offset = 8 + header + begin;
      l.bytes = end - begin;
      tensors[tag + (lora ? LoraModuleName(name) : name)] = std::move(l);
    }
  } catch (const std::exception& e) {
    SetError(error, path.string() + ": " + e.what());
    return false;
  }
  return true;
}

bool LongCatDit::Impl::ReadF32(const std::string& name, std::size_t count,
                               std::vector<float>* out, std::string* error) {
  const TensorLocation* l = Find(name);
  if (l == nullptr || (count != 0 && l->count != count) ||
      l->dtype == DType::kI8) {
    SetError(error, "LongCat DiT: missing or misshaped tensor " + name);
    return false;
  }
  std::vector<std::byte> bytes(l->bytes);
  if (platform::ReadFileAt(files[l->file], bytes.data(), bytes.size(),
                           l->offset) != bytes.size()) {
    SetError(error, "short read of " + name);
    return false;
  }
  out->resize(l->count);
  for (std::size_t i = 0; i < l->count; ++i) {
    std::uint16_t h;
    switch (l->dtype) {
    case DType::kF32:
      std::memcpy(&(*out)[i], bytes.data() + 4 * i, 4);
      break;
    case DType::kF16:
      std::memcpy(&h, bytes.data() + 2 * i, 2);
      (*out)[i] = HalfToFloat(h);
      break;
    case DType::kBF16:
      std::memcpy(&h, bytes.data() + 2 * i, 2);
      (*out)[i] = HostBf16ToFloat(h);
      break;
    case DType::kI8:
      break;
    }
  }
  return true;
}

bool LongCatDit::Impl::UploadRaw(const TensorLocation& l, void* target,
                                 std::string* error) {
  for (std::uint64_t copied = 0; copied < l.bytes;) {
    const std::size_t chunk = static_cast<std::size_t>(
        std::min<std::uint64_t>(kStagingBytes, l.bytes - copied));
    const int slot = next_slot;
    next_slot ^= 1;
    if (!Check(hipEventSynchronize(staged[slot]), "weight staging", error))
      return false;
    const std::uint64_t offset = l.offset + copied;
    const std::uint64_t aligned = offset / kSector * kSector;
    const auto lead = static_cast<std::size_t>(offset - aligned);
    const std::size_t span = (lead + chunk + kSector - 1U) / kSector * kSector;
    auto* buffer = static_cast<std::byte*>(staging[slot]);
    if (ReadFileParallel(files[l.file], buffer, span, aligned) < lead + chunk) {
      SetError(error, "short weight read");
      return false;
    }
    if (!Check(hipMemcpyAsync(static_cast<std::byte*>(target) + copied,
                              buffer + lead, chunk, hipMemcpyHostToDevice,
                              stream),
               "weight upload", error) ||
        !Check(hipEventRecord(staged[slot], stream), "weight upload", error))
      return false;
    copied += chunk;
  }
  return true;
}

bool LongCatDit::Impl::UploadF32(DeviceBuffer& b, const std::vector<float>& host,
                                 std::string* error) {
  weight_bytes += host.size() * 4;
  return b.Allocate(host.size() * 4, error) &&
         Check(hipMemcpy(b.raw(), host.data(), host.size() * 4,
                         hipMemcpyHostToDevice),
               "weight upload", error);
}

bool LongCatDit::Impl::UploadBf16(DeviceBuffer& b,
                                  const std::vector<float>& host,
                                  std::string* error) {
  std::vector<std::uint16_t> half(host.size());
  for (std::size_t i = 0; i < host.size(); ++i)
    half[i] = HostBf16(host[i]);
  weight_bytes += half.size() * 2;
  return b.Allocate(half.size() * 2, error) &&
         Check(hipMemcpy(b.raw(), half.data(), half.size() * 2,
                         hipMemcpyHostToDevice),
               "weight upload", error);
}

bool LongCatDit::Impl::LoadLinear(Int8Linear& l, const std::string& base,
                                  int rows, int columns, std::string* error) {
  const TensorLocation* w = Find(base + ".weight_int8");
  if (w == nullptr || w->dtype != DType::kI8 ||
      w->count != static_cast<std::uint64_t>(rows) * columns ||
      columns % 4 != 0) {
    SetError(error, "LongCat DiT: missing or misshaped INT8 tensor " + base);
    return false;
  }
  std::vector<float> scale;
  if (!ReadF32(base + ".weight_scale", static_cast<std::size_t>(rows), &scale,
               error) ||
      !UploadF32(l.scale, scale, error))
    return false;
  l.rows = rows;
  l.columns = columns;
  weight_bytes += w->bytes;
  if (!l.weight.Allocate(w->bytes, error) || !UploadRaw(*w, l.weight.raw(), error))
    return false;
  for (int set = 0; set < kLoraSets; ++set)
    if (has_lora[set] && !LoadLora(l, base, set, error))
      return false;
  return true;
}

// LoRA factors of `base` in set `set`, `up` scaled by alpha_scale; split ups
// (lora_up.blocks.i, one per output chunk) become a block-diagonal up.
bool LongCatDit::Impl::LoadLora(Int8Linear& l, const std::string& base,
                                int set, std::string* error) {
  const std::string tag = "lora" + std::to_string(set) + ":" + base;
  const TensorLocation* d = Find(tag + ".lora_down.weight");
  if (d == nullptr)
    return true;
  std::vector<float> down, alpha;
  if (d->shape.size() != 2 || d->shape[1] != static_cast<std::size_t>(l.columns) ||
      !ReadF32(tag + ".lora_down.weight", 0, &down, error) ||
      !ReadF32(tag + ".alpha_scale", 1, &alpha, error))
    return false;
  const int rank = static_cast<int>(d->shape[0]);
  std::vector<float> up(static_cast<std::size_t>(l.rows) * rank, 0.0F);
  if (Find(tag + ".lora_up.weight") != nullptr) {
    if (!ReadF32(tag + ".lora_up.weight", up.size(), &up, error))
      return false;
  } else {
    int parts = 0;
    while (Find(tag + ".lora_up.blocks." + std::to_string(parts) + ".weight"))
      ++parts;
    if (parts == 0 || l.rows % parts != 0 || rank % parts != 0) {
      SetError(error, "LongCat DiT: unsupported LoRA for " + base);
      return false;
    }
    const int rows = l.rows / parts, r = rank / parts;
    for (int p = 0; p < parts; ++p) {
      std::vector<float> block;
      if (!ReadF32(tag + ".lora_up.blocks." + std::to_string(p) + ".weight",
                   static_cast<std::size_t>(rows) * r, &block, error))
        return false;
      for (int i = 0; i < rows; ++i)
        std::copy_n(block.begin() + static_cast<std::size_t>(i) * r, r,
                    up.begin() + static_cast<std::size_t>(p * rows + i) * rank +
                        p * r);
    }
  }
  // The reference runs the LoRA in BF16: factors rounded, alpha_scale exact.
  for (float& v : up)
    v = HostBf16ToFloat(HostBf16(v)) * alpha[0];
  l.rank[set] = rank;
  return UploadBf16(l.up[set], up, error) &&
         UploadBf16(l.down[set], down, error);
}

bool LongCatDit::Impl::Unpack(const Int8Linear& l, std::uint16_t* target,
                              float dmd, float opsd, std::string* error) {
  const std::size_t quads = static_cast<std::size_t>(l.rows) * l.columns / 4;
  UnpackI8Kernel<<<Blocks(quads), 256, 0, stream>>>(
      static_cast<const std::uint32_t*>(l.weight.raw()), l.scale.f32(),
      l.columns, quads, target);
  const float strength[kLoraSets] = {dmd, opsd};
  for (int set = 0; set < kLoraSets; ++set)
    if (l.rank[set] > 0 && strength[set] != 0.0F &&
        !AddLowRank(blas, l.up[set].raw(), l.down[set].raw(), l.rank[set],
                    l.rows, l.columns, strength[set], target, error))
      return false;
  return true;
}

bool LongCatDit::Impl::Reserve(int tokens, int frames, std::string* error) {
  if (tokens <= reserved_tokens && frames <= reserved_frames)
    return true;
  const std::size_t T = tokens, W = kW, TP = PaddedRows(tokens);
  activation_bytes = 0;
  auto a = [&](DeviceBuffer& b, std::size_t bytes) {
    activation_bytes += bytes;
    return b.Allocate(bytes, error);
  };
  reserved_tokens = reserved_frames = 0;
  rope_frames = rope_height = rope_width = 0;
  const std::size_t chunk = std::min<std::size_t>(T, kFfnChunk);
  if (!a(latent, T * kPatchIn * 4) || !a(patches, T * kPatchIn * 2) ||
      !a(hidden, T * W * 4) || !a(normed, T * W * 2) ||
      !a(linear, T * 3 * W * 2) || !a(query_lo, T * W * 2) ||
      !a(query_hi, T * W * 2) || !a(key_full, T * W * 2) ||
      !a(key_lo, T * W * 2) || !a(value_full, T * W * 2) ||
      !a(value_lo, T * W * 2) || !a(packed_full, TP * W * 2) ||
      !a(packed_lo, TP * W * 2) || !a(query_mid, T * W * 2) ||
      !a(key_mid, T * W * 2) || !a(value_mid, T * W * 2) ||
      !a(packed_mid, TP * W * 2) || !a(attention, T * W * 2) ||
      !a(ffn_a, chunk * kFfn * 2) || !a(ffn_b, chunk * kFfn * 2) ||
      !a(rope, T * kRopePairs * 8) || !a(out_linear, T * kPatchOut * 4) ||
      !a(noise, T * kPatchOut * 4) ||
      !a(audio_kv, static_cast<std::size_t>(frames) * kAudioTokens * 2 * W * 2) ||
      !a(sinusoid, static_cast<std::size_t>(frames) * kFreq * 4) ||
      !a(temb_hidden, static_cast<std::size_t>(frames) * kTemb * 4) ||
      !a(temb, static_cast<std::size_t>(frames) * kTemb * 4) ||
      !a(mod, static_cast<std::size_t>(frames) * 6 * W * 4) ||
      !a(audio_mod, static_cast<std::size_t>(frames) * 3 * W * 4) ||
      !a(final_mod, static_cast<std::size_t>(frames) * 2 * W * 4))
    return false;
  reserved_tokens = tokens;
  reserved_frames = frames;
  return true;
}

bool LongCatDit::Impl::Download(const void* device, bool bf16,
                                std::size_t count, std::vector<float>* out,
                                std::string* error) {
  out->resize(count);
  if (!bf16)
    return Check(hipMemcpyAsync(out->data(), device, count * 4,
                                hipMemcpyDeviceToHost, stream),
                 "readback", error) &&
           Check(hipStreamSynchronize(stream), "readback", error);
  std::vector<std::uint16_t> half(count);
  if (!Check(hipMemcpyAsync(half.data(), device, count * 2,
                            hipMemcpyDeviceToHost, stream),
             "readback", error) ||
      !Check(hipStreamSynchronize(stream), "readback", error))
    return false;
  for (std::size_t i = 0; i < count; ++i)
    (*out)[i] = HostBf16ToFloat(half[i]);
  return true;
}

// Text keys / values of every block for one LoRA strength pair (kv_linear
// carries LoRAs).
bool LongCatDit::Impl::PrepareContext(float dmd, float opsd,
                                      std::string* error) {
  for (const Context& c : contexts)
    if (c.dmd == dmd && c.opsd == opsd && c.key.raw() != nullptr)
      return true;
  if (text_rows == 0) {
    SetError(error, "LongCat DiT: SetText first");
    return false;
  }
  Context& c = contexts[next_context];
  next_context ^= 1;
  constexpr std::size_t L = LongCatDit::kTextRows, W = kW;
  c.dmd = c.opsd = -1;
  if ((c.key.raw() == nullptr &&
       (!c.key.Allocate(static_cast<std::size_t>(layers) * L * W * 2, error) ||
        !c.packed.Allocate(static_cast<std::size_t>(layers) * L * W * 2,
                           error))))
    return false;
  DeviceBuffer kv, values;
  if (!kv.Allocate(L * 2 * W * 2, error) || !values.Allocate(L * W * 2, error))
    return false;
  for (int layer = 0; layer < layers; ++layer) {
    const Block& b = blocks[layer];
    if (!LinearGemmUnpacked(b.cross_kv, b.cross_kv_b, text_states.get(),
                            kv.get(), static_cast<int>(L), dmd, opsd, error))
      return false;
    HeadArgs k;
    k.linear = kv.get();
    k.stride = 2 * kW;
    k.rows = static_cast<int>(L);
    k.norm = b.cross_k_norm.f32();
    k.full = c.key.get() + layer * L * W;
    HeadKernel<<<dim3(L, kHeads), 64, 0, stream>>>(k);
    HeadArgs v;
    v.linear = kv.get() + W;
    v.stride = 2 * kW;
    v.rows = static_cast<int>(L);
    v.full = values.get();
    HeadKernel<<<dim3(L, kHeads), 64, 0, stream>>>(v);
    LaunchPackValues(values.get(), c.packed.get() + layer * L * W,
                     static_cast<std::uint32_t>(L), kHeads, stream);
  }
  if (!Check(hipGetLastError(), "context", error) ||
      !Check(hipStreamSynchronize(stream), "context", error))
    return false;
  c.dmd = dmd;
  c.opsd = opsd;
  return true;
}

LongCatDit::LongCatDit(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LongCatDit::~LongCatDit() = default;
std::size_t LongCatDit::weight_bytes() const { return impl_->weight_bytes; }
std::size_t LongCatDit::activation_bytes() const {
  return impl_->activation_bytes;
}
int LongCatDit::layers() const { return impl_->layers; }
hipStream_t LongCatDit::stream() const { return impl_->stream; }

void LongCatDit::ReleaseJobBuffers() {
  Impl& m = *impl_;
  for (Impl::Context& c : m.contexts) {
    c.key.Release();
    c.packed.Release();
    c.dmd = c.opsd = -1;
  }
  for (DeviceBuffer* b :
       {&m.latent, &m.patches, &m.hidden, &m.normed, &m.linear, &m.query_lo,
        &m.query_hi, &m.key_full, &m.key_lo, &m.value_full, &m.value_lo,
        &m.packed_full, &m.packed_lo, &m.query_mid, &m.key_mid, &m.value_mid,
        &m.packed_mid, &m.attention, &m.ffn_a, &m.ffn_b,
        &m.rope, &m.out_linear, &m.noise, &m.audio_kv})
    b->Release();
  m.reserved_tokens = m.reserved_frames = 0;
  m.rope_frames = 0;
  m.activation_bytes = 0;
}

std::unique_ptr<LongCatDit> LongCatDit::Load(
    const std::filesystem::path& int8_dir,
    const std::vector<std::filesystem::path>& loras, int layers,
    std::string* error) {
  auto impl = std::make_unique<Impl>();
  Impl& m = *impl;
  m.layers = layers > 0 && layers < kLayers ? layers : kLayers;
  std::vector<std::filesystem::path> shards;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(int8_dir, ec)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("quantized_model-", 0) == 0 &&
        entry.path().extension() == ".safetensors")
      shards.push_back(entry.path());
  }
  std::sort(shards.begin(), shards.end());
  if (shards.empty()) {
    SetError(error, "LongCat DiT: no quantized_model-*.safetensors in " +
                        int8_dir.string());
    return nullptr;
  }
  for (const auto& shard : shards)
    if (!m.Index(shard, "", false, error))
      return nullptr;
  for (std::size_t i = 0; i < loras.size() && i < kLoraSets; ++i) {
    if (loras[i].empty())
      continue;
    if (!m.Index(loras[i], "lora" + std::to_string(i) + ":", true, error))
      return nullptr;
    m.has_lora[i] = true;
  }
  if (m.Find("blocks.47.ffn.w2.weight_int8") == nullptr ||
      m.Find("audio_proj.proj1_vf.weight_int8") == nullptr) {
    SetError(error, "not a LongCat-Video-Avatar INT8 checkpoint");
    return nullptr;
  }
  if (!Check(hipStreamCreateWithFlags(&m.stream, hipStreamNonBlocking),
             "stream", error) ||
      !m.gemm.Init(m.stream, error))
    return nullptr;
  if (rocblas_create_handle(&m.blas) != rocblas_status_success ||
      rocblas_set_stream(m.blas, m.stream) != rocblas_status_success) {
    SetError(error, "LongCat DiT rocBLAS handle");
    return nullptr;
  }
  for (int s = 0; s < 2; ++s)
    if (!Check(hipHostMalloc(&m.staging[s], kStagingBytes + 2 * kSector,
                             hipHostMallocDefault),
               "pinned staging", error) ||
        !Check(hipEventCreateWithFlags(&m.staged[s], hipEventDisableTiming),
               "staging event", error) ||
        !Check(hipEventRecord(m.staged[s], m.stream), "staging event", error))
      return nullptr;

  constexpr int W = kW;
  std::vector<float> host;
  // Patch embedding [4096, 16, 1, 2, 2] -> [4096, 64] (c * 4 + kh * 2 + kw).
  if (!m.Vector(m.x_w, "x_embedder.proj.weight", W * 64, true, error) ||
      !m.Vector(m.x_b, "x_embedder.proj.bias", W, true, error) ||
      !m.LoadLinear(m.t0, "t_embedder.mlp.0", kTemb, kFreq, error) ||
      !m.Vector(m.t0_b, "t_embedder.mlp.0.bias", kTemb, false, error) ||
      !m.LoadLinear(m.t2, "t_embedder.mlp.2", kTemb, kTemb, error) ||
      !m.Vector(m.t2_b, "t_embedder.mlp.2.bias", kTemb, false, error) ||
      !m.LoadLinear(m.y0, "y_embedder.y_proj.0", W, kTextWidth, error) ||
      !m.Vector(m.y0_b, "y_embedder.y_proj.0.bias", W, true, error) ||
      !m.LoadLinear(m.y2, "y_embedder.y_proj.2", W, W, error) ||
      !m.Vector(m.y2_b, "y_embedder.y_proj.2.bias", W, true, error) ||
      !m.LoadLinear(m.a1, "audio_proj.proj1", kAudioHidden, kAudioFirst, error) ||
      !m.Vector(m.a1_b, "audio_proj.proj1.bias", kAudioHidden, true, error) ||
      !m.LoadLinear(m.a1vf, "audio_proj.proj1_vf", kAudioHidden, kAudioLater,
                    error) ||
      !m.Vector(m.a1vf_b, "audio_proj.proj1_vf.bias", kAudioHidden, true,
                error) ||
      !m.LoadLinear(m.a2, "audio_proj.proj2", kAudioHidden, kAudioHidden,
                    error) ||
      !m.Vector(m.a2_b, "audio_proj.proj2.bias", kAudioHidden, true, error) ||
      !m.LoadLinear(m.a3, "audio_proj.proj3", kAudioTokens * kAudioWidth,
                    kAudioHidden, error) ||
      !m.Vector(m.a3_b, "audio_proj.proj3.bias", kAudioTokens * kAudioWidth,
                true, error) ||
      !m.Vector(m.audio_norm_w, "audio_proj.norm.weight", kAudioWidth, false,
                error) ||
      !m.Vector(m.audio_norm_b, "audio_proj.norm.bias", kAudioWidth, false,
                error) ||
      !m.LoadLinear(m.final_adaln, "final_layer.adaLN_modulation.1", 2 * W,
                    kTemb, error) ||
      !m.Vector(m.final_adaln_b, "final_layer.adaLN_modulation.1.bias", 2 * W,
                false, error) ||
      !m.Vector(m.final_w, "final_layer.linear.weight", 64 * W, false, error) ||
      !m.Vector(m.final_b, "final_layer.linear.bias", 64, false, error))
    return nullptr;
  m.blocks = std::vector<Block>(m.layers);
  for (int i = 0; i < m.layers; ++i) {
    Block& b = m.blocks[i];
    const std::string p = "blocks." + std::to_string(i) + ".";
    if (!m.LoadLinear(b.adaln, p + "adaLN_modulation.1", 6 * W, kTemb, error) ||
        !m.Vector(b.adaln_b, p + "adaLN_modulation.1.bias", 6 * W, false,
                  error) ||
        !m.LoadLinear(b.audio_adaln, p + "audio_adaLN_modulation.1", 3 * W,
                      kTemb, error) ||
        !m.Vector(b.audio_adaln_b, p + "audio_adaLN_modulation.1.bias", 3 * W,
                  false, error) ||
        !m.LoadLinear(b.qkv, p + "attn.qkv", 3 * W, W, error) ||
        !m.Vector(b.qkv_b, p + "attn.qkv.bias", 3 * W, true, error) ||
        !m.Vector(b.q_norm, p + "attn.q_norm.weight", kHeadDim, false, error) ||
        !m.Vector(b.k_norm, p + "attn.k_norm.weight", kHeadDim, false, error) ||
        !m.LoadLinear(b.proj, p + "attn.proj", W, W, error) ||
        !m.Vector(b.proj_b, p + "attn.proj.bias", W, true, error) ||
        !m.Vector(b.cross_norm_w, p + "pre_crs_attn_norm.weight", W, false,
                  error) ||
        !m.Vector(b.cross_norm_b, p + "pre_crs_attn_norm.bias", W, false,
                  error) ||
        !m.LoadLinear(b.cross_q, p + "cross_attn.q_linear", W, W, error) ||
        !m.Vector(b.cross_q_b, p + "cross_attn.q_linear.bias", W, true, error) ||
        !m.LoadLinear(b.cross_kv, p + "cross_attn.kv_linear", 2 * W, W, error) ||
        !m.Vector(b.cross_kv_b, p + "cross_attn.kv_linear.bias", 2 * W, true,
                  error) ||
        !m.Vector(b.cross_q_norm, p + "cross_attn.q_norm.weight", kHeadDim,
                  false, error) ||
        !m.Vector(b.cross_k_norm, p + "cross_attn.k_norm.weight", kHeadDim,
                  false, error) ||
        !m.LoadLinear(b.cross_proj, p + "cross_attn.proj", W, W, error) ||
        !m.Vector(b.cross_proj_b, p + "cross_attn.proj.bias", W, true, error) ||
        !m.Vector(b.video_norm_w, p + "pre_video_crs_attn_norm.weight", W,
                  false, error) ||
        !m.Vector(b.video_norm_b, p + "pre_video_crs_attn_norm.bias", W, false,
                  error) ||
        !m.LoadLinear(b.audio_q, p + "audio_cross_attn.q_linear", W, W, error) ||
        !m.Vector(b.audio_q_b, p + "audio_cross_attn.q_linear.bias", W, true,
                  error) ||
        !m.LoadLinear(b.audio_kv, p + "audio_cross_attn.kv_linear", 2 * W,
                      kAudioWidth, error) ||
        !m.Vector(b.audio_kv_b, p + "audio_cross_attn.kv_linear.bias", 2 * W,
                  true, error) ||
        !m.Vector(b.audio_q_norm, p + "audio_cross_attn.q_norm.weight",
                  kHeadDim, false, error) ||
        !m.Vector(b.audio_k_norm, p + "audio_cross_attn.k_norm.weight",
                  kHeadDim, false, error) ||
        !m.LoadLinear(b.audio_proj, p + "audio_cross_attn.proj", W, W, error) ||
        !m.Vector(b.audio_proj_b, p + "audio_cross_attn.proj.bias", W, true,
                  error) ||
        !m.LoadLinear(b.w1, p + "ffn.w1", kFfn, W, error) ||
        !m.LoadLinear(b.w2, p + "ffn.w2", W, kFfn, error) ||
        !m.LoadLinear(b.w3, p + "ffn.w3", kFfn, W, error))
      return nullptr;
  }
  // Scratch: w1 | w3 | w2, or the 51200-wide proj1_vf.
  const std::size_t scratch =
      std::max<std::size_t>(3ULL * kFfn * W,
                            static_cast<std::size_t>(kAudioHidden) * kAudioLater);
  if (!m.scratch.Allocate(scratch * 2, error) ||
      !Check(hipStreamSynchronize(m.stream), "weight upload", error))
    return nullptr;
  for (int s = 0; s < 2; ++s) {
    (void)hipHostFree(m.staging[s]);
    m.staging[s] = nullptr;
  }
  for (auto file : m.files)
    if (platform::FileValid(file))
      platform::CloseFile(file);
  m.files.clear();
  return std::unique_ptr<LongCatDit>(new LongCatDit(std::move(impl)));
}

bool LongCatDit::SetText(std::span<const float> states, int rows,
                         std::string* error) {
  Impl& m = *impl_;
  constexpr std::size_t L = kTextRows, W = kW;
  if (rows < 1 || rows > kTextRows ||
      states.size() != static_cast<std::size_t>(rows) * kTextWidth) {
    SetError(error, "LongCat DiT: invalid text states");
    return false;
  }
  std::vector<std::uint16_t> half(L * kTextWidth, 0);
  for (std::size_t i = 0; i < states.size(); ++i)
    half[i] = HostBf16(states[i]);
  DeviceBuffer in, mid;
  if (!in.Allocate(half.size() * 2, error) || !mid.Allocate(L * W * 2, error) ||
      (m.text_states.raw() == nullptr &&
       !m.text_states.Allocate(L * W * 2, error)) ||
      !Check(hipMemcpyAsync(in.raw(), half.data(), half.size() * 2,
                            hipMemcpyHostToDevice, m.stream),
             "text upload", error))
    return false;
  // y_proj: Linear, GELU (tanh), Linear in BF16; rows past the prompt -> 0.
  if (!m.LinearGemmUnpacked(m.y0, m.y0_b, in.get(), mid.get(),
                            static_cast<int>(L), 0, 0, error))
    return false;
  GeluTanhKernel<<<Blocks(L * W), 256, 0, m.stream>>>(mid.get(), L * W);
  if (!m.LinearGemmUnpacked(m.y2, m.y2_b, mid.get(), m.text_states.get(),
                            static_cast<int>(L), 0, 0, error))
    return false;
  const std::size_t from = static_cast<std::size_t>(rows) * W;
  if (from < L * W)
    ZeroRowsKernel<<<Blocks(L * W - from), 256, 0, m.stream>>>(
        m.text_states.get(), from, L * W - from);
  m.text_rows = rows;
  for (Impl::Context& c : m.contexts)
    c.dmd = c.opsd = -1;
  return Check(hipGetLastError(), "text", error) &&
         Check(hipStreamSynchronize(m.stream), "text", error);
}

bool LongCatDit::SetAudio(std::span<const float> window, int frames,
                          std::string* error) {
  Impl& m = *impl_;
  constexpr int kFrame = kAudioWindow * kAudioGroups * kAudioChannels;  // 32000
  if (frames < 5 || (frames - 1) % 4 != 0 ||
      window.size() != static_cast<std::size_t>(frames) * kFrame) {
    SetError(error, "LongCat DiT: audio window must be [4k+1][5][5][1280]");
    return false;
  }
  const int groups = (frames - 1) / 4;
  const int latent_frames = groups + 1;
  // First frame: its window as is; group g (frames 1 + 4g .. 4 + 4g): frame
  // 0 of the group windows 0..2, frames 1, 2 window 2, frame 3 windows 2..4.
  const std::size_t per_window = static_cast<std::size_t>(kAudioGroups) * kAudioChannels;
  std::vector<std::uint16_t> first(kFrame), later(static_cast<std::size_t>(groups) * kAudioLater);
  for (int i = 0; i < kFrame; ++i)
    first[i] = HostBf16(window[i]);
  for (int g = 0; g < groups; ++g) {
    std::uint16_t* out = later.data() + static_cast<std::size_t>(g) * kAudioLater;
    int at = 0;
    const auto put = [&](int frame, int w) {
      const float* src = window.data() + static_cast<std::size_t>(frame) * kFrame +
                         static_cast<std::size_t>(w) * per_window;
      for (std::size_t i = 0; i < per_window; ++i)
        out[at * per_window + i] = HostBf16(src[i]);
      ++at;
    };
    const int base = 1 + 4 * g;
    for (int w = 0; w <= 2; ++w) put(base, w);
    put(base + 1, 2);
    put(base + 2, 2);
    for (int w = 2; w <= 4; ++w) put(base + 3, w);
  }
  const int L = latent_frames;
  DeviceBuffer in_first, in_later, h1, h2, tok;
  if (!in_first.Allocate(first.size() * 2, error) ||
      !in_later.Allocate(later.size() * 2, error) ||
      !h1.Allocate(static_cast<std::size_t>(L) * kAudioHidden * 2, error) ||
      !h2.Allocate(static_cast<std::size_t>(L) * kAudioHidden * 2, error) ||
      !tok.Allocate(static_cast<std::size_t>(L) * kAudioTokens * kAudioWidth * 2,
                    error) ||
      !m.audio_tokens.Allocate(
          static_cast<std::size_t>(L) * kAudioTokens * kAudioWidth * 2, error) ||
      !Check(hipMemcpyAsync(in_first.raw(), first.data(), first.size() * 2,
                            hipMemcpyHostToDevice, m.stream),
             "audio upload", error) ||
      !Check(hipMemcpyAsync(in_later.raw(), later.data(), later.size() * 2,
                            hipMemcpyHostToDevice, m.stream),
             "audio upload", error))
    return false;
  if (!m.LinearGemmUnpacked(m.a1, m.a1_b, in_first.get(), h1.get(), 1, 0, 0,
                            error) ||
      (groups > 0 &&
       !m.LinearGemmUnpacked(m.a1vf, m.a1vf_b, in_later.get(),
                             h1.get() + kAudioHidden, groups, 0, 0, error)))
    return false;
  const std::size_t hidden = static_cast<std::size_t>(L) * kAudioHidden;
  ReluKernel<<<Blocks(hidden), 256, 0, m.stream>>>(h1.get(), hidden);
  if (!m.LinearGemmUnpacked(m.a2, m.a2_b, h1.get(), h2.get(), L, 0, 0, error))
    return false;
  ReluKernel<<<Blocks(hidden), 256, 0, m.stream>>>(h2.get(), hidden);
  if (!m.LinearGemmUnpacked(m.a3, m.a3_b, h2.get(), tok.get(), L, 0, 0, error))
    return false;
  LayerNormAnyKernel<<<static_cast<unsigned>(L * kAudioTokens), kThreads, 0,
                       m.stream>>>(tok.get(), kAudioWidth, m.audio_norm_w.f32(),
                                   m.audio_norm_b.f32(), 1e-5F,
                                   m.audio_tokens.get());
  m.audio_frames = L;
  return Check(hipGetLastError(), "audio projection", error) &&
         Check(hipStreamSynchronize(m.stream), "audio projection", error);
}

bool LongCatDit::Forward(const Input& input, std::vector<float>* out,
                         Probes* probes, std::string* error) {
  Impl& m = *impl_;
  const int F = input.frames, H = input.height, Wd = input.width;
  if (F < 2 || H <= 0 || Wd <= 0 || H % 2 != 0 || Wd % 2 != 0 ||
      H / 2 > 1024 || Wd / 2 > 1024 || F > 1024) {
    SetError(error, "LongCat DiT: invalid latent shape");
    return false;
  }
  const int C = input.cond_latents, ref = input.ref ? 1 : 0;
  if (m.audio_frames + ref != F || C < 1 + ref || C >= F) {
    SetError(error, "LongCat DiT: audio tokens / cond latents do not match the "
                    "latent frames");
    return false;
  }
  const int ph = H / 2, pw = Wd / 2;
  const int S = ph * pw;  // tokens per latent frame
  const int N = F * S;
  const int CS = C * S;   // clean (cond) tokens
  const int noise_rows = N - CS;
  // Self-attention groups: [0, split) and [split, CS) attend only
  // themselves (ref | cond, or all cond), noise attends all.
  const int split = ref ? S : CS;
  const std::size_t latent_count = 16ULL * F * H * Wd;
  if (input.latent.size() != latent_count) {
    SetError(error, "LongCat DiT: input size does not match its shape");
    return false;
  }
  if (!m.PrepareContext(input.dmd, input.opsd, error) ||
      !m.Reserve(N, F, error))
    return false;
  const Impl::Context* context = nullptr;
  for (const Impl::Context& c : m.contexts)
    if (c.dmd == input.dmd && c.opsd == input.opsd)
      context = &c;
  hipStream_t s = m.stream;
  std::vector<float> rope;
  const int rope_key = F + 4096 * (ref ? 1 + input.ref_index : 0);
  const bool new_rope =
      m.rope_frames != rope_key || m.rope_height != H || m.rope_width != Wd;
  if (new_rope) {
    // 3D RoPE as the reference: axes 44 / 42 / 42 dims, base 10000, FP32.
    rope.resize(static_cast<std::size_t>(N) * kRopePairs * 2);
    for (int t = 0; t < N; ++t) {
      const int frame = t / S;
      const int time = !ref ? frame : (frame == 0 ? input.ref_index : frame - 1);
      const int pos[3] = {time, (t / pw) % ph, t % pw};
      for (int j = 0; j < kRopePairs; ++j) {
        const int axis = j < kRopeTimePairs
                             ? 0
                             : (j < kRopeTimePairs + kRopeSpacePairs ? 1 : 2);
        const int k =
            axis == 0 ? j : j - kRopeTimePairs - (axis == 2) * kRopeSpacePairs;
        const int dims = axis == 0 ? 2 * kRopeTimePairs : 2 * kRopeSpacePairs;
        const float freq = 1.0F / std::pow(10000.0F, static_cast<float>(2 * k) /
                                                         static_cast<float>(dims));
        const float angle = static_cast<float>(pos[axis]) * freq;
        rope[(static_cast<std::size_t>(t) * kRopePairs + j) * 2] = std::cos(angle);
        rope[(static_cast<std::size_t>(t) * kRopePairs + j) * 2 + 1] =
            std::sin(angle);
      }
    }
  }
  if (!Check(hipMemcpyAsync(m.latent.f32(), input.latent.data(),
                            latent_count * 4, hipMemcpyHostToDevice, s),
             "input upload", error) ||
      (new_rope && !Check(hipMemcpyAsync(m.rope.f32(), rope.data(),
                                         rope.size() * 4,
                                         hipMemcpyHostToDevice, s),
                          "input upload", error)) ||
      !Check(hipStreamSynchronize(s), "input upload", error))
    return false;
  if (new_rope) {
    m.rope_frames = rope_key;
    m.rope_height = H;
    m.rope_width = Wd;
  }
  const std::size_t W = kW, count = static_cast<std::size_t>(N) * W;
  const std::size_t noise_count = static_cast<std::size_t>(noise_rows) * W;
  const auto* rope_table = reinterpret_cast<const float2*>(m.rope.f32());
  std::uint16_t* scratch = m.scratch.get();
  std::uint16_t* linear = m.linear.get();
  const float dmd = input.dmd, opsd = input.opsd;

  // Patch embedding, residual stream (BF16 values in FP32 storage).
  PatchKernel<<<Blocks(static_cast<std::size_t>(N) * kPatchIn), 256, 0, s>>>(
      m.latent.f32(), F, H, Wd, m.patches.get());
  if (!m.Gemm(m.x_w.get(), m.x_b, m.patches.get(), linear, N, kW, kPatchIn,
              error))
    return false;
  SetKernel<<<Blocks(count), 256, 0, s>>>(linear, count, m.hidden.f32());

  // Time embedding per frame (FP32; the timestep enters as a BF16 value).
  const float t = HostBf16ToFloat(HostBf16(input.timestep));
  SinusoidKernel<<<F, 128, 0, s>>>(t, C, m.sinusoid.f32());
  m.MatVec(m.t0, m.t0_b, m.sinusoid.f32(), F, false, m.temb_hidden.f32());
  m.MatVec(m.t2, m.t2_b, m.temb_hidden.f32(), F, true, m.temb.f32());
  if (!Check(hipGetLastError(), "embedding", error))
    return false;
  if (probes != nullptr) {
    if (!m.Download(m.temb.f32(), false, static_cast<std::size_t>(F) * kTemb,
                    &probes->temb, error) ||
        !m.Download(m.audio_tokens.get(), true,
                    static_cast<std::size_t>(F) * kAudioTokens * kAudioWidth,
                    &probes->audio, error))
      return false;
  }

  const unsigned rows = static_cast<unsigned>(N);
  const float* mod = m.mod.f32();
  const float* amod = m.audio_mod.f32();
  const std::size_t M6 = 6 * W, M3 = 3 * W;
  for (int layer = 0; layer < m.layers; ++layer) {
    const Block& b = m.blocks[layer];
    m.MatVec(b.adaln, b.adaln_b, m.temb.f32(), F, true, m.mod.f32());
    m.MatVec(b.audio_adaln, b.audio_adaln_b, m.temb.f32(), F, true,
             m.audio_mod.f32());
    // 1. Self-attention (frame 0 attends to itself, the rest to all).
    NormArgs na;
    na.shift = mod;
    na.scale = mod + W;
    na.stride = static_cast<int>(M6);
    na.frame_rows = S;
    LayerNormKernel<float><<<rows, kThreads, 0, s>>>(m.hidden.f32(), na,
                                                     m.normed.get());
    if (!m.LinearGemmUnpacked(b.qkv, b.qkv_b, m.normed.get(), linear, N, dmd,
                              opsd, error))
      return false;
    HeadArgs q;
    q.linear = linear;
    q.stride = 3 * kW;
    q.rows = N;
    q.norm = b.q_norm.f32();
    q.rope = rope_table;
    q.low = m.query_lo.get();
    q.mid = split < CS ? m.query_mid.get() : nullptr;
    q.high = m.query_hi.get();
    q.split = split;
    q.split2 = CS;
    HeadKernel<<<dim3(rows, kHeads), 64, 0, s>>>(q);
    HeadArgs k = q;
    k.linear = linear + W;
    k.norm = b.k_norm.f32();
    k.full = m.key_full.get();
    k.low = m.key_lo.get();
    k.mid = split < CS ? m.key_mid.get() : nullptr;
    k.high = nullptr;
    HeadKernel<<<dim3(rows, kHeads), 64, 0, s>>>(k);
    HeadArgs v;
    v.linear = linear + 2 * W;
    v.stride = 3 * kW;
    v.rows = N;
    v.full = m.value_full.get();
    v.low = m.value_lo.get();
    v.mid = split < CS ? m.value_mid.get() : nullptr;
    v.split = split;
    v.split2 = CS;
    HeadKernel<<<dim3(rows, kHeads), 64, 0, s>>>(v);
    LaunchPackValues(m.value_full.get(), m.packed_full.get(), N, kHeads, s);
    LaunchPackValues(m.value_lo.get(), m.packed_lo.get(), split, kHeads, s);
    LaunchAttention(m.query_lo.get(), m.key_lo.get(), m.packed_lo.get(),
                    m.attention.get(), split, split, kHeads, s);
    if (split < CS) {
      LaunchPackValues(m.value_mid.get(), m.packed_mid.get(), CS - split,
                       kHeads, s);
      LaunchAttention(m.query_mid.get(), m.key_mid.get(), m.packed_mid.get(),
                      m.attention.get() + static_cast<std::size_t>(split) * W,
                      CS - split, CS - split, kHeads, s);
    }
    LaunchAttention(m.query_hi.get(), m.key_full.get(), m.packed_full.get(),
                    m.attention.get() + static_cast<std::size_t>(CS) * W,
                    noise_rows, N, kHeads, s);
    if (!m.LinearGemmUnpacked(b.proj, b.proj_b, m.attention.get(), linear, N,
                              dmd, opsd, error))
      return false;
    ResidualKernel<<<Blocks(count), 256, 0, s>>>(linear, mod + 2 * W,
                                                 static_cast<int>(M6), S, 0,
                                                 count, m.hidden.f32());

    // 2. Text cross-attention (noise tokens only).
    NormArgs nc;
    nc.weight = b.cross_norm_w.f32();
    nc.bias = b.cross_norm_b.f32();
    LayerNormKernel<float><<<static_cast<unsigned>(noise_rows), kThreads, 0,
                             s>>>(m.hidden.f32() + static_cast<std::size_t>(CS) * W, nc, m.normed.get());
    if (!m.LinearGemmUnpacked(b.cross_q, b.cross_q_b, m.normed.get(), linear,
                              noise_rows, dmd, opsd, error))
      return false;
    HeadArgs cq;
    cq.linear = linear;
    cq.stride = kW;
    cq.rows = noise_rows;
    cq.norm = b.cross_q_norm.f32();
    cq.full = m.query_hi.get();
    HeadKernel<<<dim3(static_cast<unsigned>(noise_rows), kHeads), 64, 0, s>>>(cq);
    constexpr std::size_t L = kTextRows;
    LaunchAttention(m.query_hi.get(), context->key.get() + layer * L * W,
                    context->packed.get() + layer * L * W, m.attention.get(),
                    noise_rows, kTextRows, kHeads, s);
    if (!m.LinearGemmUnpacked(b.cross_proj, b.cross_proj_b, m.attention.get(),
                              linear, noise_rows, dmd, opsd, error))
      return false;
    ResidualKernel<<<Blocks(noise_count), 256, 0, s>>>(
        linear, nullptr, 0, S, static_cast<std::size_t>(CS), noise_count,
        m.hidden.f32());

    // 3. Audio cross-attention per latent frame (noise tokens only), the
    // result layer-normed, modulated and gated (frames 1..).
    NormArgs nv;
    nv.weight = b.video_norm_w.f32();
    nv.bias = b.video_norm_b.f32();
    LayerNormKernel<float><<<static_cast<unsigned>(noise_rows), kThreads, 0,
                             s>>>(m.hidden.f32() + static_cast<std::size_t>(CS) * W, nv, m.normed.get());
    if (!m.LinearGemmUnpacked(b.audio_q, b.audio_q_b, m.normed.get(), linear,
                              noise_rows, 0, 0, error) ||
        !m.LinearGemmUnpacked(b.audio_kv, b.audio_kv_b,
                              m.audio_tokens.get() +
                                  static_cast<std::size_t>(C - ref) * kAudioTokens *
                                      kAudioWidth,
                              m.audio_kv.get(), (F - C) * kAudioTokens, 0, 0,
                              error))
      return false;
    HeadNormInPlaceKernel<<<dim3(static_cast<unsigned>(noise_rows), kHeads), 64,
                            0, s>>>(linear, kW, 0, b.audio_q_norm.f32());
    HeadNormInPlaceKernel<<<dim3(static_cast<unsigned>((F - C) * kAudioTokens),
                                 kHeads), 64, 0, s>>>(
        m.audio_kv.get(), 2 * kW, 0, b.audio_k_norm.f32());
    AudioAttentionKernel<<<static_cast<unsigned>(noise_rows), kThreads, 0, s>>>(
        linear, m.audio_kv.get(), S, m.attention.get());
    if (!m.LinearGemmUnpacked(b.audio_proj, b.audio_proj_b, m.attention.get(),
                              linear, noise_rows, 0, 0, error))
      return false;
    NormArgs na2;
    na2.shift = amod;
    na2.scale = amod + W;
    na2.stride = static_cast<int>(M3);
    na2.frame_rows = S;
    na2.frame_offset = C;
    LayerNormKernel<std::uint16_t><<<static_cast<unsigned>(noise_rows), kThreads,
                                     0, s>>>(linear, na2, m.normed.get());
    ResidualKernel<<<Blocks(noise_count), 256, 0, s>>>(
        m.normed.get(), amod + 2 * W, static_cast<int>(M3), S,
        static_cast<std::size_t>(CS), noise_count, m.hidden.f32());

    // 4. SwiGLU feed-forward with modulation.
    NormArgs nf;
    nf.shift = mod + 3 * W;
    nf.scale = mod + 4 * W;
    nf.stride = static_cast<int>(M6);
    nf.frame_rows = S;
    LayerNormKernel<float><<<rows, kThreads, 0, s>>>(m.hidden.f32(), nf,
                                                     m.normed.get());
    std::uint16_t* w1 = scratch;
    std::uint16_t* w3 = scratch + static_cast<std::size_t>(kFfn) * W;
    std::uint16_t* w2 = scratch + 2ULL * kFfn * W;
    if (!m.Unpack(b.w1, w1, dmd, opsd, error) ||
        !m.Unpack(b.w3, w3, dmd, opsd, error) ||
        !m.Unpack(b.w2, w2, dmd, opsd, error))
      return false;
    DeviceBuffer none;
    for (int first = 0; first < N; first += kFfnChunk) {
      const int chunk = std::min(kFfnChunk, N - first);
      const std::size_t up = static_cast<std::size_t>(chunk) * kFfn;
      if (!m.Gemm(w1, none, m.normed.get() + first * W, m.ffn_a.get(), chunk,
                  kFfn, kW, error) ||
          !m.Gemm(w3, none, m.normed.get() + first * W, m.ffn_b.get(), chunk,
                  kFfn, kW, error))
        return false;
      SwiGluKernel<<<Blocks(up), 256, 0, s>>>(m.ffn_a.get(), m.ffn_b.get(), up);
      if (!m.Gemm(w2, none, m.ffn_a.get(), linear + first * W, chunk, kW, kFfn,
                  error))
        return false;
    }
    ResidualKernel<<<Blocks(count), 256, 0, s>>>(linear, mod + 5 * W,
                                                 static_cast<int>(M6), S, 0,
                                                 count, m.hidden.f32());
    if (!Check(hipGetLastError(), "block", error))
      return false;
    if (probes != nullptr && layer == 0 &&
        !m.Download(m.hidden.f32(), false, count, &probes->block0, error))
      return false;
  }
  if (probes != nullptr &&
      !m.Download(m.hidden.f32(), false, count, &probes->last, error))
    return false;

  // Final layer: modulated norm (BF16), FP32 projection, unpatchify.
  m.MatVec(m.final_adaln, m.final_adaln_b, m.temb.f32(), F, true,
           m.final_mod.f32());
  NormArgs fin;
  fin.shift = m.final_mod.f32();
  fin.scale = m.final_mod.f32() + W;
  fin.stride = static_cast<int>(2 * W);
  fin.frame_rows = S;
  LayerNormKernel<float><<<rows, kThreads, 0, s>>>(m.hidden.f32(), fin,
                                                   m.normed.get());
  FinalLinearKernel<<<rows, kThreads, 0, s>>>(m.normed.get(), m.final_w.f32(),
                                              m.final_b.f32(),
                                              m.out_linear.f32());
  UnpatchKernel<<<Blocks(static_cast<std::size_t>(N) * kPatchOut), 256, 0, s>>>(
      m.out_linear.f32(), F, H, Wd, m.noise.f32());
  return Check(hipGetLastError(), "output", error) &&
         m.Download(m.noise.f32(), false, latent_count, out, error);
}

}  // namespace gufo::models::wan22
