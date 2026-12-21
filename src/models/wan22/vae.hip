#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include "src/models/wan22/gemm.hpp"
#include "src/models/wan22/lightvae.hpp"
#include "src/models/wan22/longcat_memory.hpp"
#include "src/models/wan22/vae.hpp"

// Activations are channels-last BF16 [frames, height, width, channels].
// Causal 3x3x3 convolutions see the stream "two cached input frames ++ the
// current frames"; the cache starts as zeros, which is the zero padding of
// Diffusers' WanCausalConv3d on the first chunk.

namespace gufo::models::wan22 {
namespace {

constexpr int kZ = VaeDecoder::kLatentChannels;
constexpr int kTop = 1024;      // decoder_base_dim 256 * dim_mult[-1] 4
constexpr int kOutPadded = 16;  // conv_out rows 12 padded for the GEMM
constexpr int kThreads = 256;
constexpr std::size_t kColumnBytes = 256U << 20U;

__device__ __forceinline__ float FromBf16(std::uint16_t value) {
  return __uint_as_float(static_cast<unsigned int>(value) << 16U);
}

__device__ __forceinline__ std::uint16_t ToBf16(float value) {
  const unsigned int bits = __float_as_uint(value);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16U) | 0x40U);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >>
                                    16U);
}

struct Im2colArgs {
  const std::uint16_t* current;  // [source frames, Hs, Ws, stride]
  const std::uint16_t* history;  // [2, Hs, Ws, stride] for kt = 3
  int frames, height, width;     // output grid
  int channels;                  // channels per tap
  int stride;                    // source channels per pixel
  int source_height, source_width;
  int upsample;  // 1: nearest 2x spatial upsample of the source
  int split;     // 1: frame f = source frame f / 2, channel block f % 2
  int down;      // 1: stride 2 from the top-left, zeros past the right/bottom
  int tdown;     // 1: temporal stride 2 over "last history frame ++ current"
  int kt, ks;
};

// Stream frame read by output frame f at temporal tap dt: negative indices
// address the two-frame history (-1 is its last frame).
__device__ __forceinline__ int StreamFrame(const Im2colArgs& a, int f, int dt) {
  return a.tdown ? 2 * f + dt - 1 : f + dt - (a.kt - 1);
}

// columns[row, ((dt * ks + dy) * ks + dx) * C + c], eight channels a thread.
__global__ void Im2colKernel(Im2colArgs a, std::size_t first_row,
                             std::size_t rows, std::uint16_t* columns) {
  const int groups = a.channels / 8;
  const std::size_t per_row =
      static_cast<std::size_t>(a.kt) * a.ks * a.ks * groups;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * per_row)
    return;
  const std::size_t local = index / per_row;
  const int q = static_cast<int>(index % per_row);
  const int group = q % groups;
  const int tap = q / groups;
  const int dx = tap % a.ks, dy = (tap / a.ks) % a.ks, dt = tap / (a.ks * a.ks);
  const std::size_t row = first_row + local;
  const int x = static_cast<int>(row % a.width);
  const int y = static_cast<int>((row / a.width) % a.height);
  const int f =
      static_cast<int>(row / (static_cast<std::size_t>(a.width) * a.height));
  const int ef = StreamFrame(a, f, dt);
  int sy, sx;
  bool inside;
  if (a.down) {
    // ZeroPad2d((0, 1, 0, 1)) then a stride-2 convolution (WanResample).
    sy = 2 * y + dy;
    sx = 2 * x + dx;
    inside = sy < a.source_height && sx < a.source_width;
  } else {
    const int yy = y + dy - a.ks / 2;
    const int xx = x + dx - a.ks / 2;
    inside = yy >= 0 && yy < a.height && xx >= 0 && xx < a.width;
    sy = yy >> a.upsample;
    sx = xx >> a.upsample;
  }
  uint4 value = make_uint4(0, 0, 0, 0);
  if (inside) {
    const std::size_t pixel =
        static_cast<std::size_t>(sy) * a.source_width + sx;
    const std::size_t plane =
        static_cast<std::size_t>(a.source_height) * a.source_width;
    const std::uint16_t* source;
    if (ef >= 0) {
      const int sf = a.split ? ef >> 1 : ef;
      const int offset = a.split ? (ef & 1) * a.channels : 0;
      source = a.current + (sf * plane + pixel) * a.stride + offset;
    } else {
      source = a.history + ((ef + 2) * plane + pixel) * a.stride;
    }
    value = reinterpret_cast<const uint4*>(source)[group];
  }
  reinterpret_cast<uint4*>(columns + local * per_row * 8)[q] = value;
}

// Channel 0 of tap `tap` for output position (f, y, x) of the im2col source
// above, nullptr where the window reads padding.
__device__ __forceinline__ const std::uint16_t* ConvSource(const Im2colArgs& a,
                                                           int f, int y, int x,
                                                           int tap) {
  const int dx = tap % a.ks, dy = (tap / a.ks) % a.ks, dt = tap / (a.ks * a.ks);
  const int ef = StreamFrame(a, f, dt);
  int sy, sx;
  if (a.down) {
    sy = 2 * y + dy;
    sx = 2 * x + dx;
    if (sy >= a.source_height || sx >= a.source_width)
      return nullptr;
  } else {
    const int yy = y + dy - a.ks / 2;
    const int xx = x + dx - a.ks / 2;
    if (yy < 0 || yy >= a.height || xx < 0 || xx >= a.width)
      return nullptr;
    sy = yy >> a.upsample;
    sx = xx >> a.upsample;
  }
  const std::size_t pixel = static_cast<std::size_t>(sy) * a.source_width + sx;
  const std::size_t plane =
      static_cast<std::size_t>(a.source_height) * a.source_width;
  if (ef >= 0) {
    const int sf = a.split ? ef >> 1 : ef;
    const int offset = a.split ? (ef & 1) * a.channels : 0;
    return a.current + (sf * plane + pixel) * a.stride + offset;
  }
  return a.history + ((ef + 2) * plane + pixel) * a.stride;
}

// Implicit-GEMM convolution: out[pixel, row] = bias[row] + sum over taps and
// channels of weight[row, tap * C + c] * source(pixel, tap)[c], the im2col
// above without materializing the columns. A block computes 128 rows x 128
// pixels with eight waves (2 x 4, each 64 rows x 32 pixels) of BF16 WMMA with
// FP32 accumulation; K advances 64 channels of one tap per stage through LDS,
// the next stage is fetched into registers meanwhile.
constexpr int kTileM = 128, kTileN = 128, kTileK = 64, kLdsK = kTileK + 8;
constexpr int kOutStride = kTileM + 8;
using Frag = __attribute__((ext_vector_type(16))) unsigned short;
using Acc = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ Frag LoadFrag(const std::uint16_t* p) {
  union {
    Frag f;
    uint4 v[2];
  } u;
  u.v[0] = *reinterpret_cast<const uint4*>(p);
  u.v[1] = *reinterpret_cast<const uint4*>(p + 8);
  return u.f;
}

__launch_bounds__(256) __global__
    void ImplicitConvKernel(Im2colArgs a, const std::uint16_t* weight,
                            const std::uint16_t* bias, int rows, int pixels,
                            std::uint16_t* out) {
  __shared__ __align__(16) std::uint16_t lds[2 * kTileM * kLdsK];
  std::uint16_t* as = lds;
  std::uint16_t* bs = lds + kTileM * kLdsK;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int sl = lane & 15, wr = wave >> 2, wt = wave & 3;
  const int row0 = blockIdx.y * kTileM;
  const int pixel0 = blockIdx.x * kTileN;
  const int group = tid & 7, line = tid >> 3;
  int pf[4], py[4], px[4];
  bool valid[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int p = pixel0 + line + 32 * i;
    valid[i] = p < pixels;
    px[i] = p % a.width;
    py[i] = (p / a.width) % a.height;
    pf[i] = p / (a.width * a.height);
  }
  const int chunks = a.channels / kTileK;
  const int stages = a.kt * a.ks * a.ks * chunks;
  const std::size_t k_total = static_cast<std::size_t>(stages) * kTileK;
  uint4 av[4], bv[4];
  const auto fetch = [&](int s) {
    const int tap = s / chunks;
    const int c = (s % chunks) * kTileK + group * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint16_t* source =
          valid[i] ? ConvSource(a, pf[i], py[i], px[i], tap) : nullptr;
      bv[i] = source != nullptr ? *reinterpret_cast<const uint4*>(source + c)
                                : make_uint4(0, 0, 0, 0);
      av[i] = *reinterpret_cast<const uint4*>(
          weight + static_cast<std::size_t>(row0 + line + 32 * i) * k_total +
          static_cast<std::size_t>(s) * kTileK + group * 8);
    }
  };
  Acc acc[4][2]{};
  fetch(0);
  for (int s = 0; s < stages; ++s) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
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
      Frag fa[4], fb[2];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        fa[i] = LoadFrag(as + ((wr * 4 + i) * 16 + sl) * kLdsK + kk);
#pragma unroll
      for (int j = 0; j < 2; ++j)
        fb[j] = LoadFrag(bs + ((wt * 2 + j) * 16 + sl) * kLdsK + kk);
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              fa[i], fb[j], acc[i][j]);
    }
  }
  __syncthreads();
  // Stage [pixel, row] through LDS for row-contiguous stores.
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int r = (wr * 4 + i) * 16 + 2 * z + lane / 16;
        const int p = (wt * 2 + j) * 16 + sl;
        lds[p * kOutStride + r] =
            ToBf16(acc[i][j][z] + FromBf16(bias[row0 + r]));
      }
  __syncthreads();
  for (int index = tid; index < kTileN * kTileM / 8; index += 256) {
    const int p = index / (kTileM / 8), g = index % (kTileM / 8);
    if (pixel0 + p < pixels)
      *reinterpret_cast<uint4*>(out +
                                static_cast<std::size_t>(pixel0 + p) * rows +
                                row0 + g * 8) =
          *reinterpret_cast<const uint4*>(lds + p * kOutStride + g * 8);
  }
}

// out = act(x / max(|x|, 1e-12) * sqrt(C) * gamma + beta) per pixel
// (F.normalize over channels, WanRMS_norm; beta only in LightVAE decoders,
// nullptr otherwise), FP32 math, BF16 out.
template<bool kSilu>
__global__ void NormKernel(const std::uint16_t* x, const float* gamma,
                           const float* beta, int channels,
                           std::uint16_t* out) {
  __shared__ float partial[kThreads];
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * channels;
  float sum = 0;
  for (int c = threadIdx.x; c < channels; c += kThreads) {
    const float v = FromBf16(x[base + c]);
    sum += v * v;
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale =
      sqrtf(static_cast<float>(channels)) / fmaxf(sqrtf(partial[0]), 1e-12F);
  for (int c = threadIdx.x; c < channels; c += kThreads) {
    float v = FromBf16(x[base + c]) * scale * gamma[c];
    if (beta != nullptr)
      v += beta[c];
    if (kSilu)
      v = v / (1.0F + expf(-v));
    out[base + c] = ToBf16(v);
  }
}

__global__ void AddKernel(std::uint16_t* out, const std::uint16_t* a,
                          std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = ToBf16(FromBf16(out[i]) + FromBf16(a[i]));
}

// LightVAE temporal low-rank convolutions (lightvae.hpp). `p` holds the
// spatial convolution P [frames * pixels, rows] of the current chunk:
// channels [0, co) the current-frame term, [co, co + rank) Z1 and
// [co + rank, co + 2 rank) Z2; `history` [2, pixels, 2 rank] the Z of the
// last two stream frames before the chunk.
__device__ __forceinline__ float TlrZ(const std::uint16_t* p, int rows, int co,
                                      const std::uint16_t* history, int rank,
                                      std::size_t pixels, int t,
                                      std::size_t pixel, int channel) {
  if (t >= 0)
    return FromBf16(p[(static_cast<std::size_t>(t) * pixels + pixel) * rows +
                      co + channel]);
  return FromBf16(
      history[(static_cast<std::size_t>(t + 2) * pixels + pixel) * 2 * rank +
              channel]);
}

// q [frames * pixels, r_pad] = Z1[t - 1] + Z2[t - 2] (zeros past rank).
__global__ void TlrGatherKernel(const std::uint16_t* p, int rows, int co,
                                int rank, int r_pad,
                                const std::uint16_t* history, int frames,
                                std::size_t pixels, std::uint16_t* q) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(frames) * pixels * r_pad)
    return;
  const int j = static_cast<int>(i % r_pad);
  const std::size_t token = i / r_pad;
  const int f = static_cast<int>(token / pixels);
  const std::size_t pixel = token % pixels;
  if (j >= rank) {
    q[i] = 0;
    return;
  }
  q[i] = ToBf16(TlrZ(p, rows, co, history, rank, pixels, f - 1, pixel, j) +
                TlrZ(p, rows, co, history, rank, pixels, f - 2, pixel,
                     rank + j));
}

// out [tokens, out_rows] = P[:, 0, co) + correction (zeros past co).
__global__ void TlrCombineKernel(const std::uint16_t* p, int rows,
                                 const std::uint16_t* correction,
                                 int correction_rows, int co, int out_rows,
                                 std::size_t tokens, std::uint16_t* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= tokens * out_rows)
    return;
  const int c = static_cast<int>(i % out_rows);
  const std::size_t token = i / out_rows;
  out[i] = c < co ? ToBf16(FromBf16(p[token * rows + c]) +
                           FromBf16(correction[token * correction_rows + c]))
                  : std::uint16_t{0};
}

// history = Z of the last two frames of (history ++ chunk).
__global__ void TlrHistoryKernel(const std::uint16_t* p, int rows, int co,
                                 int rank, int frames, std::size_t pixels,
                                 std::uint16_t* history) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int width = 2 * rank;
  if (i >= pixels * width)
    return;
  const int j = static_cast<int>(i % width);
  const std::size_t pixel = i / width;
  std::uint16_t older, newer;
  if (frames >= 2) {
    older = p[(static_cast<std::size_t>(frames - 2) * pixels + pixel) * rows +
              co + j];
    newer = p[(static_cast<std::size_t>(frames - 1) * pixels + pixel) * rows +
              co + j];
  } else {
    older = history[(pixels + pixel) * width + j];
    newer = p[pixel * rows + co + j];
  }
  history[pixel * width + j] = older;
  history[(pixels + pixel) * width + j] = newer;
}

// DupUp3D shortcut added to `out` [frames, 2H, 2W, Co]: channel
// n = ((co * ft + ti) * 2 + sy) * 2 + sx of the repeat-interleaved input
// [Tin, H, W, Ci] (n / repeats); the first chunk drops ft - 1 frames.
__global__ void DupUpAddKernel(std::uint16_t* out, const std::uint16_t* in,
                               int frames, int height, int width, int co_count,
                               int ci_count, int ft, int skip) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh = 2 * height, ow = 2 * width;
  const std::size_t count =
      static_cast<std::size_t>(frames) * oh * ow * co_count;
  if (i >= count)
    return;
  const int co = static_cast<int>(i % co_count);
  std::size_t pixel = i / co_count;
  const int ox = static_cast<int>(pixel % ow);
  pixel /= ow;
  const int oy = static_cast<int>(pixel % oh);
  const int f = static_cast<int>(pixel / oh) + skip;
  const int t = f / ft, ti = f % ft;
  const int repeats = co_count * ft * 4 / ci_count;
  const int n = ((co * ft + ti) * 2 + (oy & 1)) * 2 + (ox & 1);
  const std::size_t source =
      ((static_cast<std::size_t>(t) * height + (oy >> 1)) * width + (ox >> 1)) *
          ci_count +
      n / repeats;
  out[i] = ToBf16(FromBf16(out[i]) + FromBf16(in[source]));
}

// AvgDown3D shortcut of one frame added to `out` [H/2, W/2, Co]: input
// channel n = ((ci * ft + ti) * 2 + sy) * 2 + sx, out channel o averages n in
// [o * group, (o + 1) * group). With ft = 2 the zero frame padded in front of
// the single input frame is ti = 0.
__global__ void AvgDownAddKernel(std::uint16_t* out, const std::uint16_t* in,
                                 int height, int width, int co_count,
                                 int ci_count, int ft) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh = height / 2, ow = width / 2;
  if (i >= static_cast<std::size_t>(oh) * ow * co_count)
    return;
  const int o = static_cast<int>(i % co_count);
  const std::size_t pixel = i / co_count;
  const int ox = static_cast<int>(pixel % ow);
  const int oy = static_cast<int>(pixel / ow);
  const int factor = ft * 4;
  const int group = ci_count * factor / co_count;
  float sum = 0;
  for (int g = 0; g < group; ++g) {
    const int n = o * group + g;
    const int r = n % factor;
    if (r / 4 != ft - 1)
      continue;
    const int c = n / factor;
    const int sy = 2 * oy + ((r >> 1) & 1), sx = 2 * ox + (r & 1);
    sum += FromBf16(
        in[(static_cast<std::size_t>(sy) * width + sx) * ci_count + c]);
  }
  out[i] = ToBf16(FromBf16(out[i]) + sum / static_cast<float>(group));
}

// AvgDown3D shortcut of a chunk added to `out` [frames_out, H/2, W/2, Co]
// from `in` [frames_in, H, W, Ci]: like AvgDownAddKernel, with the padded
// input frame index t * ft + ti - pad (pad zero frames in front so that
// frames_in + pad is a multiple of ft; padded frames contribute zero).
__global__ void AvgDownAddVideoKernel(std::uint16_t* out,
                                      const std::uint16_t* in, int frames_out,
                                      int frames_in, int height, int width,
                                      int co_count, int ci_count, int ft) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh = height / 2, ow = width / 2;
  const std::size_t plane = static_cast<std::size_t>(oh) * ow * co_count;
  if (i >= plane * frames_out)
    return;
  const int t = static_cast<int>(i / plane);
  const std::size_t rest = i % plane;
  const int o = static_cast<int>(rest % co_count);
  const std::size_t pixel = rest / co_count;
  const int ox = static_cast<int>(pixel % ow);
  const int oy = static_cast<int>(pixel / ow);
  const int factor = ft * 4;
  const int group = ci_count * factor / co_count;
  const int pad = (ft - frames_in % ft) % ft;
  float sum = 0;
  for (int g = 0; g < group; ++g) {
    const int n = o * group + g;
    const int r = n % factor;
    const int frame = t * ft + r / 4 - pad;
    if (frame < 0)
      continue;
    const int c = n / factor;
    const int sy = 2 * oy + ((r >> 1) & 1), sx = 2 * ox + (r & 1);
    sum += FromBf16(in[((static_cast<std::size_t>(frame) * height + sy) * width +
                        sx) *
                           ci_count +
                       c]);
  }
  out[i] = ToBf16(FromBf16(out[i]) + sum / static_cast<float>(group));
}

__global__ void WidenKernel(const std::uint16_t* x, std::size_t count,
                            float* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = FromBf16(x[i]);
}

__global__ void NarrowKernel(const float* x, std::size_t count,
                             std::uint16_t* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = ToBf16(x[i]);
}

// In-place softmax(scale * row) of FP32 scores [rows, columns].
__global__ void SoftmaxKernel(float* scores, int columns, float scale) {
  __shared__ float partial[kThreads];
  float* row = scores + static_cast<std::size_t>(blockIdx.x) * columns;
  float maximum = -INFINITY;
  for (int c = threadIdx.x; c < columns; c += kThreads)
    maximum = fmaxf(maximum, row[c] * scale);
  partial[threadIdx.x] = maximum;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      partial[threadIdx.x] =
          fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    __syncthreads();
  }
  maximum = partial[0];
  __syncthreads();
  float sum = 0;
  for (int c = threadIdx.x; c < columns; c += kThreads) {
    const float e = expf(row[c] * scale - maximum);
    row[c] = e;
    sum += e;
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = 1.0F / partial[0];
  for (int c = threadIdx.x; c < columns; c += kThreads)
    row[c] *= inverse;
}

// conv_out rows [frames, H, W, 16] -> clamped RGB [frames, 2H, 2W, 3]:
// unpatchify puts channel c * 4 + q1 * 2 + q2 at (2y + q2, 2x + q1).
__global__ void OutputKernel(const std::uint16_t* x, int frames, int height,
                             int width, float* rgb) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh = 2 * height, ow = 2 * width;
  const std::size_t count = static_cast<std::size_t>(frames) * oh * ow * 3;
  if (i >= count)
    return;
  const int c = static_cast<int>(i % 3);
  std::size_t pixel = i / 3;
  const int ox = static_cast<int>(pixel % ow);
  pixel /= ow;
  const int oy = static_cast<int>(pixel % oh);
  const int f = static_cast<int>(pixel / oh);
  const int q1 = ox & 1, q2 = oy & 1;
  const std::size_t source =
      ((static_cast<std::size_t>(f) * height + (oy >> 1)) * width + (ox >> 1)) *
          kOutPadded +
      c * 4 + q1 * 2 + q2;
  rgb[i] = fminf(fmaxf(FromBf16(x[source]), -1.0F), 1.0F);
}

// Wan 2.1: conv_out rows [frames, H, W, 16] -> clamped RGB [frames, H, W, 3].
__global__ void OutputDirectKernel(const std::uint16_t* x, std::size_t count,
                                   float* rgb) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  rgb[i] = fminf(fmaxf(FromBf16(x[(i / 3) * kOutPadded + i % 3]), -1.0F), 1.0F);
}

unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

bool Check(hipError_t status, const char* operation, std::string* error) {
  if (status == hipSuccess)
    return true;
  SetError(error, std::string("Wan VAE ") + operation + ": " +
                      hipGetErrorString(status));
  return false;
}

std::uint16_t HostBf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16U) | 0x40U);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >>
                                    16U);
}

// Owns its allocation, or views memory owned elsewhere (a DeviceArena).
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)),
        owned_(std::exchange(other.owned_, false)) {}
  ~DeviceBuffer() { Release(); }
  bool Allocate(std::size_t bytes, std::string* error) {
    Release();
    bytes_ = std::max<std::size_t>(bytes, 256);
    owned_ = Check(hipMalloc(&data_, bytes_), "device allocation", error);
    if (!owned_) {
      data_ = nullptr;
      bytes_ = 0;
    }
    return owned_;
  }
  void View(void* data, std::size_t bytes) {
    Release();
    data_ = data;
    bytes_ = bytes;
  }
  void Release() {
    if (data_ != nullptr && owned_)
      (void)hipFree(data_);
    data_ = nullptr;
    bytes_ = 0;
    owned_ = false;
  }
  std::uint16_t* get() const { return static_cast<std::uint16_t*>(data_); }
  float* f32() const { return static_cast<float*>(data_); }
  std::size_t bytes() const { return bytes_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
  bool owned_{false};
};

struct Conv {
  DeviceBuffer weight;  // BF16 [rows, kt * ks * ks * cin]
  DeviceBuffer bias;    // BF16 [rows]
  int cin{0}, cout{0}, rows{0}, kt{1}, ks{1};
  DeviceBuffer history;  // [2, H, W, cin] of the last input (kt = 3)
  int history_height{0}, history_width{0};
  // LightVAE temporal low-rank convolution (rank > 0): `weight` is the
  // spatial `down` kernel with rows >= cout + 2 rank (kt = 1), `up` BF16
  // [co_pad, r_pad], `history` [2, H, W, 2 rank] the projections Z, and the
  // output has out_rows channels per pixel (cout, or padded for conv_out).
  int rank{0}, r_pad{0}, co_pad{0}, out_rows{0};
  DeviceBuffer up;
};

struct Resnet {
  DeviceBuffer gamma1, gamma2;  // FP32
  DeviceBuffer beta1, beta2;    // FP32 norm biases (LightVAE only)
  Conv conv1, conv2;
  bool has_shortcut{false};
  Conv shortcut;
  bool pruned{false};  // LightVAE: the block is its shortcut (or identity)
};

struct UpBlock {
  std::vector<Resnet> resnets;
  int mode{0};  // 0 none, 2 upsample2d, 3 upsample3d
  Conv time_conv, resample;
  int in_channels{0}, out_channels{0};
};

// A view of channels-last activations.
struct Tensor {
  std::uint16_t* data{nullptr};
  int frames{0}, height{0}, width{0}, channels{0};
  std::size_t count() const {
    return static_cast<std::size_t>(frames) * height * width * channels;
  }
};

struct DownBlock {
  std::vector<Resnet> resnets;
  bool down{false};
  int ft{1};  // AvgDown3D temporal factor
  Conv resample;
  bool temporal{false};  // Wan 2.1 downsample3d: stride-2 time convolution
  Conv time_conv;
  int in_channels{0}, out_channels{0};
};

}  // namespace

// Weights file, stream, GEMMs and the layers shared by encoder and decoder.
struct WanVaeCore {
  ~WanVaeCore() {
    if (platform::FileValid(file))
      platform::CloseFile(file);
    if (blas != nullptr)
      (void)rocblas_destroy_handle(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  // Reads config.json (checked for the TI2V-5B VAE, latents statistics into
  // mean/std_dev), indexes the safetensors file and creates the stream.
  bool Open(const std::filesystem::path& dir, std::string* error);
  // Indexes the F32 tensors of a safetensors file, creates stream and GEMMs.
  bool OpenFile(const std::filesystem::path& path, std::string* error);
  void Close() {
    if (platform::FileValid(file))
      platform::CloseFile(file);
    file = platform::kInvalidFile;
    tensors.clear();
  }
  bool ReadTensor(const std::string& name, std::vector<float>* values,
                  std::vector<std::size_t>* shape, std::string* error);
  // `only_tap` >= 0 loads one temporal tap of a 3D kernel as a 2D kernel
  // (kt = 1); `cin_padded` widens the input channels with zero columns.
  bool LoadConv(const std::string& name, int kt, int ks, int rows_padded,
                Conv* conv, std::string* error, int only_tap = -1,
                int cin_padded = 0);
  bool LoadGamma(const std::string& name, int channels, DeviceBuffer* buffer,
                 std::string* error);
  bool LoadResnet(const std::string& prefix, int cin, int cout, Resnet* resnet,
                  std::string* error, int only_tap = -1);
  bool LoadAttention(const std::string& prefix, int channels,
                     std::string* error);
  // LightVAE (lightvae.hpp): a TLR convolution `name` (.down.weight,
  // .up.weight, .bias or .packed_bias) with the geometry of `record`;
  // `out_rows` > cout pads the output channels (conv_out).
  bool LoadTlr(const std::string& name, const LightVaeConv& record,
               bool folded, int out_rows, Conv* conv, std::string* error);
  bool LoadLightResnet(int index, const LightVaeArchitecture& architecture,
                       Resnet* resnet, std::string* error);
  bool LoadOptionalGamma(const std::string& name, int channels,
                         DeviceBuffer* buffer, std::string* error);

  // Convolution of `source` (output grid frames x height x width) into
  // `out` [frames, height, width, rows].
  bool RunConv(Conv& conv, const Im2colArgs& source, std::uint16_t* out,
               std::string* error);
  bool CausalConv(Conv& conv, const Tensor& in, std::uint16_t* out,
                  std::string* error);
  bool TlrConv(Conv& conv, const Tensor& in, std::uint16_t* out,
               std::string* error);
  bool Norm(const Tensor& in, const DeviceBuffer& gamma, bool silu,
            std::uint16_t* out, const DeviceBuffer* beta = nullptr);
  bool RunResnet(Resnet& resnet, const Tensor& in, std::uint16_t* out,
                 std::uint16_t* scratch_a, std::uint16_t* scratch_b,
                 std::string* error);
  bool RunAttention(const Tensor& in, std::uint16_t* out,
                    std::uint16_t* scratch_a, std::uint16_t* scratch_b,
                    std::string* error);
  // Attention scratch for `pixels` positions of `channels`.
  bool PrepareAttention(std::size_t pixels, int channels, ArenaCursor& cursor,
                        std::string* error);
  // Takes `buffer` from `cursor` and counts it in activation_bytes (unless
  // only measuring).
  bool TakeActivation(DeviceBuffer& buffer, std::size_t bytes,
                      ArenaCursor& cursor, std::string* error) {
    if (!cursor.Take(buffer, bytes, error))
      return false;
    if (!cursor.measure())
      activation_bytes += buffer.bytes();
    return true;
  }
  // Optional shared block for the geometry-dependent buffers.
  const DeviceArena* arena{nullptr};

  platform::PlatformFile file{platform::kInvalidFile};
  struct Location {
    std::uint64_t offset{0};
    std::uint64_t bytes{0};
    std::vector<std::size_t> shape;
  };
  std::map<std::string, Location, std::less<>> tensors;
  std::vector<float> mean, std_dev;
  // Wan 2.1 (z_dim 16, base_dim 96, 8x8 spatial, no patchify, plain
  // up/down blocks) instead of the Wan 2.2 TI2V-5B VAE.
  bool v21{false};
  int z{kZ};
  int spatial{VaeDecoder::kSpatialRatio};

  DeviceBuffer attn_gamma, attn_beta;
  Conv attn_qkv, attn_proj;
  std::size_t weight_bytes{0};
  // LightVAE decoder: TLR scratch (P, q, U q) sized for the widest layer.
  bool light{false};
  DeviceBuffer tlr_p, tlr_q, tlr_correction;

  hipStream_t stream{nullptr};
  rocblas_handle blas{nullptr};
  LinearGemm gemm;

  DeviceBuffer columns;
  DeviceBuffer qkv32, scores, attn32;
  std::size_t activation_bytes{0};

  // Spatial/temporal convolutions with at most 256 output rows use the
  // implicit kernel, wider ones im2col + hipBLASLt (faster there on gfx1151:
  // at 1280x704x121 up_blocks.3 26.3 + 10.2 -> 20.1 + 8.2 s, the 1024-row
  // layers ~15% slower). GUFO_WAN_VAE_CONV=gemm or =implicit forces one path.
  int conv_mode{1};  // 0 gemm, 1 by width, 2 implicit
  bool UseImplicit(const Conv& conv) const {
    return conv_mode != 0 && conv.kt * conv.ks * conv.ks > 1 &&
           conv.rows % kTileM == 0 && conv.cin % kTileK == 0 &&
           (conv_mode == 2 || conv.rows <= 256);
  }
  // GUFO_WAN_VAE_PROFILE=1: synchronized per-convolution timing, printed to
  // stderr after each decode, keyed by `stage` and shape.
  bool profile{false};
  std::string stage;
  std::map<std::string, std::pair<double, int>> times;
  bool RunConvTimed(Conv& conv, const Im2colArgs& source, std::uint16_t* out,
                    std::string* error);
  void PrintProfile(double total_seconds);
};

struct VaeDecoder::Impl : WanVaeCore {
  bool Prepare(int height, int width, std::string* error);
  // The geometry-dependent buffers in order (cursor.measure(): only sizes).
  bool Layout(int height, int width, ArenaCursor& cursor, std::string* error);
  void ReleaseActivations();
  bool DecodeFrame(int frame, bool first, const std::uint16_t* latent_frame,
                   float* rgb, int* out_frames, std::string* error);

  Conv post_quant, conv_in, conv_out;
  Resnet mid0, mid1;
  std::array<UpBlock, 4> up;
  DeviceBuffer norm_out, norm_out_beta;
  int top{kTop};  // channels of conv_in and the mid block

  // Geometry-dependent state.
  int prepared_height{0}, prepared_width{0};
  std::array<DeviceBuffer, 5> pool;
  DeviceBuffer rgb_device;
  DeviceBuffer latent_device;
};

struct VaeEncoder::Impl : WanVaeCore {
  bool Prepare(int height, int width, std::string* error);
  bool Layout(int height, int width, ArenaCursor& cursor, std::string* error);
  bool VideoLayout(int height, int width, ArenaCursor& cursor,
                   std::string* error);
  void ReleaseActivations();

  Conv conv_in, conv_out, quant;
  std::array<DownBlock, 4> blocks;
  Resnet mid0, mid1;
  DeviceBuffer norm_out;

  int prepared_height{0}, prepared_width{0};
  std::array<DeviceBuffer, 6> pool;

  // Wan 2.1 video encoding (full 3x3x3 kernels with causal caches).
  bool LoadV21(std::string* error);
  // Wan 2.2 encoder; only_tap 2 for single images (kt = 1 kernels), -1 for
  // videos (full kernels, time_conv of the temporal downsamplers).
  bool LoadV22(int only_tap, std::string* error);
  bool video22{false};  // LoadV22(-1): EncodeVideo works, Encode uses it
  bool PrepareVideo(int height, int width, std::string* error);
  int video_height{0}, video_width{0};
};

bool WanVaeCore::Open(const std::filesystem::path& dir, std::string* error) {
  std::ifstream config_file(dir / "config.json", std::ios::binary);
  std::stringstream config_text;
  config_text << config_file.rdbuf();
  json::Value config;
  try {
    config = json::parse(config_text.str());
  } catch (const std::exception& e) {
    SetError(error, "cannot read VAE config: " + std::string(e.what()));
    return false;
  }
  const json::Value* mean_value = config.find("latents_mean");
  const json::Value* std_value = config.find("latents_std");
  const json::Value* mult = config.find("dim_mult");
  const json::Value* residual_flag = config.find("is_residual");
  const json::Value* patch = config.find("patch_size");
  v21 = config.member_double("z_dim") == 16 &&
        (residual_flag == nullptr || !residual_flag->as_bool()) &&
        (patch == nullptr || patch->is_null());
  if (v21) {
    z = 16;
    spatial = 8;
  }
  const json::Value* attn_list = config.find("attn_scales");
  const json::Value* down_list = config.find("temperal_downsample");
  if (v21 &&
      (config.member_str("_class_name") != "AutoencoderKLWan" ||
       config.member_double("base_dim") != 96 ||
       config.member_double("num_res_blocks") != 2 || mean_value == nullptr ||
       !mean_value->is_array() || mean_value->size() != 16 ||
       std_value == nullptr || !std_value->is_array() ||
       std_value->size() != 16 || mult == nullptr || !mult->is_array() ||
       mult->size() != 4 || mult->items()[0].as_size() != 1 ||
       mult->items()[1].as_size() != 2 || mult->items()[2].as_size() != 4 ||
       mult->items()[3].as_size() != 4 ||
       (attn_list != nullptr && !(attn_list->is_array() && attn_list->empty())) ||
       down_list == nullptr || !down_list->is_array() ||
       down_list->size() != 3 || down_list->items()[0].as_bool() ||
       !down_list->items()[1].as_bool() || !down_list->items()[2].as_bool())) {
    SetError(error, "unsupported Wan 2.1 VAE configuration");
    return false;
  }
  if (!v21 && (config.member_str("_class_name") != "AutoencoderKLWan" ||
      config.member_double("z_dim") != kZ ||
      config.member_double("base_dim") != 160 ||
      config.member_double("decoder_base_dim") != 256 ||
      config.member_double("patch_size") != 2 ||
      config.member_double("num_res_blocks") != 2 ||
      config.member_double("in_channels") != 12 ||
      config.member_double("out_channels") != 12 || mean_value == nullptr ||
      !mean_value->is_array() || mean_value->size() != kZ ||
      std_value == nullptr || !std_value->is_array() ||
      std_value->size() != kZ || mult == nullptr || !mult->is_array() ||
      mult->size() != 4 || mult->items()[0].as_size() != 1 ||
      mult->items()[1].as_size() != 2 || mult->items()[2].as_size() != 4 ||
      mult->items()[3].as_size() != 4)) {
    SetError(error, "unsupported VAE configuration (Wan 2.2 TI2V-5B only)");
    return false;
  }
  const json::Value* attn = config.find("attn_scales");
  const json::Value* down = config.find("temperal_downsample");
  const json::Value* residual = config.find("is_residual");
  if (!v21 && ((attn != nullptr && !(attn->is_array() && attn->empty())) ||
      down == nullptr || !down->is_array() || down->size() != 3 ||
      down->items()[0].as_bool() || !down->items()[1].as_bool() ||
      !down->items()[2].as_bool() || residual == nullptr ||
      !residual->as_bool())) {
    SetError(error, "unsupported VAE configuration (Wan 2.2 TI2V-5B only)");
    return false;
  }
  for (int c = 0; c < z; ++c) {
    mean.push_back(static_cast<float>(mean_value->items()[c].as_double()));
    std_dev.push_back(static_cast<float>(std_value->items()[c].as_double()));
  }

  return OpenFile(dir / "diffusion_pytorch_model.safetensors", error);
}

bool WanVaeCore::OpenFile(const std::filesystem::path& path,
                          std::string* error) {
  std::string open_error;
  file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open " + path.string() + ": " + open_error);
    return false;
  }
  const auto file_size = platform::FileSizeBytes(file);
  std::uint64_t header_size = 0;
  if (!file_size || platform::ReadFileAt(file, &header_size, 8, 0) != 8 ||
      header_size == 0 || header_size > (32U << 20U) ||
      header_size > *file_size - 8) {
    SetError(error, "invalid safetensors header in " + path.string());
    return false;
  }
  std::string text(static_cast<std::size_t>(header_size), '\0');
  if (platform::ReadFileAt(file, text.data(), text.size(), 8) != text.size()) {
    SetError(error, "short read of " + path.string());
    return false;
  }
  try {
    const json::Value header = json::parse(text);
    for (const auto& [name, entry] : header.members()) {
      if (name == "__metadata__")
        continue;
      const json::Value* shape = entry.find("shape");
      const json::Value* offsets = entry.find("data_offsets");
      if (entry.member_str("dtype") != "F32" || shape == nullptr ||
          !shape->is_array() || offsets == nullptr || !offsets->is_array() ||
          offsets->size() != 2)
        continue;
      Location location;
      std::uint64_t bytes = 4;
      for (const auto& dim : shape->items()) {
        location.shape.push_back(dim.as_size());
        bytes *= location.shape.back();
      }
      const std::uint64_t begin = offsets->items()[0].as_size();
      const std::uint64_t end = offsets->items()[1].as_size();
      if (end < begin || end - begin != bytes ||
          8 + header_size + end > *file_size) {
        SetError(error, "invalid VAE tensor extent " + name);
        return false;
      }
      location.offset = 8 + header_size + begin;
      location.bytes = bytes;
      tensors[name] = std::move(location);
    }
  } catch (const std::exception& e) {
    SetError(error, path.string() + ": " + e.what());
    return false;
  }
  if (!Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream",
             error) ||
      !gemm.Init(stream, error))
    return false;
  if (rocblas_create_handle(&blas) != rocblas_status_success ||
      rocblas_set_stream(blas, stream) != rocblas_status_success) {
    SetError(error, "Wan VAE rocBLAS handle");
    return false;
  }
  const char* conv_env = std::getenv("GUFO_WAN_VAE_CONV");
  const std::string conv_name = conv_env != nullptr ? conv_env : "";
  conv_mode = conv_name == "gemm" ? 0 : (conv_name == "implicit" ? 2 : 1);
  const char* profile_mode = std::getenv("GUFO_WAN_VAE_PROFILE");
  profile = profile_mode != nullptr && std::string(profile_mode) == "1";
  return true;
}

bool WanVaeCore::LoadAttention(const std::string& prefix, int channels,
                               std::string* error) {
  return LoadGamma(prefix + ".norm.gamma", channels, &attn_gamma, error) &&
         LoadConv(prefix + ".to_qkv", 1, 1, 0, &attn_qkv, error) &&
         LoadConv(prefix + ".proj", 1, 1, 0, &attn_proj, error);
}

bool WanVaeCore::PrepareAttention(std::size_t pixels, int channels,
                                  ArenaCursor& cursor, std::string* error) {
  return TakeActivation(qkv32, pixels * 3 * channels * 4, cursor, error) &&
         TakeActivation(scores, pixels * pixels * 4, cursor, error) &&
         TakeActivation(attn32, pixels * channels * 4, cursor, error);
}

bool WanVaeCore::ReadTensor(const std::string& name, std::vector<float>* values,
                            std::vector<std::size_t>* shape,
                            std::string* error) {
  const auto it = tensors.find(name);
  if (it == tensors.end()) {
    SetError(error, "missing VAE tensor " + name);
    return false;
  }
  *shape = it->second.shape;
  values->resize(it->second.bytes / 4);
  auto* bytes = reinterpret_cast<std::byte*>(values->data());
  for (std::uint64_t read = 0; read < it->second.bytes;) {
    const std::size_t result = platform::ReadFileAt(
        file, bytes + read,
        static_cast<std::size_t>(std::min<std::uint64_t>(
            it->second.bytes - read, std::uint64_t{64} << 20U)),
        it->second.offset + read);
    if (result == 0) {
      SetError(error, "short read of VAE tensor " + name);
      return false;
    }
    read += result;
  }
  return true;
}

// Weight [cout, cin, (kt,) kh, kw] -> BF16 rows [cout, kt, kh, kw, cin]
// (zero rows up to rows_padded); bias -> BF16.
bool WanVaeCore::LoadConv(const std::string& name, int kt, int ks,
                          int rows_padded, Conv* conv, std::string* error,
                          int only_tap, int cin_padded) {
  std::vector<float> weight, bias;
  std::vector<std::size_t> shape, bias_shape;
  // A convolution without bias (TAEHV) gets zeros.
  const bool has_bias = tensors.count(name + ".bias") != 0;
  if (!ReadTensor(name + ".weight", &weight, &shape, error) ||
      (has_bias && !ReadTensor(name + ".bias", &bias, &bias_shape, error)))
    return false;
  if (!has_bias && !shape.empty())
    bias.assign(shape[0], 0.0F);
  const bool three_d = shape.size() == 5;
  const int file_cin = shape.size() >= 2 ? static_cast<int>(shape[1]) : 0;
  const int cin = std::max(file_cin, cin_padded);
  if ((shape.size() != 5 && shape.size() != 4) ||
      (three_d &&
       (static_cast<int>(shape[2]) != kt || static_cast<int>(shape[3]) != ks ||
        static_cast<int>(shape[4]) != ks)) ||
      (!three_d && (kt != 1 || static_cast<int>(shape[2]) != ks ||
                    static_cast<int>(shape[3]) != ks)) ||
      bias.size() != shape[0] || cin % 8 != 0 ||
      (only_tap >= 0 && (!three_d || only_tap >= kt))) {
    SetError(error, "unexpected shape of VAE tensor " + name);
    return false;
  }
  const int file_taps = kt * ks * ks;
  const int first_tap = only_tap >= 0 ? only_tap * ks * ks : 0;
  if (only_tap >= 0)
    kt = 1;
  conv->cout = static_cast<int>(shape[0]);
  conv->cin = cin;
  conv->rows = std::max(conv->cout, rows_padded);
  conv->kt = kt;
  conv->ks = ks;
  const int taps = kt * ks * ks;
  const std::size_t columns = static_cast<std::size_t>(taps) * conv->cin;
  std::vector<std::uint16_t> packed(columns * conv->rows, 0);
  for (int o = 0; o < conv->cout; ++o)
    for (int i = 0; i < file_cin; ++i)
      for (int tap = 0; tap < taps; ++tap)
        packed[o * columns + static_cast<std::size_t>(tap) * conv->cin + i] =
            HostBf16(weight[(static_cast<std::size_t>(o) * file_cin + i) *
                                file_taps +
                            first_tap + tap]);
  std::vector<std::uint16_t> packed_bias(conv->rows, 0);
  for (int o = 0; o < conv->cout; ++o)
    packed_bias[o] = HostBf16(bias[o]);
  weight_bytes += packed.size() * 2 + packed_bias.size() * 2;
  return conv->weight.Allocate(packed.size() * 2, error) &&
         conv->bias.Allocate(packed_bias.size() * 2, error) &&
         Check(hipMemcpy(conv->weight.get(), packed.data(), packed.size() * 2,
                         hipMemcpyHostToDevice),
               "weight upload", error) &&
         Check(hipMemcpy(conv->bias.get(), packed_bias.data(),
                         packed_bias.size() * 2, hipMemcpyHostToDevice),
               "weight upload", error);
}

bool WanVaeCore::LoadGamma(const std::string& name, int channels,
                           DeviceBuffer* buffer, std::string* error) {
  std::vector<float> values;
  std::vector<std::size_t> shape;
  if (!ReadTensor(name, &values, &shape, error))
    return false;
  if (static_cast<int>(values.size()) != channels) {
    SetError(error, "unexpected shape of VAE tensor " + name);
    return false;
  }
  weight_bytes += values.size() * 4;
  return buffer->Allocate(values.size() * 4, error) &&
         Check(hipMemcpy(buffer->get(), values.data(), values.size() * 4,
                         hipMemcpyHostToDevice),
               "weight upload", error);
}

bool WanVaeCore::LoadResnet(const std::string& prefix, int cin, int cout,
                            Resnet* resnet, std::string* error, int only_tap) {
  resnet->has_shortcut = cin != cout;
  if (!LoadGamma(prefix + ".norm1.gamma", cin, &resnet->gamma1, error) ||
      !LoadGamma(prefix + ".norm2.gamma", cout, &resnet->gamma2, error) ||
      !LoadConv(prefix + ".conv1", 3, 3, 0, &resnet->conv1, error, only_tap) ||
      !LoadConv(prefix + ".conv2", 3, 3, 0, &resnet->conv2, error, only_tap) ||
      (resnet->has_shortcut &&
       !LoadConv(prefix + ".conv_shortcut", 1, 1, 0, &resnet->shortcut, error)))
    return false;
  if (resnet->conv1.cin != cin || resnet->conv1.cout != cout ||
      resnet->conv2.cin != cout || resnet->conv2.cout != cout) {
    SetError(error, "unexpected channels in " + prefix);
    return false;
  }
  return true;
}

bool WanVaeCore::LoadOptionalGamma(const std::string& name, int channels,
                                   DeviceBuffer* buffer, std::string* error) {
  if (tensors.count(name) == 0)
    return true;
  return LoadGamma(name, channels, buffer, error);
}

namespace {
int RoundUp(int value, int multiple) {
  return (value + multiple - 1) / multiple * multiple;
}
}  // namespace

bool WanVaeCore::LoadTlr(const std::string& name, const LightVaeConv& record,
                         bool folded, int out_rows, Conv* conv,
                         std::string* error) {
  const int co = record.co, ci = record.ci, rank = record.rank;
  const int ks = record.kh;
  const int rows = co + 2 * rank;
  std::vector<float> down, up, bias;
  std::vector<std::size_t> shape, up_shape, bias_shape;
  if (!ReadTensor(name + ".down.weight", &down, &shape, error) ||
      !ReadTensor(name + (folded ? ".packed_bias" : ".bias"), &bias,
                  &bias_shape, error) ||
      (rank > 0 && !ReadTensor(name + ".up.weight", &up, &up_shape, error)))
    return false;
  if (shape != std::vector<std::size_t>{static_cast<std::size_t>(rows),
                                        static_cast<std::size_t>(ci),
                                        static_cast<std::size_t>(ks),
                                        static_cast<std::size_t>(ks)} ||
      record.kw != ks || bias.size() != static_cast<std::size_t>(folded ? rows : co) ||
      (rank > 0 && up.size() != static_cast<std::size_t>(co) * rank) ||
      ci % 8 != 0) {
    SetError(error, "unexpected shape of LightVAE tensor " + name);
    return false;
  }
  if (!folded) {
    FoldTlr(down, up, co, ci, ks, ks, rank);
    bias.resize(rows, 0.0F);
  }
  conv->cin = ci;
  conv->cout = co;
  conv->kt = 1;
  conv->ks = ks;
  conv->rank = rank;
  conv->out_rows = std::max(co, out_rows);
  // Rank 0: a plain spatial convolution straight into the output.
  conv->rows = rank > 0 ? RoundUp(rows, 16) : conv->out_rows;
  const int taps = ks * ks;
  const std::size_t columns = static_cast<std::size_t>(taps) * ci;
  std::vector<std::uint16_t> packed(columns * conv->rows, 0);
  for (int o = 0; o < rows; ++o)
    for (int i = 0; i < ci; ++i)
      for (int tap = 0; tap < taps; ++tap)
        packed[o * columns + static_cast<std::size_t>(tap) * ci + i] =
            HostBf16(down[(static_cast<std::size_t>(o) * ci + i) * taps + tap]);
  std::vector<std::uint16_t> packed_bias(conv->rows, 0);
  for (int o = 0; o < rows; ++o)
    packed_bias[o] = HostBf16(bias[o]);
  weight_bytes += packed.size() * 2 + packed_bias.size() * 2;
  if (!conv->weight.Allocate(packed.size() * 2, error) ||
      !conv->bias.Allocate(packed_bias.size() * 2, error) ||
      !Check(hipMemcpy(conv->weight.get(), packed.data(), packed.size() * 2,
                       hipMemcpyHostToDevice),
             "weight upload", error) ||
      !Check(hipMemcpy(conv->bias.get(), packed_bias.data(),
                       packed_bias.size() * 2, hipMemcpyHostToDevice),
             "weight upload", error))
    return false;
  if (rank == 0)
    return true;
  conv->r_pad = RoundUp(rank, 16);
  conv->co_pad = RoundUp(co, 16);
  std::vector<std::uint16_t> packed_up(
      static_cast<std::size_t>(conv->co_pad) * conv->r_pad, 0);
  for (int o = 0; o < co; ++o)
    for (int r = 0; r < rank; ++r)
      packed_up[static_cast<std::size_t>(o) * conv->r_pad + r] =
          HostBf16(up[static_cast<std::size_t>(o) * rank + r]);
  weight_bytes += packed_up.size() * 2;
  return conv->up.Allocate(packed_up.size() * 2, error) &&
         Check(hipMemcpy(conv->up.get(), packed_up.data(),
                         packed_up.size() * 2, hipMemcpyHostToDevice),
               "weight upload", error);
}

// Residual block `index` of a LightVAE decoder: residual.0 / .3 norms (with
// bias), residual.2 / .6 TLR convolutions; a pruned block keeps only its
// shortcut (a 1x1 convolution where the channels change, else identity).
bool WanVaeCore::LoadLightResnet(int index,
                                 const LightVaeArchitecture& architecture,
                                 Resnet* resnet, std::string* error) {
  const std::string prefix = "decoder." + Wan21ResidualBlockPath(index);
  int cin = 0, cout = 0;
  Wan21ResidualBlockChannels(index, &cin, &cout);
  resnet->has_shortcut = cin != cout;
  resnet->pruned = !architecture.Kept(index);
  if (resnet->has_shortcut &&
      !LoadConv(prefix + ".shortcut", 1, 1, 0, &resnet->shortcut, error))
    return false;
  if (resnet->pruned)
    return true;
  const LightVaeConv* conv1 = architecture.Find(
      Wan21ResidualBlockPath(index) + ".residual.2");
  const LightVaeConv* conv2 = architecture.Find(
      Wan21ResidualBlockPath(index) + ".residual.6");
  if (conv1 == nullptr || conv2 == nullptr) {
    SetError(error, "LightVAE records missing for " + prefix);
    return false;
  }
  return LoadGamma(prefix + ".residual.0.gamma", cin, &resnet->gamma1,
                   error) &&
         LoadOptionalGamma(prefix + ".residual.0.bias", cin, &resnet->beta1,
                           error) &&
         LoadTlr(prefix + ".residual.2", *conv1, architecture.folded, 0,
                 &resnet->conv1, error) &&
         LoadGamma(prefix + ".residual.3.gamma", cout, &resnet->gamma2,
                   error) &&
         LoadOptionalGamma(prefix + ".residual.3.bias", cout, &resnet->beta2,
                           error) &&
         LoadTlr(prefix + ".residual.6", *conv2, architecture.folded, 0,
                 &resnet->conv2, error);
}

bool WanVaeCore::RunConv(Conv& conv, const Im2colArgs& source,
                         std::uint16_t* out, std::string* error) {
  if (!profile)
    return RunConvTimed(conv, source, out, error);
  if (!Check(hipStreamSynchronize(stream), "profile", error))
    return false;
  const auto start = std::chrono::steady_clock::now();
  if (!RunConvTimed(conv, source, out, error) ||
      !Check(hipStreamSynchronize(stream), "profile", error))
    return false;
  const bool implicit = UseImplicit(conv);
  std::ostringstream key;
  key << stage << " " << conv.kt << "x" << conv.ks << "x" << conv.ks << " "
      << conv.cin << "->" << conv.rows << " " << source.height << "x"
      << source.width << (implicit ? " implicit" : " gemm");
  auto& entry = times[key.str()];
  entry.first += std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start)
                     .count();
  ++entry.second;
  return true;
}

void WanVaeCore::PrintProfile(double total_seconds) {
  if (!profile)
    return;
  double convs = 0;
  for (const auto& [key, entry] : times) {
    std::fprintf(stderr, "vae profile %-48s %4d calls %8.3f s\n", key.c_str(),
                 entry.second, entry.first);
    convs += entry.first;
  }
  std::fprintf(stderr,
               "vae profile convolutions %.3f s, other %.3f s, total %.3f s\n",
               convs, total_seconds - convs, total_seconds);
  times.clear();
}

bool WanVaeCore::RunConvTimed(Conv& conv, const Im2colArgs& source,
                              std::uint16_t* out, std::string* error) {
  const std::size_t rows =
      static_cast<std::size_t>(source.frames) * source.height * source.width;
  const int taps = conv.kt * conv.ks * conv.ks;
  if (UseImplicit(conv) && source.channels == conv.cin) {
    const dim3 grid(static_cast<unsigned>((rows + kTileN - 1) / kTileN),
                    static_cast<unsigned>(conv.rows / kTileM));
    ImplicitConvKernel<<<grid, 256, 0, stream>>>(source, conv.weight.get(),
                                                 conv.bias.get(), conv.rows,
                                                 static_cast<int>(rows), out);
    return Check(hipGetLastError(), "implicit convolution", error);
  }
  if (taps == 1 && !source.upsample && !source.split && !source.down &&
      source.stride == conv.cin)
    return gemm.Run(conv.weight.get(), conv.bias.get(), source.current, out,
                    static_cast<int>(rows), conv.rows, conv.cin, error);
  const std::size_t width = static_cast<std::size_t>(taps) * conv.cin;
  std::size_t pass = columns.bytes() / (width * 2);
  pass = std::max<std::size_t>(pass / LinearGemm::kRowChunk, 1) *
         LinearGemm::kRowChunk;
  for (std::size_t first = 0; first < rows; first += pass) {
    const std::size_t count = std::min(pass, rows - first);
    Im2colKernel<<<Blocks(count * width / 8), kThreads, 0, stream>>>(
        source, first, count, columns.get());
    if (!gemm.Run(conv.weight.get(), conv.bias.get(), columns.get(),
                  out + first * conv.rows, static_cast<int>(count), conv.rows,
                  static_cast<int>(width), error))
      return false;
  }
  return Check(hipGetLastError(), "im2col", error);
}

bool WanVaeCore::CausalConv(Conv& conv, const Tensor& in, std::uint16_t* out,
                            std::string* error) {
  if (conv.rank > 0)
    return TlrConv(conv, in, out, error);
  Im2colArgs args{};
  args.current = in.data;
  args.history = conv.history.get();
  args.frames = in.frames;
  args.height = args.source_height = in.height;
  args.width = args.source_width = in.width;
  args.channels = args.stride = in.channels;
  args.kt = conv.kt;
  args.ks = conv.ks;
  if (in.channels != conv.cin) {
    SetError(error, "Wan VAE channel mismatch");
    return false;
  }
  if (!RunConv(conv, args, out, error))
    return false;
  if (conv.kt != 3)
    return true;
  // history = last two frames of (history ++ input).
  const std::size_t plane =
      static_cast<std::size_t>(in.height) * in.width * in.channels * 2;
  auto* history = reinterpret_cast<std::byte*>(conv.history.get());
  const auto* current = reinterpret_cast<const std::byte*>(in.data);
  if (in.frames >= 2)
    return Check(hipMemcpyAsync(history, current + (in.frames - 2) * plane,
                                2 * plane, hipMemcpyDeviceToDevice, stream),
                 "cache update", error);
  return Check(hipMemcpyAsync(history, history + plane, plane,
                              hipMemcpyDeviceToDevice, stream),
               "cache update", error) &&
         Check(hipMemcpyAsync(history + plane, current, plane,
                              hipMemcpyDeviceToDevice, stream),
               "cache update", error);
}

// LightVAE TLR convolution of a chunk: P = down * x (GEMM), q = Z1[t - 1] +
// Z2[t - 2] from P and the history, out = P[:, 0, co) + U q, then the
// history keeps the Z of the last two stream frames.
bool WanVaeCore::TlrConv(Conv& conv, const Tensor& in, std::uint16_t* out,
                         std::string* error) {
  if (in.channels != conv.cin) {
    SetError(error, "Wan VAE channel mismatch");
    return false;
  }
  const std::size_t pixels = static_cast<std::size_t>(in.height) * in.width;
  const std::size_t tokens = pixels * in.frames;
  if (tokens * conv.rows * 2 > tlr_p.bytes() ||
      tokens * conv.r_pad * 2 > tlr_q.bytes() ||
      tokens * conv.co_pad * 2 > tlr_correction.bytes() ||
      pixels * 2 * conv.rank * 2 > conv.history.bytes()) {
    SetError(error, "LightVAE scratch too small");
    return false;
  }
  Im2colArgs args{};
  args.current = in.data;
  args.frames = in.frames;
  args.height = args.source_height = in.height;
  args.width = args.source_width = in.width;
  args.channels = args.stride = in.channels;
  args.kt = 1;
  args.ks = conv.ks;
  if (!RunConv(conv, args, tlr_p.get(), error))
    return false;
  TlrGatherKernel<<<Blocks(tokens * conv.r_pad), kThreads, 0, stream>>>(
      tlr_p.get(), conv.rows, conv.cout, conv.rank, conv.r_pad,
      conv.history.get(), in.frames, pixels, tlr_q.get());
  if (!Check(hipGetLastError(), "TLR gather", error) ||
      !gemm.Run(conv.up.get(), nullptr, tlr_q.get(), tlr_correction.get(),
                static_cast<int>(tokens), conv.co_pad, conv.r_pad, error))
    return false;
  TlrCombineKernel<<<Blocks(tokens * conv.out_rows), kThreads, 0, stream>>>(
      tlr_p.get(), conv.rows, tlr_correction.get(), conv.co_pad, conv.cout,
      conv.out_rows, tokens, out);
  TlrHistoryKernel<<<Blocks(pixels * 2 * conv.rank), kThreads, 0, stream>>>(
      tlr_p.get(), conv.rows, conv.cout, conv.rank, in.frames, pixels,
      conv.history.get());
  return Check(hipGetLastError(), "TLR combine", error);
}

bool WanVaeCore::Norm(const Tensor& in, const DeviceBuffer& gamma, bool silu,
                      std::uint16_t* out, const DeviceBuffer* beta) {
  const unsigned pixels = static_cast<unsigned>(in.count() / in.channels);
  const float* bias = beta != nullptr ? beta->f32() : nullptr;
  if (silu)
    NormKernel<true><<<pixels, kThreads, 0, stream>>>(in.data, gamma.f32(),
                                                      bias, in.channels, out);
  else
    NormKernel<false><<<pixels, kThreads, 0, stream>>>(in.data, gamma.f32(),
                                                       bias, in.channels, out);
  return true;
}

bool WanVaeCore::RunResnet(Resnet& resnet, const Tensor& in, std::uint16_t* out,
                           std::uint16_t* scratch_a, std::uint16_t* scratch_b,
                           std::string* error) {
  if (resnet.pruned) {
    // LightVAE pruned block: its shortcut alone.
    if (resnet.has_shortcut)
      return CausalConv(resnet.shortcut, in, out, error);
    return Check(hipMemcpyAsync(out, in.data, in.count() * 2,
                                hipMemcpyDeviceToDevice, stream),
                 "identity block", error);
  }
  const int cout = resnet.conv1.cout;
  Tensor a = in;
  a.data = scratch_a;
  Norm(in, resnet.gamma1, true, scratch_a, &resnet.beta1);
  if (!CausalConv(resnet.conv1, a, scratch_b, error))
    return false;
  Tensor b = in;
  b.data = scratch_b;
  b.channels = cout;
  a.channels = cout;
  Norm(b, resnet.gamma2, true, scratch_a, &resnet.beta2);
  if (!CausalConv(resnet.conv2, a, out, error))
    return false;
  Tensor result = b;
  result.data = out;
  const std::uint16_t* shortcut = in.data;
  if (resnet.has_shortcut) {
    if (!CausalConv(resnet.shortcut, in, scratch_b, error))
      return false;
    shortcut = scratch_b;
  }
  AddKernel<<<Blocks(result.count()), kThreads, 0, stream>>>(out, shortcut,
                                                             result.count());
  return Check(hipGetLastError(), "resnet", error);
}

// Single-head spatial self-attention per frame (WanAttentionBlock).
bool WanVaeCore::RunAttention(const Tensor& in, std::uint16_t* out,
                              std::uint16_t* scratch_a,
                              std::uint16_t* scratch_b, std::string* error) {
  const int n = in.height * in.width;
  const int c = in.channels;
  Norm(in, attn_gamma, false, scratch_a, &attn_beta);
  for (int f = 0; f < in.frames; ++f) {
    const std::size_t offset = static_cast<std::size_t>(f) * n * c;
    if (!gemm.Run(attn_qkv.weight.get(), attn_qkv.bias.get(),
                  scratch_a + offset, scratch_b, n, 3 * c, c, error))
      return false;
    const std::size_t qkv_count = static_cast<std::size_t>(n) * 3 * c;
    WidenKernel<<<Blocks(qkv_count), kThreads, 0, stream>>>(
        scratch_b, qkv_count, qkv32.f32());
    const float one = 1.0F, zero = 0.0F;
    const float* q = qkv32.f32();
    const float* k = q + c;
    const float* v = q + 2 * c;
    if (rocblas_sgemm(blas, rocblas_operation_transpose, rocblas_operation_none,
                      n, n, c, &one, k, 3 * c, q, 3 * c, &zero, scores.f32(),
                      n) != rocblas_status_success) {
      SetError(error, "Wan VAE attention scores GEMM failed");
      return false;
    }
    SoftmaxKernel<<<n, kThreads, 0, stream>>>(
        scores.f32(), n, 1.0F / std::sqrt(static_cast<float>(c)));
    if (rocblas_sgemm(blas, rocblas_operation_none, rocblas_operation_none, c,
                      n, n, &one, v, 3 * c, scores.f32(), n, &zero,
                      attn32.f32(), c) != rocblas_status_success) {
      SetError(error, "Wan VAE attention value GEMM failed");
      return false;
    }
    const std::size_t count = static_cast<std::size_t>(n) * c;
    NarrowKernel<<<Blocks(count), kThreads, 0, stream>>>(attn32.f32(), count,
                                                         scratch_b);
    if (!gemm.Run(attn_proj.weight.get(), attn_proj.bias.get(), scratch_b,
                  out + offset, n, c, c, error))
      return false;
  }
  AddKernel<<<Blocks(in.count()), kThreads, 0, stream>>>(out, in.data,
                                                         in.count());
  return Check(hipGetLastError(), "attention", error);
}

bool VaeDecoder::Impl::Layout(int height, int width, ArenaCursor& cursor,
                              std::string* error) {
  const bool measure = cursor.measure();
  const std::size_t hw = static_cast<std::size_t>(height) * width;
  // Largest activation: 4 frames at 8x the latent size with 512 channels
  // (or the 1024-channel time convolution output at 2x).
  // Wan 2.1: 4 frames at 8x with 96 channels (block 2's upsampler output).
  const std::size_t largest =
      v21 ? std::size_t{4 * 64 * 96} * hw
          : std::max<std::size_t>(4 * 64 * 512, 2 * 4 * 2048) * hw;
  if (!measure)
    activation_bytes = 0;
  for (auto& buffer : pool)
    if (!TakeActivation(buffer, largest * 2, cursor, error))
      return false;
  const std::size_t widest = static_cast<std::size_t>(27) * top * 2;
  const std::size_t pixels_out =
      static_cast<std::size_t>(spatial) * spatial * hw;
  if (!TakeActivation(columns,
                      std::max(kColumnBytes, LinearGemm::kRowChunk * widest),
                      cursor, error) ||
      !TakeActivation(qkv32, hw * 3 * top * 4, cursor, error) ||
      !TakeActivation(scores, hw * hw * 4, cursor, error) ||
      !TakeActivation(attn32, hw * top * 4, cursor, error) ||
      !TakeActivation(rgb_device, 4 * pixels_out * 3 * 4, cursor, error) ||
      !TakeActivation(latent_device, hw * z * 2, cursor, error))
    return false;
  // LightVAE: TLR scratch for the widest layer. Frames per chunk after the
  // first: 1 up to block 0, 2 in block 1, 4 from block 2 on.
  if (light) {
    std::size_t p_elements = 0, q_elements = 0, correction_elements = 0;
    const auto need = [&](const Conv& conv, int frames, int scale) {
      if (conv.rank == 0)
        return;
      const std::size_t tokens =
          static_cast<std::size_t>(frames) * hw * scale * scale;
      p_elements = std::max(p_elements, tokens * conv.rows);
      q_elements = std::max(q_elements, tokens * conv.r_pad);
      correction_elements =
          std::max(correction_elements, tokens * conv.co_pad);
    };
    const auto need_resnet = [&](const Resnet& resnet, int frames, int scale) {
      need(resnet.conv1, frames, scale);
      need(resnet.conv2, frames, scale);
    };
    need(conv_in, 1, 1);
    need_resnet(mid0, 1, 1);
    need_resnet(mid1, 1, 1);
    for (int b = 0; b < 4; ++b) {
      const int frames = b == 0 ? 1 : (b == 1 ? 2 : 4);
      for (const auto& resnet : up[b].resnets)
        need_resnet(resnet, frames, 1 << b);
      if (up[b].mode == 3)
        need(up[b].time_conv, frames, 1 << b);
    }
    need(conv_out, 4, 8);
    if (!TakeActivation(tlr_p, p_elements * 2, cursor, error) ||
        !TakeActivation(tlr_q, q_elements * 2, cursor, error) ||
        !TakeActivation(tlr_correction, correction_elements * 2, cursor,
                        error))
      return false;
  }
  // Cache of every causal convolution at its resolution (LightVAE TLR
  // layers: the 2 x rank projections Z of the last two frames).
  const auto history = [&](Conv& conv, int scale) {
    if (conv.kt != 3 && conv.rank == 0)
      return true;
    if (!measure) {
      conv.history_height = height * scale;
      conv.history_width = width * scale;
    }
    const int channels = conv.rank > 0 ? 2 * conv.rank : conv.cin;
    const std::size_t bytes = 2 * hw * scale * scale * channels * 2;
    return TakeActivation(conv.history, bytes, cursor, error);
  };
  const auto resnet_history = [&](Resnet& resnet, int scale) {
    return history(resnet.conv1, scale) && history(resnet.conv2, scale);
  };
  if (!history(conv_in, 1) || !resnet_history(mid0, 1) ||
      !resnet_history(mid1, 1))
    return false;
  for (int b = 0; b < 4; ++b) {
    const int scale = 1 << b;
    for (auto& resnet : up[b].resnets)
      if (!resnet_history(resnet, scale))
        return false;
    if (up[b].mode == 3 && !history(up[b].time_conv, scale))
      return false;
  }
  return history(conv_out, 8);
}

void VaeDecoder::Impl::ReleaseActivations() {
  for (auto& buffer : pool)
    buffer.Release();
  for (DeviceBuffer* b : {&columns, &qkv32, &scores, &attn32, &rgb_device,
                          &latent_device, &tlr_p, &tlr_q, &tlr_correction})
    b->Release();
  const auto resnet = [](Resnet& r) {
    r.conv1.history.Release();
    r.conv2.history.Release();
  };
  conv_in.history.Release();
  resnet(mid0);
  resnet(mid1);
  for (auto& block : up) {
    for (auto& r : block.resnets)
      resnet(r);
    block.time_conv.history.Release();
  }
  conv_out.history.Release();
  prepared_height = prepared_width = 0;
  activation_bytes = 0;
}

bool VaeDecoder::Impl::Prepare(int height, int width, std::string* error) {
  if (height != prepared_height || width != prepared_width) {
    prepared_height = prepared_width = 0;
    ArenaCursor cursor(arena, false);
    if (!Layout(height, width, cursor, error))
      return false;
    prepared_height = height;
    prepared_width = width;
  }
  // Zero caches: the causal padding of the first chunk.
  const auto clear = [&](Conv& conv) {
    return (conv.kt != 3 && conv.rank == 0) ||
           Check(hipMemsetAsync(conv.history.get(), 0, conv.history.bytes(),
                                stream),
                 "cache reset", error);
  };
  bool ok = clear(conv_in) && clear(mid0.conv1) && clear(mid0.conv2) &&
            clear(mid1.conv1) && clear(mid1.conv2) && clear(conv_out);
  for (auto& block : up) {
    for (auto& resnet : block.resnets)
      ok = ok && clear(resnet.conv1) && clear(resnet.conv2);
    if (block.mode == 3)
      ok = ok && clear(block.time_conv);
  }
  return ok;
}

// One latent frame through post_quant_conv and the decoder; writes
// `out_frames` (1 for the first chunk, else 4) RGB frames to `rgb`.
bool VaeDecoder::Impl::DecodeFrame(int frame, bool first,
                                   const std::uint16_t* latent_frame,
                                   float* rgb, int* out_frames,
                                   std::string* error) {
  (void)frame;
  const int h = prepared_height, w = prepared_width;
  std::array<std::uint16_t*, 5> p{};
  for (int i = 0; i < 5; ++i)
    p[i] = pool[i].get();
  // Latent [h, w, 48] -> post_quant_conv -> conv_in -> mid block.
  stage = "in";
  Tensor x{p[0], 1, h, w, z};
  if (!CausalConv(post_quant,
                  Tensor{const_cast<std::uint16_t*>(latent_frame), 1, h, w, z},
                  p[0], error) ||
      !CausalConv(conv_in, x, p[1], error))
    return false;
  x = Tensor{p[1], 1, h, w, top};
  stage = "mid";
  if (!RunResnet(mid0, x, p[0], p[2], p[3], error))
    return false;
  x.data = p[0];
  if (!RunAttention(x, p[1], p[2], p[3], error))
    return false;
  x.data = p[1];
  if (!RunResnet(mid1, x, p[0], p[2], p[3], error))
    return false;
  x.data = p[0];
  // Buffers: input I = p[0]; A, B, S1, S2 = the others.
  int in_index = 0;
  for (int b = 0; b < 4; ++b) {
    UpBlock& block = up[b];
    stage = "up" + std::to_string(b);
    std::array<int, 4> other{};
    for (int i = 0, n = 0; i < 5; ++i)
      if (i != in_index)
        other[n++] = i;
    std::uint16_t* a = p[other[0]];
    std::uint16_t* bb = p[other[1]];
    std::uint16_t* s1 = p[other[2]];
    std::uint16_t* s2 = p[other[3]];
    const Tensor block_in = x;
    Tensor y = x;
    std::uint16_t* targets[3] = {a, bb, a};
    for (std::size_t r = 0; r < block.resnets.size(); ++r) {
      if (!RunResnet(block.resnets[r], y, targets[r], s1, s2, error))
        return false;
      y.data = targets[r];
      y.channels = block.out_channels;
    }
    if (block.mode == 0) {
      x = y;
      in_index = other[0];
      continue;
    }
    // Upsampler: (time conv ->) nearest 2x -> 3x3 conv into B.
    Im2colArgs args{};
    args.current = y.data;
    args.frames = y.frames;
    args.channels = args.stride = y.channels;
    args.source_height = y.height;
    args.source_width = y.width;
    if (block.mode == 3 && !first) {
      if (!CausalConv(block.time_conv, y, s1, error))
        return false;
      args.current = s1;
      args.stride = 2 * y.channels;
      args.split = 1;
      args.frames = 2 * y.frames;
    }
    args.height = 2 * y.height;
    args.width = 2 * y.width;
    args.upsample = 1;
    args.kt = 1;
    args.ks = 3;
    if (!RunConv(block.resample, args, bb, error))
      return false;
    Tensor up_out{bb, args.frames, args.height, args.width,
                  block.resample.cout};
    if (!v21) {
      // Wan 2.2 residual up block: DupUp3D shortcut.
      const int ft = block.mode == 3 ? 2 : 1;
      const int skip = first ? ft - 1 : 0;
      DupUpAddKernel<<<Blocks(up_out.count()), kThreads, 0, stream>>>(
          bb, block_in.data, up_out.frames, block_in.height, block_in.width,
          block.out_channels, block_in.channels, ft, skip);
      if (!Check(hipGetLastError(), "shortcut", error))
        return false;
    }
    x = up_out;
    in_index = other[1];
  }
  // Head: norm_out + SiLU -> conv_out -> unpatchify, clamp.
  stage = "head";
  std::array<int, 4> other{};
  for (int i = 0, n = 0; i < 5; ++i)
    if (i != in_index)
      other[n++] = i;
  Tensor a = x;
  a.data = p[other[0]];
  Norm(x, norm_out, true, a.data, &norm_out_beta);
  if (!CausalConv(conv_out, a, p[other[1]], error))
    return false;
  const std::size_t count = static_cast<std::size_t>(x.frames) *
                            (v21 ? 1 : 4) * x.height * x.width * 3;
  if (v21)
    OutputDirectKernel<<<Blocks(count), kThreads, 0, stream>>>(
        p[other[1]], count, rgb_device.f32());
  else
    OutputKernel<<<Blocks(count), kThreads, 0, stream>>>(
        p[other[1]], x.frames, x.height, x.width, rgb_device.f32());
  *out_frames = x.frames;
  return Check(hipGetLastError(), "output", error) &&
         Check(hipMemcpyAsync(rgb, rgb_device.f32(), count * 4,
                              hipMemcpyDeviceToHost, stream),
               "output download", error) &&
         Check(hipStreamSynchronize(stream), "decode", error);
}

VaeDecoder::VaeDecoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VaeDecoder::~VaeDecoder() = default;

int VaeDecoder::latent_channels() const {
  return impl_->z;
}
int VaeDecoder::spatial_ratio() const {
  return impl_->spatial;
}

std::size_t VaeDecoder::weight_bytes() const {
  return impl_->weight_bytes;
}
std::size_t VaeDecoder::activation_bytes() const {
  return impl_->activation_bytes;
}
std::size_t VaeDecoder::ArenaBytes(int height, int width) const {
  ArenaCursor cursor(nullptr, true);
  (void)impl_->Layout(height, width, cursor, nullptr);
  return cursor.used();
}
void VaeDecoder::UseArena(const DeviceArena* arena) {
  impl_->ReleaseActivations();
  impl_->arena = arena;
}
void VaeDecoder::ReleaseActivations() {
  impl_->ReleaseActivations();
}

std::unique_ptr<VaeDecoder> VaeDecoder::Load(const std::filesystem::path& dir,
                                             std::string* error) {
  auto impl = std::make_unique<Impl>();
  Impl& m = *impl;
  if (!m.Open(dir, error))
    return nullptr;
  const std::string d = "decoder.";
  m.top = m.v21 ? 384 : kTop;
  if (!m.LoadConv("post_quant_conv", 1, 1, 0, &m.post_quant, error) ||
      !m.LoadConv(d + "conv_in", 3, 3, 0, &m.conv_in, error) ||
      !m.LoadResnet(d + "mid_block.resnets.0", m.top, m.top, &m.mid0, error) ||
      !m.LoadResnet(d + "mid_block.resnets.1", m.top, m.top, &m.mid1, error) ||
      !m.LoadAttention(d + "mid_block.attentions.0", m.top, error) ||
      !m.LoadGamma(d + "norm_out.gamma", m.v21 ? 96 : 256, &m.norm_out,
                   error) ||
      !m.LoadConv(d + "conv_out", 3, 3, kOutPadded, &m.conv_out, error))
    return nullptr;
  // Wan 2.2: dims [1024, 1024, 1024, 512, 256]; Wan 2.1: [384, 384, 384,
  // 192, 96], where every upsampler halves the channels, so blocks 1..3 start
  // at half their nominal width. Temporal upsampling in blocks 0, 1.
  constexpr int kDims22[5] = {1024, 1024, 1024, 512, 256};
  constexpr int kDims21[5] = {384, 384, 384, 192, 96};
  const int* dims = m.v21 ? kDims21 : kDims22;
  for (int b = 0; b < 4; ++b) {
    UpBlock& block = m.up[b];
    block.in_channels = m.v21 && b > 0 ? dims[b] / 2 : dims[b];
    block.out_channels = dims[b + 1];
    block.mode = b < 2 ? 3 : (b == 2 ? 2 : 0);
    const std::string prefix = d + "up_blocks." + std::to_string(b);
    const std::string upsampler =
        prefix + (m.v21 ? ".upsamplers.0" : ".upsampler");
    block.resnets.resize(3);
    for (int r = 0; r < 3; ++r)
      if (!m.LoadResnet(prefix + ".resnets." + std::to_string(r),
                        r == 0 ? block.in_channels : block.out_channels,
                        block.out_channels, &block.resnets[r], error))
        return nullptr;
    if (block.mode == 3 && !m.LoadConv(upsampler + ".time_conv", 3, 1, 0,
                                       &block.time_conv, error))
      return nullptr;
    if (block.mode != 0 && !m.LoadConv(upsampler + ".resample.1", 1, 3, 0,
                                       &block.resample, error))
      return nullptr;
  }
  if (m.conv_in.cin != m.z || m.conv_in.cout != m.top) {
    SetError(error, "unexpected Wan VAE decoder shapes");
    return nullptr;
  }
  m.Close();
  return std::unique_ptr<VaeDecoder>(new VaeDecoder(std::move(impl)));
}

// LightVAE Wan 2.1 decoder (lightvae.hpp): native Wan module names
// (conv2 = post_quant_conv, decoder.middle.{0,1,2}, decoder.upsamples.N,
// decoder.head.{0,2}), pruned residual blocks, TLR convolutions, norms with
// bias and the latent statistics in the file.
std::unique_ptr<VaeDecoder> VaeDecoder::LoadLight(
    const std::filesystem::path& file, std::string* error) {
  LightVaeArchitecture architecture;
  if (!ReadLightVaeArchitecture(file, &architecture, error) ||
      !CheckWan21LightVae(architecture, error))
    return nullptr;
  auto impl = std::make_unique<Impl>();
  Impl& m = *impl;
  m.v21 = true;
  m.light = true;
  m.z = 16;
  m.spatial = 8;
  m.top = 384;
  if (!m.OpenFile(file, error))
    return nullptr;
  std::vector<std::size_t> shape;
  if (!m.ReadTensor("latents_mean", &m.mean, &shape, error) ||
      !m.ReadTensor("latents_std", &m.std_dev, &shape, error))
    return nullptr;
  if (m.mean.size() != 16 || m.std_dev.size() != 16) {
    SetError(error, "LightVAE latent statistics must have 16 channels");
    return nullptr;
  }
  const bool folded = architecture.folded;
  const auto record = [&](const std::string& path) -> const LightVaeConv& {
    return *architecture.Find(path);  // CheckWan21LightVae: all present
  };
  const std::string d = "decoder.";
  if (!m.LoadConv("conv2", 1, 1, 0, &m.post_quant, error) ||
      !m.LoadTlr(d + "conv1", record("conv1"), folded, 0, &m.conv_in,
                 error) ||
      !m.LoadLightResnet(0, architecture, &m.mid0, error) ||
      !m.LoadGamma(d + "middle.1.norm.gamma", m.top, &m.attn_gamma, error) ||
      !m.LoadOptionalGamma(d + "middle.1.norm.bias", m.top, &m.attn_beta,
                           error) ||
      !m.LoadConv(d + "middle.1.to_qkv", 1, 1, 0, &m.attn_qkv, error) ||
      !m.LoadConv(d + "middle.1.proj", 1, 1, 0, &m.attn_proj, error) ||
      !m.LoadLightResnet(1, architecture, &m.mid1, error) ||
      !m.LoadGamma(d + "head.0.gamma", 96, &m.norm_out, error) ||
      !m.LoadOptionalGamma(d + "head.0.bias", 96, &m.norm_out_beta, error) ||
      !m.LoadTlr(d + "head.2", record("head.2"), folded, kOutPadded,
                 &m.conv_out, error))
    return nullptr;
  constexpr int kDims21[5] = {384, 384, 384, 192, 96};
  for (int b = 0; b < 4; ++b) {
    UpBlock& block = m.up[b];
    block.in_channels = b > 0 ? kDims21[b] / 2 : kDims21[b];
    block.out_channels = kDims21[b + 1];
    block.mode = b < 2 ? 3 : (b == 2 ? 2 : 0);
    block.resnets.resize(3);
    for (int r = 0; r < 3; ++r)
      if (!m.LoadLightResnet(2 + 3 * b + r, architecture, &block.resnets[r],
                             error))
        return nullptr;
    const std::string upsampler =
        "upsamples." + std::to_string(4 * b + 3);
    if (block.mode == 3 &&
        !m.LoadTlr(d + upsampler + ".time_conv",
                   record(upsampler + ".time_conv"), folded, 0,
                   &block.time_conv, error))
      return nullptr;
    if (block.mode != 0 && !m.LoadConv(d + upsampler + ".resample.1", 1, 3, 0,
                                       &block.resample, error))
      return nullptr;
  }
  if (m.conv_in.cin != m.z || m.conv_in.cout != m.top ||
      m.conv_out.cout != 3 || m.post_quant.cin != m.z) {
    SetError(error, "unexpected LightVAE decoder shapes");
    return nullptr;
  }
  m.Close();
  return std::unique_ptr<VaeDecoder>(new VaeDecoder(std::move(impl)));
}

bool VaeDecoder::light() const {
  return impl_->light;
}

std::unique_ptr<VaeDecoder> LoadWanVaeDecoder(const std::filesystem::path& dir,
                                              std::string* error) {
  const std::filesystem::path light = LightVaeDecoderFile();
  if (!light.empty()) {
    // Only for the Wan 2.1 VAE (z_dim 16); other VAEs keep their decoder.
    std::ifstream config_file(dir / "config.json", std::ios::binary);
    std::stringstream text;
    text << config_file.rdbuf();
    try {
      if (json::parse(text.str()).member_double("z_dim") == 16)
        return VaeDecoder::LoadLight(light, error);
    } catch (const std::exception&) {
      // Load reports the unreadable config.
    }
  }
  return VaeDecoder::Load(dir, error);
}

bool VaeDecoder::Decode(std::span<const float> latent, int frames, int height,
                        int width, bool want_float, bool want_rgb8,
                        DecodedVideo* video,
                        const std::function<void(int, int)>& progress,
                        const std::function<bool()>& keep_going,
                        std::string* error) {
  Impl& m = *impl_;
  const std::size_t plane = static_cast<std::size_t>(height) * width;
  if (frames < 1 || height < 1 || width < 1 ||
      latent.size() != plane * frames * m.z) {
    SetError(error, "Wan VAE: latent size does not match its shape");
    return false;
  }
  if (!m.Prepare(height, width, error))
    return false;
  const int out_height = height * m.spatial;
  const int out_width = width * m.spatial;
  const int total = 1 + (frames - 1) * kTemporalRatio;
  const std::size_t frame_values =
      static_cast<std::size_t>(out_height) * out_width * 3;
  video->frames = total;
  video->height = out_height;
  video->width = out_width;
  video->rgb.clear();
  video->rgb8.clear();
  if (want_float)
    video->rgb.resize(frame_values * total);
  if (want_rgb8)
    video->rgb8.resize(frame_values * total);
  std::vector<float> chunk(frame_values * kTemporalRatio);
  std::vector<std::uint16_t> host(plane * m.z);
  const auto decode_start = std::chrono::steady_clock::now();
  int written = 0;
  for (int f = 0; f < frames; ++f) {
    if (keep_going && !keep_going()) {
      SetError(error, "cancelled");
      return false;
    }
    // De-normalize (latents * std + mean) into channels-last BF16.
    for (int c = 0; c < m.z; ++c) {
      const float* source =
          latent.data() + (static_cast<std::size_t>(c) * frames + f) * plane;
      for (std::size_t i = 0; i < plane; ++i)
        host[i * m.z + c] = HostBf16(source[i] * m.std_dev[c] + m.mean[c]);
    }
    if (!Check(hipMemcpyAsync(m.latent_device.get(), host.data(),
                              host.size() * 2, hipMemcpyHostToDevice, m.stream),
               "latent upload", error))
      return false;
    int produced = 0;
    if (!m.DecodeFrame(f, f == 0, m.latent_device.get(), chunk.data(),
                       &produced, error))
      return false;
    const std::size_t values = frame_values * produced;
    if (want_float)
      std::copy_n(chunk.data(), values,
                  video->rgb.data() + frame_values * written);
    if (want_rgb8) {
      std::uint8_t* out = video->rgb8.data() + frame_values * written;
      for (std::size_t i = 0; i < values; ++i) {
        const float unit = std::clamp(chunk[i] * 0.5F + 0.5F, 0.0F, 1.0F);
        out[i] = static_cast<std::uint8_t>(unit * 255.0F);
      }
    }
    written += produced;
    if (progress)
      progress(f + 1, frames);
  }
  m.PrintProfile(std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - decode_start)
                     .count());
  return true;
}

// Geometry of the patchified image (height x width = H/2 x W/2).
bool VaeEncoder::Impl::Layout(int height, int width, ArenaCursor& cursor,
                              std::string* error) {
  const std::size_t hw = static_cast<std::size_t>(height) * width;
  // Largest activation: block 0 at full resolution with 160 channels.
  const std::size_t largest = hw * 160;
  if (!cursor.measure())
    activation_bytes = 0;
  for (auto& buffer : pool)
    if (!TakeActivation(buffer, largest * 2, cursor, error))
      return false;
  const std::size_t widest = static_cast<std::size_t>(9) * 640 * 2;
  return TakeActivation(columns,
                        std::max(kColumnBytes, LinearGemm::kRowChunk * widest),
                        cursor, error) &&
         PrepareAttention(hw / 64, 640, cursor, error);
}

bool VaeEncoder::Impl::Prepare(int height, int width, std::string* error) {
  if (height == prepared_height && width == prepared_width)
    return true;
  prepared_height = prepared_width = 0;
  ArenaCursor cursor(arena, false);
  if (!Layout(height, width, cursor, error))
    return false;
  prepared_height = height;
  prepared_width = width;
  return true;
}

void VaeEncoder::Impl::ReleaseActivations() {
  for (auto& buffer : pool)
    buffer.Release();
  for (DeviceBuffer* b : {&columns, &qkv32, &scores, &attn32})
    b->Release();
  const auto resnet = [](Resnet& r) {
    r.conv1.history.Release();
    r.conv2.history.Release();
  };
  conv_in.history.Release();
  for (auto& block : blocks) {
    for (auto& r : block.resnets)
      resnet(r);
    block.time_conv.history.Release();
  }
  resnet(mid0);
  resnet(mid1);
  conv_out.history.Release();
  prepared_height = prepared_width = 0;
  video_height = video_width = 0;
  activation_bytes = 0;
}

VaeEncoder::VaeEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VaeEncoder::~VaeEncoder() = default;

std::size_t VaeEncoder::weight_bytes() const {
  return impl_->weight_bytes;
}
std::size_t VaeEncoder::activation_bytes() const {
  return impl_->activation_bytes;
}
std::size_t VaeEncoder::ArenaBytes(int height, int width) const {
  Impl& m = *impl_;
  ArenaCursor cursor(nullptr, true);
  if (m.v21 || m.video22) {
    // EncodeFrames' geometry (Wan 2.2 patchifies 2x2 before conv_in).
    const int patch = m.v21 ? 1 : 2;
    (void)m.VideoLayout(height / patch, width / patch, cursor, nullptr);
  } else {
    (void)m.Layout(height / 2, width / 2, cursor, nullptr);
  }
  return cursor.used();
}
void VaeEncoder::UseArena(const DeviceArena* arena) {
  impl_->ReleaseActivations();
  impl_->arena = arena;
}
void VaeEncoder::ReleaseActivations() {
  impl_->ReleaseActivations();
}

std::unique_ptr<VaeEncoder> VaeEncoder::Load(const std::filesystem::path& dir,
                                             std::string* error) {
  auto impl = std::make_unique<Impl>();
  Impl& m = *impl;
  if (!m.Open(dir, error))
    return nullptr;
  // One frame: every causal 3x3x3 kernel sees two zero frames and the image,
  // so only its last temporal tap contributes.
  if (m.v21 ? !m.LoadV21(error) : !m.LoadV22(2, error))
    return nullptr;
  m.Close();
  return std::unique_ptr<VaeEncoder>(new VaeEncoder(std::move(impl)));
}

std::unique_ptr<VaeEncoder> VaeEncoder::LoadForVideo(
    const std::filesystem::path& dir, std::string* error) {
  auto impl = std::make_unique<Impl>();
  Impl& m = *impl;
  if (!m.Open(dir, error))
    return nullptr;
  if (m.v21 ? !m.LoadV21(error) : !m.LoadV22(-1, error))
    return nullptr;
  m.video22 = !m.v21;
  m.Close();
  return std::unique_ptr<VaeEncoder>(new VaeEncoder(std::move(impl)));
}

bool VaeEncoder::Impl::LoadV22(int only_tap, std::string* error) {
  Impl& m = *this;
  const std::string e = "encoder.";
  // dims [160, 160, 320, 640, 640]; temporal factors of the AvgDown3D
  // shortcuts 1, 2, 2 (temperal_downsample [false, true, true]).
  constexpr int kDims[5] = {160, 160, 320, 640, 640};
  if (!m.LoadConv(e + "conv_in", 3, 3, 0, &m.conv_in, error, only_tap, 16))
    return false;
  for (int b = 0; b < 4; ++b) {
    DownBlock& block = m.blocks[b];
    block.in_channels = kDims[b];
    block.out_channels = kDims[b + 1];
    block.down = b < 3;
    block.ft = b == 1 || b == 2 ? 2 : 1;
    // Videos: downsample3d also runs the stride-2 time convolution.
    block.temporal = only_tap < 0 && block.ft == 2;
    const std::string prefix = e + "down_blocks." + std::to_string(b);
    block.resnets.resize(2);
    for (int r = 0; r < 2; ++r)
      if (!m.LoadResnet(prefix + ".resnets." + std::to_string(r),
                        r == 0 ? block.in_channels : block.out_channels,
                        block.out_channels, &block.resnets[r], error,
                        only_tap))
        return false;
    if (block.down && !m.LoadConv(prefix + ".downsampler.resample.1", 1, 3, 0,
                                  &block.resample, error))
      return false;
    if (block.temporal && !m.LoadConv(prefix + ".downsampler.time_conv", 3, 1,
                                      0, &block.time_conv, error))
      return false;
  }
  if (!m.LoadResnet(e + "mid_block.resnets.0", 640, 640, &m.mid0, error,
                    only_tap) ||
      !m.LoadResnet(e + "mid_block.resnets.1", 640, 640, &m.mid1, error,
                    only_tap) ||
      !m.LoadAttention(e + "mid_block.attentions.0", 640, error) ||
      !m.LoadGamma(e + "norm_out.gamma", 640, &m.norm_out, error) ||
      !m.LoadConv(e + "conv_out", 3, 3, 0, &m.conv_out, error, only_tap) ||
      !m.LoadConv("quant_conv", 1, 1, 0, &m.quant, error))
    return false;
  if (m.conv_in.cout != 160 || m.conv_out.cout != 2 * kZ ||
      m.quant.cin != 2 * kZ || m.quant.cout != 2 * kZ) {
    SetError(error, "unexpected Wan VAE encoder shapes");
    return false;
  }
  return true;
}

bool VaeEncoder::Encode(std::span<const float> rgb, int height, int width,
                        bool normalize, std::vector<float>* latent,
                        std::string* error) {
  Impl& m = *impl_;
  if (m.v21 || m.video22)
    return EncodeVideo(rgb, 1, height, width, normalize, latent, error);
  if (height < 16 || width < 16 || height % 16 != 0 || width % 16 != 0 ||
      rgb.size() != static_cast<std::size_t>(height) * width * 3) {
    SetError(error, "Wan VAE encoder: image must be WxHx3 with W, H % 16 == 0");
    return false;
  }
  const int h = height / 2, w = width / 2;
  if (!m.Prepare(h, w, error))
    return false;
  std::array<std::uint16_t*, 6> p{};
  for (int i = 0; i < 6; ++i)
    p[i] = m.pool[i].get();
  // patchify: channel c * 4 + px * 2 + py holds pixel (2y + py, 2x + px);
  // channels 12..15 pad conv_in's input to a multiple of 8.
  constexpr int kIn = 16;
  std::vector<std::uint16_t> host(static_cast<std::size_t>(h) * w * kIn, 0);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int py = 0; py < 2; ++py)
        for (int px = 0; px < 2; ++px)
          for (int c = 0; c < 3; ++c)
            host[(static_cast<std::size_t>(y) * w + x) * kIn + c * 4 + px * 2 +
                 py] =
                HostBf16(rgb[((static_cast<std::size_t>(2 * y + py)) * width +
                              2 * x + px) *
                                 3 +
                             c]);
  if (!Check(hipMemcpyAsync(p[0], host.data(), host.size() * 2,
                            hipMemcpyHostToDevice, m.stream),
             "image upload", error) ||
      !m.CausalConv(m.conv_in, Tensor{p[0], 1, h, w, kIn}, p[1], error))
    return false;
  Tensor x{p[1], 1, h, w, 160};
  int current = 1;
  const auto others = [&](int skip) {
    std::array<int, 5> list{};
    for (int i = 0, n = 0; i < 6; ++i)
      if (i != skip)
        list[n++] = i;
    return list;
  };
  for (DownBlock& block : m.blocks) {
    const auto o = others(current);
    std::uint16_t *a = p[o[0]], *b = p[o[1]], *s1 = p[o[2]], *s2 = p[o[3]];
    if (!m.RunResnet(block.resnets[0], x, a, s1, s2, error))
      return false;
    Tensor y{a, 1, x.height, x.width, block.out_channels};
    if (!m.RunResnet(block.resnets[1], y, b, s1, s2, error))
      return false;
    y.data = b;
    if (!block.down) {
      AddKernel<<<Blocks(y.count()), kThreads, 0, m.stream>>>(b, x.data,
                                                              y.count());
      x = y;
      current = o[1];
      continue;
    }
    Im2colArgs args{};
    args.current = b;
    args.frames = 1;
    args.height = y.height / 2;
    args.width = y.width / 2;
    args.channels = args.stride = y.channels;
    args.source_height = y.height;
    args.source_width = y.width;
    args.down = 1;
    args.kt = 1;
    args.ks = 3;
    std::uint16_t* c = p[o[4]];
    if (!m.RunConv(block.resample, args, c, error))
      return false;
    Tensor z{c, 1, args.height, args.width, block.out_channels};
    AvgDownAddKernel<<<Blocks(z.count()), kThreads, 0, m.stream>>>(
        c, x.data, x.height, x.width, block.out_channels, x.channels, block.ft);
    if (!Check(hipGetLastError(), "shortcut", error))
      return false;
    x = z;
    current = o[4];
  }
  // Mid block, head, quant_conv.
  {
    const auto o = others(current);
    std::uint16_t *a = p[o[0]], *b = p[o[1]], *s1 = p[o[2]], *s2 = p[o[3]];
    if (!m.RunResnet(m.mid0, x, a, s1, s2, error))
      return false;
    Tensor y = x;
    y.data = a;
    if (!m.RunAttention(y, b, s1, s2, error))
      return false;
    y.data = b;
    if (!m.RunResnet(m.mid1, y, a, s1, s2, error))
      return false;
    y.data = a;
    m.Norm(y, m.norm_out, true, s1);
    y.data = s1;
    if (!m.CausalConv(m.conv_out, y, s2, error))
      return false;
    y.data = s2;
    y.channels = 2 * kZ;
    if (!m.CausalConv(m.quant, y, b, error))
      return false;
    x = y;
    x.data = b;
  }
  const std::size_t plane = static_cast<std::size_t>(x.height) * x.width;
  std::vector<std::uint16_t> moments(plane * 2 * kZ);
  if (!Check(hipMemcpyAsync(moments.data(), x.data, moments.size() * 2,
                            hipMemcpyDeviceToHost, m.stream),
             "latent download", error) ||
      !Check(hipStreamSynchronize(m.stream), "encode", error))
    return false;
  // Posterior mean (the first 48 channels), channel-first.
  latent->resize(plane * kZ);
  for (int c = 0; c < kZ; ++c)
    for (std::size_t i = 0; i < plane; ++i) {
      const std::uint32_t bits =
          static_cast<std::uint32_t>(moments[i * 2 * kZ + c]) << 16U;
      float value;
      std::memcpy(&value, &bits, 4);
      if (normalize)
        value = (value - m.mean[c]) * (1.0F / m.std_dev[c]);
      (*latent)[c * plane + i] = value;
    }
  return true;
}

int VaeEncoder::latent_channels() const {
  return impl_->z;
}

// Wan 2.1 encoder for videos: diffusers' WanEncoder3d with is_residual
// false, whose down_blocks are one flat list (two resnets, then a resample
// per level), with full 3x3x3 kernels and causal caches.
bool VaeEncoder::Impl::LoadV21(std::string* error) {
  Impl& m = *this;
  const std::string e = "encoder.";
  constexpr int kDims[5] = {96, 96, 192, 384, 384};
  // RGB padded to 8 input channels.
  if (!m.LoadConv(e + "conv_in", 3, 3, 0, &m.conv_in, error, -1, 8))
    return false;
  int index = 0;
  for (int b = 0; b < 4; ++b) {
    DownBlock& block = m.blocks[b];
    block.in_channels = kDims[b];
    block.out_channels = kDims[b + 1];
    block.down = b < 3;
    block.temporal = b == 1 || b == 2;
    block.resnets.resize(2);
    for (int r = 0; r < 2; ++r, ++index)
      if (!m.LoadResnet(e + "down_blocks." + std::to_string(index),
                        r == 0 ? block.in_channels : block.out_channels,
                        block.out_channels, &block.resnets[r], error))
        return false;
    if (!block.down)
      continue;
    const std::string prefix = e + "down_blocks." + std::to_string(index++);
    if (!m.LoadConv(prefix + ".resample.1", 1, 3, 0, &block.resample, error) ||
        (block.temporal &&
         !m.LoadConv(prefix + ".time_conv", 3, 1, 0, &block.time_conv, error)))
      return false;
  }
  if (!m.LoadResnet(e + "mid_block.resnets.0", 384, 384, &m.mid0, error) ||
      !m.LoadResnet(e + "mid_block.resnets.1", 384, 384, &m.mid1, error) ||
      !m.LoadAttention(e + "mid_block.attentions.0", 384, error) ||
      !m.LoadGamma(e + "norm_out.gamma", 384, &m.norm_out, error) ||
      !m.LoadConv(e + "conv_out", 3, 3, 0, &m.conv_out, error) ||
      !m.LoadConv("quant_conv", 1, 1, 0, &m.quant, error))
    return false;
  if (m.conv_in.cout != 96 || m.conv_out.cout != 2 * m.z ||
      m.quant.cin != 2 * m.z || m.quant.cout != 2 * m.z) {
    SetError(error, "unexpected Wan 2.1 VAE encoder shapes");
    return false;
  }
  return true;
}

// Buffers and causal caches for chunks of up to four frames of
// height x width pixels at conv_in (Wan 2.2: the patchified image).
bool VaeEncoder::Impl::PrepareVideo(int height, int width,
                                    std::string* error) {
  if (height == video_height && width == video_width)
    return true;
  video_height = video_width = 0;
  prepared_height = prepared_width = 0;
  ArenaCursor cursor(arena, false);
  if (!VideoLayout(height, width, cursor, error))
    return false;
  video_height = height;
  video_width = width;
  return true;
}

bool VaeEncoder::Impl::VideoLayout(int height, int width, ArenaCursor& cursor,
                                   std::string* error) {
  const bool measure = cursor.measure();
  const std::size_t hw = static_cast<std::size_t>(height) * width;
  const int base = v21 ? 96 : 160, top = v21 ? 384 : 640;
  // Largest activation: four frames at full resolution with base channels.
  const std::size_t largest = 4 * hw * base;
  if (!measure)
    activation_bytes = 0;
  for (auto& buffer : pool)
    if (!TakeActivation(buffer, largest * 2, cursor, error))
      return false;
  const std::size_t widest = static_cast<std::size_t>(27) * top * 2;
  if (!TakeActivation(columns,
                      std::max(kColumnBytes, LinearGemm::kRowChunk * widest),
                      cursor, error) ||
      !PrepareAttention(hw / 64, top, cursor, error))
    return false;
  // A cache of two input frames for every causal convolution at its
  // resolution (`shift` halvings of the image size).
  const auto history = [&](Conv& conv, int shift) {
    if (conv.kt != 3)
      return true;
    const int h = height >> shift, w = width >> shift;
    if (!measure) {
      conv.history_height = h;
      conv.history_width = w;
    }
    const std::size_t bytes =
        std::size_t{2} * static_cast<std::size_t>(h) * w * conv.cin * 2;
    return TakeActivation(conv.history, bytes, cursor, error);
  };
  const auto resnet_history = [&](Resnet& resnet, int shift) {
    return history(resnet.conv1, shift) && history(resnet.conv2, shift);
  };
  if (!history(conv_in, 0))
    return false;
  for (int b = 0; b < 4; ++b) {
    for (auto& resnet : blocks[b].resnets)
      if (!resnet_history(resnet, b))
        return false;
    if (blocks[b].temporal && !history(blocks[b].time_conv, b + 1))
      return false;
  }
  return resnet_history(mid0, 3) && resnet_history(mid1, 3) &&
         history(conv_out, 3);
}

bool VaeEncoder::EncodeVideo(std::span<const float> rgb, int frames, int height,
                             int width, bool normalize,
                             std::vector<float>* latent, std::string* error) {
  if (frames < 1 ||
      rgb.size() != static_cast<std::size_t>(frames) * height * width * 3) {
    SetError(error,
             "Wan VAE encoder: video must be Fx(H)x(W)x3 with F = 4k + 1, "
             "W, H % 16 == 0");
    return false;
  }
  const std::size_t frame_values = static_cast<std::size_t>(height) * width * 3;
  return EncodeFrames(
      [&](int f) { return rgb.data() + f * frame_values; }, frames, height,
      width, normalize, latent, error);
}

bool VaeEncoder::EncodeStartFrameVideo(std::span<const float> first,
                                       int frames, int height, int width,
                                       bool normalize,
                                       std::vector<float>* latent,
                                       std::string* error) {
  const std::size_t frame_values =
      static_cast<std::size_t>(std::max(height, 0)) * std::max(width, 0) * 3;
  if (first.size() != frame_values) {
    SetError(error, "Wan VAE encoder: start frame must be WxHx3");
    return false;
  }
  const std::vector<float> grey(frame_values, 0.0F);
  return EncodeFrames(
      [&](int f) { return f == 0 ? first.data() : grey.data(); }, frames,
      height, width, normalize, latent, error);
}

bool VaeEncoder::EncodeFrames(const std::function<const float*(int)>& frame_at,
                              int frames, int height, int width,
                              bool normalize, std::vector<float>* latent,
                              std::string* error) {
  Impl& m = *impl_;
  if (!m.v21 && !m.video22) {
    SetError(error, "Wan VAE: video encoding needs VaeEncoder::LoadForVideo");
    return false;
  }
  if (frames < 1 || (frames - 1) % 4 != 0 || height < 16 || width < 16 ||
      height % 16 != 0 || width % 16 != 0) {
    SetError(error,
             "Wan VAE encoder: video must be Fx(H)x(W)x3 with F = 4k + 1, "
             "W, H % 16 == 0");
    return false;
  }
  // Wan 2.2 patchifies 2x2 before conv_in (16 latent pixels per side).
  const int patch = m.v21 ? 1 : 2;
  const int conv_h = height / patch, conv_w = width / patch;
  if (!m.PrepareVideo(conv_h, conv_w, error))
    return false;
  // Zero caches: the causal padding of the first chunk.
  const auto clear = [&](Conv& conv) {
    return conv.kt != 3 || Check(hipMemsetAsync(conv.history.get(), 0,
                                                conv.history.bytes(), m.stream),
                                 "cache reset", error);
  };
  bool ok = clear(m.conv_in) && clear(m.mid0.conv1) && clear(m.mid0.conv2) &&
            clear(m.mid1.conv1) && clear(m.mid1.conv2) && clear(m.conv_out);
  for (auto& block : m.blocks) {
    for (auto& resnet : block.resnets)
      ok = ok && clear(resnet.conv1) && clear(resnet.conv2);
    if (block.temporal)
      ok = ok && clear(block.time_conv);
  }
  if (!ok)
    return false;
  std::array<std::uint16_t*, 6> p{};
  for (int i = 0; i < 6; ++i)
    p[i] = m.pool[i].get();
  const auto others = [&](int skip) {
    std::array<int, 5> list{};
    for (int i = 0, n = 0; i < 6; ++i)
      if (i != skip)
        list[n++] = i;
    return list;
  };
  // Wan 2.2: out += AvgDown3D(block input) (frames padded in front).
  const auto AddShortcut = [&](const DownBlock& block, const Tensor& in,
                               const Tensor& out) {
    AvgDownAddVideoKernel<<<Blocks(out.count()), kThreads, 0, m.stream>>>(
        out.data, in.data, out.frames, in.frames, in.height, in.width,
        block.out_channels, in.channels, block.ft);
    return Check(hipGetLastError(), "shortcut", error);
  };
  const int z = m.z;
  const int lh = conv_h / 8, lw = conv_w / 8;
  const int latent_frames = 1 + (frames - 1) / 4;
  const std::size_t latent_plane = static_cast<std::size_t>(lh) * lw;
  latent->assign(latent_plane * z * latent_frames, 0.0F);
  // conv_in input channels: RGB padded to 8 (Wan 2.1) or the 12 patchified
  // channels c * 4 + px * 2 + py padded to 16 (Wan 2.2).
  const int in_channels = m.v21 ? 8 : 16;
  const std::size_t image_plane = static_cast<std::size_t>(height) * width;
  const std::size_t conv_plane = static_cast<std::size_t>(conv_h) * conv_w;
  std::vector<std::uint16_t> host(4 * conv_plane * in_channels, 0);
  std::vector<std::uint16_t> moments(latent_plane * 2 * z);
  const int base = m.v21 ? 96 : 160;
  for (int chunk = 0; chunk < latent_frames; ++chunk) {
    const int first = chunk == 0 ? 0 : 1 + 4 * (chunk - 1);
    const int count = chunk == 0 ? 1 : 4;
    for (int f = 0; f < count; ++f) {
      const float* frame = frame_at(first + f);
      std::uint16_t* out = host.data() + f * conv_plane * in_channels;
      if (patch == 1) {
        for (std::size_t i = 0; i < image_plane; ++i)
          for (int c = 0; c < 3; ++c)
            out[i * in_channels + c] = HostBf16(frame[i * 3 + c]);
        continue;
      }
      for (int y = 0; y < conv_h; ++y)
        for (int x = 0; x < conv_w; ++x)
          for (int py = 0; py < 2; ++py)
            for (int px = 0; px < 2; ++px)
              for (int c = 0; c < 3; ++c)
                out[(static_cast<std::size_t>(y) * conv_w + x) * in_channels +
                    c * 4 + px * 2 + py] = HostBf16(
                    frame[((static_cast<std::size_t>(2 * y + py)) * width +
                           2 * x + px) *
                              3 +
                          c]);
    }
    if (!Check(hipMemcpyAsync(p[0], host.data(),
                              count * conv_plane * in_channels * 2,
                              hipMemcpyHostToDevice, m.stream),
               "video upload", error) ||
        !m.CausalConv(m.conv_in, Tensor{p[0], count, conv_h, conv_w, in_channels},
                      p[1], error))
      return false;
    Tensor x{p[1], count, conv_h, conv_w, base};
    int current = 1;
    for (DownBlock& block : m.blocks) {
      const auto o = others(current);
      std::uint16_t *a = p[o[0]], *b = p[o[1]], *s1 = p[o[2]], *s2 = p[o[3]];
      if (!m.RunResnet(block.resnets[0], x, a, s1, s2, error))
        return false;
      Tensor y{a, x.frames, x.height, x.width, block.out_channels};
      if (!m.RunResnet(block.resnets[1], y, b, s1, s2, error))
        return false;
      y.data = b;
      if (!block.down) {
        // Wan 2.2: residual down block, identity AvgDown3D shortcut.
        if (!m.v21) {
          AddKernel<<<Blocks(y.count()), kThreads, 0, m.stream>>>(
              b, x.data, y.count());
          if (!Check(hipGetLastError(), "shortcut", error))
            return false;
        }
        x = y;
        current = o[1];
        continue;
      }
      const Tensor block_input = x;  // Wan 2.2 AvgDown3D shortcut source
      // ZeroPad2d((0, 1, 0, 1)) + stride-2 3x3 convolution per frame.
      Im2colArgs args{};
      args.current = b;
      args.frames = y.frames;
      args.height = y.height / 2;
      args.width = y.width / 2;
      args.channels = args.stride = y.channels;
      args.source_height = y.height;
      args.source_width = y.width;
      args.down = 1;
      args.kt = 1;
      args.ks = 3;
      std::uint16_t* c = p[o[4]];
      if (!m.RunConv(block.resample, args, c, error))
        return false;
      Tensor down{c, y.frames, args.height, args.width, block.out_channels};
      x = down;
      current = o[4];
      if (!block.temporal) {
        if (!m.v21 && !AddShortcut(block, block_input, x))
          return false;
        continue;
      }
      // downsample3d: the first chunk only caches its frame; later chunks
      // run the stride-2 time convolution over "cached last frame ++ chunk".
      const std::size_t plane = static_cast<std::size_t>(down.height) *
                                down.width * down.channels * 2;
      auto* history = reinterpret_cast<std::byte*>(block.time_conv.history.get());
      const auto* last =
          reinterpret_cast<const std::byte*>(c) + (down.frames - 1) * plane;
      if (chunk > 0) {
        Im2colArgs t{};
        t.current = c;
        t.history = block.time_conv.history.get();
        t.frames = down.frames / 2;
        t.height = t.source_height = down.height;
        t.width = t.source_width = down.width;
        t.channels = t.stride = down.channels;
        t.kt = 3;
        t.ks = 1;
        t.tdown = 1;
        if (!m.RunConv(block.time_conv, t, a, error))
          return false;
        x = Tensor{a, t.frames, down.height, down.width, down.channels};
        current = o[0];
      }
      if (!Check(hipMemcpyAsync(history + plane, last, plane,
                                hipMemcpyDeviceToDevice, m.stream),
                 "cache update", error))
        return false;
      if (!m.v21 && !AddShortcut(block, block_input, x))
        return false;
    }
    if (x.frames != 1) {
      SetError(error, "Wan VAE encoder: unexpected chunk length");
      return false;
    }
    // Mid block, head, quant_conv.
    const auto o = others(current);
    std::uint16_t *a = p[o[0]], *b = p[o[1]], *s1 = p[o[2]], *s2 = p[o[3]];
    if (!m.RunResnet(m.mid0, x, a, s1, s2, error))
      return false;
    Tensor y = x;
    y.data = a;
    if (!m.RunAttention(y, b, s1, s2, error))
      return false;
    y.data = b;
    if (!m.RunResnet(m.mid1, y, a, s1, s2, error))
      return false;
    y.data = a;
    m.Norm(y, m.norm_out, true, s1);
    y.data = s1;
    if (!m.CausalConv(m.conv_out, y, s2, error))
      return false;
    y.data = s2;
    y.channels = 2 * z;
    if (!m.CausalConv(m.quant, y, b, error) ||
        !Check(hipMemcpyAsync(moments.data(), b, moments.size() * 2,
                              hipMemcpyDeviceToHost, m.stream),
               "latent download", error) ||
        !Check(hipStreamSynchronize(m.stream), "encode", error))
      return false;
    // Posterior mean (the first z channels), channel-first [z, F, h, w].
    for (int ch = 0; ch < z; ++ch)
      for (std::size_t i = 0; i < latent_plane; ++i) {
        const std::uint32_t bits =
            static_cast<std::uint32_t>(moments[i * 2 * z + ch]) << 16U;
        float value;
        std::memcpy(&value, &bits, 4);
        if (normalize)
          value = (value - m.mean[ch]) * (1.0F / m.std_dev[ch]);
        (*latent)[(static_cast<std::size_t>(ch) * latent_frames + chunk) *
                      latent_plane +
                  i] = value;
      }
  }
  return true;
}

// ---------------------------------------------------------------------------
// TAEW2.2-Super decoder (TAEHV, github.com/madebyollin/taehv, MIT).
// decoder = Conv1x1(48, 512), 3 x SuperMemBlock(512), Conv3x3(512, 4 * 256)
// + ReLU + PixelShuffle(2), TGrow(256, 1), 3 x SuperMemBlock(256),
// Conv3x3(256, 4 * 128) + ReLU + PixelShuffle(2), TGrow(128, 2),
// 3 x SuperMemBlock(128), Conv3x3(128, 4 * 64) + ReLU + PixelShuffle(2),
// TGrow(64, 2), Conv3x3(64, 12), pixel_shuffle(2), clamp(0, 1).
// SuperMemBlock(n)(x, past) = x + Conv1x1(4n, n)(ReLU(Conv1x1(2n, 4n)(
// DepthwiseConv7x7(cat(x, past))))), past = the block's previous input
// (zeros for the first frame). Run frame by frame (StreamingTAEHV order).
namespace {

constexpr int kTaeTile = 16;  // output pixels per side of a depthwise tile

// Depthwise 7x7 convolution (zero padding 3, no bias) of cat(x, past)
// [H, W, 2C] -> out [H, W, 2C]; `weight` FP32 [2C, 49]; past may be null
// (zeros). Block: a 16x16 pixel tile x 8 channels.
__global__ void TaeDepthwiseKernel(const std::uint16_t* x,
                                   const std::uint16_t* past,
                                   const float* weight, int height, int width,
                                   int channels, std::uint16_t* out) {
  __shared__ float tile[(kTaeTile + 6) * (kTaeTile + 6)][8];
  __shared__ float taps[8][49];
  const int group = blockIdx.z;
  const int c0 = group * 8;
  const bool from_past = c0 >= channels;
  const std::uint16_t* source = from_past ? past : x;
  const int sc0 = from_past ? c0 - channels : c0;
  const int ty0 = blockIdx.y * kTaeTile, tx0 = blockIdx.x * kTaeTile;
  const int thread = threadIdx.y * kTaeTile + threadIdx.x;
  for (int i = thread; i < 8 * 49; i += kTaeTile * kTaeTile)
    taps[i / 49][i % 49] = weight[(c0 + i / 49) * 49 + i % 49];
  constexpr int kSide = kTaeTile + 6;
  for (int i = thread; i < kSide * kSide; i += kTaeTile * kTaeTile) {
    const int yy = ty0 + i / kSide - 3, xx = tx0 + i % kSide - 3;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (source != nullptr && yy >= 0 && yy < height && xx >= 0 && xx < width) {
      const uint4 raw = *reinterpret_cast<const uint4*>(
          source + (static_cast<std::size_t>(yy) * width + xx) * channels +
          sc0);
      const unsigned int w[4] = {raw.x, raw.y, raw.z, raw.w};
      for (int k = 0; k < 4; ++k) {
        v[2 * k] = __uint_as_float(w[k] << 16U);
        v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000U);
      }
    }
    for (int k = 0; k < 8; ++k)
      tile[i][k] = v[k];
  }
  __syncthreads();
  const int y = ty0 + threadIdx.y, xo = tx0 + threadIdx.x;
  if (y >= height || xo >= width)
    return;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int dy = 0; dy < 7; ++dy)
    for (int dx = 0; dx < 7; ++dx) {
      const float* t = tile[(threadIdx.y + dy) * kSide + threadIdx.x + dx];
      for (int k = 0; k < 8; ++k)
        acc[k] += t[k] * taps[k][dy * 7 + dx];
    }
  std::uint16_t* o =
      out + (static_cast<std::size_t>(y) * width + xo) * 2 * channels + c0;
  for (int k = 0; k < 8; ++k)
    o[k] = ToBf16(acc[k]);
}

__global__ void TaeReluKernel(std::uint16_t* x, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count && (x[i] & 0x8000U) != 0)
    x[i] = 0;
}

// PixelShuffle(2), channels-last: in [H, W, 4C] (channel c * 4 + i * 2 + j)
// -> out [2H, 2W, C] at (2y + i, 2x + j); `relu` applies ReLU first.
__global__ void TaePixelShuffleKernel(const std::uint16_t* in, int height,
                                      int width, int channels, bool relu,
                                      std::uint16_t* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh = 2 * height, ow = 2 * width;
  if (i >= static_cast<std::size_t>(oh) * ow * channels)
    return;
  const int c = static_cast<int>(i % channels);
  const std::size_t pixel = i / channels;
  const int ox = static_cast<int>(pixel % ow), oy = static_cast<int>(pixel / ow);
  std::uint16_t v =
      in[(static_cast<std::size_t>(oy >> 1) * width + (ox >> 1)) * 4 *
             channels +
         c * 4 + (oy & 1) * 2 + (ox & 1)];
  if (relu && (v & 0x8000U) != 0)
    v = 0;
  out[i] = v;
}

// Channel block k of in [P, C * stride] -> out [P, C] (TGrow frame k).
__global__ void TaeSliceKernel(const std::uint16_t* in, std::size_t pixels,
                               int channels, int stride, int k,
                               std::uint16_t* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= pixels * channels)
    return;
  out[i] = in[(i / channels) * channels * stride + k * channels + i % channels];
}

// Final conv rows [H, W, rows] (12 used) -> pixel_shuffle(2), clamp(0, 1):
// RGB [2H, 2W, 3], channel c * 4 + i * 2 + j at (2y + i, 2x + j).
__global__ void TaeOutputKernel(const std::uint16_t* x, int height, int width,
                                int rows, float* rgb) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh = 2 * height, ow = 2 * width;
  if (i >= static_cast<std::size_t>(oh) * ow * 3)
    return;
  const int c = static_cast<int>(i % 3);
  const std::size_t pixel = i / 3;
  const int ox = static_cast<int>(pixel % ow), oy = static_cast<int>(pixel / ow);
  const float v = FromBf16(
      x[(static_cast<std::size_t>(oy >> 1) * width + (ox >> 1)) * rows + c * 4 +
        (oy & 1) * 2 + (ox & 1)]);
  rgb[i] = fminf(fmaxf(v, 0.0F), 1.0F);
}

struct TaeMemBlock {
  DeviceBuffer depthwise;  // FP32 [2C, 49]
  Conv expand, reduce;     // 1x1 2C -> 4C (+ bias), 4C -> C
  DeviceBuffer past;       // BF16 [H, W, C], the previous input
  bool has_past{false};
};

}  // namespace

struct TaeDecoder::Impl : WanVaeCore {
  static constexpr int kWidths[4] = {512, 256, 128, 64};
  static constexpr int kGrow[3] = {1, 2, 2};
  Conv in;                                // 1x1 48 -> 512
  std::array<TaeMemBlock, 9> blocks;      // 3 per stage
  std::array<Conv, 3> up;                 // 3x3 C -> 4 * C'
  std::array<Conv, 3> grow;               // TGrow 1x1 C' -> C' * stride
  Conv out;                               // 3x3 64 -> 12 (rows 16)
  // Geometry-dependent buffers.
  int prepared_height{0}, prepared_width{0};
  std::array<DeviceBuffer, 4> scratch;    // largest stage activations
  std::array<DeviceBuffer, 3> hold;       // second TGrow frame per stage
  DeviceBuffer latent_device, rgb_device;
  std::vector<float> host_rgb;
  int skip{3};                            // leading frames still to drop

  bool LoadBlock(int index, int channels, std::string* error);
  bool Prepare(int height, int width, std::string* error);
  bool RunBlock(TaeMemBlock& block, std::uint16_t* x, int h, int w, int c,
                std::string* error);
  // Stage s (0..2) from x [h, w, C_s]; emits frames through `emit`.
  bool RunStage(int s, std::uint16_t* x, int h, int w,
                const std::function<bool(const float*)>& emit,
                std::string* error);
};

bool TaeDecoder::Impl::LoadBlock(int index, int channels, std::string* error) {
  TaeMemBlock& block = blocks[index];
  const int layer = index / 3 * 7 + 1 + index % 3;  // 1-3, 8-10, 15-17
  const std::string name = "decoder." + std::to_string(layer) + ".conv.";
  std::vector<float> depthwise;
  std::vector<std::size_t> shape;
  if (!ReadTensor(name + "0.weight", &depthwise, &shape, error))
    return false;
  if (shape.size() != 4 || static_cast<int>(shape[0]) != 2 * channels ||
      shape[1] != 1 || shape[2] != 7 || shape[3] != 7) {
    SetError(error, "unexpected TAEHV tensor " + name + "0.weight");
    return false;
  }
  weight_bytes += depthwise.size() * 4;
  if (!block.depthwise.Allocate(depthwise.size() * 4, error) ||
      !Check(hipMemcpy(block.depthwise.get(), depthwise.data(),
                       depthwise.size() * 4, hipMemcpyHostToDevice),
             "weight upload", error) ||
      !LoadConv(name + "1", 1, 1, 0, &block.expand, error) ||
      !LoadConv(name + "3", 1, 1, 0, &block.reduce, error))
    return false;
  if (block.expand.cin != 2 * channels || block.expand.cout != 4 * channels ||
      block.reduce.cin != 4 * channels || block.reduce.cout != channels) {
    SetError(error, "unexpected TAEHV block " + name);
    return false;
  }
  return true;
}

TaeDecoder::TaeDecoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
TaeDecoder::~TaeDecoder() = default;
std::size_t TaeDecoder::weight_bytes() const { return impl_->weight_bytes; }

std::unique_ptr<TaeDecoder> TaeDecoder::Load(const std::filesystem::path& file,
                                             std::string* error) {
  auto impl = std::make_unique<Impl>();
  Impl& m = *impl;
  if (!m.OpenFile(file, error) ||
      !m.LoadConv("decoder.0", 1, 1, 0, &m.in, error))
    return nullptr;
  if (m.in.cin != kZ || m.in.cout != Impl::kWidths[0]) {
    SetError(error, "TAEHV: not a TAEW2.2-Super decoder (48 latent channels)");
    return nullptr;
  }
  for (int s = 0; s < 3; ++s) {
    const int c = Impl::kWidths[s], next = Impl::kWidths[s + 1];
    for (int b = 0; b < 3; ++b)
      if (!m.LoadBlock(s * 3 + b, c, error))
        return nullptr;
    const std::string up = "decoder." + std::to_string(s * 7 + 4);
    const std::string grow = "decoder." + std::to_string(s * 7 + 7);
    if (!m.LoadConv(up, 1, 3, 0, &m.up[s], error) ||
        !m.LoadConv(grow + ".conv", 1, 1, 0, &m.grow[s], error))
      return nullptr;
    if (m.up[s].cout != 4 * next || m.grow[s].cin != next ||
        m.grow[s].cout != next * Impl::kGrow[s]) {
      SetError(error, "unexpected TAEHV upsampling layers");
      return nullptr;
    }
  }
  if (!m.LoadConv("decoder.22", 1, 3, kOutPadded, &m.out, error))
    return nullptr;
  if (m.out.cin != 64 || m.out.cout != 12) {
    SetError(error, "unexpected TAEHV output layer");
    return nullptr;
  }
  m.Close();
  return std::unique_ptr<TaeDecoder>(new TaeDecoder(std::move(impl)));
}

bool TaeDecoder::Impl::Prepare(int height, int width, std::string* error) {
  if (height == prepared_height && width == prepared_width)
    return true;
  prepared_height = prepared_width = 0;
  // Largest activation per stage s (h_s = height << s): the 4C expansion and
  // the 4C' up-convolution output, both h_s * w_s * 4 * C_s; the final
  // stage's 3x3 output rows at 8x: 64 * hw * 16.
  std::size_t largest = 0;
  for (int s = 0; s < 3; ++s) {
    const std::size_t hw = static_cast<std::size_t>(height << s) * (width << s);
    largest = std::max(largest, hw * 4 * kWidths[s]);
    largest = std::max(largest, hw * 2 * kWidths[s]);
  }
  const std::size_t hw8 = static_cast<std::size_t>(height * 8) * (width * 8);
  largest = std::max(largest, hw8 * kOutPadded);
  largest = std::max(largest, hw8 * kWidths[3] * 2);  // TGrow output
  for (auto& buffer : scratch)
    if (!buffer.Allocate(largest * 2, error))
      return false;
  for (int s = 0; s < 3; ++s) {
    const std::size_t big =
        static_cast<std::size_t>(height << (s + 1)) * (width << (s + 1));
    if (kGrow[s] > 1 && !hold[s].Allocate(big * kWidths[s + 1] * 2, error))
      return false;
  }
  for (int i = 0; i < 9; ++i) {
    const int s = i / 3;
    const std::size_t hw = static_cast<std::size_t>(height << s) * (width << s);
    if (!blocks[i].past.Allocate(hw * kWidths[s] * 2, error))
      return false;
  }
  if (!columns.Allocate(std::max(kColumnBytes, LinearGemm::kRowChunk *
                                                   std::size_t{9} * 512 * 2),
                        error) ||
      !latent_device.Allocate(static_cast<std::size_t>(height) * width * kZ * 2,
                              error) ||
      !rgb_device.Allocate(hw8 * 4 * 3 * 4, error))
    return false;
  host_rgb.resize(hw8 * 4 * 3);
  prepared_height = height;
  prepared_width = width;
  return true;
}

// x [h, w, c] (in scratch[0] or [1]) -> x + block(x, past), in place; the
// block's past becomes x.
bool TaeDecoder::Impl::RunBlock(TaeMemBlock& block, std::uint16_t* x, int h,
                                int w, int c, std::string* error) {
  const std::size_t pixels = static_cast<std::size_t>(h) * w;
  std::uint16_t* cat = scratch[2].get();
  std::uint16_t* wide = scratch[3].get();
  const dim3 grid((w + kTaeTile - 1) / kTaeTile, (h + kTaeTile - 1) / kTaeTile,
                  2 * c / 8);
  TaeDepthwiseKernel<<<grid, dim3(kTaeTile, kTaeTile), 0, stream>>>(
      x, block.has_past ? block.past.get() : nullptr, block.depthwise.f32(), h,
      w, c, cat);
  if (!Check(hipGetLastError(), "TAEHV depthwise", error) ||
      !gemm.Run(block.expand.weight.get(), block.expand.bias.get(), cat, wide,
                static_cast<int>(pixels), block.expand.rows, block.expand.cin,
                error))
    return false;
  TaeReluKernel<<<Blocks(pixels * 4 * c), kThreads, 0, stream>>>(
      wide, pixels * 4 * c);
  // The past for the next frame: this frame's input.
  if (!Check(hipMemcpyAsync(block.past.get(), x, pixels * c * 2,
                            hipMemcpyDeviceToDevice, stream),
             "TAEHV memory", error) ||
      !gemm.Run(block.reduce.weight.get(), nullptr, wide, cat,
                static_cast<int>(pixels), block.reduce.rows, block.reduce.cin,
                error))
    return false;
  block.has_past = true;
  AddKernel<<<Blocks(pixels * c), kThreads, 0, stream>>>(x, cat, pixels * c);
  return Check(hipGetLastError(), "TAEHV block", error);
}

bool TaeDecoder::Impl::RunStage(int s, std::uint16_t* x, int h, int w,
                                const std::function<bool(const float*)>& emit,
                                std::string* error) {
  const int c = kWidths[s], next = kWidths[s + 1];
  for (int b = 0; b < 3; ++b)
    if (!RunBlock(blocks[s * 3 + b], x, h, w, c, error))
      return false;
  // 3x3 up-convolution -> ReLU + PixelShuffle -> TGrow.
  std::uint16_t* wide = scratch[3].get();
  if (!CausalConv(up[s], Tensor{x, 1, h, w, c}, wide, error))
    return false;
  std::uint16_t* shuffled = scratch[2].get();
  const std::size_t big = static_cast<std::size_t>(4) * h * w;  // 2h x 2w
  TaePixelShuffleKernel<<<Blocks(big * next), kThreads, 0, stream>>>(
      wide, h, w, next, true, shuffled);
  if (!Check(hipGetLastError(), "TAEHV pixel shuffle", error) ||
      !gemm.Run(grow[s].weight.get(), nullptr, shuffled, wide,
                static_cast<int>(big), grow[s].rows, grow[s].cin, error))
    return false;
  // TGrow frames of the next stage, in order. Frame 0 goes straight into
  // the next stage's input buffer (stage inputs alternate scratch 0 / 1);
  // later frames wait in hold[s], since the recursion reuses scratch 2 / 3.
  const int stride = kGrow[s];
  const std::size_t slice = big * next;
  for (int k = 1; k < stride; ++k) {
    TaeSliceKernel<<<Blocks(slice), kThreads, 0, stream>>>(
        wide, big, next, stride, k, hold[s].get());
    if (!Check(hipGetLastError(), "TAEHV hold", error))
      return false;
  }
  for (int k = 0; k < stride; ++k) {
    std::uint16_t* frame = scratch[s % 2 == 0 ? 1 : 0].get();
    if (k == 0) {
      TaeSliceKernel<<<Blocks(slice), kThreads, 0, stream>>>(
          wide, big, next, stride, 0, frame);
      if (!Check(hipGetLastError(), "TAEHV slice", error))
        return false;
    } else if (!Check(hipMemcpyAsync(frame, hold[s].get(), slice * 2,
                                     hipMemcpyDeviceToDevice, stream),
                      "TAEHV hold", error)) {
      return false;
    }
    if (s + 1 < 3) {
      if (!RunStage(s + 1, frame, 2 * h, 2 * w, emit, error))
        return false;
      continue;
    }
    // Output: 3x3 64 -> 12, pixel_shuffle, clamp.
    std::uint16_t* rows = scratch[3].get();
    if (!CausalConv(out, Tensor{frame, 1, 2 * h, 2 * w, next}, rows, error))
      return false;
    if (skip > 0) {
      --skip;
      continue;
    }
    const std::size_t values = static_cast<std::size_t>(16) * h * w * 3;
    TaeOutputKernel<<<Blocks(values), kThreads, 0, stream>>>(
        rows, 2 * h, 2 * w, out.rows, rgb_device.f32());
    if (!Check(hipGetLastError(), "TAEHV output", error) ||
        !Check(hipMemcpyAsync(host_rgb.data(), rgb_device.f32(), values * 4,
                              hipMemcpyDeviceToHost, stream),
               "TAEHV download", error) ||
        !Check(hipStreamSynchronize(stream), "TAEHV decode", error) ||
        !emit(host_rgb.data()))
      return false;
  }
  return true;
}

bool TaeDecoder::Decode(std::span<const float> latent, int frames, int height,
                        int width, bool want_float, bool want_rgb8,
                        DecodedVideo* video,
                        const std::function<void(int, int)>& progress,
                        const std::function<bool()>& keep_going,
                        std::string* error) {
  Impl& m = *impl_;
  const std::size_t plane = static_cast<std::size_t>(height) * width;
  if (frames < 1 || height < 1 || width < 1 ||
      latent.size() != plane * frames * kZ) {
    SetError(error, "TAEHV: latent size does not match its shape");
    return false;
  }
  if (!m.Prepare(height, width, error))
    return false;
  for (auto& block : m.blocks)
    block.has_past = false;
  m.skip = 3;
  const int out_height = height * 16, out_width = width * 16;
  const int total = 1 + (frames - 1) * 4;
  const std::size_t frame_values =
      static_cast<std::size_t>(out_height) * out_width * 3;
  video->frames = total;
  video->height = out_height;
  video->width = out_width;
  video->rgb.clear();
  video->rgb8.clear();
  if (want_float)
    video->rgb.resize(frame_values * total);
  if (want_rgb8)
    video->rgb8.resize(frame_values * total);
  int written = 0;
  const auto emit = [&](const float* unit) {
    if (written >= total) {
      SetError(error, "TAEHV: too many frames");
      return false;
    }
    if (want_float) {
      float* o = video->rgb.data() + frame_values * written;
      for (std::size_t i = 0; i < frame_values; ++i)
        o[i] = unit[i] * 2.0F - 1.0F;
    }
    if (want_rgb8) {
      std::uint8_t* o = video->rgb8.data() + frame_values * written;
      for (std::size_t i = 0; i < frame_values; ++i)
        o[i] = static_cast<std::uint8_t>(unit[i] * 255.0F);
    }
    ++written;
    return true;
  };
  std::vector<std::uint16_t> host(plane * kZ);
  for (int f = 0; f < frames; ++f) {
    if (keep_going && !keep_going()) {
      SetError(error, "cancelled");
      return false;
    }
    for (int c = 0; c < kZ; ++c) {
      const float* source =
          latent.data() + (static_cast<std::size_t>(c) * frames + f) * plane;
      for (std::size_t i = 0; i < plane; ++i)
        host[i * kZ + c] = HostBf16(source[i]);
    }
    std::uint16_t* x = m.scratch[0].get();
    if (!Check(hipMemcpyAsync(m.latent_device.get(), host.data(),
                              host.size() * 2, hipMemcpyHostToDevice, m.stream),
               "latent upload", error) ||
        !m.gemm.Run(m.in.weight.get(), nullptr, m.latent_device.get(), x,
                    static_cast<int>(plane), m.in.rows, m.in.cin, error) ||
        !m.RunStage(0, x, height, width, emit, error))
      return false;
    if (progress)
      progress(f + 1, frames);
  }
  if (written != total) {
    SetError(error, "TAEHV: decoded " + std::to_string(written) + " of " +
                        std::to_string(total) + " frames");
    return false;
  }
  return true;
}

}  // namespace gufo::models::wan22
