// Written with AI assistance (Claude Code).
#include "src/models/ace_music/kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>

namespace gufo::models::ace_music {
namespace {

__device__ __forceinline__ float Bf(std::uint16_t v) {
  return __uint_as_float(static_cast<std::uint32_t>(v) << 16);
}
__device__ __forceinline__ std::uint16_t ToBfBits(float f) {
  std::uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  u += 0x7fffU + ((u >> 16) & 1U);
  return static_cast<std::uint16_t>(u >> 16);
}
__device__ __forceinline__ std::uint16_t ToHalfBits(float f) {
  f = fminf(fmaxf(f, -65504.0f), 65504.0f);
  return __half_as_ushort(__float2half(f));
}
__device__ __forceinline__ float Silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float Softplus(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

// Sum over the block (blockDim.x a multiple of 32, at most 1024).
__device__ float BlockSum(float v, float* scratch) {
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m, 32);
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) scratch[wave] = v;
  __syncthreads();
  const int waves = (blockDim.x + 31) >> 5;
  float total = 0;
  for (int i = 0; i < waves; ++i) total += scratch[i];
  return total;
}

__global__ void RmsNormKernel(const float* x, const float* w, int width,
                              float eps, std::uint16_t* ob, float* of) {
  __shared__ float scratch[32];
  const long row = blockIdx.x;
  const float* xr = x + row * width;
  float s = 0;
  for (int i = threadIdx.x; i < width; i += blockDim.x) s += xr[i] * xr[i];
  s = BlockSum(s, scratch);
  const float r = rsqrtf(s / width + eps);
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    const float y = xr[i] * r * (w ? w[i] : 1.0f);
    if (ob) ob[row * width + i] = ToBfBits(y);
    if (of) of[row * width + i] = y;
  }
}

__global__ void QkPrepKernel(const std::uint16_t* y, int ystride, int heads,
                             int kv_heads, int D, const float* qn,
                             const float* kn, int rd, float theta, int pos0,
                             float eps, std::uint16_t* q, std::uint16_t* k) {
  __shared__ float scratch[32];
  __shared__ float v[256];
  const long row = blockIdx.x;
  const int h = blockIdx.y;
  const bool is_q = h < heads;
  const int d = threadIdx.x;
  const std::uint16_t* src =
      y + row * ystride +
      (is_q ? static_cast<long>(h) * 2 * D
            : static_cast<long>(heads) * 2 * D + static_cast<long>(h - heads) * D);
  float x = d < D ? Bf(src[d]) : 0.0f;
  const float s = BlockSum(x * x, scratch);
  const float r = rsqrtf(s / D + eps);
  if (d < D) {
    // HF Qwen3.5: the norm output is rounded to the activation type first.
    x = Bf(ToBfBits(x * r * (is_q ? qn[d] : kn[d])));
    v[d] = x;
  }
  __syncthreads();
  if (d < D) {
    float out = x;
    const int half = rd / 2;
    if (d < rd) {
      const int i = d < half ? d : d - half;
      const float inv = powf(theta, -2.0f * i / rd);
      const float angle = static_cast<float>(pos0 + row) * inv;
      const float c = Bf(ToBfBits(cosf(angle))), sn = Bf(ToBfBits(sinf(angle)));
      out = d < half ? x * c - v[d + half] * sn : x * c + v[d - half] * sn;
    }
    if (is_q)
      q[row * heads * D + static_cast<long>(h) * D + d] = ToBfBits(out);
    else
      k[row * kv_heads * D + static_cast<long>(h - heads) * D + d] = ToBfBits(out);
  }
}

// One wave (32 lanes) per query row, 8 rows per block, key tiles of 32.
template <int D>
__global__ __launch_bounds__(256) void AttentionKernel(AttentionArgs a) {
  constexpr int kRows = 8, kTile = 32, kPitch = D + 2, kPer = D / 32;
  __shared__ float qs[kRows][D];
  __shared__ std::uint16_t ks[kTile][kPitch];
  __shared__ std::uint16_t vs[kTile][D];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int h = blockIdx.y, g = h / (a.heads / a.kv_heads);
  const int row0 = blockIdx.x * kRows, row = row0 + wave;
  const bool active = row < a.rows;
  for (int i = threadIdx.x; i < kRows * D; i += blockDim.x) {
    const int r = row0 + i / D, d = i % D;
    qs[i / D][d] = r < a.rows ? Bf(a.q[r * a.q_row + h * a.q_head + d]) * a.scale : 0.0f;
  }
  int key_end = a.keys;
  if (a.causal)
    key_end = min(a.keys, min(a.rows, row0 + kRows) - 1 + a.causal_offset + 1);
  float m = -INFINITY, l = 0, o[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) o[i] = 0;
  const std::uint16_t* kb = a.k + g * a.k_head;
  const std::uint16_t* vb = a.v + g * a.v_head;
  for (int t0 = 0; t0 < key_end; t0 += kTile) {
    __syncthreads();
    for (int i = threadIdx.x; i < kTile * (D / 2); i += blockDim.x) {
      const int j = i / (D / 2), d2 = (i % (D / 2)) * 2;
      const int key = t0 + j;
      std::uint32_t kk = 0, vv = 0;
      if (key < a.keys) {
        kk = *reinterpret_cast<const std::uint32_t*>(kb + key * a.k_row + d2);
        vv = *reinterpret_cast<const std::uint32_t*>(vb + key * a.v_row + d2);
      }
      ks[j][d2] = static_cast<std::uint16_t>(kk & 0xffffU);
      ks[j][d2 + 1] = static_cast<std::uint16_t>(kk >> 16);
      *reinterpret_cast<std::uint32_t*>(&vs[j][d2]) = vv;
    }
    __syncthreads();
    const int key = t0 + lane;
    float s = -INFINITY;
    if (key < a.keys && (!a.causal || key <= row + a.causal_offset)) {
      float acc = 0;
#pragma unroll 8
      for (int d = 0; d < D; ++d) acc += qs[wave][d] * Bf(ks[lane][d]);
      s = acc;
    }
    float tmax = s;
    for (int sh = 16; sh > 0; sh >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, sh, 32));
    const float mn = fmaxf(m, tmax);
    if (mn == -INFINITY) continue;
    const float corr = __expf(m - mn);
    const float p = s == -INFINITY ? 0.0f : __expf(s - mn);
    float psum = p;
    for (int sh = 16; sh > 0; sh >>= 1) psum += __shfl_xor(psum, sh, 32);
    l = l * corr + psum;
    m = mn;
#pragma unroll
    for (int i = 0; i < kPer; ++i) o[i] *= corr;
    for (int j = 0; j < kTile; ++j) {
      const float pj = __shfl(p, j, 32);
      if (pj == 0.0f) continue;
#pragma unroll
      for (int i = 0; i < kPer; ++i) o[i] += pj * Bf(vs[j][lane + 32 * i]);
    }
  }
  if (!active) return;
  const float inv = l > 0 ? 1.0f / l : 0.0f;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int d = lane + 32 * i;
    float y = o[i] * inv;
    if (a.gate) {
      const float gv = Bf(a.gate[row * a.gate_row + h * a.gate_head + d]);
      y = Bf(ToBfBits(y)) * (1.0f / (1.0f + __expf(-gv)));
    }
    a.out[row * a.out_row + h * D + d] = ToBfBits(y);
  }
}

__global__ void GdnConvKernel(const std::uint16_t* y, int ystride, int S,
                              int C, const float* w, const float* state,
                              int reverse, float* out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y;  // scan index
  if (c >= C) return;
  float acc = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int src = i - 3 + k;
    float x = 0;
    if (src >= 0) {
      const int t = reverse ? S - 1 - src : src;
      x = Bf(y[static_cast<long>(t) * ystride + c]);
    } else if (state) {
      x = state[(3 + src) * C + c];
    }
    acc += w[c * 4 + k] * x;
  }
  const int t = reverse ? S - 1 - i : i;
  out[static_cast<long>(t) * C + c] = Silu(acc);
}

__global__ void GdnConvStateKernel(const std::uint16_t* y, int ystride, int S,
                                   int C, float* state, int reverse) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float v[3];
  for (int k = 0; k < 3; ++k) {
    const int src = S - 3 + k;
    if (src >= 0) {
      const int t = reverse ? S - 1 - src : src;
      v[k] = Bf(y[static_cast<long>(t) * ystride + c]);
    } else {
      v[k] = state[(3 + src) * C + c];
    }
  }
  for (int k = 0; k < 3; ++k) state[k * C + c] = v[k];
}

__global__ void GdnPrepKernel(const float* conv, int heads, int dim,
                              const std::uint16_t* y, int ystride, int a_col,
                              int b_col, const float* decay,
                              const float* dt_bias, float* qn, float* kn,
                              float* gb) {
  __shared__ float scratch[32];
  const long t = blockIdx.x;
  const int h = blockIdx.y, d = threadIdx.x;
  const long C = 3L * heads * dim;  // q, k, v channels (equal head counts)
  const float* row = conv + t * C;
  const float q = d < dim ? row[h * dim + d] : 0.0f;
  const float k = d < dim ? row[static_cast<long>(heads) * dim + h * dim + d] : 0.0f;
  const float sq = BlockSum(q * q, scratch);
  const float sk = BlockSum(k * k, scratch);
  const long o = (t * heads + h) * dim;
  if (d < dim) {
    qn[o + d] = q * rsqrtf(sq + 1e-6f) * rsqrtf(static_cast<float>(dim));
    kn[o + d] = k * rsqrtf(sk + 1e-6f);
  }
  if (d == 0) {
    const float av = Bf(y[t * ystride + a_col + h]);
    const float bv = Bf(y[t * ystride + b_col + h]);
    gb[(t * heads + h) * 2] = decay[h] * Softplus(av + dt_bias[h]);
    gb[(t * heads + h) * 2 + 1] = 1.0f / (1.0f + __expf(-bv));
  }
}

// One wave per (head, 32 value columns); each lane keeps one state column.
__global__ __launch_bounds__(32) void GdnScanKernel(
    const float* qn, const float* kn, const float* gb, const float* conv,
    int conv_stride, int v_col, int S, int heads, int reverse, float* state,
    float* out) {
  constexpr int kDim = 128;
  __shared__ float ks[kDim], qs[kDim];
  const int h = blockIdx.x, lane = threadIdx.x;
  const int j = blockIdx.y * 32 + lane;
  float s[kDim];
  float* st = state ? state + static_cast<long>(h) * kDim * kDim : nullptr;
#pragma unroll
  for (int i = 0; i < kDim; ++i) s[i] = st ? st[i * kDim + j] : 0.0f;
  for (int n = 0; n < S; ++n) {
    const long t = reverse ? S - 1 - n : n;
    const long base = (t * heads + h) * kDim;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ks[lane + 32 * i] = kn[base + lane + 32 * i];
      qs[lane + 32 * i] = qn[base + lane + 32 * i];
    }
    __syncthreads();
    const float decay = __expf(gb[(t * heads + h) * 2]);
    const float beta = gb[(t * heads + h) * 2 + 1];
    const float v = conv[t * conv_stride + v_col + h * kDim + j];
    float kv = 0;
#pragma unroll
    for (int i = 0; i < kDim; ++i) {
      s[i] *= decay;
      kv += s[i] * ks[i];
    }
    const float u = (v - kv) * beta;
    float o = 0;
#pragma unroll
    for (int i = 0; i < kDim; ++i) {
      s[i] += ks[i] * u;
      o += s[i] * qs[i];
    }
    out[t * heads * kDim + h * kDim + j] = o;
  }
  if (st) {
#pragma unroll
    for (int i = 0; i < kDim; ++i) st[i * kDim + j] = s[i];
  }
}

__global__ void GdnOutKernel(const float* o, int heads, int dim,
                             const float* w, float eps,
                             const std::uint16_t* y, int ystride, int z_col,
                             std::uint16_t* out) {
  __shared__ float scratch[32];
  const long t = blockIdx.x;
  const int h = blockIdx.y, d = threadIdx.x;
  const float x = d < dim ? o[(t * heads + h) * dim + d] : 0.0f;
  const float s = BlockSum(x * x, scratch);
  if (d < dim) {
    const float z = Bf(y[t * ystride + z_col + h * dim + d]);
    // HF Qwen3_5RMSNormGated: weight * norm(x) in the input type, times silu(z).
    const float n = Bf(ToBfBits(x * rsqrtf(s / dim + eps))) * w[d];
    out[t * heads * dim + h * dim + d] = ToBfBits(n * Silu(z));
  }
}

__global__ void AddBf16Kernel(float* hidden, const std::uint16_t* y,
                              int ystride, int width, long n, float scale) {
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x) {
    const long r = i / width, c = i % width;
    hidden[i] += Bf(y[r * ystride + c]) * scale;
  }
}

__global__ void SwiGluKernel(const std::uint16_t* x, int F, long n,
                             std::uint16_t* out) {
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x) {
    const long r = i / F, f = i % F;
    const float gv = Bf(x[r * 2 * F + f]), uv = Bf(x[r * 2 * F + F + f]);
    out[i] = ToBfBits(Bf(ToBfBits(Silu(gv))) * uv);
  }
}

__global__ void GatherKernel(const std::uint16_t* table, const int* ids,
                             int width, float* out) {
  const long r = blockIdx.x;
  const long id = ids[r];
  for (int c = threadIdx.x; c < width; c += blockDim.x)
    out[r * width + c] = Bf(table[id * width + c]);
}

__global__ void ToBf16Kernel(const float* x, long n, std::uint16_t* out) {
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x)
    out[i] = ToBfBits(x[i]);
}
__global__ void ToF16Kernel(const float* x, long n, std::uint16_t* out) {
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x)
    out[i] = ToHalfBits(x[i]);
}
__global__ void Bf16ToF32Kernel(const std::uint16_t* x, long n, float* out) {
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x)
    out[i] = Bf(x[i]);
}

__global__ void LoopBoundaryKernel(float* x, const std::uint16_t* projected,
                                   float* write, const float* scale,
                                   const float* decay, const float* initial,
                                   int pos0, int width, float eps, int first) {
  __shared__ float scratch[32];
  const long row = blockIdx.x;
  float* xr = x + row * width;
  float* wr = write + row * width;
  float dot = 0, norm = 0;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float w;
    if (first) {
      w = Bf(ToBfBits(Bf(projected[row * width + i]) * scale[i]));
      wr[i] = w;
    } else {
      w = wr[i];
    }
    const float state = first ? initial[(pos0 + row) * static_cast<long>(width) + i] : xr[i];
    const float r = Bf(ToBfBits(state * decay[i]));
    xr[i] = r;
    dot += r * w;
    norm += w * w;
  }
  dot = BlockSum(dot, scratch);
  norm = BlockSum(norm, scratch);
  const float coef = eps > 0 ? dot / (norm + eps) : 0.0f;
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    xr[i] = Bf(ToBfBits(Bf(ToBfBits(xr[i] - coef * wr[i])) + wr[i]));
}

// ---- decoder

__global__ void SnakeKernel(const float* x, long n, int freq, int C,
                            const float* a, const float* ib, int per_freq,
                            float* out, std::uint16_t* out16) {
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x) {
    const long p = i / C;
    const int c = static_cast<int>(i % C);
    const int f = per_freq ? static_cast<int>(p % freq) : c;
    const float v = x[i];
    const float s = sinf(v * a[f]);
    const float y = v + ib[f] * s * s;
    if (out) out[i] = y;
    if (out16) out16[i] = ToHalfBits(y);
  }
}

__global__ void Im2ColKernel(const float* x, int T, int F, int C, int kt,
                             int kf, int pt, int pf, int To, int Fo,
                             long first, long n, std::uint16_t* out) {
  const long width = static_cast<long>(kt) * kf * C;
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x) {
    const long r = i / width, e = i % width;
    const long pos = first + r;
    const int to = static_cast<int>(pos / Fo), fo = static_cast<int>(pos % Fo);
    const int c = static_cast<int>(e % C);
    const int tap = static_cast<int>(e / C);
    const int dt = tap / kf, df = tap % kf;
    const int t = to + dt - pt, f = fo + df - pf;
    float v = 0;
    if (t >= 0 && t < T && f >= 0 && f < F)
      v = x[(static_cast<long>(t) * F + f) * C + c];
    out[i] = ToHalfBits(v);
  }
}

__global__ void AddBiasKernel(float* x, long n, int C, const float* b) {
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x)
    x[i] += b[i % C];
}

__global__ void PhaseScatterKernel(const float* conv, int T2, int F2, int T,
                                   int F, int C, int st, int sf,
                                   const float* shortcut, const float* bias,
                                   float* out) {
  const long n = static_cast<long>(T) * st * F * sf * C;
  const int Fo = F * sf;
  const int phases = st * sf;
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x) {
    const int c = static_cast<int>(i % C);
    const long p = i / C;
    const int tt = static_cast<int>(p / Fo), ff = static_cast<int>(p % Fo);
    const int ut = tt + (st > 1 ? st / 2 : 0), uf = ff + (sf > 1 ? sf / 2 : 0);
    const int t2 = ut / st, ts = ut % st, f2 = uf / sf, fs = uf % sf;
    const int ch = fs + sf * (ts + st * c);
    float v = 0;
    if (t2 < T2 && f2 < F2) v = conv[(static_cast<long>(t2) * F2 + f2) * C * phases + ch];
    v += shortcut[(static_cast<long>(tt / st) * F + ff / sf) * C + c] + bias[c];
    out[i] = v;
  }
}

__global__ void BinSplitKernel(const float* z, int T, int bins, int C,
                               float* out) {
  const long n = static_cast<long>(T) * bins * C;
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x) {
    const int c = static_cast<int>(i % C);
    const long p = i / C;
    const int f = static_cast<int>(p % bins);
    const long t = p / bins;
    out[i] = z[t * bins * C + static_cast<long>(c) * bins + f];
  }
}

__global__ void ChannelSliceKernel(const float* x, long positions, int ct,
                                   int c0, int C, float* out) {
  const long n = positions * C;
  for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long>(gridDim.x) * blockDim.x)
    out[i] = x[(i / C) * ct + c0 + i % C];
}

// 7x7 convolution to (real, imag): tiles of 4 time x 64 frequency positions,
// input halo and weights staged in LDS 16 channels at a time.
constexpr int kOcT = 4, kOcF = 64, kOcC = 16, kOcPitch = kOcC + 1;
__global__ __launch_bounds__(256) void OutputConvKernel(
    const float* x, int T, int F, int C, const float* w, const float* b,
    float* re, float* im) {
  __shared__ float tile[(kOcT + 6) * (kOcF + 6) * kOcPitch];
  __shared__ float ws[2 * 49 * kOcC];
  const int ty = threadIdx.x / kOcF, fx = threadIdx.x % kOcF;
  const int t0 = blockIdx.y * kOcT, f0 = blockIdx.x * kOcF;
  float s0 = b[0], s1 = b[1];
  for (int c0 = 0; c0 < C; c0 += kOcC) {
    __syncthreads();
    for (int i = threadIdx.x; i < (kOcT + 6) * (kOcF + 6) * kOcC; i += blockDim.x) {
      const int c = i % kOcC, p = i / kOcC;
      const int pf = p % (kOcF + 6), pt = p / (kOcF + 6);
      const int t = t0 + pt - 3, f = f0 + pf - 3;
      float v = 0;
      if (t >= 0 && t < T && f >= 0 && f < F && c0 + c < C)
        v = x[(static_cast<long>(t) * F + f) * C + c0 + c];
      tile[(pt * (kOcF + 6) + pf) * kOcPitch + c] = v;
    }
    for (int i = threadIdx.x; i < 2 * 49 * kOcC; i += blockDim.x) {
      const int c = i % kOcC, k = (i / kOcC) % 49, o = i / (kOcC * 49);
      ws[i] = c0 + c < C ? w[(static_cast<long>(o) * 49 + k) * C + c0 + c] : 0.0f;
    }
    __syncthreads();
    for (int dt = 0; dt < 7; ++dt)
      for (int df = 0; df < 7; ++df) {
        const float* in = tile + ((ty + dt) * (kOcF + 6) + fx + df) * kOcPitch;
        const float* w0 = ws + (dt * 7 + df) * kOcC;
        const float* w1 = ws + 49 * kOcC + (dt * 7 + df) * kOcC;
#pragma unroll
        for (int c = 0; c < kOcC; ++c) {
          s0 += in[c] * w0[c];
          s1 += in[c] * w1[c];
        }
      }
  }
  const int t = t0 + ty, f = f0 + fx;
  if (t < T && f < F) {
    re[static_cast<long>(t) * F + f] = s0;
    im[static_cast<long>(t) * F + f] = s1;
  }
}

// One wave per output row, 16-byte loads; BF16 weights and input vector.
__global__ __launch_bounds__(256) void GemvKernel(const std::uint16_t* w, const void* bias,
                                                  const std::uint16_t* x, void* out, int rows,
                                                  int cols, int out_f32) {
  const int lane = threadIdx.x & 31;
  const long row = static_cast<long>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const uint4* wr = reinterpret_cast<const uint4*>(w + row * cols);
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  float acc = 0;
  for (int i = lane; i < cols / 8; i += 32) {
    const uint4 a = wr[i], b = xv[i];
    const std::uint32_t wa[4] = {a.x, a.y, a.z, a.w}, xb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      acc += __uint_as_float(wa[k] << 16) * __uint_as_float(xb[k] << 16);
      acc += __uint_as_float(wa[k] & 0xffff0000U) * __uint_as_float(xb[k] & 0xffff0000U);
    }
  }
  for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor(acc, m, 32);
  if (lane == 0) {
    if (out_f32) {
      if (bias) acc += static_cast<const float*>(bias)[row];
      static_cast<float*>(out)[row] = acc;
    } else {
      if (bias) acc += Bf(static_cast<const std::uint16_t*>(bias)[row]);
      static_cast<std::uint16_t*>(out)[row] = ToBfBits(acc);
    }
  }
}

unsigned Blocks(long n, int threads = 256) {
  return static_cast<unsigned>(std::min<long>((n + threads - 1) / threads, 65535L * 8));
}

}  // namespace

void LaunchRmsNorm(const float* x, const float* w, int rows, int width,
                   float eps, std::uint16_t* ob, float* of, hipStream_t s) {
  if (rows > 0) RmsNormKernel<<<rows, 256, 0, s>>>(x, w, width, eps, ob, of);
}

void LaunchQkPrep(const std::uint16_t* y, int ystride, int rows, int heads,
                  int kv_heads, int D, const float* qn, const float* kn,
                  int rd, float theta, int pos0, float eps, std::uint16_t* q,
                  std::uint16_t* k, hipStream_t s) {
  if (rows <= 0) return;
  QkPrepKernel<<<dim3(rows, heads + kv_heads), 256, 0, s>>>(
      y, ystride, heads, kv_heads, D, qn, kn, rd, theta, pos0, eps, q, k);
}

void LaunchAttention(const AttentionArgs& a, hipStream_t s) {
  if (a.rows <= 0) return;
  const dim3 grid((a.rows + 7) / 8, a.heads);
  if (a.head_dim == 256)
    AttentionKernel<256><<<grid, 256, 0, s>>>(a);
  else
    AttentionKernel<128><<<grid, 256, 0, s>>>(a);
}

void LaunchGdnConv(const std::uint16_t* y, int ystride, int S, int C,
                   const float* w, const float* state, bool reverse,
                   float* out, hipStream_t s) {
  if (S > 0)
    GdnConvKernel<<<dim3((C + 255) / 256, S), 256, 0, s>>>(y, ystride, S, C, w,
                                                           state, reverse, out);
}
void LaunchGdnConvState(const std::uint16_t* y, int ystride, int S, int C,
                        float* state, bool reverse, hipStream_t s) {
  GdnConvStateKernel<<<(C + 255) / 256, 256, 0, s>>>(y, ystride, S, C, state,
                                                     reverse);
}
void LaunchGdnPrep(const float* conv, int S, int heads, int dim,
                   const std::uint16_t* y, int ystride, int a_col, int b_col,
                   const float* decay, const float* dt_bias, float* qn,
                   float* kn, float* gb, hipStream_t s) {
  if (S > 0)
    GdnPrepKernel<<<dim3(S, heads), 128, 0, s>>>(conv, heads, dim, y, ystride,
                                                 a_col, b_col, decay, dt_bias,
                                                 qn, kn, gb);
}
void LaunchGdnScan(const float* qn, const float* kn, const float* gb,
                   const float* conv, int conv_stride, int v_col, int S,
                   int heads, int dim, bool reverse, float* state, float* out,
                   hipStream_t s) {
  (void)dim;  // 128
  GdnScanKernel<<<dim3(heads, 4), 32, 0, s>>>(qn, kn, gb, conv, conv_stride,
                                              v_col, S, heads, reverse, state,
                                              out);
}
void LaunchGdnOut(const float* o, int S, int heads, int dim, const float* w,
                  float eps, const std::uint16_t* y, int ystride, int z_col,
                  std::uint16_t* out, hipStream_t s) {
  if (S > 0)
    GdnOutKernel<<<dim3(S, heads), 128, 0, s>>>(o, heads, dim, w, eps, y,
                                                ystride, z_col, out);
}

void LaunchAddBf16(float* hidden, const std::uint16_t* y, int ystride,
                   int rows, int width, float scale, hipStream_t s) {
  const long n = static_cast<long>(rows) * width;
  if (n > 0) AddBf16Kernel<<<Blocks(n), 256, 0, s>>>(hidden, y, ystride, width, n, scale);
}
void LaunchSwiGlu(const std::uint16_t* x, int rows, int F, std::uint16_t* out,
                  hipStream_t s) {
  const long n = static_cast<long>(rows) * F;
  if (n > 0) SwiGluKernel<<<Blocks(n), 256, 0, s>>>(x, F, n, out);
}
void LaunchGather(const std::uint16_t* table, const int* ids, int rows,
                  int width, float* out, hipStream_t s) {
  if (rows > 0) GatherKernel<<<rows, 256, 0, s>>>(table, ids, width, out);
}
void LaunchToBf16(const float* x, std::size_t n, std::uint16_t* out,
                  hipStream_t s) {
  if (n) ToBf16Kernel<<<Blocks(static_cast<long>(n)), 256, 0, s>>>(x, static_cast<long>(n), out);
}
void LaunchToF16(const float* x, std::size_t n, std::uint16_t* out,
                 hipStream_t s) {
  if (n) ToF16Kernel<<<Blocks(static_cast<long>(n)), 256, 0, s>>>(x, static_cast<long>(n), out);
}
void LaunchBf16ToF32(const std::uint16_t* x, std::size_t n, float* out,
                     hipStream_t s) {
  if (n) Bf16ToF32Kernel<<<Blocks(static_cast<long>(n)), 256, 0, s>>>(x, static_cast<long>(n), out);
}
void LaunchLoopBoundary(float* x, const std::uint16_t* projected, float* write,
                        const float* scale, const float* decay,
                        const float* initial, int pos0, int rows, int width,
                        float eps, bool first, hipStream_t s) {
  if (rows > 0)
    LoopBoundaryKernel<<<rows, 256, 0, s>>>(x, projected, write, scale, decay,
                                            initial, pos0, width, eps, first);
}

void LaunchSnake(const float* x, std::size_t positions, int freq, int C,
                 const float* a, const float* ib, bool per_freq, float* out,
                 std::uint16_t* out16, hipStream_t s) {
  const long n = static_cast<long>(positions) * C;
  if (n > 0) SnakeKernel<<<Blocks(n), 256, 0, s>>>(x, n, freq, C, a, ib, per_freq, out, out16);
}
void LaunchIm2Col(const float* x, int T, int F, int C, int kt, int kf, int pt,
                  int pf, long first, long count, std::uint16_t* out,
                  hipStream_t s) {
  const int To = T + 2 * pt - kt + 1, Fo = F + 2 * pf - kf + 1;
  const long n = count * kt * kf * C;
  if (n > 0)
    Im2ColKernel<<<Blocks(n), 256, 0, s>>>(x, T, F, C, kt, kf, pt, pf, To, Fo,
                                           first, n, out);
}
void LaunchAddBias(float* x, std::size_t positions, int C, const float* b,
                   hipStream_t s) {
  const long n = static_cast<long>(positions) * C;
  if (n > 0) AddBiasKernel<<<Blocks(n), 256, 0, s>>>(x, n, C, b);
}
void LaunchPhaseScatter(const float* conv, int T2, int F2, int T, int F, int C,
                        int st, int sf, const float* shortcut,
                        const float* bias, float* out, hipStream_t s) {
  const long n = static_cast<long>(T) * st * F * sf * C;
  PhaseScatterKernel<<<Blocks(n), 256, 0, s>>>(conv, T2, F2, T, F, C, st, sf,
                                               shortcut, bias, out);
}
void LaunchBinSplit(const float* z, int T, int bins, int C, float* out,
                    hipStream_t s) {
  const long n = static_cast<long>(T) * bins * C;
  BinSplitKernel<<<Blocks(n), 256, 0, s>>>(z, T, bins, C, out);
}
void LaunchChannelSlice(const float* x, std::size_t positions, int ct, int c0,
                        int C, float* out, hipStream_t s) {
  const long n = static_cast<long>(positions) * C;
  ChannelSliceKernel<<<Blocks(n), 256, 0, s>>>(x, static_cast<long>(positions), ct, c0, C, out);
}
void LaunchOutputConv(const float* x, int T, int F, int C, const float* w,
                      const float* b, float* re, float* im, hipStream_t s) {
  const dim3 grid((F + kOcF - 1) / kOcF, (T + kOcT - 1) / kOcT);
  OutputConvKernel<<<grid, 256, 0, s>>>(x, T, F, C, w, b, re, im);
}

void LaunchGemvBf16(const std::uint16_t* w, const void* bias,
                   const std::uint16_t* x, void* out, int rows, int cols,
                   bool out_f32, hipStream_t s) {
  GemvKernel<<<(rows + 7) / 8, 256, 0, s>>>(w, bias, x, out, rows, cols, out_f32);
}

}  // namespace gufo::models::ace_music
