// Hi3D: HIP building blocks (see hip_ops.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

#include "src/models/hi3d/hip_ops.hpp"

namespace gufo::hi3d::gpu {

// Raw buffer load (bounded: zeros past the descriptor's byte count), as in wan22/attention.hip.
__device__ __attribute__((ext_vector_type(4))) unsigned Hi3dRawBufferLoad(
    __attribute__((ext_vector_type(4))) unsigned, unsigned, unsigned, unsigned) __asm("llvm.amdgcn.raw.buffer.load.v4i32");

namespace {

constexpr int kThreads = 256;

void check(hipError_t s, const char* what) {
    if (s != hipSuccess) throw std::runtime_error(std::string("Hi3D HIP ") + what + ": " + hipGetErrorString(s));
}
void check_blas(rocblas_status s, const char* what) {
    if (s != rocblas_status_success)
        throw std::runtime_error(std::string("Hi3D rocBLAS ") + what + ": " + rocblas_status_to_string(s));
}
unsigned blocks_for(std::size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }
void launched(const char* what) { check(hipGetLastError(), what); }

// Profiler (profile_enable): every public op synchronises before and after and adds the
// wall time to its category; nested ops count for the outermost one. hipMalloc and GEMM
// tuning are counted on their own as well (they are also inside the op that caused them).
std::atomic<bool> g_prof{false};
thread_local int g_prof_depth = 0;
std::mutex g_prof_mu;
std::map<std::string, std::pair<double, long long>> g_prof_acc;
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void prof_add(const char* name, double seconds) {
    std::lock_guard<std::mutex> lock(g_prof_mu);
    auto& e = g_prof_acc[name];
    e.first += seconds;
    ++e.second;
}

__global__ void FillKernel(float* x, float v, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}
__global__ void CopyKernel(float* d, const float* s, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) d[i] = s[i];
}
__global__ void BroadcastRowsKernel(float* y, const float* b, std::size_t n, int cols) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = b[i % cols];
}
__global__ void AddVectorKernel(float* x, const float* v, std::size_t n, int cols) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += v[i % cols];
}
__global__ void AddGatedKernel(float* x, const float* y, std::size_t n, int cols, const float* gate) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += (gate ? gate[i % cols] : 1.f) * y[i];
}
__global__ void ToHalfKernel(const float* x, __half* y, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
__global__ void SiluKernel(float* x, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] / (1.f + expf(-x[i]));
}
__global__ void GeluTanhKernel(float* x, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float e = x[i];
        x[i] = 0.5f * e * (1.f + tanhf(0.7978845608028654f * (e + 0.044715f * e * e * e)));
    }
}
__global__ void GeluErfKernel(float* x, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.5f * x[i] * (1.f + erff(x[i] * 0.7071067811865476f));
}
__global__ void QuickGeluKernel(float* x, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] / (1.f + expf(-1.702f * x[i]));
}
__global__ void TanhKernel(float* x, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i]);
}
__global__ void ModulateKernel(float* x, std::size_t n, int cols, const float* shift, const float* scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int c = static_cast<int>(i % cols);
        x[i] = x[i] * (1.f + scale[c]) + shift[c];
    }
}
__global__ void CopyColumnsKernel(float* dst, int dst_cols, int off, const float* src, int w, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const std::size_t r = i / w;
        dst[r * dst_cols + off + i % w] = src[i];
    }
}
__global__ void GatherRowsKernel(const float* src, int cols, const std::int32_t* index, std::size_t n, float* dst) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const std::size_t r = i / cols;
        dst[i] = src[static_cast<std::size_t>(index[r]) * cols + i % cols];
    }
}
__global__ void ScatterAddKernel(const float* fine, int cols, const std::int32_t* index, std::size_t n, float* coarse) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const std::size_t r = i / cols;
        atomicAdd(&coarse[static_cast<std::size_t>(index[r]) * cols + i % cols], fine[i]);
    }
}
__global__ void ScaleRowsKernel(float* x, const float* inv, std::size_t n, int cols) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= inv[i / cols];
}

// im2col for one row block: col[r, t*ci + c] = x[nbr[(r0 + r)*27 + t], c] or 0.
template <class T>
__global__ void GatherKernel(const float* x, const std::int32_t* nbr, int r0, int rows, int ci, T* col) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t k = static_cast<std::size_t>(27) * ci;
    if (i >= static_cast<std::size_t>(rows) * k) return;
    const std::size_t r = i / k;
    const int t = static_cast<int>((i % k) / ci), c = static_cast<int>(i % ci);
    const std::int32_t src = nbr[(static_cast<std::size_t>(r0) + r) * 27 + t];
    const float v = src < 0 ? 0.f : x[static_cast<std::size_t>(src) * ci + c];
    if constexpr (sizeof(T) == 2) col[i] = __float2half(v);
    else col[i] = v;
}

__device__ float block_sum(float v, float* shared) {
    shared[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) shared[threadIdx.x] += shared[threadIdx.x + s];
        __syncthreads();
    }
    const float r = shared[0];
    __syncthreads();
    return r;
}

__device__ float block_max(float v, float* shared) {
    shared[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = shared[0];
    __syncthreads();
    return r;
}

// Row softmax of the score block: p[r, :] = softmax(s[r, :] * scale); s is overwritten
// with the exponentials. T = float (in place allowed) or __half.
template <class T>
__global__ void SoftmaxRowsKernel(float* s, T* p, int cols, float scale) {
    __shared__ float shared[kThreads];
    float* row = s + static_cast<std::size_t>(blockIdx.x) * cols;
    T* out = p + static_cast<std::size_t>(blockIdx.x) * cols;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c]);
    m = block_max(m, shared);
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float e = expf((row[c] - m) * scale);
        row[c] = e;
        sum += e;
    }
    const float inv = 1.f / block_sum(sum, shared);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = row[c] * inv;
        if constexpr (sizeof(T) == 2) out[c] = __float2half(v);
        else out[c] = v;
    }
}

// C[b * sc + j * ldc + i] = beta * C[...] + D[(b * n + j) * m + i] (D: dense F16 result).
__global__ void AddHalfKernel(float* c, int ldc, long long sc, const __half* d, int m, int n, std::size_t total, float beta) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::size_t i = idx % m, j = (idx / m) % n, b = idx / (static_cast<std::size_t>(m) * n);
    float* p = c + b * static_cast<std::size_t>(sc) + j * static_cast<std::size_t>(ldc) + i;
    const float v = __half2float(d[idx]);
    *p = beta != 0.f ? beta * *p + v : v;
}

// out[0] = max |a - b|, out[1] = max |b| as float bits (non-negative floats order like unsigned).
__global__ void MaxDiffKernel(const float* a, const float* b, std::size_t n, unsigned* out) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float d = fabsf(a[i] - b[i]), r = fabsf(b[i]);
    atomicMax(out, __float_as_uint(d == d ? d : INFINITY));
    atomicMax(out + 1, __float_as_uint(r));
}

// dst[r, c] = half(src[r * stride + c]) for c < cols.
__global__ void StridedToHalfKernel(const float* src, int stride, int cols, std::size_t n, __half* dst) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[(i / cols) * static_cast<std::size_t>(stride) + i % cols]);
}

__global__ void LayerNormKernel(const float* x, int cols, const float* w, const float* b, float eps, float* y) {
    __shared__ float shared[kThreads];
    const float* row = x + static_cast<std::size_t>(blockIdx.x) * cols;
    float* dst = y + static_cast<std::size_t>(blockIdx.x) * cols;
    float s = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += row[c];
    const float mean = block_sum(s, shared) / cols;
    float q = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float d = row[c] - mean;
        q += d * d;
    }
    const float inv = rsqrtf(block_sum(q, shared) / cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = (row[c] - mean) * inv;
        if (w) v = v * w[c] + (b ? b[c] : 0.f);
        dst[c] = v;
    }
}

// Per-group sums over points (groups <= 32): partial sums in shared memory, then atomics.
__global__ void GroupStatsKernel(const float* x, std::size_t n, int c, int groups, double* sums) {
    __shared__ float s[32], q[32];
    if (threadIdx.x < 32) {
        s[threadIdx.x] = 0.f;
        q[threadIdx.x] = 0.f;
    }
    __syncthreads();
    const int cp = c / groups;
    const std::size_t total = n * c;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const float v = x[i];
        const int g = static_cast<int>(i % c) / cp;
        atomicAdd(&s[g], v);
        atomicAdd(&q[g], v * v);
    }
    __syncthreads();
    if (static_cast<int>(threadIdx.x) < groups) {
        atomicAdd(&sums[threadIdx.x], static_cast<double>(s[threadIdx.x]));
        atomicAdd(&sums[32 + threadIdx.x], static_cast<double>(q[threadIdx.x]));
    }
}
__global__ void GroupApplyKernel(const float* x, std::size_t n, int c, int cp, const float* mean, const float* inv,
                                 const float* w, const float* b, float* y) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * c) return;
    const int ch = static_cast<int>(i % c), g = ch / cp;
    y[i] = (x[i] - mean[g]) * inv[g] * w[ch] + b[ch];
}

// One block per (row, head): q and k parts get RoPE then the RMS norm.
__global__ void RopeRmsKernel(float* qkv, int width, int heads, const float* cs, const float* sn, const float* qg,
                              const float* kg) {
    const int row = blockIdx.x, h = blockIdx.y, part = blockIdx.z;   // part 0 = q, 1 = k
    const int d = width / heads, pairs = d / 2;
    float* v = qkv + static_cast<std::size_t>(row) * 3 * width + static_cast<std::size_t>(part) * width +
               static_cast<std::size_t>(h) * d;
    __shared__ float buf[128];
    __shared__ float shared[64];
    const float* c = cs + static_cast<std::size_t>(row) * pairs;
    const float* s = sn + static_cast<std::size_t>(row) * pairs;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const float a = v[2 * p], b = v[2 * p + 1];
        buf[2 * p] = a * c[p] - b * s[p];
        buf[2 * p + 1] = a * s[p] + b * c[p];
    }
    __syncthreads();
    float q = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) q += buf[i] * buf[i];
    const float norm = sqrtf(block_sum(q, shared));
    const float inv = 1.f / fmaxf(norm, 1e-12f) * sqrtf(static_cast<float>(d));
    const float* g = (part == 0 ? qg : kg) + static_cast<std::size_t>(h) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) v[i] = buf[i] * inv * g[i];
}

__global__ void L2RowsKernel(float* x, int cols) {
    __shared__ float shared[kThreads];
    float* row = x + static_cast<std::size_t>(blockIdx.x) * cols;
    float q = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) q += row[c] * row[c];
    const float inv = 1.f / fmaxf(sqrtf(block_sum(q, shared)), 1e-12f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] *= inv;
}

// Attention, one block of 64 threads per (query, head); thread t owns channels t and t + 64.
constexpr int kAttnThreads = 64;
__global__ void AttentionKernel(AttentionArgs a) {
    const int i = blockIdx.x, h = blockIdx.y, t = threadIdx.x, d = a.d;
    __shared__ float q[128];
    __shared__ float p[kAttnThreads];
    __shared__ float red[kAttnThreads];
    const int qrow = a.q_index ? a.q_index[i] : i;
    const float* qp = a.q + static_cast<std::size_t>(qrow) * a.q_stride + static_cast<std::size_t>(h) * d;
    for (int c = t; c < d; c += kAttnThreads) q[c] = qp[c] * a.scale;
    __syncthreads();
    const int kb = a.k_begin ? a.k_begin[i] : 0;
    const int kn = a.k_count ? a.k_count[i] : a.tk;
    float m = -INFINITY, l = 0.f, acc0 = 0.f, acc1 = 0.f;
    for (int base = 0; base < kn; base += kAttnThreads) {
        const int j = base + t;
        float s = -INFINITY;
        if (j < kn) {
            const int kr = kb + j;
            const int krow = a.k_index ? a.k_index[kr] : kr;
            const float* kp = a.k + static_cast<std::size_t>(krow) * a.kv_stride + static_cast<std::size_t>(h) * d;
            float acc = 0.f;
            for (int c = 0; c < d; ++c) acc += q[c] * kp[c];
            s = acc;
        }
        // tile max
        red[t] = s;
        __syncthreads();
        for (int w = kAttnThreads / 2; w > 0; w >>= 1) {
            if (t < w) red[t] = fmaxf(red[t], red[t + w]);
            __syncthreads();
        }
        const float m_new = fmaxf(m, red[0]);
        __syncthreads();
        const float e = j < kn ? expf(s - m_new) : 0.f;
        p[t] = e;
        red[t] = e;
        __syncthreads();
        for (int w = kAttnThreads / 2; w > 0; w >>= 1) {
            if (t < w) red[t] += red[t + w];
            __syncthreads();
        }
        const float corr = expf(m - m_new);
        l = l * corr + red[0];
        acc0 *= corr;
        acc1 *= corr;
        const int cnt = min(kAttnThreads, kn - base);
        for (int jj = 0; jj < cnt; ++jj) {
            const int kr = kb + base + jj;
            const int krow = a.k_index ? a.k_index[kr] : kr;
            const float* vp = a.v + static_cast<std::size_t>(krow) * a.kv_stride + static_cast<std::size_t>(h) * d;
            const float pj = p[jj];
            if (t < d) acc0 += pj * vp[t];
            if (t + kAttnThreads < d) acc1 += pj * vp[t + kAttnThreads];
        }
        m = m_new;
        __syncthreads();
    }
    float* o = a.out + static_cast<std::size_t>(qrow) * a.out_stride + static_cast<std::size_t>(h) * d;
    const float inv = 1.f / l;
    if (t < d) o[t] = acc0 * inv;
    if (t + kAttnThreads < d) o[t + kAttnThreads] = acc1 * inv;
}

rocblas_handle handle(Context& c) { return static_cast<rocblas_handle>(c.blas()); }

// ---- Fused WMMA attention (flash style), head 96 ------------------------------------
// Adapted from src/models/wan22/attention.hip (itself from minimax_h3/attention.hip,
// head 128, BF16 q / k): same structure - eight waves own sixteen queries each, every
// 32-key tile of K and V staged once in LDS (double-buffered, one barrier per tile),
// online base-two softmax in FP32 that rescales only when a row maximum grew by more
// than 2^kFlashSlack, P V in FP16 with FP32 accumulators - changed for Hi3D: head D = 96
// (6 fragments), q / k in FP16 (like the probe's flash-attn) instead of BF16, any scale,
// F32 output written into the strided [rows, heads * D] layout. No score buffer.
constexpr int kFlashQueries = 128;
constexpr float kFlashSlack = 8.0f;
constexpr std::uint64_t kFlashMaxPairs = std::uint64_t{1} << 31;   // per launch (2 s watchdog)

using FlashBuffer = __attribute__((ext_vector_type(4))) unsigned;
using FlashFragment = __attribute__((ext_vector_type(16))) _Float16;
using FlashWords = __attribute__((ext_vector_type(8))) unsigned;
using FlashAcc = __attribute__((ext_vector_type(8))) float;

constexpr unsigned flash_padded(unsigned rows) { return (rows + 31u) & ~31u; }

__device__ __forceinline__ FlashBuffer flash_make_buffer(const void* p, unsigned bytes) {
    const auto a = reinterpret_cast<std::uintptr_t>(p);
    return {unsigned(a), unsigned(a >> 32), bytes, 0x31004000U};
}
__device__ __forceinline__ uint4 flash_load(FlashBuffer r, unsigned offset) {
    union {
        FlashBuffer v;
        uint4 u;
    } x;
    x.v = Hi3dRawBufferLoad(r, offset, 0, 0);
    return x.u;
}
__device__ __forceinline__ FlashFragment flash_fragment(const std::uint16_t* p) {
    union {
        FlashFragment f;
        uint4 w[2];
    } v;
    v.w[0] = *reinterpret_cast<const uint4*>(p);
    v.w[1] = *reinterpret_cast<const uint4*>(p + 8);
    return v.f;
}
__device__ __forceinline__ unsigned flash_pack(float lo, float hi) {
    return unsigned(__builtin_bit_cast(std::uint16_t, static_cast<_Float16>(lo))) |
           (unsigned(__builtin_bit_cast(std::uint16_t, static_cast<_Float16>(hi))) << 16);
}
__device__ __forceinline__ unsigned flash_swap(unsigned x) {   // lane l <-> l ^ 16
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210U, 0xfedcba98U, false, false);
}

// q / k: [heads][rows][D] F16; v: [heads][D][flash_padded(tk)] F16 (pad zero).
template <int D>
__global__ __launch_bounds__(256, 1) void FlashAttentionKernel(const std::uint16_t* query, const std::uint16_t* key,
                                                               const std::uint16_t* value, float* out, int out_stride,
                                                               unsigned tq, unsigned tk, unsigned first_block,
                                                               float scale_log2) {
    constexpr int F = D / 16;              // fragments per head
    constexpr int kVectors = 4 * D;        // uint4 per 32-key tile, for K and for V
    constexpr int kPerThread = (kVectors + 255) / 256;
    __shared__ __align__(16) std::uint16_t staged_key[2][32][D + 8];
    __shared__ __align__(16) std::uint16_t staged_value[2][D][40];
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const unsigned head = blockIdx.y;
    const int first_query = static_cast<int>((first_block + blockIdx.x) * kFlashQueries) + wave * 16;
    query += std::size_t(head) * tq * D;
    key += std::size_t(head) * tk * D;
    const unsigned padded = flash_padded(tk);
    value += std::size_t(head) * padded * D;
    const auto key_buffer = flash_make_buffer(key, tk * D * 2);           // zeros past the last key
    const auto value_buffer = flash_make_buffer(value, padded * D * 2);
    FlashFragment q[F];
#pragma unroll
    for (int d = 0; d < F; ++d) {
        q[d] = {};
        if (static_cast<unsigned>(first_query + lane % 16) < tq)
            q[d] = flash_fragment(query + std::size_t(first_query + lane % 16) * D + d * 16);
    }
    const unsigned select_even = lane < 16 ? 0x05040100U : 0x01000504U;
    const unsigned select_odd = lane < 16 ? 0x07060302U : 0x03020706U;
    uint4 key_stage[kPerThread], value_stage[kPerThread];
    auto fetch = [&](unsigned base) {
#pragma unroll
        for (int z = 0; z < kPerThread; ++z) {
            const int idx = tid + z * 256;
            if (idx < kVectors) {
                const int kr = idx / (D / 8), kd = (idx % (D / 8)) * 8;
                key_stage[z] = flash_load(key_buffer, ((base + kr) * D + kd) * 2);
                const int vd = idx / 4, vk = (idx % 4) * 8;
                value_stage[z] = flash_load(value_buffer, (vd * padded + base + vk) * 2);
            }
        }
    };
    auto stash = [&](int buffer) {
#pragma unroll
        for (int z = 0; z < kPerThread; ++z) {
            const int idx = tid + z * 256;
            if (idx < kVectors) {
                const int kr = idx / (D / 8), kd = (idx % (D / 8)) * 8;
                *reinterpret_cast<uint4*>(staged_key[buffer][kr] + kd) = key_stage[z];
                const int vd = idx / 4, vk = (idx % 4) * 8;
                *reinterpret_cast<uint4*>(staged_value[buffer][vd] + vk) = value_stage[z];
            }
        }
    };
    fetch(0);
    stash(0);
    __syncthreads();

    FlashAcc result[F]{};
    float maximum = -INFINITY, sum = 0.f;
    const unsigned tiles = (tk + 31) / 32;
    for (unsigned tile = 0; tile < tiles; ++tile) {
        const int buffer = tile & 1;
        const unsigned base = tile * 32;
        if (tile + 1 < tiles) fetch(base + 32);
        FlashAcc scores[2]{};
#pragma unroll
        for (int d = 0; d < F; ++d) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const FlashFragment k = flash_fragment(staged_key[buffer][half * 16 + lane % 16] + d * 16);
                scores[half] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k, q[d], scores[half]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (base + 32 > tk) {
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (base + half * 16 + 2 * i + lane / 16 >= tk) scores[half][i] = -INFINITY;
        }
        float top = scores[0][0];
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
            for (int i = 0; i < 8; ++i) top = fmaxf(top, scores[half][i]);
        top = fmaxf(top, __uint_as_float(flash_swap(__float_as_uint(top)))) * scale_log2;
        if (!__all(top <= maximum + kFlashSlack)) {
            const float next = fmaxf(maximum, top);
            const float correction = __builtin_amdgcn_exp2f(maximum - next);
            maximum = next;
            sum *= correction;
#pragma unroll
            for (int d = 0; d < F; ++d) result[d] *= correction;
        }
        FlashWords probabilities[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const float p0 = __builtin_amdgcn_exp2f(__builtin_fmaf(scores[half][2 * a], scale_log2, -maximum));
                const float p1 = __builtin_amdgcn_exp2f(__builtin_fmaf(scores[half][2 * a + 1], scale_log2, -maximum));
                sum += p0 + p1;
                const unsigned own = flash_pack(p0, p1);
                const unsigned peer = flash_swap(own);
                probabilities[half][2 * a] = __builtin_amdgcn_perm(peer, own, select_even);
                probabilities[half][2 * a + 1] = __builtin_amdgcn_perm(peer, own, select_odd);
            }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const auto p = __builtin_bit_cast(FlashFragment, probabilities[half]);
#pragma unroll
            for (int d = 0; d < F; ++d) {
                const FlashFragment v = flash_fragment(staged_value[buffer][d * 16 + lane % 16] + half * 16);
                result[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v, p, result[d]);
                if (d % 2 == 1) __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (tile + 1 < tiles) stash(buffer ^ 1);
        __syncthreads();
    }
    sum += __uint_as_float(flash_swap(__float_as_uint(sum)));
    const unsigned row = static_cast<unsigned>(first_query + lane % 16);
    if (row < tq) {
        const float reciprocal = 1.f / sum;
        float* o = out + std::size_t(row) * out_stride + std::size_t(head) * D;
#pragma unroll
        for (int d = 0; d < F; ++d)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[d * 16 + 2 * i + lane / 16] = result[d][i] * reciprocal;
    }
}

// dst[h][r][c] = half(src[r * stride + h * d + c])
__global__ void FlashPackRowsKernel(const float* src, int stride, unsigned rows, int d, std::size_t n, std::uint16_t* dst) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const std::size_t c = i % d, r = (i / d) % rows, h = i / (static_cast<std::size_t>(d) * rows);
    dst[i] = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(src[r * stride + h * d + c]));
}
// dst[h][c][r] = half(src[r * stride + h * d + c]) for r < rows, 0 up to `padded`.
__global__ void FlashPackValuesKernel(const float* src, int stride, unsigned rows, unsigned padded, int d, std::size_t n,
                                      std::uint16_t* dst) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const std::size_t r = i % padded, c = (i / padded) % d, h = i / (static_cast<std::size_t>(padded) * d);
    const float v = r < rows ? src[r * stride + h * d + c] : 0.f;
    dst[i] = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(v));
}

bool flash_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("HI3D_ATTN");
        return !(e && std::string(e) == "gemm");
    }();
    return on;
}

void flash_attention(Context& c, const AttentionArgs& a) {
    constexpr int D = 96;
    const unsigned tq = static_cast<unsigned>(a.tq), tk = static_cast<unsigned>(a.tk), H = static_cast<unsigned>(a.heads);
    const unsigned padded = flash_padded(tk);
    const std::size_t nq = std::size_t(H) * tq * D, nk = std::size_t(H) * tk * D, nv = std::size_t(H) * padded * D;
    c.attn_half().reserve(nq + nk + nv);
    auto* qh = c.attn_half().data();
    auto* kh = qh + nq;
    auto* vh = kh + nk;
    FlashPackRowsKernel<<<blocks_for(nq), kThreads>>>(a.q, a.q_stride, tq, D, nq, qh);
    FlashPackRowsKernel<<<blocks_for(nk), kThreads>>>(a.k, a.kv_stride, tk, D, nk, kh);
    FlashPackValuesKernel<<<blocks_for(nv), kThreads>>>(a.v, a.kv_stride, tk, padded, D, nv, vh);
    launched("flash pack");
    const float scale_log2 = a.scale * 1.4426950408889634f;
    const unsigned blocks = (tq + kFlashQueries - 1) / kFlashQueries;
    const std::uint64_t pairs = std::uint64_t{kFlashQueries} * tk * H;
    unsigned per_launch = static_cast<unsigned>(
        std::min<std::uint64_t>(blocks, std::max<std::uint64_t>(1, kFlashMaxPairs / std::max<std::uint64_t>(1, pairs))));
    const unsigned launches = (blocks + per_launch - 1) / per_launch;
    per_launch = (blocks + launches - 1) / launches;
    for (unsigned first = 0; first < blocks; first += per_launch) {
        const unsigned count = std::min(per_launch, blocks - first);
        FlashAttentionKernel<D><<<dim3(count, H), 256>>>(qh, kh, vh, a.out, a.out_stride, tq, tk, first, scale_log2);
        launched("flash attention");
    }
}

// y[m, out] (+)= x[m, in] * W for F32 weights (col-major view: Y^T = Wt^T... see hip_ops.hpp).
void gemm_f32(Context& c, const float* x, int m, const Linear& l, float* y, float beta) {
    const float one = 1.f;
    check_blas(rocblas_sgemm(handle(c), rocblas_operation_none, rocblas_operation_none, l.out, m, l.in, &one, l.w32.data(),
                             l.out, x, l.in, &beta, y, l.out),
               "sgemm");
}
// ---- F16 x F16 GEMM with F32 accumulation, kernel chosen per shape by measurement ----
// C (F32, column-major m x n, ldc; batch stride sc) = op(A) B + beta C, A / B F16.
// Candidates: rocBLAS gemm_ex with an F32 result (the old path), and - where an F16
// result is acceptable (Linear outputs, attention P V; PyTorch autocast does the same)
// - rocBLAS / hipBLASLt with an F16 result added into C, plus hipBLASLt's heuristic
// candidates for both result types. On gfx1151 the F32-result kernels are several times
// slower (see qwen_image_21/hip/blas.cpp). Each new shape is timed once (one warm-up, one
// or two timed runs into scratch buffers) and the fastest kept for the process.
// HI3D_GEMM=rocblas forces the old path (A/B measurements).
struct HalfGemm {
    bool trans_a = false;
    int m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0, batch = 1;
    long long sa = 0, sb = 0, sc = 0;
    bool half_out_ok = false;
    auto key() const { return std::make_tuple(trans_a, m, n, k, lda, ldb, ldc, batch, sa, sb, sc, half_out_ok); }
};
enum class GemmKind { kRocF32, kRocF16, kLtF32, kLtF16 };
const char* kind_name(GemmKind k) {
    switch (k) {
        case GemmKind::kRocF32: return "rocBLAS F32-out";
        case GemmKind::kRocF16: return "rocBLAS F16-out";
        case GemmKind::kLtF32: return "hipBLASLt F32-out";
        case GemmKind::kLtF16: return "hipBLASLt F16-out";
    }
    return "?";
}
struct LtDesc {
    hipblasLtMatmulDesc_t op{};
    hipblasLtMatrixLayout_t a{}, b{}, c32{}, c16{};
};
struct GemmChoice {
    GemmKind kind = GemmKind::kRocF32;
    hipblasLtMatmulAlgo_t algo{};
    std::shared_ptr<LtDesc> lt;
    double ms = 0, roc_ms = 0;
    int candidates = 0;
};
std::mutex g_tune_mu;
std::map<decltype(HalfGemm{}.key()), GemmChoice> g_choices;
hipblasLtHandle_t g_lt = nullptr;
double g_tune_seconds = 0;

bool force_rocblas() {
    static const bool f = [] {
        const char* e = std::getenv("HI3D_GEMM");
        return e && std::string(e) == "rocblas";
    }();
    return f;
}

std::shared_ptr<LtDesc> make_lt(const HalfGemm& g) {
    if (!g_lt && hipblasLtCreate(&g_lt) != HIPBLAS_STATUS_SUCCESS) {
        g_lt = nullptr;
        return nullptr;
    }
    std::shared_ptr<LtDesc> d(new LtDesc, [](LtDesc* p) {
        if (p->c16) (void)hipblasLtMatrixLayoutDestroy(p->c16);
        if (p->c32) (void)hipblasLtMatrixLayoutDestroy(p->c32);
        if (p->b) (void)hipblasLtMatrixLayoutDestroy(p->b);
        if (p->a) (void)hipblasLtMatrixLayoutDestroy(p->a);
        if (p->op) (void)hipblasLtMatmulDescDestroy(p->op);
        delete p;
    });
    bool ok = hipblasLtMatmulDescCreate(&d->op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS;
    const hipblasOperation_t ta = g.trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    ok = ok && hipblasLtMatmulDescSetAttribute(d->op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == HIPBLAS_STATUS_SUCCESS;
    // Stored shapes (column-major): A is k x m when transposed, else m x k.
    ok = ok && hipblasLtMatrixLayoutCreate(&d->a, HIP_R_16F, g.trans_a ? g.k : g.m, g.trans_a ? g.m : g.k, g.lda) ==
                   HIPBLAS_STATUS_SUCCESS;
    ok = ok && hipblasLtMatrixLayoutCreate(&d->b, HIP_R_16F, g.k, g.n, g.ldb) == HIPBLAS_STATUS_SUCCESS;
    ok = ok && hipblasLtMatrixLayoutCreate(&d->c32, HIP_R_32F, g.m, g.n, g.ldc) == HIPBLAS_STATUS_SUCCESS;
    ok = ok && hipblasLtMatrixLayoutCreate(&d->c16, HIP_R_16F, g.m, g.n, g.m) == HIPBLAS_STATUS_SUCCESS;
    if (ok && g.batch > 1) {
        const std::int64_t s16 = static_cast<std::int64_t>(g.m) * g.n;
        const std::pair<hipblasLtMatrixLayout_t, std::int64_t> ls[4] = {
            {d->a, g.sa}, {d->b, g.sb}, {d->c32, g.sc}, {d->c16, s16}};
        for (const auto& [layout, stride] : ls) {
            ok = ok && hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &g.batch,
                                                         sizeof(g.batch)) == HIPBLAS_STATUS_SUCCESS;
            ok = ok && hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                                                         sizeof(stride)) == HIPBLAS_STATUS_SUCCESS;
        }
    }
    return ok ? d : nullptr;
}

std::vector<hipblasLtMatmulAlgo_t> lt_candidates(const LtDesc& d, bool half_out, int want) {
    std::vector<hipblasLtMatmulAlgo_t> out;
    hipblasLtMatmulPreference_t pref{};
    if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) return out;
    const std::size_t workspace = 0;
    (void)hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
                                                sizeof(workspace));
    std::array<hipblasLtMatmulHeuristicResult_t, 16> r{};
    int count = 0;
    const hipblasLtMatrixLayout_t c = half_out ? d.c16 : d.c32;
    if (hipblasLtMatmulAlgoGetHeuristic(g_lt, d.op, d.a, d.b, c, c, pref, std::min<int>(want, 16), r.data(), &count) ==
        HIPBLAS_STATUS_SUCCESS)
        for (int i = 0; i < count; ++i)
            if (r[static_cast<std::size_t>(i)].state == HIPBLAS_STATUS_SUCCESS &&
                r[static_cast<std::size_t>(i)].workspaceSize == 0)
                out.push_back(r[static_cast<std::size_t>(i)].algo);
    (void)hipblasLtMatmulPreferenceDestroy(pref);
    return out;
}

// One run of a candidate; false = the library refused (no throw).
bool run_choice(Context& c, const HalfGemm& g, const GemmChoice& ch, const __half* a, const __half* b, float* cmat,
                float beta, __half* d16) {
    const float one = 1.f, zero = 0.f;
    const rocblas_operation ta = g.trans_a ? rocblas_operation_transpose : rocblas_operation_none;
    const std::size_t total = static_cast<std::size_t>(g.m) * g.n * g.batch;
    switch (ch.kind) {
        case GemmKind::kRocF32:
            return rocblas_gemm_strided_batched_ex(handle(c), ta, rocblas_operation_none, g.m, g.n, g.k, &one, a,
                                                   rocblas_datatype_f16_r, g.lda, g.sa, b, rocblas_datatype_f16_r, g.ldb,
                                                   g.sb, &beta, cmat, rocblas_datatype_f32_r, g.ldc, g.sc, cmat,
                                                   rocblas_datatype_f32_r, g.ldc, g.sc, g.batch, rocblas_datatype_f32_r,
                                                   rocblas_gemm_algo_standard, 0, 0) == rocblas_status_success;
        case GemmKind::kRocF16: {
            const rocblas_stride s16 = static_cast<rocblas_stride>(g.m) * g.n;
            if (rocblas_gemm_strided_batched_ex(handle(c), ta, rocblas_operation_none, g.m, g.n, g.k, &one, a,
                                                rocblas_datatype_f16_r, g.lda, g.sa, b, rocblas_datatype_f16_r, g.ldb, g.sb,
                                                &zero, d16, rocblas_datatype_f16_r, g.m, s16, d16, rocblas_datatype_f16_r,
                                                g.m, s16, g.batch, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0,
                                                0) != rocblas_status_success)
                return false;
            AddHalfKernel<<<blocks_for(total), kThreads>>>(cmat, g.ldc, g.sc, d16, g.m, g.n, total, beta);
            return hipGetLastError() == hipSuccess;
        }
        case GemmKind::kLtF32:
            return hipblasLtMatmul(g_lt, ch.lt->op, &one, a, ch.lt->a, b, ch.lt->b, &beta, cmat, ch.lt->c32, cmat,
                                   ch.lt->c32, &ch.algo, nullptr, 0, nullptr) == HIPBLAS_STATUS_SUCCESS;
        case GemmKind::kLtF16:
            if (hipblasLtMatmul(g_lt, ch.lt->op, &one, a, ch.lt->a, b, ch.lt->b, &zero, d16, ch.lt->c16, d16, ch.lt->c16,
                                &ch.algo, nullptr, 0, nullptr) != HIPBLAS_STATUS_SUCCESS)
                return false;
            AddHalfKernel<<<blocks_for(total), kThreads>>>(cmat, g.ldc, g.sc, d16, g.m, g.n, total, beta);
            return hipGetLastError() == hipSuccess;
    }
    return false;
}

GemmChoice tune(Context& c, const HalfGemm& g, const __half* a, const __half* b) {
    const double t_start = now_s();
    std::vector<GemmChoice> cand;
    cand.push_back(GemmChoice{});   // rocBLAS F32-out
    if (g.half_out_ok) {
        GemmChoice r;
        r.kind = GemmKind::kRocF16;
        cand.push_back(r);
    }
    if (auto lt = make_lt(g)) {
        for (const auto& al : lt_candidates(*lt, false, 6)) {
            GemmChoice x;
            x.kind = GemmKind::kLtF32;
            x.algo = al;
            x.lt = lt;
            cand.push_back(x);
        }
        if (g.half_out_ok)
            for (const auto& al : lt_candidates(*lt, true, 6)) {
                GemmChoice x;
                x.kind = GemmKind::kLtF16;
                x.algo = al;
                x.lt = lt;
                cand.push_back(x);
            }
    }
    // Scratch result buffers: C may already hold the bias.
    const std::size_t c_elems = static_cast<std::size_t>(g.batch - 1) * static_cast<std::size_t>(g.sc) +
                                static_cast<std::size_t>(g.n - 1) * g.ldc + g.m;
    F32 cbuf(c_elems), cref(c_elems);
    F16 dbuf(g.half_out_ok ? static_cast<std::size_t>(g.m) * g.n * g.batch : 1);
    Array<unsigned> diff(2);
    fill(cbuf.data(), 0.f, c_elems);   // the ldc gaps stay 0 in both
    fill(cref.data(), 0.f, c_elems);
    bool have_ref = false;
    auto* d16 = reinterpret_cast<__half*>(dbuf.data());
    hipEvent_t e0, e1;
    check(hipEventCreate(&e0), "event");
    check(hipEventCreate(&e1), "event");
    GemmChoice best;
    best.ms = 1e30;
    double roc_ms = 0;
    for (GemmChoice& ch : cand) {
        if (!run_choice(c, g, ch, a, b, cbuf.data(), 0.f, d16)) {
            (void)hipGetLastError();
            continue;
        }
        (void)hipDeviceSynchronize();
        float ms = 0;
        int runs = 0;
        double total = 0;
        bool ok = true;
        do {
            (void)hipEventRecord(e0, nullptr);
            ok = run_choice(c, g, ch, a, b, cbuf.data(), 0.f, d16);
            (void)hipEventRecord(e1, nullptr);
            (void)hipEventSynchronize(e1);
            (void)hipEventElapsedTime(&ms, e0, e1);
            total += ms;
            ++runs;
        } while (ok && runs < 2 && total < 20.0);
        if (!ok) {
            (void)hipGetLastError();
            continue;
        }
        ch.ms = total / runs;
        // Every candidate must reproduce the rocBLAS F32-result GEMM (first in the list):
        // a library kernel that mishandles the strides / batches is dropped.
        if (ch.kind == GemmKind::kRocF32) {
            roc_ms = ch.ms;
            check(hipMemcpy(cref.data(), cbuf.data(), c_elems * sizeof(float), hipMemcpyDeviceToDevice), "tune copy");
            have_ref = true;
        } else if (have_ref) {
            const unsigned zero2[2] = {0u, 0u};
            check(hipMemcpy(diff.data(), zero2, sizeof zero2, hipMemcpyHostToDevice), "tune diff");
            MaxDiffKernel<<<blocks_for(c_elems), kThreads>>>(cbuf.data(), cref.data(), c_elems, diff.data());
            unsigned h[2];
            check(hipMemcpy(h, diff.data(), sizeof h, hipMemcpyDeviceToHost), "tune diff");
            float dmax, rmax;
            std::memcpy(&dmax, &h[0], 4);
            std::memcpy(&rmax, &h[1], 4);
            if (!(dmax <= 2e-2f * rmax + 1e-6f)) continue;
        }
        if (ch.ms < best.ms) best = ch;
    }
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    best.roc_ms = roc_ms;
    best.candidates = static_cast<int>(cand.size());
    g_tune_seconds += now_s() - t_start;
    if (g_prof) prof_add("(gemm tuning, inside the ops)", now_s() - t_start);
    return best;
}

void gemm_half(Context& c, const HalfGemm& g, const __half* a, const __half* b, float* cmat, float beta) {
    GemmChoice ch;
    if (!force_rocblas()) {
        std::lock_guard<std::mutex> lock(g_tune_mu);
        auto it = g_choices.find(g.key());
        if (it == g_choices.end()) it = g_choices.emplace(g.key(), tune(c, g, a, b)).first;
        ch = it->second;
    }
    __half* d16 = nullptr;
    if (ch.kind == GemmKind::kRocF16 || ch.kind == GemmKind::kLtF16) {
        c.out_half().reserve(static_cast<std::size_t>(g.m) * g.n * g.batch);
        d16 = reinterpret_cast<__half*>(c.out_half().data());
    }
    if (!run_choice(c, g, ch, a, b, cmat, beta, d16)) throw std::runtime_error(std::string("Hi3D GEMM ") + kind_name(ch.kind));
}

// y[m, out] (+)= x[m, in] * W, W F16 [in, out] (column-major out x in).
void gemm_f16(Context& c, const __half* x, int m, const Linear& l, float* y, float beta) {
    HalfGemm g;
    g.m = l.out;
    g.n = m;
    g.k = l.in;
    g.lda = l.out;
    g.ldb = l.in;
    g.ldc = l.out;
    g.half_out_ok = true;
    gemm_half(c, g, reinterpret_cast<const __half*>(l.w16.data()), x, y, beta);
}
void prepare_output(const Linear& l, int m, float* y, bool accumulate) {
    const std::size_t n = static_cast<std::size_t>(m) * l.out;
    if (accumulate) {
        if (l.bias.size()) {
            AddVectorKernel<<<blocks_for(n), kThreads>>>(y, l.bias.data(), n, l.out);
            launched("bias add");
        }
    } else if (l.bias.size()) {
        BroadcastRowsKernel<<<blocks_for(n), kThreads>>>(y, l.bias.data(), n, l.out);
        launched("bias broadcast");
    }
}

}  // namespace

// Caching allocator: the DiT / IO blocks allocate their temporaries per call (hundreds of
// thousands of hipMalloc / hipFree per job, and hipFree waits for the device). Freed
// blocks are kept by rounded size up to kCacheLimit; a failed hipMalloc empties the cache
// and retries; the runner calls trim_cache() after unloading a model and after a job.
namespace {
constexpr std::size_t kCacheLimit = std::size_t{2} << 30;
std::mutex g_alloc_mu;
std::multimap<std::size_t, void*> g_free_blocks;
std::unordered_map<void*, std::size_t> g_block_size;
std::size_t g_cached = 0;

std::size_t round_bytes(std::size_t b) {
    const std::size_t g = b >= (std::size_t{1} << 20) ? (std::size_t{64} << 10) : 256;
    return (b + g - 1) / g * g;
}
void trim_locked() {
    for (auto& [size, p] : g_free_blocks) (void)hipFree(p);
    g_free_blocks.clear();
    g_cached = 0;
}
}  // namespace

void* device_alloc(std::size_t bytes) {
    const std::size_t size = round_bytes(std::max<std::size_t>(bytes, 1));
    std::lock_guard<std::mutex> lock(g_alloc_mu);
    if (auto it = g_free_blocks.find(size); it != g_free_blocks.end()) {
        void* p = it->second;
        g_free_blocks.erase(it);
        g_cached -= size;
        return p;
    }
    void* p = nullptr;
    const double t0 = g_prof ? now_s() : 0.0;
    if (hipMalloc(&p, size) != hipSuccess) {
        (void)hipGetLastError();
        trim_locked();
        check(hipMalloc(&p, size), ("hipMalloc " + std::to_string(bytes >> 20) + " MiB").c_str());
    }
    if (g_prof) prof_add("(hipMalloc, inside the ops)", now_s() - t0);
    g_block_size[p] = size;
    return p;
}
void device_free(void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(g_alloc_mu);
    auto it = g_block_size.find(p);
    if (it == g_block_size.end()) {
        (void)hipFree(p);
        return;
    }
    const std::size_t size = it->second;
    if (g_cached + size <= kCacheLimit) {
        g_free_blocks.emplace(size, p);
        g_cached += size;
    } else {
        g_block_size.erase(it);
        (void)hipFree(p);
    }
}
void trim_cache() {
    std::lock_guard<std::mutex> lock(g_alloc_mu);
    for (auto& [size, p] : g_free_blocks) g_block_size.erase(p);
    trim_locked();
}
std::size_t cached_bytes() {
    std::lock_guard<std::mutex> lock(g_alloc_mu);
    return g_cached;
}

ProfileScope::ProfileScope(const char* name) : name_(name) {
    if (!g_prof) return;
    counted_ = true;
    on_ = g_prof_depth++ == 0;
    if (on_) {
        (void)hipDeviceSynchronize();
        t0_ = now_s();
    }
}
ProfileScope::~ProfileScope() {
    if (!counted_) return;
    --g_prof_depth;
    if (on_) {
        (void)hipDeviceSynchronize();
        prof_add(name_, now_s() - t0_);
    }
}
void profile_enable(bool on) { g_prof = on; }
std::vector<ProfileLine> profile_take() {
    std::lock_guard<std::mutex> lock(g_prof_mu);
    std::vector<ProfileLine> out;
    for (const auto& [name, v] : g_prof_acc) out.push_back(ProfileLine{name, v.first, v.second});
    g_prof_acc.clear();
    std::sort(out.begin(), out.end(), [](const ProfileLine& a, const ProfileLine& b) { return a.seconds > b.seconds; });
    return out;
}
std::vector<std::string> gemm_tuning_report() {
    std::lock_guard<std::mutex> lock(g_tune_mu);
    std::vector<std::string> out;
    char buf[256];
    std::snprintf(buf, sizeof buf, "GEMM tuning total %.2f s, %zu shapes%s", g_tune_seconds, g_choices.size(),
                  force_rocblas() ? " (HI3D_GEMM=rocblas: not used)" : "");
    out.push_back(buf);
    for (const auto& [key, ch] : g_choices) {
        const auto& [ta, m, n, k, lda, ldb, ldc, batch, sa, sb, sc, half_ok] = key;
        (void)lda; (void)ldb; (void)ldc; (void)sa; (void)sb; (void)sc;
        std::snprintf(buf, sizeof buf, "  %s m %d n %d k %d batch %d%s: %s %.3f ms (rocBLAS F32-out %.3f ms, %d candidates)",
                      ta ? "T" : "N", m, n, k, batch, half_ok ? "" : " (F32 result)", kind_name(ch.kind), ch.ms, ch.roc_ms,
                      ch.candidates);
        out.push_back(buf);
    }
    return out;
}
void upload_bytes(void* dst, const void* src, std::size_t bytes) {
    ProfileScope prof("host -> device copies");
    check(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "upload");
}
void download_bytes(void* dst, const void* src, std::size_t bytes) {
    ProfileScope prof("device -> host copies");
    check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), "download");
}
void synchronize() {
    ProfileScope prof("synchronize");
    check(hipDeviceSynchronize(), "synchronize");
}
std::size_t device_free_bytes() {
    std::size_t f = 0, t = 0;
    (void)hipMemGetInfo(&f, &t);
    return f;
}

void make_linear(Linear* l, const std::vector<float>& wt, const std::vector<float>& b, int in, int out, bool half) {
    l->in = in;
    l->out = out;
    l->half = half;
    if (half) {
        std::vector<std::uint16_t> h(wt.size());
        for (std::size_t i = 0; i < wt.size(); ++i) {
            const __half v = __float2half(wt[i]);
            h[i] = *reinterpret_cast<const std::uint16_t*>(&v);
        }
        l->w16.upload(h);
        l->w32.reset();
    } else {
        l->w32.upload(wt);
        l->w16.reset();
    }
    if (b.empty()) l->bias.reset();
    else l->bias.upload(b);
}

std::unique_ptr<Context> Context::Create(std::string* error) {
    std::unique_ptr<Context> c(new Context());
    rocblas_handle h = nullptr;
    if (rocblas_create_handle(&h) != rocblas_status_success) {
        if (error) *error = "Hi3D: rocBLAS handle";
        return nullptr;
    }
    c->blas_ = h;
    return c;
}
Context::~Context() {
    if (blas_) rocblas_destroy_handle(static_cast<rocblas_handle>(blas_));
}
std::size_t Context::gather_rows(int k) const {
    constexpr std::size_t kBudget = 256u << 20;   // bytes of one im2col / half block
    return std::max<std::size_t>(64, kBudget / (static_cast<std::size_t>(k) * 4));
}

void linear(Context& c, const float* x, int m, const Linear& l, float* y, bool accumulate) {
    if (m == 0) return;
    ProfileScope prof(l.half ? "linear F16 weights (to-half + GEMM)" : "linear F32 weights (sgemm)");
    prepare_output(l, m, y, accumulate);
    const float beta = (accumulate || l.bias.size()) ? 1.f : 0.f;
    if (!l.half) {
        gemm_f32(c, x, m, l, y, beta);
        return;
    }
    const std::size_t rows = c.gather_rows(l.in);
    for (std::size_t r0 = 0; r0 < static_cast<std::size_t>(m); r0 += rows) {
        const int r = static_cast<int>(std::min(rows, static_cast<std::size_t>(m) - r0));
        const std::size_t n = static_cast<std::size_t>(r) * l.in;
        c.half_scratch().reserve(n);
        auto* hx = reinterpret_cast<__half*>(c.half_scratch().data());
        ToHalfKernel<<<blocks_for(n), kThreads>>>(x + r0 * l.in, hx, n);
        launched("to half");
        gemm_f16(c, hx, r, l, y + r0 * l.out, beta);
    }
}

void sparse_conv3(Context& c, const float* x, int n, int ci, const std::int32_t* nbr, const Linear& l, float* y) {
    if (n == 0) return;
    if (l.in != 27 * ci) throw std::runtime_error("Hi3D conv: weight is not [27*ci, co]");
    ProfileScope prof("sparse conv 3^3 (gather + GEMM)");
    prepare_output(l, n, y, false);
    const float beta = l.bias.size() ? 1.f : 0.f;
    const std::size_t rows = c.gather_rows(l.in);
    for (std::size_t r0 = 0; r0 < static_cast<std::size_t>(n); r0 += rows) {
        const int r = static_cast<int>(std::min(rows, static_cast<std::size_t>(n) - r0));
        const std::size_t cnt = static_cast<std::size_t>(r) * l.in;
        if (l.half) {
            c.half_scratch().reserve(cnt);
            auto* col = reinterpret_cast<__half*>(c.half_scratch().data());
            GatherKernel<__half><<<blocks_for(cnt), kThreads>>>(x, nbr, static_cast<int>(r0), r, ci, col);
            launched("gather f16");
            gemm_f16(c, col, r, l, y + r0 * l.out, beta);
        } else {
            c.f32_scratch().reserve(cnt);
            float* col = c.f32_scratch().data();
            GatherKernel<float><<<blocks_for(cnt), kThreads>>>(x, nbr, static_cast<int>(r0), r, ci, col);
            launched("gather f32");
            gemm_f32(c, col, r, l, y + r0 * l.out, beta);
        }
    }
}

void layer_norm(const float* x, int rows, int cols, const float* w, const float* b, float eps, float* y) {
    ProfileScope prof("layer norm");
    if (rows == 0) return;
    LayerNormKernel<<<rows, kThreads>>>(x, cols, w, b, eps, y);
    launched("layer norm");
}

void group_norm_points(const float* x, std::size_t n, int c, int groups, const float* w, const float* b, float eps,
                       float* y) {
    ProfileScope prof("group norm");
    Array<double> sums(64);
    std::vector<double> zero(64, 0.0);
    sums.upload(zero);
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(4096, blocks_for(n * c)));
    GroupStatsKernel<<<std::max(1u, grid), kThreads>>>(x, n, c, groups, sums.data());
    launched("group stats");
    const std::vector<double> h = sums.download();
    const int cp = c / groups;
    const double count = static_cast<double>(n) * cp + eps;
    std::vector<float> mean(static_cast<std::size_t>(groups)), inv(static_cast<std::size_t>(groups));
    for (int g = 0; g < groups; ++g) {
        const double m = h[static_cast<std::size_t>(g)] / count;
        const double var = h[32 + static_cast<std::size_t>(g)] / count - m * m;
        mean[static_cast<std::size_t>(g)] = static_cast<float>(m);
        inv[static_cast<std::size_t>(g)] = static_cast<float>(1.0 / std::sqrt(std::max(var, 0.0) + eps));
    }
    F32 dm, di;
    dm.upload(mean);
    di.upload(inv);
    GroupApplyKernel<<<blocks_for(n * c), kThreads>>>(x, n, c, cp, dm.data(), di.data(), w, b, y);
    launched("group apply");
    synchronize();   // dm / di go out of scope
}

void silu(float* x, std::size_t n) {
    ProfileScope prof("activations");
    if (n) SiluKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("silu");
}
void gelu_tanh(float* x, std::size_t n) {
    ProfileScope prof("activations");
    if (n) GeluTanhKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("gelu tanh");
}
void gelu_erf(float* x, std::size_t n) {
    ProfileScope prof("activations");
    if (n) GeluErfKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("gelu erf");
}
void quick_gelu(float* x, std::size_t n) {
    ProfileScope prof("activations");
    if (n) QuickGeluKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("quick gelu");
}
void tanh_inplace(float* x, std::size_t n) {
    ProfileScope prof("activations");
    if (n) TanhKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("tanh");
}
void modulate(float* x, int rows, int cols, const float* shift, const float* scale) {
    ProfileScope prof("modulate / gated add");
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    if (n) ModulateKernel<<<blocks_for(n), kThreads>>>(x, n, cols, shift, scale);
    launched("modulate");
}
void add_gated(float* x, const float* y, std::size_t n, int cols, const float* gate) {
    ProfileScope prof("modulate / gated add");
    if (n) AddGatedKernel<<<blocks_for(n), kThreads>>>(x, y, n, cols, gate);
    launched("add gated");
}
void add_vector(float* x, const float* v, std::size_t n, int cols) {
    ProfileScope prof("modulate / gated add");
    if (n) AddVectorKernel<<<blocks_for(n), kThreads>>>(x, v, n, cols);
    launched("add vector");
}
void copy(float* d, const float* s, std::size_t n) {
    ProfileScope prof("copy / gather / scatter");
    if (n) CopyKernel<<<blocks_for(n), kThreads>>>(d, s, n);
    launched("copy");
}
void fill(float* d, float v, std::size_t n) {
    ProfileScope prof("copy / gather / scatter");
    if (n) FillKernel<<<blocks_for(n), kThreads>>>(d, v, n);
    launched("fill");
}
void copy_columns(float* dst, int dst_cols, int off, const float* src, int w, int rows) {
    ProfileScope prof("copy / gather / scatter");
    const std::size_t n = static_cast<std::size_t>(rows) * w;
    if (n) CopyColumnsKernel<<<blocks_for(n), kThreads>>>(dst, dst_cols, off, src, w, n);
    launched("copy columns");
}
void gather_rows(const float* src, int cols, const std::int32_t* index, int rows, float* dst) {
    ProfileScope prof("copy / gather / scatter");
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    if (n) GatherRowsKernel<<<blocks_for(n), kThreads>>>(src, cols, index, n, dst);
    launched("gather rows");
}
void scatter_mean(const float* fine, int cols, const std::int32_t* index, int rows, const float* inv_count, int coarse_rows,
                  float* coarse) {
    ProfileScope prof("copy / gather / scatter");
    const std::size_t nc = static_cast<std::size_t>(coarse_rows) * cols, nf = static_cast<std::size_t>(rows) * cols;
    fill(coarse, 0.f, nc);
    if (nf) ScatterAddKernel<<<blocks_for(nf), kThreads>>>(fine, cols, index, nf, coarse);
    launched("scatter add");
    if (nc) ScaleRowsKernel<<<blocks_for(nc), kThreads>>>(coarse, inv_count, nc, cols);
    launched("scale rows");
}
void rope_rms(float* qkv, int n, int width, int heads, const float* cs, const float* sn, const float* qg, const float* kg) {
    ProfileScope prof("rope + rms norm");
    if (n == 0) return;
    if (width / heads > 128) throw std::runtime_error("Hi3D rope_rms: head dim > 128");
    RopeRmsKernel<<<dim3(static_cast<unsigned>(n), static_cast<unsigned>(heads), 2), 64>>>(qkv, width, heads, cs, sn, qg, kg);
    launched("rope rms");
}
void l2_normalize_rows(float* x, int rows, int cols) {
    ProfileScope prof("l2 rows");
    if (rows) L2RowsKernel<<<rows, kThreads>>>(x, cols);
    launched("l2 rows");
}
void attention(const AttentionArgs& a) {
    if (a.tq == 0) return;
    ProfileScope prof("attention, tiled kernel (decoder windows)");
    if (a.d > 128) throw std::runtime_error("Hi3D attention: head dim > 128");
    AttentionKernel<<<dim3(static_cast<unsigned>(a.tq), static_cast<unsigned>(a.heads)), kAttnThreads>>>(a);
    launched("attention");
}

void attention(Context& c, const AttentionArgs& a) {
    if (a.tq == 0) return;
    if (a.q_index || a.k_index || a.k_begin || a.k_count || a.tk == 0) {
        attention(a);
        return;
    }
    if (a.half && a.fused && a.d == 96 && flash_enabled()) {
        ProfileScope prof("attention fused WMMA F16 (head 96)");
        flash_attention(c, a);
        return;
    }
    ProfileScope prof(a.half ? "attention dense F16 (GEMM - softmax - GEMM)" : "attention dense F32");
    const int H = a.heads, d = a.d, tq = a.tq, tk = a.tk, hd = H * d;
    // Query chunk: H * chunk * tk F32 scores within 256 MiB (multiple of 64 rows).
    constexpr std::size_t kScoreBytes = std::size_t{256} << 20;
    const std::size_t per_row = static_cast<std::size_t>(H) * tk;
    std::size_t chunk = std::max<std::size_t>(1, kScoreBytes / (per_row * sizeof(float)));
    if (chunk < static_cast<std::size_t>(tq) && chunk > 64) chunk -= chunk % 64;
    chunk = std::min<std::size_t>(chunk, static_cast<std::size_t>(tq));
    c.attn_scores().reserve(chunk * per_row);
    float* scores = c.attn_scores().data();
    const float one = 1.f, zero = 0.f;
    __half *qh = nullptr, *kh = nullptr, *vh = nullptr, *probs = nullptr;
    if (a.half) {
        const std::size_t nq = static_cast<std::size_t>(tq) * hd, nk = static_cast<std::size_t>(tk) * hd;
        c.attn_half().reserve(nq + 2 * nk);
        qh = reinterpret_cast<__half*>(c.attn_half().data());
        kh = qh + nq;
        vh = kh + nk;
        StridedToHalfKernel<<<blocks_for(nq), kThreads>>>(a.q, a.q_stride, hd, nq, qh);
        StridedToHalfKernel<<<blocks_for(nk), kThreads>>>(a.k, a.kv_stride, hd, nk, kh);
        StridedToHalfKernel<<<blocks_for(nk), kThreads>>>(a.v, a.kv_stride, hd, nk, vh);
        launched("attention to half");
        c.attn_probs().reserve(chunk * per_row);
        probs = reinterpret_cast<__half*>(c.attn_probs().data());
    }
    for (int i0 = 0; i0 < tq; i0 += static_cast<int>(chunk)) {
        const int cnt = std::min(static_cast<int>(chunk), tq - i0);
        const rocblas_stride cs = static_cast<rocblas_stride>(tk) * cnt;
        // Column-major S^T_h [tk, cnt] = K_h^T Q_h, heads as the batch (stride d).
        if (a.half) {
            HalfGemm g;   // scores stay F32 for the softmax
            g.trans_a = true;
            g.m = tk;
            g.n = cnt;
            g.k = d;
            g.lda = hd;
            g.ldb = hd;
            g.ldc = tk;
            g.batch = H;
            g.sa = d;
            g.sb = d;
            g.sc = cs;
            gemm_half(c, g, kh, qh + static_cast<std::size_t>(i0) * hd, scores, 0.f);
        } else {
            check_blas(rocblas_sgemm_strided_batched(handle(c), rocblas_operation_transpose, rocblas_operation_none, tk,
                                                     cnt, d, &one, a.k, a.kv_stride, d,
                                                     a.q + static_cast<std::size_t>(i0) * a.q_stride, a.q_stride, d,
                                                     &zero, scores, tk, cs, H),
                       "attention scores");
        }
        const unsigned rows = static_cast<unsigned>(H) * static_cast<unsigned>(cnt);
        if (a.half) SoftmaxRowsKernel<__half><<<rows, kThreads>>>(scores, probs, tk, a.scale);
        else SoftmaxRowsKernel<float><<<rows, kThreads>>>(scores, scores, tk, a.scale);
        launched("attention softmax");
        // out_h [d, cnt] (ld out_stride, head offset d) = V_h [d, tk] P_h [tk, cnt].
        float* out = a.out + static_cast<std::size_t>(i0) * a.out_stride;
        if (a.half) {
            HalfGemm g;
            g.m = d;
            g.n = cnt;
            g.k = tk;
            g.lda = hd;
            g.ldb = tk;
            g.ldc = a.out_stride;
            g.batch = H;
            g.sa = d;
            g.sb = cs;
            g.sc = d;
            g.half_out_ok = true;
            gemm_half(c, g, vh, probs, out, 0.f);
        } else {
            check_blas(rocblas_sgemm_strided_batched(handle(c), rocblas_operation_none, rocblas_operation_none, d, cnt,
                                                     tk, &one, a.v, a.kv_stride, d, scores, tk, cs, &zero, out,
                                                     a.out_stride, d, H),
                       "attention values");
        }
    }
}

}  // namespace gufo::hi3d::gpu
