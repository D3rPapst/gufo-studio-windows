// Hi3D: HIP building blocks (see hip_ops.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "src/models/hi3d/hip_ops.hpp"

namespace gufo::hi3d::gpu {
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

// y[m, out] (+)= x[m, in] * W for F32 weights (col-major view: Y^T = Wt^T... see hip_ops.hpp).
void gemm_f32(Context& c, const float* x, int m, const Linear& l, float* y, float beta) {
    const float one = 1.f;
    check_blas(rocblas_sgemm(handle(c), rocblas_operation_none, rocblas_operation_none, l.out, m, l.in, &one, l.w32.data(),
                             l.out, x, l.in, &beta, y, l.out),
               "sgemm");
}
void gemm_f16(Context& c, const __half* x, int m, const Linear& l, float* y, float beta) {
    const float one = 1.f;
    check_blas(rocblas_gemm_ex(handle(c), rocblas_operation_none, rocblas_operation_none, l.out, m, l.in, &one,
                               l.w16.data(), rocblas_datatype_f16_r, l.out, x, rocblas_datatype_f16_r, l.in, &beta, y,
                               rocblas_datatype_f32_r, l.out, y, rocblas_datatype_f32_r, l.out, rocblas_datatype_f32_r,
                               rocblas_gemm_algo_standard, 0, 0),
               "gemm_ex f16");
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

void* device_alloc(std::size_t bytes) {
    void* p = nullptr;
    check(hipMalloc(&p, bytes), ("hipMalloc " + std::to_string(bytes >> 20) + " MiB").c_str());
    return p;
}
void device_free(void* p) { (void)hipFree(p); }
void upload_bytes(void* dst, const void* src, std::size_t bytes) { check(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "upload"); }
void download_bytes(void* dst, const void* src, std::size_t bytes) {
    check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), "download");
}
void synchronize() { check(hipDeviceSynchronize(), "synchronize"); }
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
    if (rows == 0) return;
    LayerNormKernel<<<rows, kThreads>>>(x, cols, w, b, eps, y);
    launched("layer norm");
}

void group_norm_points(const float* x, std::size_t n, int c, int groups, const float* w, const float* b, float eps,
                       float* y) {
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
    if (n) SiluKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("silu");
}
void gelu_tanh(float* x, std::size_t n) {
    if (n) GeluTanhKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("gelu tanh");
}
void gelu_erf(float* x, std::size_t n) {
    if (n) GeluErfKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("gelu erf");
}
void quick_gelu(float* x, std::size_t n) {
    if (n) QuickGeluKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("quick gelu");
}
void tanh_inplace(float* x, std::size_t n) {
    if (n) TanhKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("tanh");
}
void modulate(float* x, int rows, int cols, const float* shift, const float* scale) {
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    if (n) ModulateKernel<<<blocks_for(n), kThreads>>>(x, n, cols, shift, scale);
    launched("modulate");
}
void add_gated(float* x, const float* y, std::size_t n, int cols, const float* gate) {
    if (n) AddGatedKernel<<<blocks_for(n), kThreads>>>(x, y, n, cols, gate);
    launched("add gated");
}
void add_vector(float* x, const float* v, std::size_t n, int cols) {
    if (n) AddVectorKernel<<<blocks_for(n), kThreads>>>(x, v, n, cols);
    launched("add vector");
}
void copy(float* d, const float* s, std::size_t n) {
    if (n) CopyKernel<<<blocks_for(n), kThreads>>>(d, s, n);
    launched("copy");
}
void fill(float* d, float v, std::size_t n) {
    if (n) FillKernel<<<blocks_for(n), kThreads>>>(d, v, n);
    launched("fill");
}
void copy_columns(float* dst, int dst_cols, int off, const float* src, int w, int rows) {
    const std::size_t n = static_cast<std::size_t>(rows) * w;
    if (n) CopyColumnsKernel<<<blocks_for(n), kThreads>>>(dst, dst_cols, off, src, w, n);
    launched("copy columns");
}
void gather_rows(const float* src, int cols, const std::int32_t* index, int rows, float* dst) {
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    if (n) GatherRowsKernel<<<blocks_for(n), kThreads>>>(src, cols, index, n, dst);
    launched("gather rows");
}
void scatter_mean(const float* fine, int cols, const std::int32_t* index, int rows, const float* inv_count, int coarse_rows,
                  float* coarse) {
    const std::size_t nc = static_cast<std::size_t>(coarse_rows) * cols, nf = static_cast<std::size_t>(rows) * cols;
    fill(coarse, 0.f, nc);
    if (nf) ScatterAddKernel<<<blocks_for(nf), kThreads>>>(fine, cols, index, nf, coarse);
    launched("scatter add");
    if (nc) ScaleRowsKernel<<<blocks_for(nc), kThreads>>>(coarse, inv_count, nc, cols);
    launched("scale rows");
}
void rope_rms(float* qkv, int n, int width, int heads, const float* cs, const float* sn, const float* qg, const float* kg) {
    if (n == 0) return;
    if (width / heads > 128) throw std::runtime_error("Hi3D rope_rms: head dim > 128");
    RopeRmsKernel<<<dim3(static_cast<unsigned>(n), static_cast<unsigned>(heads), 2), 64>>>(qkv, width, heads, cs, sn, qg, kg);
    launched("rope rms");
}
void l2_normalize_rows(float* x, int rows, int cols) {
    if (rows) L2RowsKernel<<<rows, kThreads>>>(x, cols);
    launched("l2 rows");
}
void attention(const AttentionArgs& a) {
    if (a.tq == 0) return;
    if (a.d > 128) throw std::runtime_error("Hi3D attention: head dim > 128");
    AttentionKernel<<<dim3(static_cast<unsigned>(a.tq), static_cast<unsigned>(a.heads)), kAttnThreads>>>(a);
    launched("attention");
}

}  // namespace gufo::hi3d::gpu
