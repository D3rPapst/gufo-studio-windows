// Hi3D: HIP building blocks for the GPU path (gfx1151), self-contained on the HIP runtime
// and rocBLAS like trellis2/ss_dec.hip and dinov3.hip (no Qwen-Image runtime):
//   * device arrays, rocBLAS GEMM on the CPU loaders' transposed [in, out] matrices,
//     F32 (decoder, encoders, DiT stem) or F16 weights with F32 accumulation
//     (rocblas_gemm_ex f16 x f16 -> f32; the DiT blocks / IO blocks are F16 in the file),
//   * sparse 3^3 conv = gather (im2col in row blocks) + GEMM on the TRELLIS.2 neighbour
//     table [N, 27] (built on the host by trellis2::build_neighbour_table, uploaded),
//   * LayerNorm, PointGroupNorm, SiLU / GELU / quick-GELU, AdaLN modulation, gated adds,
//   * RoPE + per-head RMS norm on the fused qkv rows,
//   * dense attention (DiT self / cross, encoders) as rocBLAS strided-batched GEMMs over
//     the heads with a row softmax in between, in query chunks (score buffer <= 256 MiB),
//     F32 or F16 operands with F32 accumulation - the same pattern as vision_dsg and the
//     Qwen-Image runtime's non-128 path (the repo's fused WMMA kernels are head 128 only),
//   * fused WMMA attention for head 96 in F16 (online softmax, no score buffer; adapted
//     from wan22/attention.hip) - the DiT's self and cross attention,
//   * windowed attention for any head size <= 128 (16 for the decoder windows): one block
//     per (query, head), keys in tiles of 64 with an online softmax; index arrays select
//     query rows / key rows / a key range per query, which is how the PTv3 windows (48
//     points along a z-order curve, shifted last window) run without padding copies,
//   * a small caching allocator (freed blocks are reused by size; trim_cache() returns
//     them), because the blocks allocate their temporaries per call,
//   * F16 GEMMs (F16 weights, dense F16 attention) choose per shape, by one timed trial,
//     between rocBLAS and hipBLASLt with an F32 or an F16 result (HI3D_GEMM=rocblas keeps
//     the old rocBLAS F32-result path),
//   * a profiler for hi3d_gpu_test `profile` (per-category wall time with synchronisation).
// Errors throw std::runtime_error inside this layer; the model classes catch them.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gufo::hi3d::gpu {

void* device_alloc(std::size_t bytes);
void device_free(void* p);
void upload_bytes(void* dst, const void* src, std::size_t bytes);
void download_bytes(void* dst, const void* src, std::size_t bytes);
void synchronize();
std::size_t device_free_bytes();
// Returns the cached free blocks to the driver (after a model is unloaded / a job ends).
void trim_cache();
std::size_t cached_bytes();

// Profiling (off by default): each op synchronises before / after and adds its wall time.
struct ProfileLine {
    std::string name;
    double seconds = 0;
    long long count = 0;
};
void profile_enable(bool on);
std::vector<ProfileLine> profile_take();   // sorted by time, clears the counters
std::vector<std::string> gemm_tuning_report();
// Host-side sections can be timed with the same counters.
class ProfileScope {
public:
    explicit ProfileScope(const char* name);
    ~ProfileScope();
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;

private:
    const char* name_;
    double t0_ = 0;
    bool on_ = false;
    bool counted_ = false;
};

template <class T>
class Array {
public:
    Array() = default;
    explicit Array(std::size_t n) { resize(n); }
    ~Array() { reset(); }
    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;
    Array(Array&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
    Array& operator=(Array&& o) noexcept {
        if (this != &o) {
            reset();
            p_ = std::exchange(o.p_, nullptr);
            n_ = std::exchange(o.n_, 0);
        }
        return *this;
    }
    void resize(std::size_t n) {
        if (n == n_) return;
        reset();
        if (n) p_ = static_cast<T*>(device_alloc(n * sizeof(T)));
        n_ = n;
    }
    // Grows only (keeps the allocation when large enough).
    void reserve(std::size_t n) {
        if (n > n_) resize(n);
    }
    void reset() {
        if (p_) device_free(p_);
        p_ = nullptr;
        n_ = 0;
    }
    void upload(const T* src, std::size_t n) {
        resize(n);
        if (n) upload_bytes(p_, src, n * sizeof(T));
    }
    void upload(const std::vector<T>& v) { upload(v.data(), v.size()); }
    std::vector<T> download(std::size_t n = 0) const {
        std::vector<T> v(n ? n : n_);
        if (!v.empty()) download_bytes(v.data(), p_, v.size() * sizeof(T));
        return v;
    }
    T* data() { return p_; }
    const T* data() const { return p_; }
    std::size_t size() const { return n_; }
    std::size_t bytes() const { return n_ * sizeof(T); }

private:
    T* p_ = nullptr;
    std::size_t n_ = 0;
};
using F32 = Array<float>;
using F16 = Array<std::uint16_t>;   // IEEE half bits
using I32 = Array<std::int32_t>;

// A linear map stored transposed ([in, out] row-major), F32 or F16.
struct Linear {
    int in = 0, out = 0;
    bool half = false;
    F32 w32;
    F16 w16;
    F32 bias;   // empty = none
    std::size_t bytes() const { return w32.bytes() + w16.bytes() + bias.bytes(); }
};
// wt: transposed [in, out] host matrix; b may be empty.
void make_linear(Linear* l, const std::vector<float>& wt, const std::vector<float>& b, int in, int out, bool half);

// Owns the rocBLAS handle and the scratch buffers (F16 copies of activations, im2col).
class Context {
public:
    static std::unique_ptr<Context> Create(std::string* error);
    ~Context();
    void* blas() const { return blas_; }
    F16& half_scratch() { return half_; }
    F32& f32_scratch() { return f32_; }
    F16& attn_half() { return attn_half_; }     // F16 copies of q / k / v
    F32& attn_scores() { return scores_; }
    F16& attn_probs() { return probs_; }
    F16& out_half() { return out_half_; }        // F16 GEMM results before the F32 add
    std::size_t gather_rows(int k) const;   // rows per im2col block for K = 27 * Ci

private:
    Context() = default;
    void* blas_ = nullptr;
    F16 half_;
    F32 f32_;
    F16 attn_half_;
    F32 scores_;
    F16 probs_;
    F16 out_half_;
};

// y[m, out] = x[m, in] * W + b  (accumulate: y += ...).
void linear(Context& c, const float* x, int m, const Linear& l, float* y, bool accumulate = false);
// Sparse 3^3 conv: l.in = 27 * ci.
void sparse_conv3(Context& c, const float* x, int n, int ci, const std::int32_t* neighbours, const Linear& l, float* y);

void layer_norm(const float* x, int rows, int cols, const float* w, const float* b, float eps, float* y);
void group_norm_points(const float* x, std::size_t n, int c, int groups, const float* w, const float* b, float eps, float* y);
void silu(float* x, std::size_t count);
void gelu_tanh(float* x, std::size_t count);
void gelu_erf(float* x, std::size_t count);
void quick_gelu(float* x, std::size_t count);
void tanh_inplace(float* x, std::size_t count);
// x[r, c] = x[r, c] * (1 + scale[c]) + shift[c]
void modulate(float* x, int rows, int cols, const float* shift, const float* scale);
// x[i] += (gate ? gate[i % cols] : 1) * y[i]
void add_gated(float* x, const float* y, std::size_t count, int cols, const float* gate);
void add_vector(float* x, const float* v, std::size_t count, int cols);   // x[i] += v[i % cols]
void copy(float* dst, const float* src, std::size_t count);
void fill(float* dst, float value, std::size_t count);
// dst[r, off : off + w] = src[r, :]  (dst has dst_cols columns)
void copy_columns(float* dst, int dst_cols, int off, const float* src, int w, int rows);
// fine[i] = coarse[index[i]]
void gather_rows(const float* src, int cols, const std::int32_t* index, int rows, float* dst);
// coarse[index[i]] += fine[i]; then divided by count (scatter mean with counts on the host)
void scatter_mean(const float* fine, int cols, const std::int32_t* index, int rows, const float* inv_count, int coarse_rows,
                  float* coarse);
// Hi3D DiT: q and k parts of qkv rows [n, 3W]: RoPE (cos / sin [n, D/2]) then
// F.normalize * gamma * sqrt(D) per head.
void rope_rms(float* qkv, int n, int width, int heads, const float* cs, const float* sn, const float* q_gamma,
              const float* k_gamma);
// L2-normalise rows in place.
void l2_normalize_rows(float* x, int rows, int cols);

// Attention: out[qi] = softmax(q k^T * scale) v for every query i < tq and head.
// q row = q_index ? q_index[i] : i; key j of query i: kr = k_begin ? k_begin[i] + j : j for
// j < (k_count ? k_count[i] : tk), key row = k_index ? k_index[kr] : kr; output row =
// q_index ? q_index[i] : i. d <= 128.
struct AttentionArgs {
    const float* q = nullptr;
    int q_stride = 0;
    const float* k = nullptr;
    const float* v = nullptr;
    int kv_stride = 0;
    float* out = nullptr;
    int out_stride = 0;
    int tq = 0, tk = 0, heads = 0, d = 0;
    float scale = 1.f;
    const std::int32_t* q_index = nullptr;
    const std::int32_t* k_index = nullptr;
    const std::int32_t* k_begin = nullptr;
    const std::int32_t* k_count = nullptr;
    bool half = false;   // dense GEMM path: F16 operands (F32 accumulation), like flash-attn
    bool fused = true;   // with half and d = 96: fused WMMA kernel (HI3D_ATTN=gemm turns it off)
};
// Tiled one-block-per-(query, head) kernel; handles the index arrays.
void attention(const AttentionArgs& a);
// Dense path (no index arrays): GEMM - softmax - GEMM; falls back to the kernel above
// when an index array is set.
void attention(Context& c, const AttentionArgs& a);

}  // namespace gufo::hi3d::gpu
