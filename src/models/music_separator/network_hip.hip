// HIP network of the Mel-Band RoFormer (see network.hpp): the CPU network's
// steps on the GPU in FP32. Token-wise layers and the attention products
// (strided-batched) through rocBLAS; own kernels for RMSNorm, rotary
// positions (interleaved pairs), softmax, the head gates, GELU, tanh, GLU
// and the band transposes. Whole chunk at once: for the 8-second chunk of
// the vocals model (801 frames x 60 bands, dim 384) about 1.6 GB of device
// memory besides the 0.9 GB of weights (estimate, not measured yet).
// Written with AI assistance (Claude Code).
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/models/music_separator/network.hpp"

namespace gufo::models::music_separator {
namespace {

constexpr int kThreads = 256;

unsigned Blocks(long long count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

__device__ __forceinline__ float BlockSum(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride)
      shared[tid] += shared[tid + stride];
    __syncthreads();
  }
  const float result = shared[0];
  __syncthreads();
  return result;
}

__device__ __forceinline__ float BlockMax(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride)
      shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
    __syncthreads();
  }
  const float result = shared[0];
  __syncthreads();
  return result;
}

// One block per row: y = x / max(|x|, 1e-12) * sqrt(width) * gamma. In place
// is allowed (every thread reads its elements before the sum is known).
__global__ void RmsNormKernel(const float* in, int width, long long ld_in,
                              const float* gamma, float* out,
                              long long ld_out) {
  __shared__ float shared[kThreads];
  const long long row = blockIdx.x;
  const float* x = in + row * ld_in;
  float* y = out + row * ld_out;
  float sum = 0;
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    sum += x[i] * x[i];
  const float total = BlockSum(sum, shared);
  const float scale = sqrtf(static_cast<float>(width)) / fmaxf(sqrtf(total), 1e-12f);
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    y[i] = x[i] * scale * gamma[i];
}

// c[r, :n] = bias (or += bias); bias null -> 0 / unchanged.
__global__ void BiasRowsKernel(float* c, long long rows, int n, long long ldc,
                               const float* bias, int accumulate) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (i >= rows * n)
    return;
  const long long r = i / n;
  const int j = static_cast<int>(i % n);
  float* p = c + r * ldc + j;
  const float b = bias != nullptr ? bias[j] : 0.0f;
  *p = accumulate ? *p + b : b;
}

__global__ void GeluKernel(float* x, long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (i < count)
    x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752f));
}

__global__ void TanhKernel(float* x, long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (i < count)
    x[i] = tanhf(x[i]);
}

// out[(b * A + a) * D + d] = in[(a * B + b) * D + d].
__global__ void TransposeKernel(const float* in, float* out, int A, int B,
                                int D) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  const long long total = static_cast<long long>(A) * B * D;
  if (i >= total)
    return;
  const int d = static_cast<int>(i % D);
  const long long ab = i / D;
  const int b = static_cast<int>(ab % B);
  const long long a = ab / B;
  out[(static_cast<long long>(b) * A + a) * D + d] = in[i];
}

// qkv[token][3][heads][hd] (token = seq * len + pos) -> q / k / v
// [seq][head][pos][hd]; rotary on q and k: pairs (2i, 2i + 1) turned by
// pos * freqs[i] (rotary_embedding_torch, interleaved).
__global__ void SplitHeadsKernel(const float* qkv, long long tokens, int len,
                                 int heads, int hd, const float* freqs,
                                 float* q, float* k, float* v) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;  // (token, head, pair)
  const int half = hd / 2;
  const int width = heads * hd;
  if (i >= tokens * heads * half)
    return;
  const long long t = i / (heads * half);
  const int rem = static_cast<int>(i % (heads * half));
  const int h = rem / half, p = rem % half;
  const long long seq = t / len;
  const int pos = static_cast<int>(t % len);
  const float* row = qkv + t * 3 * width + h * hd + 2 * p;
  const float angle = static_cast<float>(pos) * freqs[p];
  const float cs = cosf(angle), sn = sinf(angle);
  const long long dst = ((seq * heads + h) * len + pos) * hd + 2 * p;
  const float q1 = row[0], q2 = row[1];
  const float k1 = row[width], k2 = row[width + 1];
  q[dst] = q1 * cs - q2 * sn;
  q[dst + 1] = q2 * cs + q1 * sn;
  k[dst] = k1 * cs - k2 * sn;
  k[dst + 1] = k2 * cs + k1 * sn;
  v[dst] = row[2 * width];
  v[dst + 1] = row[2 * width + 1];
}

// Rows of `n` scores: softmax(scale * row) in place. One block per row.
__global__ void SoftmaxKernel(float* x, int n, float scale) {
  __shared__ float shared[kThreads];
  float* row = x + static_cast<long long>(blockIdx.x) * n;
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x)
    mx = fmaxf(mx, row[j]);
  mx = BlockMax(mx, shared) * scale;
  float sum = 0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    const float e = expf(row[j] * scale - mx);
    row[j] = e;
    sum += e;
  }
  const float inv = 1.0f / BlockSum(sum, shared);
  for (int j = threadIdx.x; j < n; j += blockDim.x)
    row[j] *= inv;
}

// o[seq][head][pos][hd] * sigmoid(gate[token][head]) -> out[token][head hd].
__global__ void MergeHeadsKernel(const float* o, const float* gate,
                                 long long count, int len, int heads, int hd,
                                 float* out) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (i >= count)
    return;
  const int d = static_cast<int>(i % hd);
  const long long r = i / hd;  // (seq, head, pos)
  const long long seq = r / (static_cast<long long>(heads) * len);
  const int h = static_cast<int>((r / len) % heads);
  const int pos = static_cast<int>(r % len);
  const long long token = seq * len + pos;
  const float g = 1.0f / (1.0f + expf(-gate[token * heads + h]));
  out[token * heads * hd + h * hd + d] = o[i] * g;
}

// masks[t * ld + j] = a[t][j] * sigmoid(a[t][width + j]).
__global__ void GluKernel(const float* a, int frames, int width, float* masks,
                          long long ld) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (i >= static_cast<long long>(frames) * width)
    return;
  const long long t = i / width;
  const int j = static_cast<int>(i % width);
  const float* row = a + t * 2 * width;
  masks[t * ld + j] = row[j] / (1.0f + expf(-row[width + j]));
}

bool Check(hipError_t status, const char* what, std::string* error) {
  if (status == hipSuccess)
    return true;
  if (error != nullptr)
    *error = std::string(what) + ": " + hipGetErrorString(status);
  return false;
}

bool CheckBlas(rocblas_status status, const char* what, std::string* error) {
  if (status == rocblas_status_success)
    return true;
  if (error != nullptr)
    *error = std::string(what) + ": " + rocblas_status_to_string(status);
  return false;
}

class Buffer {
public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept : p_(o.p_), n_(o.n_) {
    o.p_ = nullptr;
    o.n_ = 0;
  }
  ~Buffer() {
    if (p_ != nullptr)
      (void)hipFree(p_);
  }
  bool Reserve(std::size_t floats, std::string* error) {
    if (floats <= n_)
      return true;
    if (p_ != nullptr)
      (void)hipFree(p_);
    p_ = nullptr;
    n_ = 0;
    if (!Check(hipMalloc(&p_, floats * sizeof(float)), "hipMalloc", error))
      return false;
    n_ = floats;
    return true;
  }
  bool Upload(const std::vector<float>& host, std::string* error) {
    return Reserve(host.size(), error) &&
           Check(hipMemcpy(p_, host.data(), host.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "hipMemcpy", error);
  }
  [[nodiscard]] float* get() const { return p_; }
  [[nodiscard]] std::size_t floats() const { return n_; }

private:
  float* p_{nullptr};
  std::size_t n_{0};
};

struct DLinear {
  Buffer weight, bias;
  int out{0}, in{0};
};
struct DLayer {
  Buffer attn_norm, ff_norm;
  DLinear qkv, gates, out, ff1, ff2;
};
struct DTransformer {
  std::vector<DLayer> layers;
  Buffer norm, freqs;
};

class HipNetwork final : public Network {
public:
  explicit HipNetwork(std::shared_ptr<const Weights> weights)
      : w_(std::move(weights)) {}
  ~HipNetwork() override {
    if (blas_ != nullptr)
      (void)rocblas_destroy_handle(blas_);
    if (stream_ != nullptr)
      (void)hipStreamDestroy(stream_);
  }

  bool Init(std::string* error);
  bool Run(const std::vector<float>& features, int frames,
           std::vector<float>* masks, std::string* error) override;
  [[nodiscard]] std::string device() const override { return "gpu"; }
  [[nodiscard]] std::string details() const override { return details_; }

private:
  bool UploadLinear(const Linear& l, DLinear* d, std::string* error);
  bool UploadTransformer(const Transformer& t, DTransformer* d,
                         std::string* error);
  bool Lin(const DLinear& l, const float* a, long long lda, int m, float* c,
           long long ldc, bool accumulate, std::string* error);
  bool Rms(const float* in, int rows, int width, long long ld_in,
           const Buffer& gamma, float* out, long long ld_out,
           std::string* error);
  bool RunTransformer(const DTransformer& t, float* x, int seqs, int len,
                      std::string* error);
  bool Reserve(int frames, std::string* error);
  bool Launched(std::string* error) {
    return Check(hipGetLastError(), "kernel launch", error);
  }
  // GUFO_MUSIC_SEPARATOR_PROFILE=1: synchronized seconds per phase.
  void Mark(const char* what) {
    static const bool profile = std::getenv("GUFO_MUSIC_SEPARATOR_PROFILE") != nullptr;
    if (!profile)
      return;
    (void)hipStreamSynchronize(stream_);
    const auto now = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[music-separator gpu] %s %.4f s%c", what,
                 std::chrono::duration<double>(now - last_).count(), 10);
    last_ = now;
  }

  std::shared_ptr<const Weights> w_;
  hipStream_t stream_{nullptr};
  rocblas_handle blas_{nullptr};
  std::string details_;
  std::chrono::steady_clock::time_point last_;
  std::vector<Buffer> split_norm_;
  std::vector<DLinear> split_;
  std::vector<DTransformer> time_, freq_;
  std::vector<std::vector<std::vector<DLinear>>> masks_w_;
  int frames_{0};
  Buffer feat_, masks_, x_, xt_, n_, qkv_, gate_, att_, ff_, q_, k_, v_, o_,
      scores_, tmp_, h1_, h2_, last_out_;
};

bool HipNetwork::UploadLinear(const Linear& l, DLinear* d, std::string* error) {
  d->out = l.out;
  d->in = l.in;
  return d->weight.Upload(l.weight, error) &&
         (l.bias.empty() || d->bias.Upload(l.bias, error));
}

bool HipNetwork::UploadTransformer(const Transformer& t, DTransformer* d,
                                   std::string* error) {
  d->layers.resize(t.layers.size());
  for (std::size_t i = 0; i < t.layers.size(); ++i) {
    const TransformerLayer& L = t.layers[i];
    DLayer& D = d->layers[i];
    if (!D.attn_norm.Upload(L.attn_norm, error) ||
        !D.ff_norm.Upload(L.ff_norm, error) ||
        !UploadLinear(L.qkv, &D.qkv, error) ||
        !UploadLinear(L.gates, &D.gates, error) ||
        !UploadLinear(L.out, &D.out, error) ||
        !UploadLinear(L.ff1, &D.ff1, error) ||
        !UploadLinear(L.ff2, &D.ff2, error))
      return false;
  }
  return d->norm.Upload(t.norm, error) && d->freqs.Upload(t.rotary_freqs, error);
}

bool HipNetwork::Init(std::string* error) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
    *error = "no HIP device";
    return false;
  }
  hipDeviceProp_t props{};
  if (!Check(hipGetDeviceProperties(&props, 0), "hipGetDeviceProperties",
             error) ||
      !Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
             "hipStreamCreate", error) ||
      !CheckBlas(rocblas_create_handle(&blas_), "rocblas_create_handle",
                 error) ||
      !CheckBlas(rocblas_set_stream(blas_, stream_), "rocblas_set_stream",
                 error))
    return false;
  details_ = std::string("device=\"") + props.name + "\" arch=" +
             props.gcnArchName + " precision=fp32";
  const Weights& w = *w_;
  const int bands = w.bands();
  split_norm_.resize(bands);
  split_.resize(bands);
  for (int b = 0; b < bands; ++b)
    if (!split_norm_[b].Upload(w.split_norm[b], error) ||
        !UploadLinear(w.split[b], &split_[b], error))
      return false;
  time_.resize(w.time.size());
  freq_.resize(w.freq.size());
  for (std::size_t d = 0; d < w.time.size(); ++d)
    if (!UploadTransformer(w.time[d], &time_[d], error) ||
        !UploadTransformer(w.freq[d], &freq_[d], error))
      return false;
  masks_w_.resize(w.masks.size());
  for (std::size_t s = 0; s < w.masks.size(); ++s) {
    masks_w_[s].resize(w.masks[s].size());
    for (std::size_t b = 0; b < w.masks[s].size(); ++b) {
      masks_w_[s][b].resize(w.masks[s][b].size());
      for (std::size_t l = 0; l < w.masks[s][b].size(); ++l)
        if (!UploadLinear(w.masks[s][b][l], &masks_w_[s][b][l], error))
          return false;
    }
  }
  return true;
}

bool HipNetwork::Lin(const DLinear& l, const float* a, long long lda, int m,
                     float* c, long long ldc, bool accumulate,
                     std::string* error) {
  if (l.bias.get() != nullptr || !accumulate) {
    BiasRowsKernel<<<Blocks(static_cast<long long>(m) * l.out), kThreads, 0,
                     stream_>>>(c, m, l.out, ldc, l.bias.get(),
                                accumulate ? 1 : 0);
    if (!Launched(error))
      return false;
  }
  const float one = 1.0f;
  return CheckBlas(
      rocblas_sgemm(blas_, rocblas_operation_transpose, rocblas_operation_none,
                    l.out, m, l.in, &one, l.weight.get(), l.in, a,
                    static_cast<rocblas_int>(lda), &one, c,
                    static_cast<rocblas_int>(ldc)),
      "rocblas_sgemm", error);
}

bool HipNetwork::Rms(const float* in, int rows, int width, long long ld_in,
                     const Buffer& gamma, float* out, long long ld_out,
                     std::string* error) {
  RmsNormKernel<<<rows, kThreads, 0, stream_>>>(in, width, ld_in, gamma.get(),
                                                out, ld_out);
  return Launched(error);
}

bool HipNetwork::Reserve(int frames, std::string* error) {
  if (frames <= frames_)
    return true;
  const Weights& w = *w_;
  const Config& c = w.config;
  const std::size_t bands = static_cast<std::size_t>(w.bands());
  const std::size_t tokens = bands * frames;
  const std::size_t D = c.dim, I = c.inner(), FF = c.ff_inner();
  int max_width = 0;
  for (int v : w.band_width)
    max_width = std::max(max_width, v);
  // Attention scores in groups of (sequence, head) pairs, at most ~256 MB.
  const std::size_t longest = std::max<std::size_t>(frames, bands);
  const std::size_t scores = std::max<std::size_t>(
      longest * longest, std::min<std::size_t>(64ULL << 20,
                                               tokens * c.heads * longest));
  if (!feat_.Reserve(static_cast<std::size_t>(frames) * w.features, error) ||
      !masks_.Reserve(static_cast<std::size_t>(c.num_stems) * frames * w.features, error) ||
      !x_.Reserve(tokens * D, error) || !xt_.Reserve(tokens * D, error) ||
      !n_.Reserve(tokens * D, error) || !qkv_.Reserve(tokens * 3 * I, error) ||
      !gate_.Reserve(tokens * c.heads, error) ||
      !att_.Reserve(tokens * I, error) || !ff_.Reserve(tokens * FF, error) ||
      !q_.Reserve(tokens * I, error) || !k_.Reserve(tokens * I, error) ||
      !v_.Reserve(tokens * I, error) || !o_.Reserve(tokens * I, error) ||
      !scores_.Reserve(scores, error) ||
      !tmp_.Reserve(static_cast<std::size_t>(frames) * max_width, error) ||
      !h1_.Reserve(static_cast<std::size_t>(frames) * c.hidden(), error) ||
      !h2_.Reserve(static_cast<std::size_t>(frames) * c.hidden(), error) ||
      !last_out_.Reserve(static_cast<std::size_t>(frames) * 2 * max_width, error))
    return false;
  frames_ = frames;
  return true;
}

bool HipNetwork::RunTransformer(const DTransformer& t, float* x, int seqs,
                                int len, std::string* error) {
  const Config& c = w_->config;
  const int D = c.dim, H = c.heads, hd = c.dim_head, I = c.inner(),
            FF = c.ff_inner();
  const long long tokens = static_cast<long long>(seqs) * len;
  const int rows = static_cast<int>(tokens);
  const float one = 1.0f, zero = 0.0f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const long long pairs = static_cast<long long>(seqs) * H;
  const long long per_pair = static_cast<long long>(len) * len;
  const long long capacity = static_cast<long long>(scores_.floats());
  const long long group = std::max(1LL, std::min(pairs, capacity / per_pair));
  const long long stride = static_cast<long long>(len) * hd;
  for (const DLayer& L : t.layers) {
    if (!Rms(x, rows, D, D, L.attn_norm, n_.get(), D, error) ||
        !Lin(L.qkv, n_.get(), D, rows, qkv_.get(), 3 * I, false, error) ||
        !Lin(L.gates, n_.get(), D, rows, gate_.get(), H, false, error))
      return false;
    SplitHeadsKernel<<<Blocks(tokens * H * (hd / 2)), kThreads, 0, stream_>>>(
        qkv_.get(), tokens, len, H, hd, t.freqs.get(), q_.get(), k_.get(),
        v_.get());
    if (!Launched(error))
      return false;
    for (long long p0 = 0; p0 < pairs; p0 += group) {
      const int g = static_cast<int>(std::min(group, pairs - p0));
      const float* qp = q_.get() + p0 * stride;
      const float* kp = k_.get() + p0 * stride;
      const float* vp = v_.get() + p0 * stride;
      float* op = o_.get() + p0 * stride;
      if (!CheckBlas(rocblas_sgemm_strided_batched(
                         blas_, rocblas_operation_transpose,
                         rocblas_operation_none, len, len, hd, &one, kp, hd,
                         stride, qp, hd, stride, &zero, scores_.get(), len,
                         per_pair, g),
                     "rocblas_sgemm_strided_batched (scores)", error))
        return false;
      SoftmaxKernel<<<static_cast<unsigned>(static_cast<long long>(g) * len),
                      kThreads, 0, stream_>>>(scores_.get(), len, scale);
      if (!Launched(error))
        return false;
      if (!CheckBlas(rocblas_sgemm_strided_batched(
                         blas_, rocblas_operation_none, rocblas_operation_none,
                         hd, len, len, &one, vp, hd, stride, scores_.get(),
                         len, per_pair, &zero, op, hd, stride, g),
                     "rocblas_sgemm_strided_batched (values)", error))
        return false;
    }
    MergeHeadsKernel<<<Blocks(tokens * I), kThreads, 0, stream_>>>(
        o_.get(), gate_.get(), tokens * I, len, H, hd, att_.get());
    if (!Launched(error) ||
        !Lin(L.out, att_.get(), I, rows, x, D, true, error) ||
        !Rms(x, rows, D, D, L.ff_norm, n_.get(), D, error) ||
        !Lin(L.ff1, n_.get(), D, rows, ff_.get(), FF, false, error))
      return false;
    GeluKernel<<<Blocks(tokens * FF), kThreads, 0, stream_>>>(ff_.get(),
                                                             tokens * FF);
    if (!Launched(error) ||
        !Lin(L.ff2, ff_.get(), FF, rows, x, D, true, error))
      return false;
  }
  return Rms(x, rows, D, D, t.norm, x, D, error);
}

bool HipNetwork::Run(const std::vector<float>& features, int frames,
                     std::vector<float>* masks, std::string* error) {
  const Weights& w = *w_;
  const Config& c = w.config;
  const int bands = w.bands(), D = c.dim, F = w.features;
  if (frames <= 0 ||
      features.size() != static_cast<std::size_t>(frames) * F) {
    *error = "music separator: wrong feature size";
    return false;
  }
  if (!Reserve(frames, error))
    return false;
  last_ = std::chrono::steady_clock::now();
  if (!Check(hipMemcpyAsync(feat_.get(), features.data(),
                            features.size() * sizeof(float),
                            hipMemcpyHostToDevice, stream_),
             "hipMemcpyAsync", error))
    return false;
  for (int b = 0; b < bands; ++b) {
    const int width = w.band_width[b];
    if (!Rms(feat_.get() + w.band_offset[b], frames, width, F, split_norm_[b],
             tmp_.get(), width, error) ||
        !Lin(split_[b], tmp_.get(), width, frames,
             x_.get() + static_cast<long long>(b) * D,
             static_cast<long long>(bands) * D, false, error))
      return false;
  }
  Mark("band split");
  const long long count = static_cast<long long>(frames) * bands * D;
  for (int d = 0; d < c.depth; ++d) {
    TransposeKernel<<<Blocks(count), kThreads, 0, stream_>>>(
        x_.get(), xt_.get(), frames, bands, D);
    if (!Launched(error) ||
        !RunTransformer(time_[d], xt_.get(), bands, frames, error))
      return false;
    TransposeKernel<<<Blocks(count), kThreads, 0, stream_>>>(
        xt_.get(), x_.get(), bands, frames, D);
    if (!Launched(error) ||
        !RunTransformer(freq_[d], x_.get(), frames, bands, error))
      return false;
  }
  Mark("transformers");
  const int hidden = c.hidden();
  for (int s = 0; s < c.num_stems; ++s) {
    float* out_stem = masks_.get() + static_cast<long long>(s) * frames * F;
    for (int b = 0; b < bands; ++b) {
      const std::vector<DLinear>& mlp = masks_w_[s][b];
      const int width = w.band_width[b];
      if (!Lin(mlp[0], x_.get() + static_cast<long long>(b) * D,
               static_cast<long long>(bands) * D, frames, h1_.get(), hidden,
               false, error))
        return false;
      TanhKernel<<<Blocks(static_cast<long long>(frames) * hidden), kThreads,
                   0, stream_>>>(h1_.get(),
                                 static_cast<long long>(frames) * hidden);
      if (!Launched(error))
        return false;
      float* cur = h1_.get();
      float* nxt = h2_.get();
      for (std::size_t l = 1; l + 1 < mlp.size(); ++l) {
        if (!Lin(mlp[l], cur, hidden, frames, nxt, hidden, false, error))
          return false;
        TanhKernel<<<Blocks(static_cast<long long>(frames) * hidden),
                     kThreads, 0, stream_>>>(
            nxt, static_cast<long long>(frames) * hidden);
        if (!Launched(error))
          return false;
        std::swap(cur, nxt);
      }
      if (!Lin(mlp.back(), cur, hidden, frames, last_out_.get(), 2 * width,
               false, error))
        return false;
      GluKernel<<<Blocks(static_cast<long long>(frames) * width), kThreads, 0,
                  stream_>>>(last_out_.get(), frames, width,
                             out_stem + w.band_offset[b], F);
      if (!Launched(error))
        return false;
    }
  }
  Mark("mask estimators");
  masks->resize(static_cast<std::size_t>(c.num_stems) * frames * F);
  return Check(hipMemcpyAsync(masks->data(), masks_.get(),
                              masks->size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "hipMemcpyAsync", error) &&
         Check(hipStreamSynchronize(stream_), "hipStreamSynchronize", error);
}

}  // namespace

std::unique_ptr<Network> CreateHipNetwork(std::shared_ptr<const Weights> weights,
                                          std::string* error) {
  auto network = std::make_unique<HipNetwork>(std::move(weights));
  if (!network->Init(error))
    return nullptr;
  return network;
}

}  // namespace gufo::models::music_separator
