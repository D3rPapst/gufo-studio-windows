// HIP network of the voice isolator (see network.hpp): the CPU network's
// steps on the GPU in FP32. GEMMs (token-wise layers and the attention
// products, strided-batched) through rocBLAS; own kernels for LayerNorm,
// rotary positions, softmax, exclusive self attention, the depthwise causal
// convolution and the Mamba-1 scan (one thread per sequence and channel, 16
// states in registers). Whole chunk at once: about 1.4 GB of device memory
// for an 8-second window besides the 256 MB of weights.
// Written with AI assistance (Claude Code).
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/models/voice_isolator/network.hpp"

namespace gufo::models::voice_isolator {
namespace {

constexpr int kThreads = 256;

unsigned Blocks(long long count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

// ---- kernels ---------------------------------------------------------------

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

// One block per row: two-pass statistics, eps 1e-5. Optional FiLM before
// the norm: x * (1 + scale) + shift.
__global__ void LayerNormKernel(const float* in, int width, long long ld_in,
                                const float* weight, const float* bias,
                                const float* film_scale,
                                const float* film_shift, float* out,
                                long long ld_out) {
  __shared__ float shared[kThreads];
  const long long row = blockIdx.x;
  const float* x = in + row * ld_in;
  float* y = out + row * ld_out;
  float sum = 0;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float v = x[i];
    if (film_scale != nullptr)
      v = v * (1.0f + film_scale[i]) + film_shift[i];
    sum += v;
  }
  const float mean = BlockSum(sum, shared) / width;
  float var = 0;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float v = x[i];
    if (film_scale != nullptr)
      v = v * (1.0f + film_scale[i]) + film_shift[i];
    const float d = v - mean;
    var += d * d;
  }
  const float inv = rsqrtf(BlockSum(var, shared) / width + 1e-5f);
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float v = x[i];
    if (film_scale != nullptr)
      v = v * (1.0f + film_scale[i]) + film_shift[i];
    y[i] = (v - mean) * inv * weight[i] + bias[i];
  }
}

// c[r, :n] = bias (or += bias).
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

__global__ void SoftplusKernel(float* x, long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (i < count)
    x[i] = x[i] > 20.0f ? x[i] : log1pf(expf(x[i]));
}

__global__ void AddKernel(float* x, const float* y, long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (i < count)
    x[i] += y[i];
}

// qkv[token][3][heads][hd] (token = seq * len + pos) -> q / k / v
// [seq][head][pos][hd], with rotary positions on q and k when cos != null.
__global__ void SplitHeadsKernel(const float* qkv, long long tokens, int len,
                                 int heads, int hd, const float* cos_table,
                                 const float* sin_table, float* q, float* k,
                                 float* v) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  const int width = heads * hd;
  if (i >= tokens * width)
    return;
  const long long t = i / width;
  const int c = static_cast<int>(i % width);
  const int h = c / hd, d = c % hd;
  const long long seq = t / len;
  const int pos = static_cast<int>(t % len);
  const float* row = qkv + t * 3 * width;
  const long long dst = ((seq * heads + h) * len + pos) * hd + d;
  float qv = row[c], kv = row[width + c];
  if (cos_table != nullptr) {
    const int half = hd / 2;
    const int j = d < half ? d : d - half;
    const float cs = cos_table[pos * half + j], sn = sin_table[pos * half + j];
    const int base = h * hd;
    if (d < half) {
      qv = row[base + d] * cs - row[base + d + half] * sn;
      kv = row[width + base + d] * cs - row[width + base + d + half] * sn;
    } else {
      qv = row[base + j] * sn + row[base + d] * cs;
      kv = row[width + base + j] * sn + row[width + base + d] * cs;
    }
  }
  q[dst] = qv;
  k[dst] = kv;
  v[dst] = row[2 * width + c];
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

// o[seq][head][pos][hd] -> out[token][head * hd]; with `exclusive` minus
// each token's component along its own value.
__global__ void MergeHeadsKernel(const float* o, const float* v,
                                 long long rows, int len, int heads, int hd,
                                 int exclusive, float* out) {
  const long long r = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;  // (seq, head, pos)
  if (r >= rows)
    return;
  const float* orow = o + r * hd;
  const float* vrow = v + r * hd;
  const long long seq = r / (static_cast<long long>(heads) * len);
  const int h = static_cast<int>((r / len) % heads);
  const int pos = static_cast<int>(r % len);
  float* dst = out + (seq * len + pos) * heads * hd + h * hd;
  float coefficient = 0;
  if (exclusive) {
    float ov = 0, vv = 0;
    for (int i = 0; i < hd; ++i) {
      ov += orow[i] * vrow[i];
      vv += vrow[i] * vrow[i];
    }
    coefficient = ov / fmaxf(vv, 1e-6f);
  }
  for (int i = 0; i < hd; ++i)
    dst[i] = orow[i] - coefficient * vrow[i];
}

// in[outer][inner][width] -> out[inner][outer][width]
__global__ void TransposeKernel(const float* in, int outer, int inner,
                                int width, float* out) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  const long long total = static_cast<long long>(outer) * inner * width;
  if (i >= total)
    return;
  const int c = static_cast<int>(i % width);
  const long long rest = i / width;
  const int b = static_cast<int>(rest % inner);
  const long long a = rest / inner;
  out[(static_cast<long long>(b) * outer + a) * width + c] = in[i];
}

// Depthwise conv (kernel taps, causal along the scan direction) + SiLU:
// u[t, ch] from xz[t, ch] (row 2 * inner).
__global__ void ConvSiluKernel(const float* xz, long long tokens, int len,
                               int inner, const float* weight,
                               const float* bias, int kernel, int reverse,
                               float* u) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (i >= tokens * inner)
    return;
  const long long t = i / inner;
  const int ch = static_cast<int>(i % inner);
  const long long seq = t / len;
  const int f = static_cast<int>(t % len);
  float acc = bias[ch];
  for (int kk = 0; kk < kernel; ++kk) {
    const int src = reverse ? f + (kernel - 1) - kk : f - (kernel - 1) + kk;
    if (src < 0 || src >= len)
      continue;
    acc += weight[ch * kernel + kk] * xz[(seq * len + src) * 2 * inner + ch];
  }
  u[i] = acc / (1.0f + expf(-acc));
}

// One thread per (sequence, channel); 16 states in registers.
__global__ void ScanKernel(int seqs, int len, int inner, const float* u,
                           const float* delta, const float* dbc, int ldbc,
                           int rank, const float* a_t, const float* d,
                           const float* xz, int reverse, float* y) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (i >= static_cast<long long>(seqs) * inner)
    return;
  const long long seq = i / inner;
  const int ch = static_cast<int>(i % inner);
  float a[16], h[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    a[s] = a_t[s * inner + ch];
    h[s] = 0.0f;
  }
  const float skip = d[ch];
  for (int step = 0; step < len; ++step) {
    const int f = reverse ? len - 1 - step : step;
    const long long t = seq * len + f;
    const float dt = delta[t * inner + ch];
    const float x = u[t * inner + ch];
    const float drive = dt * x;
    const float* b = dbc + t * ldbc + rank;
    const float* c = b + 16;
    float out = 0.0f;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      h[s] = expf(dt * a[s]) * h[s] + drive * b[s];
      out += h[s] * c[s];
    }
    out += x * skip;
    const float g = xz[t * 2 * inner + inner + ch];
    y[t * inner + ch] = out * (g / (1.0f + expf(-g)));
  }
}

// ---- host side -------------------------------------------------------------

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
  [[nodiscard]] std::size_t bytes() const { return n_ * sizeof(float); }

private:
  float* p_{nullptr};
  std::size_t n_{0};
};

struct DLinear {
  Buffer weight, bias;
  int out{0}, in{0};
};
struct DNorm {
  Buffer weight, bias;
};
struct DAttention {
  DNorm tn1, tn2, bn1, bn2;
  DLinear tqkv, tproj, tf1, tf2, bqkv, bout, bf1, bf2;
};
struct DMamba {
  DLinear in_proj, x_proj, dt_proj, out_proj;
  Buffer conv_weight, conv_bias, a_t, d;
};
struct DBiMamba {
  DMamba fwd, bwd;
  DLinear output_proj;
  DNorm norm;
};
struct DMambaBlock {
  DBiMamba time, band;
};
struct DHead {
  DNorm norm;
  DLinear hidden, out;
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
  bool Run(const std::vector<float>& spectrum, int frames,
           std::vector<float>* raw, std::string* error) override;
  [[nodiscard]] std::string device() const override { return "gpu"; }
  [[nodiscard]] std::string details() const override { return details_; }

private:
  bool UploadLinear(const struct Linear& l, DLinear* d, std::string* error,
                    const std::vector<float>* bias_override = nullptr);
  bool UploadNorm(const struct Norm& n, DNorm* d, std::string* error);
  bool UploadMamba(const MambaLayer& m, DMamba* d, std::string* error);
  // c[m, l.out] (ldc) = a[m, l.in] (lda) W^T + b (or += with accumulate).
  bool Lin(const DLinear& l, const float* a, long long lda, int m, float* c,
              long long ldc, bool accumulate, std::string* error);
  bool LN(const float* in, int rows, int width, long long ld_in,
            const DNorm& n, float* out, long long ld_out, std::string* error,
            const float* film_scale = nullptr,
            const float* film_shift = nullptr);
  bool Attention(float* x, int seqs, int len, const DNorm& n1,
                 const DLinear& qkv, const DLinear& proj, const DNorm& n2,
                 const DLinear& f1, const DLinear& f2, bool rope,
                 bool exclusive, std::string* error);
  bool Mamba(float* x, int seqs, int len, const DBiMamba& m,
             std::string* error);
  bool Reserve(int frames, std::string* error);
  // GUFO_VOICE_ISOLATOR_PROFILE=1 (blocks) or 2 (steps): synchronized
  // seconds per phase on stderr.
  void Mark(int level, const char* what) {
    static const int profile = [] {
      const char* v = std::getenv("GUFO_VOICE_ISOLATOR_PROFILE");
      return v == nullptr ? 0 : std::atoi(v);
    }();
    if (profile < level)
      return;
    (void)hipStreamSynchronize(stream_);
    const auto now = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[voice-isolator gpu] %s %.4f s%c", what,
                 std::chrono::duration<double>(now - last_).count(), 10);
    last_ = now;
  }
  bool Launched(std::string* error) {
    return Check(hipGetLastError(), "kernel launch", error);
  }

  std::shared_ptr<const Weights> w_;
  hipStream_t stream_{nullptr};
  rocblas_handle blas_{nullptr};
  std::string details_;
  std::chrono::steady_clock::time_point last_;
  std::vector<DLinear> enc_;  // bias includes the band embedding
  std::vector<DNorm> enc_norm_;
  std::vector<DAttention> att_;
  std::vector<DMambaBlock> mamba_;
  std::vector<DHead> heads_;
  Buffer film_scale_, film_shift_;
  int frames_{0};
  Buffer spec_, raw_, x_, xt_, n_, p1_, p2_, p3_, p4_, p5_, dbc_, scores_,
      cos_, sin_;
};

bool HipNetwork::UploadLinear(const struct Linear& l, DLinear* d,
                              std::string* error,
                              const std::vector<float>* bias_override) {
  d->out = l.out;
  d->in = l.in;
  if (!d->weight.Upload(l.weight, error))
    return false;
  const std::vector<float>& bias = bias_override ? *bias_override : l.bias;
  return bias.empty() || d->bias.Upload(bias, error);
}

bool HipNetwork::UploadNorm(const struct Norm& n, DNorm* d,
                            std::string* error) {
  return d->weight.Upload(n.weight, error) && d->bias.Upload(n.bias, error);
}

bool HipNetwork::UploadMamba(const MambaLayer& m, DMamba* d,
                             std::string* error) {
  return UploadLinear(m.in_proj, &d->in_proj, error) &&
         UploadLinear(m.x_proj, &d->x_proj, error) &&
         UploadLinear(m.dt_proj, &d->dt_proj, error) &&
         UploadLinear(m.out_proj, &d->out_proj, error) &&
         d->conv_weight.Upload(m.conv_weight, error) &&
         d->conv_bias.Upload(m.conv_bias, error) &&
         d->a_t.Upload(m.a_t, error) && d->d.Upload(m.d, error);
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
  const int bands = w.bands(), width = w.config.width;
  enc_.resize(bands);
  enc_norm_.resize(bands);
  for (int b = 0; b < bands; ++b) {
    std::vector<float> bias = w.encoder_linears[b].bias;
    for (int i = 0; i < width; ++i)
      bias[i] += w.band_embedding[static_cast<std::size_t>(b) * width + i];
    if (!UploadNorm(w.encoder_norms[b], &enc_norm_[b], error) ||
        !UploadLinear(w.encoder_linears[b], &enc_[b], error, &bias))
      return false;
  }
  att_.resize(w.attention.size());
  for (std::size_t i = 0; i < w.attention.size(); ++i) {
    const AttentionBlock& a = w.attention[i];
    DAttention& d = att_[i];
    if (!UploadNorm(a.time_norm1, &d.tn1, error) ||
        !UploadNorm(a.time_norm2, &d.tn2, error) ||
        !UploadNorm(a.band_norm1, &d.bn1, error) ||
        !UploadNorm(a.band_norm2, &d.bn2, error) ||
        !UploadLinear(a.time_qkv, &d.tqkv, error) ||
        !UploadLinear(a.time_proj, &d.tproj, error) ||
        !UploadLinear(a.time_ffn1, &d.tf1, error) ||
        !UploadLinear(a.time_ffn2, &d.tf2, error) ||
        !UploadLinear(a.band_qkv, &d.bqkv, error) ||
        !UploadLinear(a.band_out, &d.bout, error) ||
        !UploadLinear(a.band_ffn1, &d.bf1, error) ||
        !UploadLinear(a.band_ffn2, &d.bf2, error))
      return false;
  }
  mamba_.resize(w.mamba.size());
  for (std::size_t i = 0; i < w.mamba.size(); ++i) {
    const MambaBlock& m = w.mamba[i];
    DMambaBlock& d = mamba_[i];
    const BidirectionalMamba* src[2] = {&m.time, &m.band};
    DBiMamba* dst[2] = {&d.time, &d.band};
    for (int j = 0; j < 2; ++j)
      if (!UploadMamba(src[j]->forward, &dst[j]->fwd, error) ||
          !UploadMamba(src[j]->backward, &dst[j]->bwd, error) ||
          !UploadLinear(src[j]->output_proj, &dst[j]->output_proj, error) ||
          !UploadNorm(src[j]->norm, &dst[j]->norm, error))
        return false;
  }
  heads_.resize(bands);
  for (int b = 0; b < bands; ++b)
    if (!UploadNorm(w.heads[b].norm, &heads_[b].norm, error) ||
        !UploadLinear(w.heads[b].hidden, &heads_[b].hidden, error) ||
        !UploadLinear(w.heads[b].out, &heads_[b].out, error))
      return false;
  return film_scale_.Upload(w.decoder_scale, error) &&
         film_shift_.Upload(w.decoder_shift, error);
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

bool HipNetwork::LN(const float* in, int rows, int width, long long ld_in,
                      const DNorm& n, float* out, long long ld_out,
                      std::string* error, const float* film_scale,
                      const float* film_shift) {
  LayerNormKernel<<<rows, kThreads, 0, stream_>>>(
      in, width, ld_in, n.weight.get(), n.bias.get(), film_scale, film_shift,
      out, ld_out);
  return Launched(error);
}

bool HipNetwork::Reserve(int frames, std::string* error) {
  if (frames <= frames_)
    return true;
  const Config& c = w_->config;
  const std::size_t bands = static_cast<std::size_t>(w_->bands());
  const std::size_t width = c.width, inner = c.inner();
  const std::size_t tokens = bands * frames;
  const std::size_t bins = c.bins();
  const std::size_t hd = c.head_dim(), heads = c.num_heads;
  // Time attention runs in groups of bands so the scores stay below ~128 MB.
  const std::size_t per_band = heads * frames * frames;
  const std::size_t group = std::max<std::size_t>(
      1, std::min<std::size_t>(bands, (32ULL << 20) / per_band));
  const std::size_t scores =
      std::max(group * per_band, static_cast<std::size_t>(frames) * heads *
                                     bands * bands);
  if (!spec_.Reserve(static_cast<std::size_t>(frames) * bins * 2, error) ||
      !raw_.Reserve(static_cast<std::size_t>(frames) * bins * 4, error) ||
      !x_.Reserve(tokens * width, error) ||
      !xt_.Reserve(tokens * width, error) ||
      !n_.Reserve(tokens * width, error) ||
      !p1_.Reserve(tokens * std::max(4 * width, 2 * inner), error) ||
      !p2_.Reserve(tokens * std::max(3 * width, inner), error) ||
      !p3_.Reserve(tokens * inner, error) ||
      !p4_.Reserve(tokens * std::max(width, inner), error) ||
      !p5_.Reserve(tokens * 2 * width, error) ||
      !dbc_.Reserve(tokens * (c.dt_rank() + 2 * c.mamba_state), error) ||
      !scores_.Reserve(scores, error))
    return false;
  // Rotary tables as the CPU network computes them.
  const int half = static_cast<int>(hd / 2);
  std::vector<float> cs(static_cast<std::size_t>(frames) * half),
      sn(cs.size());
  for (int i = 0; i < half; ++i) {
    const float inv = static_cast<float>(
        std::pow(10000.0f, -static_cast<float>(i) / static_cast<float>(half)));
    for (int f = 0; f < frames; ++f) {
      const float angle = static_cast<float>(f) * inv;
      cs[static_cast<std::size_t>(f) * half + i] =
          static_cast<float>(std::cos(static_cast<double>(angle)));
      sn[static_cast<std::size_t>(f) * half + i] =
          static_cast<float>(std::sin(static_cast<double>(angle)));
    }
  }
  if (!cos_.Upload(cs, error) || !sin_.Upload(sn, error))
    return false;
  frames_ = frames;
  return true;
}

bool HipNetwork::Attention(float* x, int seqs, int len, const DNorm& n1,
                           const DLinear& qkv, const DLinear& proj,
                           const DNorm& n2, const DLinear& f1,
                           const DLinear& f2, bool rope, bool exclusive,
                           std::string* error) {
  const Config& c = w_->config;
  const int width = c.width, heads = c.num_heads, hd = c.head_dim();
  const long long tokens = static_cast<long long>(seqs) * len;
  if (!LN(x, static_cast<int>(tokens), width, width, n1, n_.get(), width,
            error) ||
      !Lin(qkv, n_.get(), width, static_cast<int>(tokens), p2_.get(),
              3 * width, false, error))
    return false;
  // q, k, v, o [seq][head][pos][hd] share p1 (free until the FFN).
  float* q = p1_.get();
  float* k = q + tokens * width;
  float* v = k + tokens * width;
  float* o = v + tokens * width;
  Mark(2, "  attn norm+qkv");
  SplitHeadsKernel<<<Blocks(tokens * width), kThreads, 0, stream_>>>(
      p2_.get(), tokens, len, heads, hd, rope ? cos_.get() : nullptr,
      rope ? sin_.get() : nullptr, q, k, v);
  if (!Launched(error))
    return false;
  // Scores and products in groups of (sequence, head) pairs.
  const long long pairs = static_cast<long long>(seqs) * heads;
  const long long per_pair = static_cast<long long>(len) * len;
  const long long capacity =
      static_cast<long long>(scores_.bytes() / sizeof(float));
  const long long group = std::max(1LL, std::min(pairs, capacity / per_pair));
  const float one = 1.0f, zero = 0.0f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const long long stride = static_cast<long long>(len) * hd;
  for (long long p0 = 0; p0 < pairs; p0 += group) {
    const int g = static_cast<int>(std::min(group, pairs - p0));
    const float* qp = q + p0 * stride;
    const float* kp = k + p0 * stride;
    const float* vp = v + p0 * stride;
    float* op = o + p0 * stride;
    // S[pos_q][pos_k] = q . k (row-major [len][len]).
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
    // O[pos_q][d] = S . V.
    if (!CheckBlas(rocblas_sgemm_strided_batched(
                       blas_, rocblas_operation_none, rocblas_operation_none,
                       hd, len, len, &one, vp, hd, stride, scores_.get(), len,
                       per_pair, &zero, op, hd, stride, g),
                   "rocblas_sgemm_strided_batched (values)", error))
      return false;
  }
  Mark(2, "  attn split+scores+softmax+values");
  MergeHeadsKernel<<<Blocks(pairs * len), kThreads, 0, stream_>>>(
      o, v, pairs * len, len, heads, hd, exclusive ? 1 : 0,
      p4_.get());
  if (!Launched(error))
    return false;
  Mark(2, "  attn merge");
  if (!Lin(proj, p4_.get(), width, static_cast<int>(tokens), x, width, true,
              error) ||
      !LN(x, static_cast<int>(tokens), width, width, n2, n_.get(), width,
            error) ||
      !Lin(f1, n_.get(), width, static_cast<int>(tokens), p1_.get(),
              4 * width, false, error))
    return false;
  GeluKernel<<<Blocks(tokens * 4 * width), kThreads, 0, stream_>>>(
      p1_.get(), tokens * 4 * width);
  return Launched(error) &&
         Lin(f2, p1_.get(), 4 * width, static_cast<int>(tokens), x, width,
                true, error);
}

bool HipNetwork::Mamba(float* x, int seqs, int len, const DBiMamba& m,
                       std::string* error) {
  const Config& c = w_->config;
  const int width = c.width, inner = c.inner(), rank = c.dt_rank();
  const int ldbc = rank + 2 * c.mamba_state;
  const long long tokens = static_cast<long long>(seqs) * len;
  const int rows = static_cast<int>(tokens);
  float* cat = p5_.get();
  for (int dir = 0; dir < 2; ++dir) {
    const DMamba& l = dir == 0 ? m.fwd : m.bwd;
    float* xz = p1_.get();
    float* u = p2_.get();
    float* delta = p3_.get();
    float* y = p4_.get();
    if (!Lin(l.in_proj, x, width, rows, xz, 2 * inner, false, error))
      return false;
    Mark(2, "  mamba in_proj");
    ConvSiluKernel<<<Blocks(tokens * inner), kThreads, 0, stream_>>>(
        xz, tokens, len, inner, l.conv_weight.get(), l.conv_bias.get(),
        c.mamba_conv, dir, u);
    if (!Launched(error) ||
        !Lin(l.x_proj, u, inner, rows, dbc_.get(), ldbc, false, error) ||
        !Lin(l.dt_proj, dbc_.get(), ldbc, rows, delta, inner, false, error))
      return false;
    SoftplusKernel<<<Blocks(tokens * inner), kThreads, 0, stream_>>>(
        delta, tokens * inner);
    if (!Launched(error))
      return false;
    Mark(2, "  mamba conv+x_proj+dt");
    ScanKernel<<<Blocks(static_cast<long long>(seqs) * inner), kThreads, 0,
                 stream_>>>(seqs, len, inner, u, delta, dbc_.get(), ldbc, rank,
                            l.a_t.get(), l.d.get(), xz, dir, y);
    if (!Launched(error))
      return false;
    Mark(2, "  mamba scan");
    // cat[:, dir * width ..] = x + out_proj(y)
    float* half = cat + dir * width;
    if (!Check(hipMemcpy2DAsync(half, 2 * width * sizeof(float), x,
                                width * sizeof(float), width * sizeof(float),
                                tokens, hipMemcpyDeviceToDevice, stream_),
               "hipMemcpy2DAsync", error) ||
        !Lin(l.out_proj, y, inner, rows, half, 2 * width, true, error))
      return false;
  }
  float* o = n_.get();
  if (!Lin(m.output_proj, cat, 2 * width, rows, o, width, false, error) ||
      !LN(o, rows, width, width, m.norm, o, width, error))
    return false;
  AddKernel<<<Blocks(tokens * width), kThreads, 0, stream_>>>(x, o,
                                                              tokens * width);
  return Launched(error);
}

bool HipNetwork::Run(const std::vector<float>& spectrum, int frames,
                     std::vector<float>* raw, std::string* error) {
  const Config& c = w_->config;
  const int bins = c.bins(), width = c.width, bands = w_->bands();
  if (frames < 1 || spectrum.size() != static_cast<std::size_t>(frames) *
                                          bins * 2) {
    *error = "spectrum size does not match the frame count";
    return false;
  }
  if (!Reserve(frames, error) ||
      !Check(hipMemcpyAsync(spec_.get(), spectrum.data(),
                            spectrum.size() * sizeof(float),
                            hipMemcpyHostToDevice, stream_),
             "hipMemcpyAsync", error))
    return false;
  last_ = std::chrono::steady_clock::now();
  // Encode: x[band][frame] = W (LN(spectrum slice)) + b + embedding.
  for (int b = 0; b < bands; ++b) {
    const auto [start, end] = w_->edges[b];
    const int n = 2 * (end - start);
    if (!LN(spec_.get() + 2 * start, frames, n, 2 * bins, enc_norm_[b],
              n_.get(), n, error) ||
        !Lin(enc_[b], n_.get(), n, frames,
                x_.get() + static_cast<std::size_t>(b) * frames * width, width,
                false, error))
      return false;
  }
  Mark(1, "encode");
  const long long all = static_cast<long long>(bands) * frames * width;
  auto transpose = [&](const float* in, int outer, int inner, float* out) {
    TransposeKernel<<<Blocks(all), kThreads, 0, stream_>>>(in, outer, inner,
                                                           width, out);
    return Launched(error);
  };
  for (std::size_t i = 0; i < c.block_is_attention.size(); ++i) {
    const int index = w_->block_index[i];
    if (c.block_is_attention[i]) {
      const DAttention& a = att_[index];
      if (!Attention(x_.get(), bands, frames, a.tn1, a.tqkv, a.tproj, a.tn2,
                     a.tf1, a.tf2, true, c.exclusive_time, error) ||
          !transpose(x_.get(), bands, frames, xt_.get()) ||
          !Attention(xt_.get(), frames, bands, a.bn1, a.bqkv, a.bout, a.bn2,
                     a.bf1, a.bf2, false, c.exclusive_band, error) ||
          !transpose(xt_.get(), frames, bands, x_.get()))
        return false;
      Mark(1, "attention block");
    } else {
      const DMambaBlock& m = mamba_[index];
      if (!Mamba(x_.get(), bands, frames, m.time, error) ||
          !transpose(x_.get(), bands, frames, xt_.get()) ||
          !Mamba(xt_.get(), frames, bands, m.band, error) ||
          !transpose(xt_.get(), frames, bands, x_.get()))
        return false;
      Mark(1, "mamba block");
    }
  }
  // Decode per band: LN(FiLM(x)) -> hidden -> GELU -> 4 values per bin.
  for (int b = 0; b < bands; ++b) {
    const auto [start, end] = w_->edges[b];
    const DHead& head = heads_[b];
    if (!LN(x_.get() + static_cast<std::size_t>(b) * frames * width, frames,
              width, width, head.norm, n_.get(), width, error,
              film_scale_.get(), film_shift_.get()) ||
        !Lin(head.hidden, n_.get(), width, frames, p1_.get(), width, false,
                error))
      return false;
    GeluKernel<<<Blocks(static_cast<long long>(frames) * width), kThreads, 0,
                 stream_>>>(p1_.get(), static_cast<long long>(frames) * width);
    if (!Launched(error) ||
        !Lin(head.out, p1_.get(), width, frames,
                raw_.get() + static_cast<std::size_t>(start) * 4, bins * 4,
                false, error))
      return false;
  }
  Mark(1, "decode");
  raw->resize(static_cast<std::size_t>(frames) * bins * 4);
  return Check(hipMemcpyAsync(raw->data(), raw_.get(),
                              raw->size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "hipMemcpyAsync", error) &&
         Check(hipStreamSynchronize(stream_), "hipStreamSynchronize", error);
}

}  // namespace

std::unique_ptr<Network> CreateHipNetwork(
    std::shared_ptr<const Weights> weights, std::string* error) {
  auto network = std::make_unique<HipNetwork>(std::move(weights));
  if (!network->Init(error))
    return nullptr;
  return network;
}

}  // namespace gufo::models::voice_isolator
