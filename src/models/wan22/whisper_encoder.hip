// Written with AI assistance (Claude Code).
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "src/models/qwen3_asr/audio.hpp"
#include "src/models/wan22/tensor_file.hpp"
#include "src/models/wan22/whisper_encoder.hpp"

namespace gufo::models::wan22 {
namespace {

constexpr int kW = WhisperEncoder::kWidth;
constexpr int kT = WhisperEncoder::kFrames;
constexpr int kMel = WhisperEncoder::kMelBins;
constexpr int kMelT = WhisperEncoder::kMelFrames;
constexpr int kLayers = 32;
constexpr int kHeads = 20;
constexpr int kHeadDim = 64;
constexpr int kFfn = 5120;
constexpr int kThreads = 256;

void SetError(std::string* error, std::string m) {
  if (error != nullptr)
    *error = std::move(m);
}
bool Check(hipError_t s, const char* what, std::string* error) {
  if (s == hipSuccess)
    return true;
  SetError(error, std::string("Whisper encoder ") + what + ": " +
                      hipGetErrorString(s));
  return false;
}
unsigned Blocks(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }

__device__ __forceinline__ float BlockSum(float v, float* sh) {
  sh[threadIdx.x] = v;
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s /= 2) {
    if (threadIdx.x < s)
      sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  const float r = sh[0];
  __syncthreads();
  return r;
}

// y[t, r] += b[r] (optionally GELU (erf) after).
template<bool kGelu>
__global__ void BiasKernel(float* y, const float* b, int rows, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float v = y[i] + (b != nullptr ? b[i % rows] : 0.0F);
  if constexpr (kGelu)
    v = 0.5F * v * (1.0F + erff(v * 0.7071067811865476F));
  y[i] = v;
}

// col[t, ci * 3 + k] = x[ci, t * stride + k - 1] (x [channels][length] or
// time-major [length][channels] when `time_major`), zero outside.
__global__ void Im2ColKernel(const float* x, int channels, int length,
                             int stride, int out_len, bool time_major,
                             float* col) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = static_cast<std::size_t>(out_len) * channels * 3;
  if (i >= n)
    return;
  const int t = static_cast<int>(i / (channels * 3));
  const int r = static_cast<int>(i % (channels * 3));
  const int ci = r / 3, k = r % 3;
  const int src = t * stride + k - 1;
  float v = 0;
  if (src >= 0 && src < length)
    v = time_major ? x[static_cast<std::size_t>(src) * channels + ci]
                   : x[static_cast<std::size_t>(ci) * length + src];
  col[i] = v;
}

__global__ void AddKernel(float* y, const float* a, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] += a[i];
}

__global__ void LayerNormKernel(const float* x, const float* w, const float* b,
                                float* out) {
  __shared__ float sh[kThreads];
  const float* r = x + static_cast<std::size_t>(blockIdx.x) * kW;
  float s = 0;
  for (int c = threadIdx.x; c < kW; c += kThreads)
    s += r[c];
  const float mean = BlockSum(s, sh) / kW;
  float q = 0;
  for (int c = threadIdx.x; c < kW; c += kThreads) {
    const float d = r[c] - mean;
    q += d * d;
  }
  const float rstd = rsqrtf(BlockSum(q, sh) / kW + 1e-5F);
  float* o = out + static_cast<std::size_t>(blockIdx.x) * kW;
  for (int c = threadIdx.x; c < kW; c += kThreads)
    o[c] = (r[c] - mean) * rstd * w[c] + b[c];
}

__global__ void SoftmaxKernel(float* s, int columns) {
  __shared__ float sh[kThreads];
  float* r = s + static_cast<std::size_t>(blockIdx.x) * columns;
  float m = -INFINITY;
  for (int c = threadIdx.x; c < columns; c += kThreads)
    m = fmaxf(m, r[c]);
  sh[threadIdx.x] = m;
  __syncthreads();
  for (int st = kThreads / 2; st > 0; st /= 2) {
    if (threadIdx.x < st)
      sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + st]);
    __syncthreads();
  }
  m = sh[0];
  __syncthreads();
  float sum = 0;
  for (int c = threadIdx.x; c < columns; c += kThreads) {
    const float e = expf(r[c] - m);
    r[c] = e;
    sum += e;
  }
  const float inv = 1.0F / BlockSum(sum, sh);
  for (int c = threadIdx.x; c < columns; c += kThreads)
    r[c] *= inv;
}

// groups[t, g, c] += scale * x[t, c].
__global__ void AccumulateKernel(float* groups, const float* x, int group,
                                 float scale, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const std::size_t t = i / kW, c = i % kW;
  groups[(t * WhisperEncoder::kGroups + group) * kW + c] += scale * x[i];
}

class Buffer {
public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (p_ != nullptr)
      (void)hipFree(p_);
  }
  bool Allocate(std::size_t floats, std::string* error) {
    return Check(hipMalloc(&p_, std::max<std::size_t>(floats * 4, 256)),
                 "allocation", error);
  }
  float* get() const { return p_; }

private:
  float* p_{nullptr};
};

struct Layer {
  Buffer ln1_w, ln1_b, q_w, q_b, k_w, v_w, v_b, o_w, o_b, ln2_w, ln2_b, fc1_w,
      fc1_b, fc2_w, fc2_b;
};

}  // namespace

struct WhisperEncoder::Impl {
  ~Impl() {
    if (blas != nullptr)
      (void)rocblas_destroy_handle(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }
  // Row-major y[tokens, rows] = x[tokens, columns] . w[rows, columns]^T.
  bool Linear(const float* w, const float* b, const float* x, float* y,
              int tokens, int rows, int columns, bool gelu,
              std::string* error) {
    const float one = 1.0F, zero = 0.0F;
    if (rocblas_sgemm(blas, rocblas_operation_transpose, rocblas_operation_none,
                      rows, tokens, columns, &one, w, columns, x, columns,
                      &zero, y, rows) != rocblas_status_success) {
      SetError(error, "Whisper encoder: GEMM failed");
      return false;
    }
    const std::size_t n = static_cast<std::size_t>(tokens) * rows;
    if (gelu)
      BiasKernel<true><<<Blocks(n), 256, 0, stream>>>(y, b, rows, n);
    else
      BiasKernel<false><<<Blocks(n), 256, 0, stream>>>(y, b, rows, n);
    return true;
  }

  hipStream_t stream{nullptr};
  rocblas_handle blas{nullptr};
  Buffer conv1_w, conv1_b, conv2_w, conv2_b, positions, ln_w, ln_b;
  std::vector<Layer> layers;
  Buffer x, h, q, k, v, a, scores, ffn, col, mel, groups;
};

WhisperEncoder::WhisperEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
WhisperEncoder::~WhisperEncoder() = default;

std::unique_ptr<WhisperEncoder> WhisperEncoder::Load(
    const std::filesystem::path& file, std::string* error) {
  TensorFile tf;
  if (!tf.Open(file, error))
    return nullptr;
  std::string prefix = "model.encoder.";
  if (!tf.Has(prefix + "conv1.weight"))
    prefix = "encoder.";
  if (!tf.Has(prefix + "conv1.weight") ||
      !tf.Has(prefix + "layers.31.fc2.weight")) {
    SetError(error, "not a Whisper-large-v3 encoder: " + file.string());
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  Impl& m = *impl;
  if (!Check(hipStreamCreateWithFlags(&m.stream, hipStreamNonBlocking),
             "stream", error))
    return nullptr;
  if (rocblas_create_handle(&m.blas) != rocblas_status_success ||
      rocblas_set_stream(m.blas, m.stream) != rocblas_status_success) {
    SetError(error, "Whisper encoder rocBLAS handle");
    return nullptr;
  }
  std::vector<float> host;
  const auto load = [&](Buffer& b, const std::string& name, std::size_t n) {
    return tf.ReadF32(prefix + name, n, &host, error) &&
           b.Allocate(n, error) &&
           Check(hipMemcpy(b.get(), host.data(), n * 4, hipMemcpyHostToDevice),
                 "upload", error);
  };
  // Conv weights [out, in, 3] = row-major [out, in * 3] matching Im2Col.
  if (!load(m.conv1_w, "conv1.weight", static_cast<std::size_t>(kW) * kMel * 3) ||
      !load(m.conv1_b, "conv1.bias", kW) ||
      !load(m.conv2_w, "conv2.weight", static_cast<std::size_t>(kW) * kW * 3) ||
      !load(m.conv2_b, "conv2.bias", kW) ||
      !load(m.positions, "embed_positions.weight", static_cast<std::size_t>(kT) * kW) ||
      !load(m.ln_w, "layer_norm.weight", kW) ||
      !load(m.ln_b, "layer_norm.bias", kW))
    return nullptr;
  m.layers = std::vector<Layer>(kLayers);
  const std::size_t WW = static_cast<std::size_t>(kW) * kW;
  for (int i = 0; i < kLayers; ++i) {
    Layer& l = m.layers[i];
    const std::string p = "layers." + std::to_string(i) + ".";
    if (!load(l.ln1_w, p + "self_attn_layer_norm.weight", kW) ||
        !load(l.ln1_b, p + "self_attn_layer_norm.bias", kW) ||
        !load(l.q_w, p + "self_attn.q_proj.weight", WW) ||
        !load(l.q_b, p + "self_attn.q_proj.bias", kW) ||
        !load(l.k_w, p + "self_attn.k_proj.weight", WW) ||
        !load(l.v_w, p + "self_attn.v_proj.weight", WW) ||
        !load(l.v_b, p + "self_attn.v_proj.bias", kW) ||
        !load(l.o_w, p + "self_attn.out_proj.weight", WW) ||
        !load(l.o_b, p + "self_attn.out_proj.bias", kW) ||
        !load(l.ln2_w, p + "final_layer_norm.weight", kW) ||
        !load(l.ln2_b, p + "final_layer_norm.bias", kW) ||
        !load(l.fc1_w, p + "fc1.weight", static_cast<std::size_t>(kFfn) * kW) ||
        !load(l.fc1_b, p + "fc1.bias", kFfn) ||
        !load(l.fc2_w, p + "fc2.weight", static_cast<std::size_t>(kFfn) * kW) ||
        !load(l.fc2_b, p + "fc2.bias", kW))
      return nullptr;
  }
  const std::size_t T = kT, TW = T * kW;
  if (!m.x.Allocate(TW, error) || !m.h.Allocate(TW, error) ||
      !m.q.Allocate(TW, error) || !m.k.Allocate(TW, error) ||
      !m.v.Allocate(TW, error) || !m.a.Allocate(TW, error) ||
      !m.scores.Allocate(static_cast<std::size_t>(kHeads) * T * T, error) ||
      !m.ffn.Allocate(T * kFfn, error) ||
      !m.col.Allocate(T * kW * 3 * 2, error) ||
      !m.mel.Allocate(static_cast<std::size_t>(kMel) * kMelT, error) ||
      !m.groups.Allocate(TW * kGroups, error))
    return nullptr;
  return std::unique_ptr<WhisperEncoder>(new WhisperEncoder(std::move(impl)));
}

bool WhisperEncoder::EncodeGroups(std::span<const float> mel,
                                  std::vector<float>* groups,
                                  std::string* error) {
  Impl& m = *impl_;
  if (mel.size() != static_cast<std::size_t>(kMel) * kMelT) {
    SetError(error, "Whisper encoder: mel must be [128][3000]");
    return false;
  }
  hipStream_t s = m.stream;
  const std::size_t TW = static_cast<std::size_t>(kT) * kW;
  if (!Check(hipMemcpyAsync(m.mel.get(), mel.data(), mel.size() * 4,
                            hipMemcpyHostToDevice, s),
             "upload", error) ||
      !Check(hipMemsetAsync(m.groups.get(), 0, TW * kGroups * 4, s), "zero",
             error))
    return false;
  // conv1 (k3, p1) + GELU: [3000, 1280] in m.ffn (time-major).
  Im2ColKernel<<<Blocks(static_cast<std::size_t>(kMelT) * kMel * 3), 256, 0, s>>>(
      m.mel.get(), kMel, kMelT, 1, kMelT, false, m.col.get());
  if (!m.Linear(m.conv1_w.get(), m.conv1_b.get(), m.col.get(), m.ffn.get(),
                kMelT, kW, kMel * 3, true, error))
    return false;
  // conv2 (k3, s2, p1) + GELU + positions.
  Im2ColKernel<<<Blocks(TW * 3), 256, 0, s>>>(m.ffn.get(), kW, kMelT, 2, kT,
                                              true, m.col.get());
  if (!m.Linear(m.conv2_w.get(), m.conv2_b.get(), m.col.get(), m.x.get(), kT,
                kW, kW * 3, true, error))
    return false;
  AddKernel<<<Blocks(TW), 256, 0, s>>>(m.x.get(), m.positions.get(), TW);
  const float scaling = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
  const auto group_of = [](int state) { return state < 32 ? state / 8 : 4; };
  for (int i = 0; i < kLayers; ++i) {
    // Hidden state i (the input of layer i) into its group.
    AccumulateKernel<<<Blocks(TW), 256, 0, s>>>(m.groups.get(), m.x.get(),
                                                group_of(i), 1.0F / 8.0F, TW);
    const Layer& l = m.layers[i];
    LayerNormKernel<<<kT, kThreads, 0, s>>>(m.x.get(), l.ln1_w.get(),
                                            l.ln1_b.get(), m.h.get());
    if (!m.Linear(l.q_w.get(), l.q_b.get(), m.h.get(), m.q.get(), kT, kW, kW,
                  false, error) ||
        !m.Linear(l.k_w.get(), nullptr, m.h.get(), m.k.get(), kT, kW, kW, false,
                  error) ||
        !m.Linear(l.v_w.get(), l.v_b.get(), m.h.get(), m.v.get(), kT, kW, kW,
                  false, error))
      return false;
    const float zero = 0.0F, one = 1.0F;
    const rocblas_stride tt = static_cast<rocblas_stride>(kT) * kT;
    if (rocblas_sgemm_strided_batched(
            m.blas, rocblas_operation_transpose, rocblas_operation_none, kT, kT,
            kHeadDim, &scaling, m.k.get(), kW, kHeadDim, m.q.get(), kW,
            kHeadDim, &zero, m.scores.get(), kT, tt, kHeads) !=
        rocblas_status_success) {
      SetError(error, "Whisper encoder: score GEMM failed");
      return false;
    }
    SoftmaxKernel<<<kHeads * kT, kThreads, 0, s>>>(m.scores.get(), kT);
    if (rocblas_sgemm_strided_batched(
            m.blas, rocblas_operation_none, rocblas_operation_none, kHeadDim,
            kT, kT, &one, m.v.get(), kW, kHeadDim, m.scores.get(), kT, tt,
            &zero, m.a.get(), kW, kHeadDim, kHeads) != rocblas_status_success) {
      SetError(error, "Whisper encoder: value GEMM failed");
      return false;
    }
    if (!m.Linear(l.o_w.get(), l.o_b.get(), m.a.get(), m.h.get(), kT, kW, kW,
                  false, error))
      return false;
    AddKernel<<<Blocks(TW), 256, 0, s>>>(m.x.get(), m.h.get(), TW);
    LayerNormKernel<<<kT, kThreads, 0, s>>>(m.x.get(), l.ln2_w.get(),
                                            l.ln2_b.get(), m.h.get());
    if (!m.Linear(l.fc1_w.get(), l.fc1_b.get(), m.h.get(), m.ffn.get(), kT,
                  kFfn, kW, true, error) ||
        !m.Linear(l.fc2_w.get(), l.fc2_b.get(), m.ffn.get(), m.a.get(), kT, kW,
                  kFfn, false, error))
      return false;
    AddKernel<<<Blocks(TW), 256, 0, s>>>(m.x.get(), m.a.get(), TW);
  }
  LayerNormKernel<<<kT, kThreads, 0, s>>>(m.x.get(), m.ln_w.get(),
                                          m.ln_b.get(), m.h.get());
  AccumulateKernel<<<Blocks(TW), 256, 0, s>>>(m.groups.get(), m.h.get(), 4,
                                              1.0F, TW);
  groups->resize(TW * kGroups);
  return Check(hipGetLastError(), "launch", error) &&
         Check(hipMemcpyAsync(groups->data(), m.groups.get(),
                              groups->size() * 4, hipMemcpyDeviceToHost, s),
               "readback", error) &&
         Check(hipStreamSynchronize(s), "readback", error);
}

bool LongCatAudioFeatures(WhisperEncoder& encoder,
                          std::span<const float> speech16k, int fps,
                          std::vector<float>* features, int* video_length,
                          std::string* error) {
  constexpr std::size_t kChunk = 480000;  // 30 s, also the mel padding
  constexpr std::size_t kGW = static_cast<std::size_t>(WhisperEncoder::kGroups) *
                              WhisperEncoder::kWidth;
  const double seconds = static_cast<double>(speech16k.size()) / 16000.0;
  const int length = static_cast<int>(seconds * fps);
  if (length < 2) {
    SetError(error, "LongCat audio: speech too short");
    return false;
  }
  std::vector<float> all;  // [frames50][5][1280]
  for (std::size_t at = 0; at < speech16k.size(); at += kChunk) {
    std::vector<float> chunk(kChunk, 0.0F);
    const std::size_t n = std::min(kChunk, speech16k.size() - at);
    std::copy_n(speech16k.begin() + at, n, chunk.begin());
    qwen3_asr::LogMelFeatures mel;
    try {
      mel = qwen3_asr::ComputeLogMelFeatures(chunk);
    } catch (const std::exception& e) {
      SetError(error, std::string("LongCat audio: ") + e.what());
      return false;
    }
    if (mel.frames != WhisperEncoder::kMelFrames) {
      SetError(error, "LongCat audio: unexpected mel length");
      return false;
    }
    std::vector<float> groups;
    if (!encoder.EncodeGroups(mel.values, &groups, error))
      return false;
    all.insert(all.end(), groups.begin(), groups.end());
  }
  const int total = static_cast<int>(all.size() / kGW);
  const int in_len = std::min(total, 2 * length);
  features->assign(static_cast<std::size_t>(length) * kGW, 0.0F);
  // torch linear interpolation, align_corners=True.
  for (int i = 0; i < length; ++i) {
    const double pos = length > 1 ? static_cast<double>(i) * (in_len - 1) /
                                        (length - 1)
                                  : 0.0;
    const int i0 = std::min(static_cast<int>(std::floor(pos)), in_len - 1);
    const int i1 = std::min(i0 + 1, in_len - 1);
    const float w1 = static_cast<float>(pos - i0), w0 = 1.0F - w1;
    for (std::size_t c = 0; c < kGW; ++c)
      (*features)[static_cast<std::size_t>(i) * kGW + c] =
          w0 * all[static_cast<std::size_t>(i0) * kGW + c] +
          w1 * all[static_cast<std::size_t>(i1) * kGW + c];
  }
  *video_length = length;
  return true;
}

}  // namespace gufo::models::wan22
