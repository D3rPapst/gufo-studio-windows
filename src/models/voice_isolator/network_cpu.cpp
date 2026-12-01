// CPU (OpenMP) network of the voice isolator (see network.hpp). Layouts:
// features x[band][frame][width] (band-major) for the time phases and
// xt[frame][band][width] for the band phases; every token-wise layer runs as
// one SGEMM over a group of whole sequences (~4096 tokens), so the buffers
// stay small (about 120 MB besides the 256 MB of weights).
// Mirrors inworld/voice_isolation/model.py (VoiceIsolatorNetwork, offline).
// Written with AI assistance (Claude Code).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "src/models/voice_isolator/cpu_kernels.hpp"
#include "src/models/voice_isolator/network.hpp"

namespace gufo::models::voice_isolator {
namespace {

constexpr int kGroupTokens = 4096;

void LayerNorm(const float* in, int rows, int width, int ld_in,
               const Norm& norm, float* out, int ld_out) {
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    const float* x = in + static_cast<long long>(r) * ld_in;
    float* y = out + static_cast<long long>(r) * ld_out;
    double mean = 0;
    for (int i = 0; i < width; ++i)
      mean += x[i];
    mean /= width;
    double var = 0;
    for (int i = 0; i < width; ++i) {
      const double d = x[i] - mean;
      var += d * d;
    }
    var /= width;
    const float m = static_cast<float>(mean);
    const float inv = static_cast<float>(1.0 / std::sqrt(var + 1e-5));
    for (int i = 0; i < width; ++i)
      y[i] = (x[i] - m) * inv * norm.weight[i] + norm.bias[i];
  }
}

void Gelu(float* x, long long count) {
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < count; ++i)
    x[i] = 0.5f * x[i] *
           (1.0f + std::erf(x[i] * static_cast<float>(std::numbers::sqrt2 / 2)));
}

void Softplus(float* x, long long count) {
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < count; ++i)
    x[i] = x[i] > 20.0f ? x[i] : std::log1p(std::exp(x[i]));
}

class CpuNetwork final : public Network {
public:
  CpuNetwork(std::shared_ptr<const Weights> weights, int threads)
      : w_(std::move(weights)), k_(Kernels()), threads_(threads) {}

  [[nodiscard]] std::string device() const override { return "cpu"; }
  [[nodiscard]] std::string details() const override {
    int threads = threads_;
#if defined(_OPENMP)
    if (threads <= 0)
      threads = omp_get_max_threads();
#endif
    return std::string("kernels=") + k_.name +
           " threads=" + std::to_string(threads);
  }

  bool Run(const std::vector<float>& spectrum, int frames,
           std::vector<float>* raw, std::string* error) override;

private:
  void Gemm(int m, int n, int k, const float* a, int lda, const Linear& l,
            float* c, int ldc, bool accumulate, bool bias = true) const {
    k_.gemm(m, n, k, a, lda, l.weight.data(), l.in, true, c, ldc,
            bias && !l.bias.empty() ? l.bias.data() : nullptr, accumulate,
            true);
  }

  void Reserve(int frames);
  void Encode(const std::vector<float>& spectrum, int frames);
  void AttentionPhase(float* x, int seqs, int len, const Norm& n1,
                      const Linear& qkv, const Linear& proj, const Norm& n2,
                      const Linear& f1, const Linear& f2, bool rope,
                      bool exclusive);
  void MambaPhase(float* x, int seqs, int len, const BidirectionalMamba& m);
  void Transpose(const float* in, int outer, int inner, float* out) const;
  void Decode(int frames, std::vector<float>* raw);

  std::shared_ptr<const Weights> w_;
  const CpuKernels& k_;
  int threads_;
  int tokens_{0};
  std::vector<float> x_, xt_;
  std::vector<float> n_, p1_, p2_, p3_, p4_, p5_, dbc_;
  std::vector<float> rope_cos_, rope_sin_;
};

void CpuNetwork::Reserve(int frames) {
  const Config& c = w_->config;
  const int bands = w_->bands();
  const int width = c.width;
  const int group_bands = std::max(1, kGroupTokens / frames);
  const int group_frames = std::max(1, kGroupTokens / bands);
  const int tokens = std::max({std::min(group_bands, bands) * frames,
                               std::min(group_frames, frames) * bands, frames});
  const std::size_t all = static_cast<std::size_t>(bands) * frames * width;
  x_.resize(all);
  xt_.resize(all);
  if (tokens > tokens_) {
    const std::size_t t = static_cast<std::size_t>(tokens);
    const int inner = c.inner();
    n_.resize(t * width);
    p1_.resize(t * std::max(4 * width, 2 * inner));
    p2_.resize(t * std::max(3 * width, inner));
    p3_.resize(t * inner);
    p4_.resize(t * std::max(width, inner));
    p5_.resize(t * 2 * width);
    dbc_.resize(t * (c.dt_rank() + 2 * c.mamba_state));
    tokens_ = tokens;
  }
  // Rotary tables [frames][head_dim / 2] in float32 as model.rope_tables.
  const int half = c.head_dim() / 2;
  rope_cos_.resize(static_cast<std::size_t>(frames) * half);
  rope_sin_.resize(rope_cos_.size());
  for (int i = 0; i < half; ++i) {
    const float inv = static_cast<float>(
        std::pow(10000.0f, -static_cast<float>(i) / static_cast<float>(half)));
    for (int f = 0; f < frames; ++f) {
      const float angle = static_cast<float>(f) * inv;
      rope_cos_[static_cast<std::size_t>(f) * half + i] =
          static_cast<float>(std::cos(static_cast<double>(angle)));
      rope_sin_[static_cast<std::size_t>(f) * half + i] =
          static_cast<float>(std::sin(static_cast<double>(angle)));
    }
  }
}

void CpuNetwork::Encode(const std::vector<float>& spectrum, int frames) {
  const Config& c = w_->config;
  const int width = c.width;
  const int ld = 2 * c.bins();
  for (int b = 0; b < w_->bands(); ++b) {
    const auto [start, end] = w_->edges[b];
    const int n = 2 * (end - start);
    LayerNorm(spectrum.data() + 2 * start, frames, n, ld, w_->encoder_norms[b],
              n_.data(), n);
    float* xb = x_.data() + static_cast<std::size_t>(b) * frames * width;
    Gemm(frames, width, n, n_.data(), n, w_->encoder_linears[b], xb, width,
         false);
    const float* emb = w_->band_embedding.data() +
                       static_cast<std::size_t>(b) * width;
#pragma omp parallel for schedule(static)
    for (int t = 0; t < frames; ++t)
      for (int i = 0; i < width; ++i)
        xb[static_cast<std::size_t>(t) * width + i] += emb[i];
  }
}

void CpuNetwork::Transpose(const float* in, int outer, int inner,
                           float* out) const {
  // in[outer][inner][width] -> out[inner][outer][width]
  const int width = w_->config.width;
#pragma omp parallel for collapse(2) schedule(static)
  for (int o = 0; o < outer; ++o)
    for (int i = 0; i < inner; ++i)
      std::copy_n(in + (static_cast<std::size_t>(o) * inner + i) * width,
                  width,
                  out + (static_cast<std::size_t>(i) * outer + o) * width);
}

void CpuNetwork::AttentionPhase(float* x, int seqs, int len, const Norm& n1,
                                const Linear& qkv, const Linear& proj,
                                const Norm& n2, const Linear& f1,
                                const Linear& f2, bool rope, bool exclusive) {
  const Config& c = w_->config;
  const int width = c.width, heads = c.num_heads, hd = c.head_dim();
  const int half = hd / 2;
  const int group = std::max(1, std::min(seqs, kGroupTokens / len));
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int ld = 3 * width;
  for (int s0 = 0; s0 < seqs; s0 += group) {
    const int g = std::min(group, seqs - s0);
    const int tokens = g * len;
    float* xg = x + static_cast<std::size_t>(s0) * len * width;
    LayerNorm(xg, tokens, width, width, n1, n_.data(), width);
    float* q = p2_.data();
    Gemm(tokens, 3 * width, width, n_.data(), width, qkv, q, ld, false);
    if (rope) {
#pragma omp parallel for schedule(static)
      for (int t = 0; t < tokens; ++t) {
        const int f = t % len;
        const float* cs = rope_cos_.data() + static_cast<std::size_t>(f) * half;
        const float* sn = rope_sin_.data() + static_cast<std::size_t>(f) * half;
        for (int part = 0; part < 2; ++part)  // query, key
          for (int h = 0; h < heads; ++h) {
            float* v = q + static_cast<std::size_t>(t) * ld + part * width +
                       h * hd;
            for (int i = 0; i < half; ++i) {
              const float x1 = v[i], x2 = v[i + half];
              v[i] = x1 * cs[i] - x2 * sn[i];
              v[i + half] = x1 * sn[i] + x2 * cs[i];
            }
          }
      }
    }
    float* attn = p4_.data();
    const CpuKernels& k = k_;
#pragma omp parallel
    {
      std::vector<float> scores(static_cast<std::size_t>(len) * len);
#pragma omp for schedule(dynamic, 1)
      for (int job = 0; job < g * heads; ++job) {
        const int s = job / heads, h = job % heads;
        const float* base = q + static_cast<std::size_t>(s) * len * ld;
        const float* qh = base + h * hd;
        const float* kh = base + width + h * hd;
        const float* vh = base + 2 * width + h * hd;
        float* oh = attn + static_cast<std::size_t>(s) * len * width + h * hd;
        k.gemm(len, len, hd, qh, ld, kh, ld, true, scores.data(), len, nullptr,
               false, false);
        k.softmax(scores.data(), len, len, len, scale);
        k.gemm(len, hd, len, scores.data(), len, vh, ld, false, oh, width,
               nullptr, false, false);
        if (exclusive) {
          for (int t = 0; t < len; ++t) {
            float* o = oh + static_cast<std::size_t>(t) * width;
            const float* v = vh + static_cast<std::size_t>(t) * ld;
            float ov = 0, vv = 0;
            for (int i = 0; i < hd; ++i) {
              ov += o[i] * v[i];
              vv += v[i] * v[i];
            }
            const float coefficient = ov / std::max(vv, 1e-6f);
            for (int i = 0; i < hd; ++i)
              o[i] -= coefficient * v[i];
          }
        }
      }
    }
    Gemm(tokens, width, width, attn, width, proj, xg, width, true);
    LayerNorm(xg, tokens, width, width, n2, n_.data(), width);
    float* hidden = p1_.data();
    Gemm(tokens, 4 * width, width, n_.data(), width, f1, hidden, 4 * width,
         false);
    Gelu(hidden, static_cast<long long>(tokens) * 4 * width);
    Gemm(tokens, width, 4 * width, hidden, 4 * width, f2, xg, width, true);
  }
}

void CpuNetwork::MambaPhase(float* x, int seqs, int len,
                            const BidirectionalMamba& m) {
  const Config& c = w_->config;
  const int width = c.width, inner = c.inner(), rank = c.dt_rank();
  const int states = c.mamba_state, kernel = c.mamba_conv;
  const int ldbc = rank + 2 * states;
  const int group = std::max(1, std::min(seqs, kGroupTokens / len));
  for (int s0 = 0; s0 < seqs; s0 += group) {
    const int g = std::min(group, seqs - s0);
    const int tokens = g * len;
    float* xg = x + static_cast<std::size_t>(s0) * len * width;
    float* cat = p5_.data();
    for (int dir = 0; dir < 2; ++dir) {
      const MambaLayer& l = dir == 0 ? m.forward : m.backward;
      const bool reverse = dir == 1;
      float* xz = p1_.data();  // [tokens, 2 inner]: u | z
      Gemm(tokens, 2 * inner, width, xg, width, l.in_proj, xz, 2 * inner,
           false, false);
      float* u = p2_.data();  // [tokens, inner]
#pragma omp parallel for schedule(static)
      for (int t = 0; t < tokens; ++t) {
        const int s = t / len, f = t % len;
        float* out = u + static_cast<std::size_t>(t) * inner;
        for (int ch = 0; ch < inner; ++ch)
          out[ch] = l.conv_bias[ch];
        for (int kk = 0; kk < kernel; ++kk) {
          const int src = reverse ? f + (kernel - 1) - kk : f - (kernel - 1) + kk;
          if (src < 0 || src >= len)
            continue;
          const float* in = xz + (static_cast<std::size_t>(s) * len + src) *
                                     (2 * inner);
          for (int ch = 0; ch < inner; ++ch)
            out[ch] += l.conv_weight[static_cast<std::size_t>(ch) * kernel + kk] *
                       in[ch];
        }
        for (int ch = 0; ch < inner; ++ch)
          out[ch] = out[ch] / (1.0f + std::exp(-out[ch]));
      }
      float* dbc = dbc_.data();
      Gemm(tokens, ldbc, inner, u, inner, l.x_proj, dbc, ldbc, false, false);
      float* delta = p3_.data();
      Gemm(tokens, inner, rank, dbc, ldbc, l.dt_proj, delta, inner, false);
      Softplus(delta, static_cast<long long>(tokens) * inner);
      float* y = p4_.data();
      constexpr int kChannelBlock = 64;
      const int blocks = (inner + kChannelBlock - 1) / kChannelBlock;
      const CpuKernels& k = k_;
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
      for (int s = 0; s < g; ++s)
        for (int cb = 0; cb < blocks; ++cb) {
          const std::size_t row = static_cast<std::size_t>(s) * len;
          k.scan(len, inner, cb * kChannelBlock,
                 std::min(inner, (cb + 1) * kChannelBlock),
                 u + row * inner, inner, delta + row * inner, inner,
                 dbc + row * ldbc + rank, dbc + row * ldbc + rank + states,
                 ldbc, l.a_t.data(), l.d.data(), xz + row * 2 * inner + inner,
                 2 * inner, y + row * inner, inner, reverse);
        }
      // cat[:, dir * width ..] = out_proj(y) + x
      float* half = cat + dir * width;
#pragma omp parallel for schedule(static)
      for (int t = 0; t < tokens; ++t)
        std::copy_n(xg + static_cast<std::size_t>(t) * width, width,
                    half + static_cast<std::size_t>(t) * 2 * width);
      Gemm(tokens, width, inner, y, inner, l.out_proj, half, 2 * width, true,
           false);
    }
    float* o = n_.data();
    Gemm(tokens, width, 2 * width, cat, 2 * width, m.output_proj, o, width,
         false);
    LayerNorm(o, tokens, width, width, m.norm, o, width);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(tokens) * width; ++i)
      xg[i] += o[i];
  }
}

void CpuNetwork::Decode(int frames, std::vector<float>* raw) {
  const Config& c = w_->config;
  const int width = c.width, bins = c.bins();
  raw->assign(static_cast<std::size_t>(frames) * bins * 4, 0.0f);
  const float* scale = w_->decoder_scale.data();
  const float* shift = w_->decoder_shift.data();
  for (int b = 0; b < w_->bands(); ++b) {
    const auto [start, end] = w_->edges[b];
    const BandHead& head = w_->heads[b];
    const float* xb = x_.data() + static_cast<std::size_t>(b) * frames * width;
    float* film = p2_.data();
#pragma omp parallel for schedule(static)
    for (int t = 0; t < frames; ++t)
      for (int i = 0; i < width; ++i)
        film[static_cast<std::size_t>(t) * width + i] =
            xb[static_cast<std::size_t>(t) * width + i] * (1.0f + scale[i]) +
            shift[i];
    LayerNorm(film, frames, width, width, head.norm, n_.data(), width);
    float* hidden = p1_.data();
    Gemm(frames, width, width, n_.data(), width, head.hidden, hidden, width,
         false);
    Gelu(hidden, static_cast<long long>(frames) * width);
    Gemm(frames, 4 * (end - start), width, hidden, width, head.out,
         raw->data() + static_cast<std::size_t>(start) * 4, bins * 4, false);
  }
}

bool CpuNetwork::Run(const std::vector<float>& spectrum, int frames,
                     std::vector<float>* raw, std::string* error) {
  const Config& c = w_->config;
  if (frames < 1 ||
      spectrum.size() != static_cast<std::size_t>(frames) * c.bins() * 2) {
    if (error != nullptr)
      *error = "spectrum size does not match the frame count";
    return false;
  }
#if defined(_OPENMP)
  if (threads_ > 0)
    omp_set_num_threads(threads_);
#endif
  // GUFO_VOICE_ISOLATOR_PROFILE=1: seconds per phase on stderr.
  static const bool profile = std::getenv("GUFO_VOICE_ISOLATOR_PROFILE") != nullptr;
  auto last = std::chrono::steady_clock::now();
  auto mark = [&](const char* what) {
    if (!profile)
      return;
    const auto now = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[voice-isolator] %s %.3f s\n", what,
                 std::chrono::duration<double>(now - last).count());
    last = now;
  };
  Reserve(frames);
  Encode(spectrum, frames);
  mark("encode");
  const int bands = w_->bands();
  for (std::size_t i = 0; i < c.block_is_attention.size(); ++i) {
    const int index = w_->block_index[i];
    if (c.block_is_attention[i]) {
      const AttentionBlock& a = w_->attention[index];
      AttentionPhase(x_.data(), bands, frames, a.time_norm1, a.time_qkv,
                     a.time_proj, a.time_norm2, a.time_ffn1, a.time_ffn2, true,
                     c.exclusive_time);
      mark("attention time");
      Transpose(x_.data(), bands, frames, xt_.data());
      AttentionPhase(xt_.data(), frames, bands, a.band_norm1, a.band_qkv,
                     a.band_out, a.band_norm2, a.band_ffn1, a.band_ffn2, false,
                     c.exclusive_band);
      Transpose(xt_.data(), frames, bands, x_.data());
      mark("attention band");
    } else {
      const MambaBlock& m = w_->mamba[index];
      MambaPhase(x_.data(), bands, frames, m.time);
      mark("mamba time");
      Transpose(x_.data(), bands, frames, xt_.data());
      MambaPhase(xt_.data(), frames, bands, m.band);
      Transpose(xt_.data(), frames, bands, x_.data());
      mark("mamba band");
    }
  }
  Decode(frames, raw);
  mark("decode");
  return true;
}

}  // namespace

std::unique_ptr<Network> CreateCpuNetwork(
    std::shared_ptr<const Weights> weights, int threads) {
  return std::make_unique<CpuNetwork>(std::move(weights), threads);
}

}  // namespace gufo::models::voice_isolator
