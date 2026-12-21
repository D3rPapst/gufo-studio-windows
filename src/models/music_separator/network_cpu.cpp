// CPU (OpenMP) network of the Mel-Band RoFormer (see network.hpp). Layout
// x[frame][band][dim]; the time transformer runs on a transposed copy
// xt[band][frame][dim]. Every transformer works on groups of whole
// sequences (about 1024 tokens) with per-thread buffers, so besides the
// weights only x, xt and a few MB per thread are held. SGEMM and softmax
// come from the voice isolator's CPU kernels (AVX-512 or portable).
// Mirrors MelBandRoformer.forward (lucidrains BS-RoFormer lineage).
// Written with AI assistance (Claude Code).
#include <algorithm>
#include <cmath>
#include <numbers>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "src/models/music_separator/network.hpp"
#include "src/models/voice_isolator/cpu_kernels.hpp"

namespace gufo::models::music_separator {
namespace {

namespace vi = voice_isolator;

constexpr int kGroupTokens = 1024;

// F.normalize(x, dim=-1) * sqrt(width) * gamma (RMSNorm of the RoFormer).
void RmsRow(const float* x, int width, const float* gamma, float* y) {
  double sum = 0;
  for (int i = 0; i < width; ++i)
    sum += static_cast<double>(x[i]) * x[i];
  const double norm = std::max(std::sqrt(sum), 1e-12);
  const float scale = static_cast<float>(std::sqrt(static_cast<double>(width)) / norm);
  for (int i = 0; i < width; ++i)
    y[i] = x[i] * scale * gamma[i];
}

float Sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

class CpuNetwork final : public Network {
public:
  CpuNetwork(std::shared_ptr<const Weights> weights, int threads)
      : w_(std::move(weights)), k_(vi::Kernels()), threads_(threads) {}

  [[nodiscard]] std::string device() const override { return "cpu"; }
  [[nodiscard]] std::string details() const override {
    int threads = threads_;
#if defined(_OPENMP)
    if (threads <= 0)
      threads = omp_get_max_threads();
#endif
    return std::string("kernels=") + k_.name +
           " threads=" + std::to_string(threads) + " precision=fp32";
  }

  bool Run(const std::vector<float>& features, int frames,
           std::vector<float>* masks, std::string* error) override;

private:
  void RunTransformer(const Transformer& tr, float* x, int seqs, int len);

  std::shared_ptr<const Weights> w_;
  const vi::CpuKernels& k_;
  int threads_;
  std::vector<float> x_, xt_;
};

void CpuNetwork::RunTransformer(const Transformer& tr, float* x, int seqs,
                                int len) {
  const Config& c = w_->config;
  const int D = c.dim, H = c.heads, dh = c.dim_head, I = c.inner(),
            FF = c.ff_inner();
  const int group = std::max(1, std::min(seqs, kGroupTokens / std::max(len, 1)));
  const int groups = (seqs + group - 1) / group;
  const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
  const int half = dh / 2;
  // Rotary angles pos * freq in FP32 (RotaryEmbedding.forward), cos / sin.
  std::vector<float> cs(static_cast<std::size_t>(len) * half),
      sn(cs.size());
  for (int p = 0; p < len; ++p)
    for (int i = 0; i < half; ++i) {
      const float angle = static_cast<float>(p) * tr.rotary_freqs[i];
      cs[static_cast<std::size_t>(p) * half + i] = std::cos(angle);
      sn[static_cast<std::size_t>(p) * half + i] = std::sin(angle);
    }
#pragma omp parallel
  {
    const std::size_t rows_max = static_cast<std::size_t>(group) * len;
    std::vector<float> xn(rows_max * D), qkv(rows_max * 3 * I),
        att(rows_max * I), gate(rows_max * H), ff(rows_max * FF),
        qr(static_cast<std::size_t>(len) * dh),
        kr(static_cast<std::size_t>(len) * dh),
        scores(static_cast<std::size_t>(len) * len);
#pragma omp for schedule(dynamic, 1)
    for (int gi = 0; gi < groups; ++gi) {
      const int s0 = gi * group;
      const int n = std::min(group, seqs - s0);
      const int rows = n * len;
      float* X = x + static_cast<std::size_t>(s0) * len * D;
      for (const TransformerLayer& L : tr.layers) {
        for (int r = 0; r < rows; ++r)
          RmsRow(X + static_cast<std::size_t>(r) * D, D, L.attn_norm.data(),
                 xn.data() + static_cast<std::size_t>(r) * D);
        k_.gemm(rows, 3 * I, D, xn.data(), D, L.qkv.weight.data(), D, true,
                qkv.data(), 3 * I, nullptr, false, false);
        k_.gemm(rows, H, D, xn.data(), D, L.gates.weight.data(), D, true,
                gate.data(), H, L.gates.bias.data(), false, false);
        for (int s = 0; s < n; ++s) {
          const std::size_t row0 = static_cast<std::size_t>(s) * len;
          for (int h = 0; h < H; ++h) {
            for (int p = 0; p < len; ++p) {
              const float* q = qkv.data() + (row0 + p) * 3 * I + h * dh;
              const float* k = q + I;
              float* qo = qr.data() + static_cast<std::size_t>(p) * dh;
              float* ko = kr.data() + static_cast<std::size_t>(p) * dh;
              const float* cp = cs.data() + static_cast<std::size_t>(p) * half;
              const float* sp = sn.data() + static_cast<std::size_t>(p) * half;
              for (int i = 0; i < half; ++i) {
                const float q1 = q[2 * i], q2 = q[2 * i + 1];
                const float k1 = k[2 * i], k2 = k[2 * i + 1];
                qo[2 * i] = q1 * cp[i] - q2 * sp[i];
                qo[2 * i + 1] = q2 * cp[i] + q1 * sp[i];
                ko[2 * i] = k1 * cp[i] - k2 * sp[i];
                ko[2 * i + 1] = k2 * cp[i] + k1 * sp[i];
              }
            }
            k_.gemm(len, len, dh, qr.data(), dh, kr.data(), dh, true,
                    scores.data(), len, nullptr, false, false);
            k_.softmax(scores.data(), len, len, len, scale);
            const float* v = qkv.data() + row0 * 3 * I + 2 * I + h * dh;
            float* o = att.data() + row0 * I + h * dh;
            k_.gemm(len, dh, len, scores.data(), len, v, 3 * I, false, o, I,
                    nullptr, false, false);
            for (int p = 0; p < len; ++p) {
              const float g = Sigmoid(gate[(row0 + p) * H + h]);
              float* op = o + static_cast<std::size_t>(p) * I;
              for (int d = 0; d < dh; ++d)
                op[d] *= g;
            }
          }
        }
        k_.gemm(rows, D, I, att.data(), I, L.out.weight.data(), I, true, X, D,
                nullptr, true, false);
        for (int r = 0; r < rows; ++r)
          RmsRow(X + static_cast<std::size_t>(r) * D, D, L.ff_norm.data(),
                 xn.data() + static_cast<std::size_t>(r) * D);
        k_.gemm(rows, FF, D, xn.data(), D, L.ff1.weight.data(), D, true,
                ff.data(), FF, L.ff1.bias.data(), false, false);
        const std::size_t count = static_cast<std::size_t>(rows) * FF;
        for (std::size_t i = 0; i < count; ++i)
          ff[i] = 0.5f * ff[i] *
                  (1.0f + std::erf(ff[i] * static_cast<float>(
                                               std::numbers::sqrt2 / 2)));
        k_.gemm(rows, D, FF, ff.data(), FF, L.ff2.weight.data(), FF, true, X,
                D, L.ff2.bias.data(), true, false);
      }
      for (int r = 0; r < rows; ++r) {
        float* row = X + static_cast<std::size_t>(r) * D;
        RmsRow(row, D, tr.norm.data(), xn.data());
        std::copy(xn.data(), xn.data() + D, row);
      }
    }
  }
}

bool CpuNetwork::Run(const std::vector<float>& features, int frames,
                     std::vector<float>* masks, std::string* error) {
#if defined(_OPENMP)
  if (threads_ > 0)
    omp_set_num_threads(threads_);
#endif
  const Weights& w = *w_;
  const Config& c = w.config;
  const int bands = w.bands(), D = c.dim, F = w.features;
  if (frames <= 0 ||
      features.size() != static_cast<std::size_t>(frames) * F) {
    *error = "music separator: wrong feature size";
    return false;
  }
  const std::size_t tokens = static_cast<std::size_t>(frames) * bands;
  x_.assign(tokens * D, 0.0f);
  xt_.resize(tokens * D);
  // Band split: RMSNorm + Linear per band.
#pragma omp parallel
  {
    std::vector<float> buf;
#pragma omp for schedule(dynamic, 1)
    for (int b = 0; b < bands; ++b) {
      const int width = w.band_width[b];
      buf.resize(static_cast<std::size_t>(frames) * width);
      for (int t = 0; t < frames; ++t)
        RmsRow(features.data() + static_cast<std::size_t>(t) * F +
                   w.band_offset[b],
               width, w.split_norm[b].data(),
               buf.data() + static_cast<std::size_t>(t) * width);
      k_.gemm(frames, D, width, buf.data(), width, w.split[b].weight.data(),
              width, true, x_.data() + static_cast<std::size_t>(b) * D,
              bands * D, w.split[b].bias.data(), false, false);
    }
  }
  for (int d = 0; d < c.depth; ++d) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < frames; ++t)
      for (int b = 0; b < bands; ++b)
        std::copy_n(x_.data() + (static_cast<std::size_t>(t) * bands + b) * D,
                    D,
                    xt_.data() + (static_cast<std::size_t>(b) * frames + t) * D);
    RunTransformer(w.time[d], xt_.data(), bands, frames);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < frames; ++t)
      for (int b = 0; b < bands; ++b)
        std::copy_n(xt_.data() + (static_cast<std::size_t>(b) * frames + t) * D,
                    D,
                    x_.data() + (static_cast<std::size_t>(t) * bands + b) * D);
    RunTransformer(w.freq[d], x_.data(), frames, bands);
  }
  // Mask estimators: MLP (tanh) + GLU per band.
  masks->assign(static_cast<std::size_t>(c.num_stems) * frames * F, 0.0f);
  const int hidden = c.hidden();
  for (int s = 0; s < c.num_stems; ++s) {
    float* out_stem = masks->data() + static_cast<std::size_t>(s) * frames * F;
#pragma omp parallel
    {
      std::vector<float> h1(static_cast<std::size_t>(frames) * hidden),
          h2(h1.size()), last;
#pragma omp for schedule(dynamic, 1)
      for (int b = 0; b < bands; ++b) {
        const std::vector<Linear>& mlp = w.masks[s][b];
        const int width = w.band_width[b];
        k_.gemm(frames, hidden, D, x_.data() + static_cast<std::size_t>(b) * D,
                bands * D, mlp[0].weight.data(), D, true, h1.data(), hidden,
                mlp[0].bias.data(), false, false);
        for (float& v : h1)
          v = std::tanh(v);
        float* cur = h1.data();
        float* nxt = h2.data();
        for (std::size_t l = 1; l + 1 < mlp.size(); ++l) {
          k_.gemm(frames, hidden, hidden, cur, hidden, mlp[l].weight.data(),
                  hidden, true, nxt, hidden, mlp[l].bias.data(), false, false);
          for (std::size_t i = 0; i < h1.size(); ++i)
            nxt[i] = std::tanh(nxt[i]);
          std::swap(cur, nxt);
        }
        last.resize(static_cast<std::size_t>(frames) * 2 * width);
        k_.gemm(frames, 2 * width, hidden, cur, hidden,
                mlp.back().weight.data(), hidden, true, last.data(), 2 * width,
                mlp.back().bias.data(), false, false);
        for (int t = 0; t < frames; ++t) {
          const float* a = last.data() + static_cast<std::size_t>(t) * 2 * width;
          float* m = out_stem + static_cast<std::size_t>(t) * F + w.band_offset[b];
          for (int j = 0; j < width; ++j)
            m[j] = a[j] * Sigmoid(a[width + j]);
        }
      }
    }
  }
  return true;
}

}  // namespace

std::unique_ptr<Network> CreateCpuNetwork(std::shared_ptr<const Weights> weights,
                                          int threads) {
  return std::make_unique<CpuNetwork>(std::move(weights), threads);
}

}  // namespace gufo::models::music_separator
