// Written with AI assistance (Claude Code). The loop follows the official
// backends (acemusic/lm/flash_loop.py, src/cpp/llama.patch, Apache-2.0).
#include <hip/hip_runtime.h>

#include <cmath>
#include <fstream>

#include <gufo/ext/json.hpp>

#include "src/models/ace_music/kernels.hpp"
#include "src/models/ace_music/model.hpp"
#include "src/models/ace_music/sampler.hpp"

namespace gufo::models::ace_music {
namespace {

constexpr int kCore = 8;          // layers 8-15
constexpr int kInitialRows = 24576;  // the official loop table length

std::uint16_t HostBf16Bits(float v) { return ace_step::HostBf16(v); }

}  // namespace

bool LanguageModel::Load(const std::filesystem::path& dir, int depth,
                         int capacity, hipStream_t stream, Gemm* gemm,
                         std::string* error) {
  stream_ = stream;
  gemm_ = gemm;
  depth_ = depth;
  capacity_ = std::min(capacity, kInitialRows);
  if (depth < 1 || depth > 3) return ace_step::Fail(error, "loop depth must be 1, 2 or 3");
  SafetensorsFile f;
  if (!f.Open(dir / "model.safetensors", stream, error)) return false;
  const std::string base = "model.language_model.";
  const auto* embed = f.Find(base + "embed_tokens.weight");
  if (!embed || embed->shape.size() != 2 || embed->shape[1] != 2048)
    return ace_step::Fail(error, "ACE Music LM: missing embed_tokens");
  vocab_ = static_cast<int>(embed->shape[0]);
  TowerShape shape;  // Qwen3.5 2B defaults
  if (!tower_.Load(f, base + "layers.", base + "norm.weight", shape, stream, error) ||
      !f.Load(base + "embed_tokens.weight", static_cast<std::size_t>(vocab_) * 2048, embed_, true, error))
    return false;
  // Loop boundary: scale = softplus(dt_bias), decay = exp(-scale * exp(log_a)).
  float eps = 0;
  {
    std::ifstream in(dir / "loop" / "config.json", std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    if (text.empty()) return ace_step::Fail(error, "missing lm/loop/config.json");
    const auto cfg = json::parse(text);
    if (cfg.member_str("injection") == "orthoinj") {
      const auto* e = cfg.find("ortho_eps");
      eps = e && e->is_number() ? static_cast<float>(e->as_double()) : 1e-6f;
    }
  }
  ortho_eps_ = eps;
  SafetensorsFile loop;
  if (!loop.Open(dir / "loop" / "weights.safetensors", stream, error)) return false;
  std::vector<float> dt, log_a;
  if (!loop.ReadHost("dt_bias", 2048, &dt, error) || !loop.ReadHost("log_a", 2048, &log_a, error) ||
      !loop.Load("projection.weight", 2048 * 2048, projection_, true, error))
    return false;
  std::vector<float> scale(2048), decay(2048);
  for (int i = 0; i < 2048; ++i) {
    const double step = std::log1p(std::exp(static_cast<double>(dt[i])));
    // The MLX and vLLM backends keep both in BF16.
    scale[i] = ace_step::HostFloat(HostBf16Bits(static_cast<float>(step)));
    decay[i] = ace_step::HostFloat(HostBf16Bits(static_cast<float>(std::exp(-step * std::exp(static_cast<double>(log_a[i]))))));
  }
  // Initial state of the first core visit: no table is released; like the
  // MLX backend (flash_loop.py) it is normal noise for key 42 divided by
  // sqrt(width), in BF16.
  std::vector<float> initial = SeededNormal(static_cast<std::size_t>(kInitialRows) * 2048, 42);
  initial.resize(static_cast<std::size_t>(capacity_) * 2048);
  const float inv = 1.0f / std::sqrt(2048.0f);
  for (float& v : initial) v = ace_step::HostFloat(HostBf16Bits(v * inv));
  if (!UploadF32(scale, scale_, error) || !UploadF32(decay, decay_, error) ||
      !UploadF32(initial, initial_, error) || !loop.Finish(error))
    return false;
  layout_.clear();
  for (int i = 0; i < kCore; ++i) layout_.push_back(i);
  for (int v = 0; v < depth; ++v)
    for (int i = kCore; i < 2 * kCore; ++i) layout_.push_back(i);
  for (int i = 2 * kCore; i < 3 * kCore; ++i) layout_.push_back(i);
  caches_.resize(layout_.size());
  for (std::size_t i = 0; i < layout_.size(); ++i)
    if (!tower_.InitCache(caches_[i], layout_[i], capacity_, error)) return false;
  if (!logits_.Allocate(static_cast<std::size_t>(vocab_) * 4, error) ||
      !last_.Allocate(2048 * 2, error))
    return false;
  Reset();
  return true;
}

void LanguageModel::Reset() {
  for (std::size_t i = 0; i < caches_.size(); ++i) tower_.ResetCache(caches_[i], stream_);
  position_ = 0;
}

bool LanguageModel::Feed(const std::vector<std::uint32_t>& ids, int first,
                         int count, std::vector<float>* logits,
                         std::string* error) {
  const int S = static_cast<int>(ids.size());
  if (S == 0) return ace_step::Fail(error, "no tokens");
  if (position_ + S > capacity_) return ace_step::Fail(error, "ACE Music LM context is full");
  if (S > rows_) {
    if (!tower_.Reserve(scratch_, S, error) ||
        !x_.Reserve(static_cast<std::size_t>(S) * 2048 * 4, error) ||
        !write_.Reserve(static_cast<std::size_t>(S) * 2048 * 4, error) ||
        !ids_.Reserve(static_cast<std::size_t>(S) * 4, error))
      return false;
    rows_ = S;
  }
  std::vector<int> host(ids.begin(), ids.end());
  if (!ace_step::Check(hipMemcpyAsync(ids_.get(), host.data(), host.size() * 4,
                                      hipMemcpyHostToDevice, stream_),
                       "ids", error))
    return false;
  float* x = x_.f32();
  LaunchGather(embed_.bf16(), static_cast<const int*>(ids_.get()), S, 2048, x, stream_);
  for (std::size_t v = 0; v < layout_.size(); ++v) {
    const int index = static_cast<int>(v);
    if (index >= kCore && index < kCore + kCore * depth_ && (index - kCore) % kCore == 0) {
      const bool first_visit = index == kCore;
      if (first_visit) {
        LaunchToBf16(x, static_cast<std::size_t>(S) * 2048, scratch_.normed.bf16(), stream_);
        if (!gemm_->Bf16(projection_.bf16(), scratch_.normed.bf16(), scratch_.out.bf16(), S,
                         2048, 2048, error))
          return false;
      }
      LaunchLoopBoundary(x, scratch_.out.bf16(), write_.f32(), scale_.f32(), decay_.f32(),
                         initial_.f32(), position_, S, 2048, ortho_eps_, first_visit, stream_);
    }
    if (!tower_.Layer(*gemm_, scratch_, layout_[v], x, S, position_, &caches_[v], true,
                      false, -1, stream_, error))
      return false;
  }
  position_ += S;
  if (count <= 0) return true;
  tower_.FinalNorm(x + static_cast<std::size_t>(S - 1) * 2048, 1, last_.bf16(), nullptr, stream_);
  if (!gemm_->Run(embed_.bf16() + static_cast<std::size_t>(first) * 2048, nullptr,
                  last_.get(), logits_.get(), 1, count, 2048, Elem::kBf16, Elem::kF32, error))
    return false;
  logits->resize(count);
  return ace_step::Check(hipMemcpyAsync(logits->data(), logits_.get(),
                                        static_cast<std::size_t>(count) * 4,
                                        hipMemcpyDeviceToHost, stream_),
                         "logits", error) &&
         ace_step::Check(hipStreamSynchronize(stream_), "lm", error);
}

}  // namespace gufo::models::ace_music
