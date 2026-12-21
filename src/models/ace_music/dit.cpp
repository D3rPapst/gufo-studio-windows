// Written with AI assistance (Claude Code). Follows the official PyTorch DiT
// (acemusic/backend/pytorch/dit_model.py, dit_tower.py) and its C++ port
// (src/cpp/src/dit.h, dit-generate.h), Apache-2.0.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <fstream>

#include <gufo/ext/json.hpp>

#include "src/models/ace_music/kernels.hpp"
#include "src/models/ace_music/model.hpp"
#include "src/models/ace_music/sampler.hpp"
#include "src/models/ace_step/kernels.hpp"

namespace gufo::models::ace_music {
namespace {

constexpr int kHidden = 2048, kText = 1024, kLatent = 128;

bool Hip(hipError_t s, const char* what, std::string* error) {
  return ace_step::Check(s, what, error);
}

std::vector<std::uint16_t> ToBf16Host(const float* v, std::size_t n) {
  std::vector<std::uint16_t> r(n);
  for (std::size_t i = 0; i < n; ++i) r[i] = ace_step::HostBf16(v[i]);
  return r;
}

bool UploadBf16(const std::vector<float>& v, DeviceBuffer& b, std::string* error) {
  const auto h = ToBf16Host(v.data(), v.size());
  if (!b.Allocate(h.size() * 2, error)) return false;
  return Hip(hipMemcpy(b.get(), h.data(), h.size() * 2, hipMemcpyHostToDevice), "upload", error);
}

}  // namespace

bool Dit::Load(const std::filesystem::path& dir, hipStream_t stream, Gemm* gemm,
               std::string* error) {
  stream_ = stream;
  gemm_ = gemm;
  {
    std::ifstream in(dir / "config.json", std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    if (text.empty()) return ace_step::Fail(error, "missing dit/config.json");
    const auto cfg = json::parse(text);
    if (const auto* s = cfg.find("sampler"))
      if (const auto* v = s->find("shift"); v && v->is_number())
        shift_ = static_cast<float>(v->as_double());
  }
  SafetensorsFile f;
  if (!f.Open(dir / "weights.safetensors", stream, error)) return false;
  TowerShape big;
  TowerShape text;
  text.hidden = kText;
  text.intermediate = 3584;
  if (!backbone_.Load(f, "model.transformer.layers.", "model.final_norm.weight", big, stream, error) ||
      !prompt_.Load(f, "prompt_encoder.transformer.layers.", "prompt_encoder.norm.weight", text, stream, error) ||
      !lyric_.Load(f, "lyrics_encoder.transformer.layers.", "lyrics_encoder.norm.weight", text, stream, error))
    return false;
  std::vector<float> v;
  auto rd = [&](const std::string& n, std::size_t c) {
    if (!f.ReadHost(n, c, &v, error)) {
      if (error && error->empty()) *error = "missing DiT tensor " + n;
      return false;
    }
    return true;
  };
  auto bf = [&](const std::string& n, std::size_t c, DeviceBuffer& b) {
    if (!f.Load(n, c, b, true, error)) {
      if (error && error->empty()) *error = "missing DiT tensor " + n;
      return false;
    }
    return true;
  };
  auto f32 = [&](const std::string& n, std::size_t c, DeviceBuffer& b) {
    return rd(n, c) && UploadF32(v, b, error);
  };
  const std::size_t H = kHidden;
  if (!bf("prompt_encoder.embed_tokens.weight", 248320ULL * kText, prompt_embed_) ||
      !bf("lyrics_encoder.embed_tokens.weight", 248320ULL * kText, lyric_embed_) ||
      !bf("model.prompt_proj.weight", H * kText, prompt_w_) ||
      !f32("model.prompt_proj.bias", H, prompt_b_) ||
      !bf("model.lyric_proj.weight", H * kText, lyric_w_) ||
      !f32("model.lyric_proj.bias", H, lyric_b_) ||
      !bf("model.target_proj.weight", H * kLatent, target_w_) ||
      !bf("model.target_proj.bias", H, target_b_) ||
      !bf("model.src_proj.weight", H * kLatent, src_w_) ||
      !bf("model.src_proj.bias", H, src_b_) ||
      !f32("model.proj_in.bias", H, in_b_) ||
      !bf("model.proj_out.bias", H, out_b_) ||
      !bf("model.flow_head.weight", kLatent * H, flow_w_) ||
      !f32("model.flow_head.bias", kLatent, flow_b_) ||
      !bf("model.t_embed.mlp.0.weight", H * 256, t0_w_) ||
      !f32("model.t_embed.mlp.0.bias", H, t0_b_) ||
      !bf("model.t_embed.mlp.2.weight", H * H, t2_w_) ||
      !f32("model.t_embed.mlp.2.bias", H, t2_b_) ||
      !bf("model.embeddings.ace_music_token_embed.weight", 32768ULL * 512, music_embed_) ||
      !bf("model.embeddings.ace_music_token_proj.weight", H * 512, music_proj_))
    return false;
  // proj_in [2048][8192]: the noisy-latent part and the constant part.
  if (!rd("model.proj_in.weight", H * 4 * H)) return false;
  {
    std::vector<float> a(H * H), b(H * 3 * H);
    for (std::size_t r = 0; r < H; ++r) {
      std::copy(v.begin() + r * 4 * H, v.begin() + r * 4 * H + H, a.begin() + r * H);
      std::copy(v.begin() + r * 4 * H + H, v.begin() + (r + 1) * 4 * H, b.begin() + r * 3 * H);
    }
    if (!UploadBf16(a, in_target_, error) || !UploadBf16(b, in_static_, error)) return false;
  }
  // proj_out is a transposed 1x1 convolution [in][out][1]: the linear weight
  // is its transpose.
  if (!rd("model.proj_out.weight", H * H)) return false;
  {
    std::vector<float> t(H * H);
    for (std::size_t i = 0; i < H; ++i)
      for (std::size_t o = 0; o < H; ++o) t[o * H + i] = v[i * H + o];
    if (!UploadBf16(t, out_w_, error)) return false;
  }
  if (!rd("model.embeddings.mask_embed.weight", 2 * H)) return false;
  mask_embed_ = v;
  const auto* te = f.Find("model.embeddings.time_embed.weight");
  if (!te || te->shape.size() != 2) return ace_step::Fail(error, "missing time_embed");
  time_marks_ = static_cast<int>(te->shape[0]);
  if (!rd("model.embeddings.time_embed.weight", static_cast<std::size_t>(time_marks_) * H)) return false;
  time_embed_ = v;
  if (!rd("model.vocal_ref_encoder.null_token", H)) return false;
  null_vocal_ = v;
  const auto* sl = f.Find("silence_latents");
  if (!sl || sl->shape.size() != 3) return ace_step::Fail(error, "missing silence_latents");
  silence_rows_ = static_cast<int>(sl->shape[1]);
  if (!rd("silence_latents", static_cast<std::size_t>(silence_rows_) * kLatent)) return false;
  silence_ = v;
  return f.Finish(error) && time_in_.Allocate(256 * 2, error) &&
         time_mid_.Allocate(H * 4, error) && tail_.Allocate(H * 2, error);
}

bool Dit::EncodeOne(const Tower& t, const DeviceBuffer& table,
                    const std::vector<std::uint32_t>& ids, const DeviceBuffer& w,
                    const DeviceBuffer& b, DeviceBuffer& out_text,
                    DeviceBuffer& out_proj, std::string* error) {
  const int n = static_cast<int>(ids.size());
  if (n == 0) return ace_step::Fail(error, "empty text condition");
  if (!t.Reserve(text_scratch_, n, error) ||
      !out_text.Reserve(static_cast<std::size_t>(n) * kText * 4, error) ||
      !out_proj.Reserve(static_cast<std::size_t>(n) * kHidden * 4, error) ||
      !codes_dev_.Reserve(static_cast<std::size_t>(n) * 4, error))
    return false;
  std::vector<int> host(ids.begin(), ids.end());
  if (!Hip(hipMemcpyAsync(codes_dev_.get(), host.data(), host.size() * 4, hipMemcpyHostToDevice, stream_),
           "text ids", error))
    return false;
  float* x = out_text.f32();
  LaunchGather(table.bf16(), static_cast<const int*>(codes_dev_.get()), n, kText, x, stream_);
  for (int i = 0; i < t.shape().layers; ++i)
    if (!t.Layer(*gemm_, text_scratch_, i, x, n, 0, nullptr, true, false, -1, stream_, error))
      return false;
  t.FinalNorm(x, n, text_scratch_.normed.bf16(), x, stream_);
  if (!gemm_->Run(w.get(), b.get(), text_scratch_.normed.get(), out_proj.get(), n, kHidden,
                  kText, Elem::kBf16, Elem::kF32, error))
    return false;
  prepared_codes_.clear();  // the codes buffer was reused
  return Hip(hipStreamSynchronize(stream_), "text", error);
}

bool Dit::Encode(const std::vector<std::uint32_t>& prompt,
                 const std::vector<std::uint32_t>& lyric, std::string* error) {
  if (!EncodeOne(prompt_, prompt_embed_, prompt, prompt_w_, prompt_b_, prompt_text_, prompt_h_, error) ||
      !EncodeOne(lyric_, lyric_embed_, lyric, lyric_w_, lyric_b_, lyric_text_, lyric_h_, error))
    return false;
  prompt_rows_ = static_cast<int>(prompt.size());
  lyric_rows_ = static_cast<int>(lyric.size());
  return true;
}

bool Dit::DownloadText(std::vector<float>* p, std::vector<float>* l, std::string* error) {
  p->resize(static_cast<std::size_t>(prompt_rows_) * kText);
  l->resize(static_cast<std::size_t>(lyric_rows_) * kText);
  return Hip(hipMemcpy(p->data(), prompt_text_.get(), p->size() * 4, hipMemcpyDeviceToHost), "text", error) &&
         Hip(hipMemcpy(l->data(), lyric_text_.get(), l->size() * 4, hipMemcpyDeviceToHost), "text", error);
}

bool Dit::PrepareAudio(const std::vector<int>& codes, const std::vector<int>& mask,
                       std::string* error) {
  const int L = static_cast<int>(codes.size());
  const std::size_t H = kHidden;
  DeviceBuffer tail_in, static_tail;
  if (!static_h_.Reserve(L * H * 4, error) || !static_tail.Allocate(L * 3 * H * 2, error) ||
      !tail_in.Allocate(static_cast<std::size_t>(L) * kLatent * 2, error) ||
      !codes_dev_.Reserve(static_cast<std::size_t>(L) * 4, error) ||
      !music_.Reserve(static_cast<std::size_t>(L) * 512 * 4, error) ||
      !music_bf_.Reserve(L * H * 2, error))
    return false;
  // Source latent rows: the training silence, from its first row on.
  std::vector<float> source(static_cast<std::size_t>(L) * kLatent);
  for (int i = 0; i < L; ++i)
    std::copy_n(silence_.data() + static_cast<std::size_t>(i % silence_rows_) * kLatent, kLatent,
                source.data() + static_cast<std::size_t>(i) * kLatent);
  const auto src16 = ToBf16Host(source.data(), source.size());
  // Mask and time-mark embeddings (every fifth frame).
  std::vector<std::uint16_t> embeds(static_cast<std::size_t>(L) * 2 * H);
  for (int i = 0; i < L; ++i) {
    const int mark = i % 5 == 0 ? std::min(i / 5 + 1, time_marks_ - 1) : 0;
    for (std::size_t c = 0; c < H; ++c) {
      embeds[i * 2 * H + c] = ace_step::HostBf16(mask_embed_[mask[i] * H + c]);
      embeds[i * 2 * H + H + c] = ace_step::HostBf16(time_embed_[mark * H + c]);
    }
  }
  if (!Hip(hipMemcpyAsync(tail_in.get(), src16.data(), src16.size() * 2, hipMemcpyHostToDevice, stream_), "source", error) ||
      !gemm_->Run(src_w_.get(), src_b_.get(), tail_in.get(), static_tail.get(), L, kHidden, kLatent,
                  Elem::kBf16, Elem::kBf16, error, 3 * kHidden) ||
      !Hip(hipMemcpy2DAsync(static_tail.bf16() + H, 3 * H * 2, embeds.data(), 2 * H * 2, 2 * H * 2, L,
                            hipMemcpyHostToDevice, stream_), "embeds", error) ||
      !gemm_->Run(in_static_.get(), in_b_.get(), static_tail.get(), static_h_.get(), L, kHidden,
                  3 * kHidden, Elem::kBf16, Elem::kF32, error))
    return false;
  if (!Hip(hipMemcpyAsync(codes_dev_.get(), codes.data(), codes.size() * 4, hipMemcpyHostToDevice, stream_), "codes", error))
    return false;
  LaunchGather(music_embed_.bf16(), static_cast<const int*>(codes_dev_.get()), L, 512, music_.f32(), stream_);
  LaunchToBf16(music_.f32(), static_cast<std::size_t>(L) * 512, music_bf_.bf16(), stream_);
  if (!gemm_->Run(music_proj_.get(), nullptr, music_bf_.get(), target_.Reserve(L * H * 2, error) ? target_.get() : nullptr,
                  L, kHidden, 512, Elem::kBf16, Elem::kBf16, error))
    return false;
  LaunchAddBf16(static_h_.f32(), target_.bf16(), kHidden, L, kHidden, 1.0f, stream_);
  if (!Hip(hipStreamSynchronize(stream_), "prepare", error)) return false;
  prepared_codes_ = codes;
  prepared_mask_ = mask;
  return true;
}

bool Dit::Velocity(const std::vector<int>& codes, const std::vector<int>& mask,
                   const std::vector<float>& value, float time,
                   std::vector<float>* velocity, std::string* error) {
  const auto started = std::chrono::steady_clock::now();
  const int L = static_cast<int>(codes.size());
  if (codes != prepared_codes_ || mask != prepared_mask_)
    if (!PrepareAudio(codes, mask, error)) return false;
  const int P = prompt_rows_, Ly = lyric_rows_;
  const int total = P + Ly + 2 + L, audio = total - L;
  const std::size_t H = kHidden;
  if (!backbone_.Reserve(scratch_, total, error) || !x_.Reserve(total * H * 4, error) ||
      !value_.Reserve(static_cast<std::size_t>(L) * kLatent * 2, error) ||
      !target_.Reserve(L * H * 2, error) || !hidden_.Reserve(L * H * 2, error) ||
      !depatched_.Reserve(L * H * 2, error) ||
      !velocity_.Reserve(static_cast<std::size_t>(L) * kLatent * 4, error))
    return false;
  float* x = x_.f32();
  if (!Hip(hipMemcpyAsync(x, prompt_h_.get(), P * H * 4, hipMemcpyDeviceToDevice, stream_), "prefix", error) ||
      !Hip(hipMemcpyAsync(x + P * H, lyric_h_.get(), Ly * H * 4, hipMemcpyDeviceToDevice, stream_), "prefix", error) ||
      !Hip(hipMemcpyAsync(x + (P + Ly) * H, null_vocal_.data(), H * 4, hipMemcpyHostToDevice, stream_), "vocal", error))
    return false;
  // Time token: sinusoid (cosines, then sines) -> linear -> SiLU -> linear.
  {
    float wave[256];
    for (int i = 0; i < 128; ++i) {
      const float freq = std::exp(-std::log(10000.0f) * static_cast<float>(i) / 128.0f);
      wave[i] = std::cos(time * freq);
      wave[128 + i] = std::sin(time * freq);
    }
    const auto w16 = ToBf16Host(wave, 256);
    std::vector<float> mid(H);
    if (!Hip(hipMemcpyAsync(time_in_.get(), w16.data(), 512, hipMemcpyHostToDevice, stream_), "time", error) ||
        !gemm_->Run(t0_w_.get(), t0_b_.get(), time_in_.get(), time_mid_.get(), 1, kHidden, 256,
                    Elem::kBf16, Elem::kF32, error) ||
        !Hip(hipMemcpyAsync(mid.data(), time_mid_.get(), H * 4, hipMemcpyDeviceToHost, stream_), "time", error) ||
        !Hip(hipStreamSynchronize(stream_), "time", error))
      return false;
    std::vector<std::uint16_t> act(H);
    for (std::size_t i = 0; i < H; ++i) {
      const float m = ace_step::HostFloat(ace_step::HostBf16(mid[i]));
      act[i] = ace_step::HostBf16(m / (1.0f + std::exp(-m)));
    }
    if (!Hip(hipMemcpyAsync(tail_.get(), act.data(), H * 2, hipMemcpyHostToDevice, stream_), "time", error) ||
        !gemm_->Run(t2_w_.get(), t2_b_.get(), tail_.get(), x + (P + Ly + 1) * H, 1, kHidden, kHidden,
                    Elem::kBf16, Elem::kF32, error))
      return false;
  }
  // Audio rows: target_proj(value) through the noisy-latent part of proj_in,
  // plus the constant part.
  const auto v16 = ToBf16Host(value.data(), static_cast<std::size_t>(L) * kLatent);
  if (!Hip(hipMemcpyAsync(value_.get(), v16.data(), v16.size() * 2, hipMemcpyHostToDevice, stream_), "value", error) ||
      !gemm_->Run(target_w_.get(), target_b_.get(), value_.get(), target_.get(), L, kHidden, kLatent,
                  Elem::kBf16, Elem::kBf16, error) ||
      !gemm_->Run(in_target_.get(), nullptr, target_.get(), x + static_cast<std::size_t>(audio) * H, L,
                  kHidden, kHidden, Elem::kBf16, Elem::kF32, error))
    return false;
  ace_step::LaunchAdd(x + static_cast<std::size_t>(audio) * H, static_h_.f32(), L * H, stream_);
  for (int i = 0; i < backbone_.shape().layers; ++i) {
    const bool reverse = !backbone_.layer(i).full && i % 2 == 1;
    if (!backbone_.Layer(*gemm_, scratch_, i, x, total, 0, nullptr, false, reverse, audio, stream_, error))
      return false;
  }
  backbone_.FinalNorm(x + static_cast<std::size_t>(audio) * H, L, hidden_.bf16(), nullptr, stream_);
  if (!gemm_->Run(out_w_.get(), out_b_.get(), hidden_.get(), depatched_.get(), L, kHidden, kHidden,
                  Elem::kBf16, Elem::kBf16, error) ||
      !gemm_->Run(flow_w_.get(), flow_b_.get(), depatched_.get(), velocity_.get(), L, kLatent, kHidden,
                  Elem::kBf16, Elem::kF32, error))
    return false;
  velocity->resize(static_cast<std::size_t>(L) * kLatent);
  if (!Hip(hipMemcpyAsync(velocity->data(), velocity_.get(), velocity->size() * 4, hipMemcpyDeviceToHost, stream_),
           "velocity", error) ||
      !Hip(hipStreamSynchronize(stream_), "dit", error))
    return false;
  backbone_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  ++evaluations_;
  return true;
}

bool Dit::Generate(const std::vector<int>& tokens, std::uint64_t seed, int steps,
                   const std::string& sampler, std::vector<float>* latent,
                   std::string* error) {
  const int frames = static_cast<int>(tokens.size());
  if (frames < 1) return ace_step::Fail(error, "no music tokens");
  // The whole-song recipe repeats the final token and adds one silence row for odd lengths.
  const int padded = frames + frames % 2;
  std::vector<int> codes(padded), mask(padded);
  std::vector<float> source(static_cast<std::size_t>(padded) * kLatent);
  for (int i = 0; i < padded; ++i) {
    std::copy_n(silence_.data() + static_cast<std::size_t>(i % silence_rows_) * kLatent, kLatent,
                source.data() + static_cast<std::size_t>(i) * kLatent);
    mask[i] = i < frames;
    codes[i] = tokens[std::min(i, frames - 1)];
  }
  std::vector<float> noise = SeededNormal(static_cast<std::size_t>(frames) * kLatent, seed);
  FlowState initial = noise;
  initial.insert(initial.end(), source.begin() + static_cast<std::size_t>(frames) * kLatent, source.end());
  FlowState value(initial.size());
  const std::size_t tail = static_cast<std::size_t>(frames) * kLatent;
  FlowPredict predict = [&](const FlowState& x0, const FlowState& eps, double time, FlowState* vel) {
    const float keep = static_cast<float>(1 - time), mix = static_cast<float>(time);
    for (std::size_t i = 0; i < tail; ++i) value[i] = keep * x0[i] + mix * eps[i];
    std::copy(source.begin() + tail, source.end(), value.begin() + tail);
    return Velocity(codes, mask, value, static_cast<float>(time), vel, error);
  };
  FlowState result;
  if (!FlowSample(sampler, predict, initial, FlowForwards(sampler, steps), shift_, &result))
    return false;
  result.resize(tail);
  *latent = std::move(result);
  return true;
}

}  // namespace gufo::models::ace_music
