// Written with AI assistance (Claude Code).
#include "src/models/wan22/longcat_avatar.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
#include <string>
#include <utility>

#include "src/models/wan22/longcat_dit.hpp"
#include "src/models/wan22/longcat_memory.hpp"
#include "src/models/wan22/pipeline.hpp"
#include "src/models/wan22/text_encoder.hpp"
#include "src/models/wan22/tokenizer.hpp"
#include "src/models/wan22/whisper_encoder.hpp"

namespace gufo::models::wan22 {
namespace {

using Clock = std::chrono::steady_clock;

double Ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

std::size_t DeviceUsed() {
  std::size_t free = 0, total = 0;
  (void)hipMemGetInfo(&free, &total);
  return total - std::min(free, total);
}

// The DeviceArena of one job (freed at the end; its users only view it).
struct ArenaBlock {
  DeviceArena arena;
  ArenaBlock() = default;
  ArenaBlock(const ArenaBlock&) = delete;
  ArenaBlock& operator=(const ArenaBlock&) = delete;
  ~ArenaBlock() {
    if (arena.base != nullptr)
      (void)hipFree(arena.base);
  }
  bool Allocate(std::size_t bytes, std::string* error) {
    if (hipMalloc(&arena.base, bytes) != hipSuccess) {
      arena.base = nullptr;
      SetError(error, "LongCat: cannot allocate the " +
                          std::to_string(bytes >> 20U) +
                          " MiB activation arena");
      return false;
    }
    arena.bytes = bytes;
    return true;
  }
};

// The audio window of video frames [start, start + frames): frame i takes
// features i - 2 .. i + 2 (clamped), [frames][5][5][1280].
std::vector<float> AudioWindow(const std::vector<float>& features, int length,
                               int start, int frames) {
  constexpr std::size_t kFrame = 5ULL * 1280;
  std::vector<float> out(static_cast<std::size_t>(frames) * 5 * kFrame);
  for (int i = 0; i < frames; ++i)
    for (int w = 0; w < 5; ++w) {
      const int src = std::clamp(start + i + w - 2, 0, length - 1);
      std::copy_n(features.begin() + static_cast<std::size_t>(src) * kFrame,
                  kFrame,
                  out.begin() + (static_cast<std::size_t>(i) * 5 + w) * kFrame);
    }
  return out;
}

}  // namespace

std::vector<double> LongCatSigmas(int steps) {
  std::vector<double> s;
  for (int i = 0; i < steps; ++i) {
    const int index = static_cast<int>(std::floor(8.0 * i / steps));
    const float sigma = static_cast<float>(1000 - 125 * index) / 1000.0F;
    s.push_back(7.0F * sigma / (1.0F + 6.0F * sigma));
  }
  s.push_back(0.0);
  return s;
}

bool GenerateLongCat(const LongCatRequest& request,
                     const LongCatCallbacks& callbacks, DecodedVideo* video,
                     LongCatTelemetry* telemetry, std::string* error) {
  LongCatTelemetry local;
  LongCatTelemetry& tel = telemetry != nullptr ? *telemetry : local;
  tel = LongCatTelemetry{};
  const auto start = Clock::now();
  const int width = request.width, height = request.height;
  const int frames = request.segment_frames, cond_frames = request.cond_frames;
  const int steps = request.steps;
  const int mix_steps = request.mix_steps >= 0 ? request.mix_steps : steps / 2;
  if (width % 16 != 0 || height % 16 != 0 || width < 16 || height < 16 ||
      frames < 9 || (frames - 1) % 4 != 0 || cond_frames < 1 ||
      (cond_frames - 1) % 4 != 0 || cond_frames >= frames || steps < 1 ||
      steps > 8) {
    SetError(error, "LongCat: width/height multiples of 16, segment and "
                    "condition frames 4k + 1, steps 1..8");
    return false;
  }
  const std::size_t fb = static_cast<std::size_t>(width) * height * 3;
  if (request.first_frame.size() != fb || request.speech16k.empty()) {
    SetError(error, "LongCat: start image (at the video size) and speech "
                    "are required");
    return false;
  }
  const auto keep_going = [&] {
    if (callbacks.keep_going && !callbacks.keep_going()) {
      SetError(error, "cancelled");
      return false;
    }
    return true;
  };
  const auto progress = [&](const char* phase, int done, int total) {
    if (callbacks.progress)
      callbacks.progress(phase, done, total);
  };
  const auto log = [&](const std::string& line) {
    if (callbacks.log)
      callbacks.log(line);
  };
  const auto track = [&] {
    tel.peak_device_bytes = std::max(tel.peak_device_bytes, DeviceUsed());
  };
  const auto memory = [&](const char* stage) {
    if (!callbacks.log)
      return;
    std::ostringstream line;
    line << "LongCat: memory after " << stage << ": device used "
         << DeviceUsed() / 1e9 << " GB";
    log(line.str());
  };

  // Segments: the first one `frames`, each next one adds frames -
  // cond_frames.
  const int audio_len = std::max(
      1, static_cast<int>(static_cast<double>(request.speech16k.size()) /
                          16000.0 * 25.0));
  const int target = request.frames > 0 ? request.frames : audio_len;
  const int step_frames = frames - cond_frames;
  const int segments =
      std::max(1, 1 + (std::max(target, frames) - frames + step_frames - 1) /
                          step_frames);
  tel.segments = segments;
  // The reference pads the speech to the generated duration + 1 s.
  std::vector<float> speech(request.speech16k.begin(), request.speech16k.end());
  const double needed =
      static_cast<double>(frames + (segments - 1) * step_frames) / 25.0 + 1.0;
  if (speech.size() < static_cast<std::size_t>(needed * 16000))
    speech.resize(static_cast<std::size_t>(std::ceil(needed * 16000)), 0.0F);

  // 1. Audio features (Whisper-large-v3, 25 fps).
  std::vector<float> features;
  int feature_frames = 0;
  {
    progress("audio_guide", 0, 1);
    const auto t0 = Clock::now();
    auto enc = WhisperEncoder::Load(request.whisper, error);
    if (!enc || !LongCatAudioFeatures(*enc, speech, 25, &features,
                                      &feature_frames, error))
      return false;
    track();
    tel.audio_ms = Ms(t0);
    progress("audio_guide", 1, 1);
  }
  if (!keep_going())
    return false;
  // 2. Prompt (umT5-XXL, real tokens only).
  std::vector<float> text;
  int text_rows = 0;
  {
    progress("prompt", 0, 1);
    const auto t0 = Clock::now();
    const auto tok = Tokenizer::Load(
        request.t5_root / "tokenizer" / "tokenizer.json", error);
    if (!tok)
      return false;
    auto enc = TextEncoder::Load(request.t5_root / "text_encoder", error);
    if (!enc)
      return false;
    const auto ids = tok->Encode(CleanPrompt(request.prompt));
    if (!enc->Encode(ids, &text, error))
      return false;
    text_rows = static_cast<int>(
        std::min<std::size_t>(ids.size(), LongCatDit::kTextRows));
    text.resize(static_cast<std::size_t>(text_rows) * LongCatDit::kTextWidth);
    track();
    tel.text_ms = Ms(t0);
    progress("prompt", 1, 1);
  }
  if (!keep_going())
    return false;
  memory("audio and prompt");
  // 3. VAE encoder and decoder, and the block their activations and the
  // DiT's share (they run one after another): the stages reuse one
  // allocation instead of freeing theirs and allocating new ones.
  const int lf = 1 + (frames - 1) / 4, lh = height / 8, lw = width / 8;
  const std::size_t plane = static_cast<std::size_t>(lh) * lw;
  const int cond_latents = 1 + (cond_frames - 1) / 4;
  ArenaBlock arena;
  auto encoder = VaeEncoder::Load(request.vae_dir, error);
  if (!encoder)
    return false;
  auto decoder = LoadWanVaeDecoder(request.vae_dir, error);
  if (!decoder)
    return false;
  {
    namespace lm = longcat_memory;
    const bool reuse = request.clean_cache;
    std::size_t dit_bytes = lm::DitArenaBytes(
        lm::PassShape(lf, lh, lw, 1), LongCatDit::kLayers, reuse,
        request.clean_cache_bytes);
    if (segments > 1)
      dit_bytes = std::max(
          dit_bytes,
          lm::DitArenaBytes(lm::PassShape(1 + lf, lh, lw, 1 + cond_latents),
                            LongCatDit::kLayers, reuse,
                            request.clean_cache_bytes));
    const std::size_t encode_bytes = encoder->ArenaBytes(height, width);
    const std::size_t decode_bytes = decoder->ArenaBytes(lh, lw);
    tel.arena_bytes = std::max({dit_bytes, encode_bytes, decode_bytes});
    if (!arena.Allocate(tel.arena_bytes, error))
      return false;
    encoder->UseArena(&arena.arena);
    decoder->UseArena(&arena.arena);
    std::ostringstream line;
    line << "LongCat: arena " << tel.arena_bytes / 1e9 << " GB (DiT "
         << dit_bytes / 1e9 << ", VAE encode " << encode_bytes / 1e9
         << ", decode " << decode_bytes / 1e9 << ")";
    log(line.str());
  }
  // Start image latent [16][lh][lw].
  std::vector<float> ref_latent;
  {
    const auto t0 = Clock::now();
    std::vector<float> rgb(fb);
    for (std::size_t i = 0; i < fb; ++i)
      rgb[i] = static_cast<float>(request.first_frame[i]) / 127.5F - 1.0F;
    if (!encoder->Encode(rgb, height, width, true, &ref_latent, error))
      return false;
    encoder->ReleaseActivations();
    track();
    tel.image_ms = Ms(t0);
  }
  memory("start image");
  // 4. DiT.
  const auto t_load = Clock::now();
  auto dit = LongCatDit::Load(request.int8_dir,
                              {request.lora_dmd, request.lora_opsd}, 0, error);
  if (!dit)
    return false;
  dit->UseArena(&arena.arena);
  dit->SetCleanCacheBudget(request.clean_cache_bytes);
  if (!dit->SetText(text, text_rows, error))
    return false;
  tel.dit_load_ms = Ms(t_load);
  track();
  {
    std::ostringstream line;
    line << "LongCat: DiT " << dit->weight_bytes() / 1e9 << " GB, "
         << tel.dit_load_ms / 1000 << " s; " << segments << " segment(s)";
    log(line.str());
  }
  memory("DiT loaded");
  const auto sigmas = LongCatSigmas(steps);
  const int total_steps = segments * steps;
  std::vector<std::uint8_t> output;
  output.reserve(fb * static_cast<std::size_t>(target));
  int out_frames = 0;
  std::vector<std::uint8_t> last;  // RGB8 of the previous segment
  for (int seg = 0; seg < segments; ++seg) {
    const bool cont = seg > 0;
    const int C = cont ? 1 + cond_latents : 1;
    const int F = cont ? 1 + lf : lf;  // + reference latent
    const auto window =
        AudioWindow(features, feature_frames, seg * step_frames, frames);
    if (!dit->SetAudio(window, frames, error))
      return false;
    std::vector<float> clean;  // [16][C][lh][lw]
    if (!cont) {
      clean = ref_latent;
    } else {
      const auto t0 = Clock::now();
      std::vector<float> rgb(fb * cond_frames);
      for (std::size_t i = 0; i < rgb.size(); ++i)
        rgb[i] =
            static_cast<float>(last[fb * (frames - cond_frames) + i]) / 127.5F -
            1.0F;
      std::vector<float> encoded;
      if (!encoder->EncodeVideo(rgb, cond_frames, height, width, true,
                                &encoded, error))
        return false;
      encoder->ReleaseActivations();
      tel.encode_ms += Ms(t0);
      clean.assign(16ULL * C * plane, 0.0F);
      for (int ch = 0; ch < 16; ++ch) {
        std::copy_n(ref_latent.begin() + ch * plane, plane,
                    clean.begin() + static_cast<std::size_t>(ch) * C * plane);
        std::copy_n(encoded.begin() +
                        static_cast<std::size_t>(ch) * cond_latents * plane,
                    cond_latents * plane,
                    clean.begin() + (static_cast<std::size_t>(ch) * C + 1) * plane);
      }
    }
    std::vector<float> latents = GaussianNoise(
        16ULL * F * plane, request.seed + static_cast<std::uint64_t>(seg));
    for (int ch = 0; ch < 16; ++ch)
      std::copy_n(clean.begin() + static_cast<std::size_t>(ch) * C * plane,
                  C * plane,
                  latents.begin() + static_cast<std::size_t>(ch) * F * plane);
    std::vector<float> v;
    const int run_steps =
        request.timing_steps > 0 ? std::min(steps, request.timing_steps) : steps;
    for (int i = 0; i < run_steps; ++i) {
      if (!keep_going())
        return false;
      const auto ts = Clock::now();
      LongCatDit::Input in;
      in.latent = latents;
      in.frames = F;
      in.height = lh;
      in.width = lw;
      in.timestep = static_cast<float>(sigmas[i] * 1000.0);
      in.dmd = i < mix_steps ? 1.0F : 0.0F;
      in.opsd = i < mix_steps ? 0.0F : 1.0F;
      in.cond_latents = C;
      in.ref = cont;
      in.ref_index = request.ref_index;
      in.clean_id =
          request.clean_cache ? static_cast<std::uint64_t>(seg) + 1 : 0;
      if (!dit->Forward(in, &v, nullptr, error))
        return false;
      track();
      const float dt = static_cast<float>(sigmas[i + 1] - sigmas[i]);
      for (int ch = 0; ch < 16; ++ch)
        for (std::size_t j = static_cast<std::size_t>(C) * plane;
             j < static_cast<std::size_t>(F) * plane; ++j) {
          const std::size_t at = static_cast<std::size_t>(ch) * F * plane + j;
          latents[at] = latents[at] + dt * (-v[at]);
        }
      tel.step_ms.push_back(Ms(ts));
      std::ostringstream line;
      line << "LongCat: segment " << (seg + 1) << " of " << segments
           << ", step " << (i + 1) << " of " << steps << ": "
           << tel.step_ms.back() / 1000 << " s";
      log(line.str());
      progress("denoiser", seg * steps + i + 1, total_steps);
    }
    if (request.timing_steps > 0)
      break;
    memory("denoised");
    // Drop the reference latent; decode the segment in the arena instead of
    // the DiT's activations (weights stay for the next segment).
    dit->ReleaseActivations();
    std::vector<float> seg_lat(16ULL * lf * plane);
    for (int ch = 0; ch < 16; ++ch)
      std::copy_n(
          latents.begin() + (static_cast<std::size_t>(ch) * F + (F - lf)) * plane,
          lf * plane, seg_lat.begin() + static_cast<std::size_t>(ch) * lf * plane);
    latents = {};
    const auto td = Clock::now();
    DecodedVideo decoded;
    const auto decode_progress = [&](int done, int total) {
      progress("video_vae", seg * total + done, segments * total);
    };
    if (!decoder->Decode(seg_lat, lf, lh, lw, false, true, &decoded,
                         decode_progress, callbacks.keep_going, error))
      return false;
    track();
    memory("decoded");
    decoder->ReleaseActivations();
    tel.decode_ms += Ms(td);
    const int skip = cont ? cond_frames : 0;
    const int keep = std::min(decoded.frames - skip, target - out_frames);
    if (keep > 0) {
      output.insert(output.end(), decoded.rgb8.begin() + fb * skip,
                    decoded.rgb8.begin() + fb * (skip + keep));
      out_frames += keep;
    }
    last = std::move(decoded.rgb8);
  }
  video->frames = out_frames;
  video->width = width;
  video->height = height;
  video->rgb.clear();
  video->rgb8 = std::move(output);
  tel.total_ms = Ms(start);
  return true;
}

}  // namespace gufo::models::wan22
