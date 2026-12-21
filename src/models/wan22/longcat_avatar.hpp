// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_WAN22_LONGCAT_AVATAR_HPP_
#define GUFO_MODELS_WAN22_LONGCAT_AVATAR_HPP_

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "src/models/wan22/vae.hpp"

namespace gufo::models::wan22 {

/// LongCat-Video-Avatar 1.6 (Meituan, MIT): talking video from a start
/// image, speech and a prompt, 25 fps, as the reference's
/// run_demo_avatar_single_audio_to_video.py with the distilled LoRA mix:
/// Whisper-large-v3 features, umT5 prompt, Wan 2.1 VAE, 8 Euler steps (DMD
/// LoRA for the first half, OPSD for the rest, no CFG), segments of 93
/// frames, each next one continued from the last 13 decoded frames with the
/// start image as reference latent (RoPE index 10).
struct LongCatRequest {
  std::filesystem::path int8_dir;     // base_model_int8
  std::filesystem::path lora_dmd;     // loraA/lora.safetensors
  std::filesystem::path lora_opsd;    // loraB/lora.safetensors
  std::filesystem::path whisper;      // Whisper-large-v3 encoder safetensors
  std::filesystem::path t5_root;      // Diffusers root with tokenizer/, text_encoder/
  std::filesystem::path vae_dir;      // Wan 2.1 VAE (Diffusers vae/)
  std::string prompt;
  int width{832};
  int height{480};
  /// Output frames (25 fps); 0 = the speech length.
  int frames{0};
  int steps{8};
  /// Steps with the DMD LoRA (then OPSD); -1 = steps / 2.
  int mix_steps{-1};
  std::uint64_t seed{42};
  int segment_frames{93};  // 4k + 1
  int cond_frames{13};     // 4k + 1, < segment_frames
  int ref_index{10};
  /// Reuse the clean tokens' keys / values within a segment (exact).
  bool clean_cache{true};
  /// ... when those of all 48 blocks fit this size (832x480: the first
  /// segment's 1.2 GB do, a continuation's 6.1 GB do not and are recomputed
  /// per block and step instead, same values, ~+20% time for it).
  std::size_t clean_cache_bytes{std::size_t{2} << 30U};
  /// Timing only: > 0 runs this many steps of the first segment and stops
  /// (no VAE decode, empty video).
  int timing_steps{0};
  /// RGB8 [height, width, 3] at the video size.
  std::span<const std::uint8_t> first_frame;
  /// Speech, mono 16 kHz.
  std::span<const float> speech16k;
};

struct LongCatTelemetry {
  double audio_ms{0}, text_ms{0}, image_ms{0}, dit_load_ms{0}, decode_ms{0},
      encode_ms{0}, total_ms{0};
  std::vector<double> step_ms;
  int segments{0};
  std::size_t peak_device_bytes{0};
  std::size_t arena_bytes{0};  // the stages' shared activation block
};

struct LongCatCallbacks {
  /// Phases: "audio_guide", "prompt", "denoiser", "video_vae".
  std::function<void(const std::string& phase, int done, int total)> progress;
  /// Returning false cancels between steps / segments.
  std::function<bool()> keep_going;
  /// Optional: step log lines (timings).
  std::function<void(const std::string& line)> log;
};

/// Runs the whole job; every model is loaded for its stage and released at
/// the end. `video` receives RGB8 frames cut to the requested length.
bool GenerateLongCat(const LongCatRequest& request,
                     const LongCatCallbacks& callbacks, DecodedVideo* video,
                     LongCatTelemetry* telemetry, std::string* error);

/// Sigmas of the distilled schedule for `steps` (<= 8): flip(1000 - 125 i)
/// [floor(linspace(0, 8, steps))] / 1000, shifted by 7, then 0.
std::vector<double> LongCatSigmas(int steps);

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_LONGCAT_AVATAR_HPP_
