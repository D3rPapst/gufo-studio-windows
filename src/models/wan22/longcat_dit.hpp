// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_WAN22_LONGCAT_DIT_HPP_
#define GUFO_MODELS_WAN22_LONGCAT_DIT_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gufo::models::wan22 {

struct DeviceArena;

/// LongCat-Video-Avatar 1.6 (Meituan, MIT) diffusion transformer
/// (`LongCatVideoAvatarTransformer3DModel`) from the official weight-only
/// INT8 checkpoint (`base_model_int8/`: per-output-channel symmetric int8
/// `weight_int8` + FP32 `weight_scale`, everything else BF16), with the two
/// distillation LoRAs (`loraA` = DMD, `loraB` = OPSD; FP32, rank 128,
/// `alpha_scale`, split `lora_up.blocks.*` for qkv / kv_linear).
///
/// Width 4096, 48 blocks, 32 heads of 128, SwiGLU 11008, adaLN time
/// embedding 512 with one timestep per latent frame. Image-to-video only
/// (num_cond_latents = 1): latent frame 0 is the start image (timestep 0); its
/// tokens attend only to themselves and get no text / audio cross-attention.
/// Audio: Whisper-large-v3 features (5 groups x 1280 per 25 fps frame,
/// window 5) projected to 32 tokens of 768 per latent frame (AudioProjModel),
/// attended per frame by the noise tokens (QK RMS norm, bias), the result
/// layer-normed, modulated and gated.
///
/// Numerics follow the PyTorch reference with --use_int8: weights unpacked
/// to BF16 as int8 * bf16(scale) right before each GEMM (the active LoRA's
/// product added to the unpacked matrix), BF16 activations and residual
/// stream (rounded after every update, kept in FP32 storage), modulation,
/// norms, softmax and the final projection in FP32.
class LongCatDit {
public:
  static constexpr int kWidth = 4096;
  static constexpr int kLayers = 48;
  static constexpr int kChannels = 16;
  static constexpr int kTextWidth = 4096;
  static constexpr int kTextRows = 512;
  static constexpr int kAudioTokens = 32;
  static constexpr int kAudioWidth = 768;
  static constexpr int kAudioGroups = 5;     // Whisper layer groups
  static constexpr int kAudioChannels = 1280;
  static constexpr int kAudioWindow = 5;
  static constexpr int kLoraSets = 2;        // 0 = DMD (loraA), 1 = OPSD

  /// `int8_dir`: base_model_int8 (index + shards). `loras`: up to two files
  /// (empty paths skipped). `layers` < kLayers loads only the first blocks
  /// (oracle checks); 0 = all.
  [[nodiscard]] static std::unique_ptr<LongCatDit> Load(
      const std::filesystem::path& int8_dir,
      const std::vector<std::filesystem::path>& loras, int layers,
      std::string* error);
  ~LongCatDit();
  LongCatDit(const LongCatDit&) = delete;
  LongCatDit& operator=(const LongCatDit&) = delete;

  /// umT5 states of the prompt's real tokens [rows, 4096] (rows <= 512);
  /// embedded, zero-padded to 512 rows after the embedding (the reference's
  /// text_tokens_zero_pad) and cached for every LoRA strength pair used.
  bool SetText(std::span<const float> states, int rows, std::string* error);

  /// Audio tokens of one window of `frames` = 4k + 1 video frames:
  /// `window` [frames][5 (window)][5 (groups)][1280] (the reference's
  /// center_indices gather). Computes the AudioProjModel tokens.
  bool SetAudio(std::span<const float> window, int frames, std::string* error);

  struct Input {
    std::span<const float> latent;  // [16, frames, height, width]
    int frames{0}, height{0}, width{0};
    float timestep{0};    // of the noise frames (cond: 0), rounded to BF16
    float dmd{1.0F};      // LoRA strengths
    float opsd{0.0F};
    /// Leading clean latent frames (timestep 0, no cross-attention): 1 =
    /// image-to-video; video continuation: the reference latent (when
    /// `ref`) and the latents of the conditioning frames.
    int cond_latents{1};
    /// Frame 0 is the reference image: RoPE time `ref_index`, attends only
    /// itself; the other cond latents attend only each other; audio tokens
    /// are those of frames 1.. (SetAudio of the window without the ref).
    bool ref{false};
    int ref_index{10};
    /// Identifies the clean latents (e.g. segment number + 1). Calls with the
    /// same non-zero id, shape and LoRA pair reuse the clean tokens' keys /
    /// values of the first such call (exact: those tokens never see the
    /// noise, text or audio) when those of all layers fit the clean cache
    /// budget; otherwise, and with 0, every call recomputes them one block
    /// at a time right before the block's noise pass (same values).
    std::uint64_t clean_id{0};
  };
  struct Probes {
    std::vector<float> temb;      // [frames, 512]
    std::vector<float> audio;     // [latent frames, 32, 768]
    std::vector<float> block0;    // [tokens, 4096] after block 0
    std::vector<float> last;      // [tokens, 4096] after the last block
  };
  /// Flow prediction [16, frames, height, width] (FP32).
  bool Forward(const Input& input, std::vector<float>* out, Probes* probes,
               std::string* error);

  [[nodiscard]] std::size_t weight_bytes() const;
  [[nodiscard]] std::size_t activation_bytes() const;
  [[nodiscard]] int layers() const;
  [[nodiscard]] hipStream_t stream() const;
  /// Frees activations, cached contexts and audio tokens (weights stay).
  void ReleaseJobBuffers();
  /// Frees only the activations and the clean-token cache (e.g. before the
  /// VAE runs); text contexts and audio tokens stay.
  void ReleaseActivations();
  /// Activations and clean-token buffers from now on as views into `arena`
  /// (from offset 0, own allocations past its end; nullptr = own
  /// allocations). Releases the current ones. Size it with
  /// longcat_memory::DitArenaBytes. The arena must outlive their use.
  void UseArena(const DeviceArena* arena);
  /// Largest clean-token key / value cache of all layers (default: no
  /// limit); see Input::clean_id.
  void SetCleanCacheBudget(std::size_t bytes);

private:
  struct Impl;
  explicit LongCatDit(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_LONGCAT_DIT_HPP_
