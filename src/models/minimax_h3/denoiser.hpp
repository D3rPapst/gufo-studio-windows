#ifndef GUFO_MODELS_MINIMAX_H3_DENOISER_HPP_
#define GUFO_MODELS_MINIMAX_H3_DENOISER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/preview_hook.hpp"
#include "src/models/minimax_h3/sampling.hpp"

namespace gufo::minimax_h3 {

class LoraAdapter;

inline constexpr std::size_t kH3TextConditionWidth = 5120;
inline constexpr std::size_t kH3VideoLatentChannels = 24;
inline constexpr std::size_t kH3VideoPatchWidth = 96;
inline constexpr std::size_t kH3AudioLatentChannels = 32;
inline constexpr std::size_t kH3AudioTracks = 2;
/// Rows per pass of the F32 patch-projection scratch (patch projections,
/// final heads, control input): the scratch holds at most this many rows of
/// the hidden width instead of the whole video stream.
/// GUFO_H3_PROJECTION_CHUNK_ROWS overrides (0: one pass over all rows).
inline constexpr std::size_t kH3ProjectionChunkRows = 8192;

/// A MiniMax H3 Fun-ControlNet-Union patch (ComfyUI's
/// MiniMaxH3FunControlNetApply): a control stream that starts from the
/// packed sequence entering block 0, with the control rows projected in at
/// the target video rows, runs through one control block per injection
/// layer, and adds `strength` times each block's after_proj skip to the
/// trunk after that layer, except on the audio rows. Active on the steps
/// whose video sigma lies in [sigma_end, sigma_start].
struct DenoiserControl {
  const ModelInventory* inventory{nullptr};
  // One row of `columns` floats per target video row (patchified like the
  // target latent: channel-major within the 1x2x2 patch), zero-padded to
  // the checkpoint's input width.
  std::span<const float> rows;
  std::size_t columns{0};
  float strength{1.0F};
  float sigma_start{1.0F};
  float sigma_end{0.0F};
};

/// Injection layers of a Fun-ControlNet checkpoint with `blocks` control
/// blocks, spread evenly over the 50 base blocks (v1: 5, every 10th; 2.0:
/// 10, every 5th), as ComfyUI's model patch loader does.
[[nodiscard]] std::vector<std::size_t> ControlInjectionLayers(
    std::size_t blocks);
/// Number of control blocks in a control checkpoint (0: none).
[[nodiscard]] std::size_t CountControlBlocks(const ModelInventory& inventory);

struct DenoiserOptions {
  GenerationGeometry geometry;
  int evaluations{0};
  std::size_t text_rows{0};
  int active_blocks{50};
  int reuse_interval{1};
  bool row_parallel_attention{true};
  // Block-sparse attention requested for this job (GUFO_H3_SPARSE
  // overrides; sparse_plan.hpp). H3-Image and short sequences stay dense.
  bool sparse_attention{true};
  // Merged into the token refiner and DiT projections at load; must outlive
  // the session's creation.
  const LoraAdapter* lora{nullptr};
  // Flow shifts of the sigma schedules (MiniMaxH3SigmaShift).
  float video_sigma_shift{kH3VideoSigmaShift};
  float audio_sigma_shift{kH3AudioSigmaShift};
  // Fun-ControlNet patch (needs all 50 blocks); must outlive Create and
  // the session.
  const DenoiserControl* control{nullptr};
  // MiniMax-H3-Image: one latent frame and no audio rows
  // (BuildImageTextLayout), the provided unshifted `sigmas` grid (evaluations
  // = sigmas.size() - 1, no velocity reuse) and per step `i` the PDD output
  // head `pdd.video_out.{weight,bias}[i]` of an InspectImage inventory in
  // place of `final_layer.video_out`. No guides, no audio mask. An edit
  // passes its reference images as one-frame `references` (normalized and
  // held at t = 0.999); they pack as BuildImageEditLayout.
  bool image{false};
  std::span<const float> sigmas;
  // Base block streaming: the first `dit_resident_blocks` of the selected
  // blocks stay on the device; the others take turns in
  // `dit_stream_slots` (1 or 2) block slots and are reloaded from the
  // checkpoint (LoRA merged again) before each use. The math is unchanged.
  // Default: every block resident.
  std::size_t dit_resident_blocks{kDitBlocks};
  std::size_t dit_stream_slots{2};
};

/// An audio guide (MiniMaxH3AddGuide audio): the normalized AudioVAE
/// posterior mean `[32][2][latent_frames]` that starts at pixel frame
/// `frame` of the target video. It is held clean for every step.
struct AudioGuideLatent {
  int frame{0};
  int latent_frames{0};
  std::vector<float> latent;
};

/// A Ref2VA reference block: its placement, the conditioning latent of its
/// pictures ([24][latent frames][latent_height][latent_width], normalized
/// and noise-augmented like a guide; empty for an audio) and of its sound
/// ([32][2][audio latent frames], normalized; empty without sound).
struct ReferenceLatent {
  ReferencePlacement placement;
  std::vector<float> video;
  std::vector<float> audio;
};

struct DenoiserConditioning {
  std::span<const std::uint16_t> layer50;
  std::span<const std::uint8_t> tags;
  // Image guides (FL2VA keyframes and intermediate guide frames): one
  // normalized, noise-augmented latent frame (24 x latent_height x
  // latent_width) per guide, in packed order, and the pixel frame each one
  // is anchored at.
  std::span<const std::vector<float>> keyframe_latents;
  std::span<const int> keyframe_frames;
  // Latent frames per image guide (empty: one each). A guide clip
  // (MiniMaxH3AddGuide with a 17k + 5 frame batch) has 5k + 2, and its
  // latent is [24][latent frames][latent_height][latent_width].
  std::span<const int> keyframe_latent_frames;
  std::span<const AudioGuideLatent> audio_guides;
  // Audio noise mask: the source latent `[32][2][audio latent frames]` and
  // one byte per target audio row (track-major), 1 = hold the source row
  // clean for every step. Both empty: the whole track generates.
  std::span<const float> audio_mask_latent;
  std::span<const std::uint8_t> audio_keep;
  // Ref2VA references in request order (MiniMaxH3ReferenceToVideo).
  std::span<const ReferenceLatent> references;
};

struct DenoiserVelocity {
  std::vector<float> video;
  std::vector<float> audio;
};

[[nodiscard]] std::optional<double> DenoiserGateScore(
    std::span<const std::uint16_t> modulation, std::uint32_t time_rows,
    std::string* error = nullptr);
[[nodiscard]] std::optional<std::vector<std::size_t>>
SelectGateRankedDenoiserBlocks(std::span<const double> gate_scores,
                               int active_blocks, std::string* error = nullptr);

struct DenoiserTelemetry {
  double setup_ms{0.0};
  double text_refiner_ms{0.0};
  double adaln_precompute_ms{0.0};
  // The AdaLN modulations came from the stage cache (GUFO_H3_CACHE_DIR).
  bool adaln_cache_hit{false};
  double core_load_ms{0.0};
  std::vector<double> forward_ms;
  double sampler_ms{0.0};
  // Live preview read-backs: count and time spent in the denoiser loop
  // (device->host copy, x0 estimate, unpatchify, hand-over).
  double preview_ms{0.0};
  int previews{0};
  std::uint64_t core_weight_bytes{0};
  // Fun-ControlNet: control blocks loaded and their weight bytes.
  std::size_t control_blocks{0};
  std::uint64_t control_weight_bytes{0};
  double control_load_ms{0.0};
  // Control blocks kept on the device; the others were reloaded into one
  // slot when needed (count and host time of those reloads).
  std::size_t control_resident_blocks{0};
  std::uint64_t control_stream_loads{0};
  double control_stream_ms{0.0};
  // Base blocks kept on the device, the slots the others take turns in,
  // and the count and host time of their reloads.
  std::size_t dit_resident_blocks{0};
  std::size_t dit_stream_slots{0};
  std::uint64_t dit_stream_loads{0};
  double dit_stream_ms{0.0};
  std::uint64_t persistent_bytes{0};
  std::uint64_t scratch_bytes{0};
  std::uint64_t peak_live_bytes{0};
  std::uint64_t cumulative_allocation_bytes{0};
  std::uint64_t core_gemm_plan_validations{0};
  std::uint64_t minor_page_faults{0};
  std::uint64_t major_page_faults{0};
  std::uint64_t swap_bytes{0};
  std::uint64_t dispatches{0};
  std::uintptr_t scratch_address{0};
  bool row_parallel_attention{true};
  // Block-sparse attention: wanted for this job (gufo.sparse_attention,
  // --h3-sparse, GUFO_H3_SPARSE overriding), enabled and eligible for this
  // job (long enough, video, row-parallel kernel), its density, dense
  // warm-up evaluations and dense leading layers, and the block runs that
  // used it (or fell back to the dense kernel although planned).
  bool sparse_requested{false};
  bool sparse_attention{false};
  float sparse_density{0.0F};
  int sparse_warmup_evaluations{0};
  std::size_t sparse_dense_layers{0};
  std::uint64_t sparse_blocks{0};
  std::uint64_t sparse_fallback_blocks{0};
  std::string first_non_finite;
};

using DenoiserProgress = void (*)(int completed_steps, int total_steps,
                                  void* opaque);

class DenoiserSession {
public:
  ~DenoiserSession();

  DenoiserSession(const DenoiserSession&) = delete;
  DenoiserSession& operator=(const DenoiserSession&) = delete;
  DenoiserSession(DenoiserSession&&) noexcept;
  DenoiserSession& operator=(DenoiserSession&&) noexcept;

  [[nodiscard]] static std::unique_ptr<DenoiserSession> Create(
      const ModelInventory& inventory, const DenoiserOptions& options,
      const DenoiserConditioning& conditioning,
      const CancellationToken* cancellation, DenoiserTelemetry* telemetry,
      std::string* error = nullptr);

  [[nodiscard]] bool Forward(int step, std::span<const float> video_latent,
                             std::span<const float> audio_latent,
                             const CancellationToken* cancellation,
                             DenoiserVelocity* velocity,
                             DenoiserTelemetry* telemetry,
                             std::string* error = nullptr);

  [[nodiscard]] bool Denoise(std::span<float> video_latent,
                             std::span<float> audio_latent,
                             const CancellationToken* cancellation,
                             DenoiserTelemetry* telemetry,
                             std::string* error = nullptr);

  [[nodiscard]] bool DenoiseWithProgress(std::span<float> video_latent,
                                         std::span<float> audio_latent,
                                         const CancellationToken* cancellation,
                                         DenoiserProgress progress,
                                         void* progress_opaque,
                                         DenoiserTelemetry* telemetry,
                                         std::string* error = nullptr);

  /// Live preview of the denoised video estimate before each Euler update
  /// (channel-major [24][latent frames][height][width]); reads only.
  void SetPreview(models::PreviewHook preview);

  [[nodiscard]] const GenerationGeometry& geometry() const noexcept;
  [[nodiscard]] const PackedLayout& layout() const noexcept;
  [[nodiscard]] const SigmaSchedule& schedule() const noexcept;
  [[nodiscard]] std::span<const std::uint16_t> block0_modulation()
      const noexcept;
  [[nodiscard]] std::span<const std::uint16_t> refined_text() const noexcept;

private:
  struct Impl;
  explicit DenoiserSession(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_DENOISER_HPP_
