#ifndef GUFO_MODELS_MINIMAX_H3_GENERATION_HPP_
#define GUFO_MODELS_MINIMAX_H3_GENERATION_HPP_

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/audio_vae.hpp"
#include "src/models/minimax_h3/control.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/media.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/references.hpp"
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/video_vae.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"

namespace gufo::minimax_h3 {

inline constexpr std::string_view kH3GenerationSchema =
    "gufo.minimax-h3-text-generation.v1";

struct GenerationParameters {
  std::string preset;
  int internal_width{0};
  int internal_height{0};
  int output_width{0};
  int output_height{0};
  int frames{0};
  int evaluations{0};
  int active_blocks{0};
  int reuse_interval{0};
  bool row_parallel_attention{true};
  bool decode_audio{true};
  bool mux{true};
  std::vector<int> selected_frames;
};

/// "WxH" canvas of the "exact-WxH" preset: multiples of 32, 256..1344 per
/// side and at most 768*1344 pixels (e.g. 832x512).
[[nodiscard]] std::optional<std::pair<int, int>> ParseCanvasSize(
    std::string_view size);
[[nodiscard]] std::optional<GenerationParameters> ResolveGenerationPreset(
    std::string_view name, std::string* error = nullptr);
/// HTTP duration at 24 fps, snapped upward to the official VAE frame grid.
/// The aligned result must fit in 5..15 seconds. "1" selects the existing
/// 22-frame diagnostic extension.
[[nodiscard]] std::optional<int> ResolveDurationFrames(
    std::string_view seconds, std::string* error = nullptr);
[[nodiscard]] bool ValidateGenerationParameters(
    const GenerationParameters& parameters, std::string* error = nullptr);
[[nodiscard]] std::string GenerationParametersJson(
    const GenerationParameters& parameters, std::uint64_t seed,
    std::string_view prompt_sha256);

// Publishes a complete diagnostic PPM frame set by renaming one sibling
// staging directory. Existing output is preserved and never replaced.
[[nodiscard]] bool WriteDiagnosticFrames(const std::filesystem::path& directory,
                                         const VideoFrames& frames,
                                         const CancellationToken* cancellation,
                                         std::string* error = nullptr);
[[nodiscard]] bool WriteDiagnosticLatents(
    const std::filesystem::path& directory, const GenerationGeometry& geometry,
    std::span<const float> video, std::span<const float> audio,
    const CancellationToken* cancellation, std::string* error = nullptr);

/// `GenerationKeyframe::frame` value that places the keyframe by its anchor.
inline constexpr int kKeyframeAtAnchor = std::numeric_limits<int>::min();

/// An FL2VA keyframe or guide frame as decoded RGB8 at its own size;
/// generation fits it to the canvas (cover and centre crop).
struct GenerationKeyframe {
  KeyframeAnchor anchor{KeyframeAnchor::kFirst};
  int width{0};
  int height{0};
  std::vector<std::uint8_t> rgb;
  // Pixel frame the image is anchored at (MiniMaxH3AddGuide frame_idx);
  // negative values count from the end (-1 = last frame). kKeyframeAtAnchor
  // uses `anchor` (first or last frame).
  int frame{kKeyframeAtAnchor};
  // Also shown to the text encoder as a "<Picture i>" block when a vision
  // projector is configured (MiniMaxH3ImageToVideo first/last frames). Guide
  // frames of MiniMaxH3AddGuide condition the latents only.
  bool vision{true};
};

/// An audio guide (MiniMaxH3AddGuide audio): 32 kHz stereo PCM anchored at a
/// pixel frame and cropped to the video's remaining audio track.
struct GenerationAudioGuide {
  int frame{0};
  AudioWaveform waveform;
};

/// A guide clip (MiniMaxH3AddGuide with a multi-frame image batch, e.g. the
/// last frames of the previous part fed through LoadVideo and
/// GetVideoComponents): decoded RGB8 frames at their own size, frame-major.
/// As in the reference, generation keeps the first 17k + 5 frames (below 5
/// frames only the first one, as a single guide image), centre-crops each to
/// the canvas and encodes them as one causal clip; the clip must end inside
/// the video. Its soundtrack is a separate GenerationAudioGuide.
struct GenerationVideoGuide {
  // Pixel frame of the clip's first frame; negative counts from the end.
  int frame{0};
  int width{0};
  int height{0};
  int frames{0};
  std::vector<std::uint8_t> rgb;
};

struct GenerationRequest {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path output_path;
  std::filesystem::path frames_directory;
  std::filesystem::path latents_directory;
  std::string prompt;
  std::uint64_t seed{0};
  GenerationParameters parameters;
  // FL2VA keyframes and guide frames (at most kH3MaximumKeyframes, one per
  // pixel frame). Empty: text-to-video.
  std::vector<GenerationKeyframe> keyframes;
  // Audio guides (at most kH3MaximumAudioGuides).
  std::vector<GenerationAudioGuide> audio_guides;
  // Guide clips; each counts as one of the kH3MaximumKeyframes image guides.
  std::vector<GenerationVideoGuide> video_guides;
  // Optional transformer LoRA (original/ComfyUI layout), merged at load.
  std::filesystem::path lora_path;
  float lora_strength{1.0F};
  // pi-H3 adapter (LoraAdapter::IsPiFlowFile): base file with the time
  // table and folded AdaLN biases (empty: beside the adapter or one folder
  // up), max_raw_t (0: by adapter_steps) and the distilled step count.
  std::filesystem::path lora_base_path;
  float lora_max_raw_t{0.0F};
  int lora_adapter_steps{0};
  // Flow shifts of the video / audio sigma schedules
  // (MiniMaxH3SigmaShift, gufo.sigma_shift).
  float video_sigma_shift{kH3VideoSigmaShift};
  float audio_sigma_shift{kH3AudioSigmaShift};
  // Block-sparse attention of the video rows (gufo.sparse_attention and the
  // server's --h3-sparse; sparse_plan.hpp): the job's choice, which
  // GUFO_H3_SPARSE overrides. Short sequences stay dense either way.
  bool sparse_attention{true};
  // Audio noise mask (gufo.audio_mask; ComfyUI's LTXVConcatAVLatent with
  // SetLatentNoiseMask over VAEEncodeAudio): the source audio and two mask
  // rows (AudioKeepRows). Its rows below 0.5 hold the source audio clean
  // for every step (timestep 1, like an audio guide), the others generate.
  std::optional<AudioWaveform> audio_mask_source;
  std::vector<float> audio_mask;
  // Fun-ControlNet-Union (gufo.control; ComfyUI's
  // MiniMaxH3FunControlNetApply with a ModelPatchLoader).
  std::optional<GenerationControl> control;
  // Ref2VA references (gufo.references; ComfyUI's
  // MiniMaxH3ReferenceToVideo): non-empty runs the Ref2VA transformer of
  // the model root. `reference_image_size_max`: ref_image_size "max".
  std::vector<GenerationReference> references;
  bool reference_image_size_max{false};
  // Qwen3-VL vision tower (mmproj GGUF) for the keyframes' "<Picture i>"
  // blocks in the prompt. Empty: keyframes condition the latents only.
  std::filesystem::path vision_projector;
  // Wan 2.2 runner only (MiniMax H3 ignores them): image-to-video first
  // frame as RGB8 at its own size (empty: text-to-video), negative prompt
  // and classifier-free guidance scale.
  int first_frame_width{0};
  int first_frame_height{0};
  std::vector<std::uint8_t> first_frame;
  std::string negative_prompt;
  float guidance{5.0F};
  // Wan 2.1 camera runner only: "gufo.camera" JSON and an uploaded guide
  // video file.
  std::string camera_json;
  std::filesystem::path guide_video_path;
  // Wan 2.1 VACE runner only: "gufo.vace" options as JSON (strength,
  // mask_channel, sampler, shift), the mask file (MP4 video or a binary PPM
  // still for every frame); the control video is `guide_video_path`, the
  // reference images are `keyframes`, the negative prompt and guidance as
  // above.
  std::string vace_json;
  std::filesystem::path mask_path;
  // Wan 2.1 InfiniteTalk runner only: "gufo.talk" JSON and the speaker
  // masks (RGB8 at their own size, one per audio guide when there are two);
  // the audio guides are the speakers (frame = speaker index).
  std::string talk_json;
  std::vector<GenerationKeyframe> speaker_masks;
  // Live preview of the denoised latents (MiniMax H3 and Wan 2.2).
  models::PreviewHook preview;
  // gufo.latent_upscale (--h3-latent-upscaler, latent_upscaler.hpp): the
  // sharpness tier 1..6 of the 2D latent upscaler, 0 = off. The DiT runs at
  // internal_width x internal_height; the denoised video latent is upscaled
  // to output_width x output_height before the VAE decode.
  std::filesystem::path latent_upscaler_path;
  int latent_upscale_tier{0};
};

struct GenerationTelemetry {
  double inventory_ms{0.0};
  double tokenizer_ms{0.0};
  double prompt_ms{0.0};
  // The prompt embedding came from the stage cache (GUFO_H3_CACHE_DIR).
  bool prompt_cache_hit{false};
  double keyframe_ms{0.0};
  double audio_guide_ms{0.0};
  std::size_t audio_guides{0};
  std::size_t audio_guide_frames{0};
  double guide_clip_ms{0.0};
  double control_ms{0.0};
  std::size_t guide_clips{0};
  std::size_t guide_clip_latent_frames{0};
  double vision_ms{0.0};
  std::size_t vision_tokens{0};
  double denoiser_ms{0.0};
  // gufo.latent_upscale: weights read + upload, and the forward.
  double latent_upscale_ms{0.0};
  double video_vae_ms{0.0};
  double first_preview_ms{0.0};
  double audio_vae_ms{0.0};
  double media_ms{0.0};
  double total_ms{0.0};
  std::size_t prompt_tokens{0};
  InspectionTelemetry inventory;
  PromptEncoderTelemetry prompt_encoder;
  VideoVaeEncoderTelemetry keyframe_encoder;
  std::size_t keyframes{0};
  std::size_t lora_modules{0};
  // Adapter modules that match a transformer projection (merged) and that
  // match none (not applied; CheckLoraCoverage).
  std::size_t lora_merged_modules{0};
  std::size_t lora_unmatched_modules{0};
  // pi-H3 adapter: replaced full tensors (AdaLN rank-8, final norm, heads)
  // and the schedule's max_raw_t; 0 without one.
  std::size_t lora_full_tensors{0};
  float lora_max_raw_t{0.0F};
  // Up-front memory check of the DiT phase (video_memory.hpp): the
  // estimated peak and the memory it was checked against (0: unknown).
  std::uint64_t memory_estimate_bytes{0};
  std::uint64_t memory_available_bytes{0};
  DenoiserTelemetry denoiser;
  VideoVaeTelemetry video_vae;
  AudioVaeTelemetry audio_vae;
  MediaMuxTelemetry media;
};

using GenerationProgress = void (*)(std::string_view phase, int completed,
                                    int total, void* opaque);

[[nodiscard]] bool GenerateTextVideo(const GenerationRequest& request,
                                     const CancellationToken* cancellation,
                                     GenerationProgress progress,
                                     void* progress_opaque,
                                     GenerationTelemetry* telemetry,
                                     std::string* error = nullptr);

[[nodiscard]] std::string GenerationTelemetryJson(
    const GenerationTelemetry& telemetry);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_GENERATION_HPP_
