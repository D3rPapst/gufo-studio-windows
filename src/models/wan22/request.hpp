// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_WAN22_REQUEST_HPP_
#define GUFO_MODELS_WAN22_REQUEST_HPP_

#include <cstdint>
#include <filesystem>
#include <gufo/ext/video.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gufo/ext/json.hpp>
#include "src/models/wan22/camera_path.hpp"
#include "src/models/wan22/preview_hook.hpp"
#include "src/models/wan22/talk_audio.hpp"
#include "src/models/wan22/user_lora.hpp"

// The Wan video family as gufo video providers (capability video_generation):
// request parsing, validation and the runner's decoded job. CPU only; the
// HIP runners live in runners.cpp. Request formats are the 1.x fork's
// /v1/videos formats unchanged (the router's ComfyUI adapter sends them).
namespace gufo::models::wan22 {

enum class Family : std::uint8_t {
  kWan22,       // Wan 2.2 TI2V 5B, 24 fps
  kWan21Uni3C,  // Wan 2.1 I2V 14B + lightx2v + Uni3C camera, 16 fps
  kWan21Vace,   // Wan 2.1 T2V 14B + VACE, 16 fps
  kWan21Talk,   // Wan 2.1 I2V 14B + InfiniteTalk, 25 fps
  kWan22FunVace,  // Wan 2.2 T2V A14B (two experts) + Fun VACE, 16 fps
  kWan22Animate,  // Wan 2.2 Animate 14B (pose / face / replacement), 16 fps
  kWan22I2V,      // Wan 2.2 I2V A14B (two experts, no CLIP), 16 fps
  kWan22FunCamera,  // Wan 2.2 Fun 5B Control Camera (TI2V-5B base), 24 fps
  kLongCatAvatar,  // LongCat-Video-Avatar 1.6 (talking video), 25 fps
};

inline constexpr std::string_view kWan22ModelId = "wan2.2-ti2v-5b";
inline constexpr std::string_view kWan22Preset = "wan22";
inline constexpr std::string_view kWan21ModelId = "wan2.1-uni3c";
inline constexpr std::string_view kWan21Preset = "wan21";
inline constexpr std::string_view kWan21VaceModelId = "wan2.1-vace-14b";
inline constexpr std::string_view kWan21VacePreset = "wan21-vace";
inline constexpr std::string_view kWan21TalkModelId = "wan2.1-infinitetalk-14b";
inline constexpr std::string_view kWan21TalkPreset = "wan21-talk";
inline constexpr std::string_view kWan22FunVaceModelId =
    "wan2.2-fun-vace-a14b";
inline constexpr std::string_view kWan22FunVacePreset = "wan22-fun-vace";
inline constexpr std::string_view kWan22AnimateModelId = "wan2.2-animate-14b";
inline constexpr std::string_view kWan22AnimatePreset = "wan22-animate";
inline constexpr std::string_view kWan22I2VModelId = "wan2.2-i2v-a14b";
inline constexpr std::string_view kWan22I2VPreset = "wan22-i2v";
inline constexpr std::string_view kWan22FunCameraModelId =
    "wan2.2-fun-camera-5b";
inline constexpr std::string_view kWan22FunCameraPreset = "wan22-fun-camera";
inline constexpr std::string_view kLongCatAvatarModelId = "longcat-avatar-1.6";
inline constexpr std::string_view kLongCatAvatarPreset = "longcat-avatar";

/// The talking-video families: start image + speech (the "gufo.talk"
/// request format).
[[nodiscard]] constexpr bool IsTalkFamily(Family family) noexcept {
  return family == Family::kWan21Talk || family == Family::kLongCatAvatar;
}

[[nodiscard]] std::string_view ModelId(Family family) noexcept;
[[nodiscard]] std::string_view Preset(Family family) noexcept;
/// Frames per second of the written MP4.
[[nodiscard]] int Fps(Family family) noexcept;

/// `root/model_index.json` describes a single-transformer WanPipeline (or
/// FastVideo's WanDMDPipeline, same layout).
[[nodiscard]] bool IsWan22ModelDirectory(const std::filesystem::path& root);
/// A DMD-distilled TI2V checkpoint (model_index.json `_class_name`
/// "WanDMDPipeline", e.g. FastWan2.2-TI2V-5B): requests that leave "steps" /
/// "guidance" open run kDistilledDefaultSteps UniPC steps without CFG.
[[nodiscard]] bool IsDistilledWan22Directory(const std::filesystem::path& root);
inline constexpr int kDistilledDefaultSteps = 3;
/// TAEW2.2-Super decoder weights in a Wan 2.2 model's vae/ directory
/// ("gufo.fast_decode"; FastWan's default when present).
inline constexpr const char* kTaeDecoderFile = "taew2_2_super.safetensors";
/// Bundles: gufo-camera.json / gufo-vace.json / gufo-talk.json with their
/// `_class_name` (GufoWan21Uni3CCamera, GufoWan21Vace,
/// GufoWan21InfiniteTalk) name the parts.
[[nodiscard]] bool IsWan21CameraDirectory(const std::filesystem::path& root);
[[nodiscard]] bool IsWan21VaceDirectory(const std::filesystem::path& root);
[[nodiscard]] bool IsWan21TalkDirectory(const std::filesystem::path& root);
/// gufo-vace22.json with _class_name GufoWan22FunVace.
[[nodiscard]] bool IsWan22FunVaceDirectory(
    const std::filesystem::path& root);
/// Wan 2.1 VACE or Wan 2.2 Fun VACE (the same request format and runner).
[[nodiscard]] constexpr bool IsVaceFamily(Family family) noexcept {
  return family == Family::kWan21Vace || family == Family::kWan22FunVace;
}
/// gufo-animate.json with `_class_name` GufoWan22Animate.
[[nodiscard]] bool IsWan22AnimateDirectory(const std::filesystem::path& root);
/// gufo-i2v22.json with `_class_name` GufoWan22I2V.
[[nodiscard]] bool IsWan22I2VDirectory(const std::filesystem::path& root);
/// gufo-funcam.json with `_class_name` GufoWan22FunCamera.
[[nodiscard]] bool IsWan22FunCameraDirectory(
    const std::filesystem::path& root);
/// gufo-longcat.json with `_class_name` GufoLongCatAvatar.
[[nodiscard]] bool IsLongCatAvatarDirectory(const std::filesystem::path& root);

/// "WxH".
[[nodiscard]] bool ParseVideoSize(std::string_view size, int* width,
                                  int* height);

/// Size, frames and steps per family (preset must match the family).
[[nodiscard]] bool ValidateParameters(Family family,
                                      const ext::VideoParameters& parameters,
                                      std::string* error = nullptr);
/// HTTP "seconds" to frames: Wan 2.2 24 fps 4k + 1 (0.2..5 s), Wan 2.1
/// camera / VACE / Wan 2.2 I2V A14B 16 fps 4k + 1 (0.25..5 s), InfiniteTalk
/// round(s * 25)
/// (0.04..60 s), Animate 16 fps 4k + 1 (0.25..30 s, chained chunks).
[[nodiscard]] std::optional<int> ResolveDurationFrames(
    Family family, std::string_view seconds, std::string* error = nullptr);

/// "gufo.camera" without "render_video": {"type", "amount", "speed", "ease"}
/// or {"poses": [{"frame", "position": [x, y, z], "yaw", "pitch", "roll",
/// "zoom"}, ...]} (positions in scene depths, angles in degrees).
[[nodiscard]] bool ParseCameraSpec(const json::Value& camera, CameraSpec* spec,
                                   std::string* error);

/// Parses one `POST /v1/videos` request of `family` (see request.cpp for the
/// per-family formats). Decodes and checks every image and audio input; the
/// encoded bytes travel as attachments (names: "first_frame",
/// "guide_video", "mask", "reference_image_<n>", "audio_<n>",
/// "speaker_mask_<n>"; Animate: "first_frame" (reference image),
/// "pose_video", "face_video", "background_video", "mask",
/// "continue_motion"), the options as JSON.
[[nodiscard]] bool PrepareRequest(Family family,
                                  const ext::VideoRequestInput& input,
                                  ext::VideoPreparedRequest* prepared,
                                  ext::VideoRequestError* error);

/// A decoded RGB8 image.
struct Image {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> rgb;
};

/// What a runner needs, decoded from an `ext::VideoRequest` the provider
/// prepared (field names follow the 1.x fork's GenerationRequest).
struct JobRequest {
  Family family{Family::kWan22};
  std::filesystem::path model_root;
  std::filesystem::path output_path;
  std::string prompt;
  std::uint64_t seed{42};
  int width{0};
  int height{0};
  int frames{0};
  int steps{0};
  // Start image (Wan 2.2: optional image-to-video; Wan 2.1 camera and talk:
  // required), RGB8 at its own size.
  Image first_frame;
  std::string negative_prompt;
  double guidance{5.0};
  // Wan 2.2 TI2V-5B: "gufo.dmd_timesteps" (DMD few-step sampling); empty:
  // UniPC with `steps`.
  std::vector<int> dmd_timesteps;
  // Wan 2.2 TI2V-5B / Fun Camera 5B: "gufo.sampler" ("unipc" or "euler").
  std::string sampler{"unipc"};
  // Wan 2.2 TI2V-5B / Fun Camera 5B: "gufo.fast_decode" (TAEW2.2-Super).
  bool fast_decode{false};
  // Uni3C: "gufo.camera" as JSON, or a render video in guide_video_path.
  std::string camera_json;
  // Uni3C render video, VACE control video, InfiniteTalk input video.
  std::filesystem::path guide_video_path;
  // VACE (2.1 and 2.2 Fun): options JSON, mask file (".mp4" or ".ppm"), reference images.
  // Wan 2.2 I2V A14B: "gufo.i2v" options as JSON (the start image in
  // first_frame).
  std::string i2v_json;
  // Wan 2.2 I2V A14B: the registered LoRA "gufo.lora" names, resolved by
  // the runner against its --lora options (ResolveUserLora); empty: none.
  ResolvedUserLora user_lora;
  std::string vace_json;
  std::filesystem::path mask_path;
  std::vector<Image> references;
  // InfiniteTalk: normalized "gufo.talk" options, one or two speakers and
  // (two speakers) their masks.
  std::string talk_json;
  std::vector<AudioWaveform> speakers;
  std::vector<Image> speaker_masks;
  // Animate: options JSON ("gufo.animate" without media), the reference in
  // first_frame, the character mask in mask_path, the videos written next
  // to the output (pose.mp4, face.mp4, background.mp4, continue.mp4).
  std::string animate_json;
  std::filesystem::path pose_video_path;
  std::filesystem::path face_video_path;
  std::filesystem::path background_video_path;
  std::filesystem::path continue_video_path;
  // "gufo.lossless" (Wan 2.1 Uni3C, Wan 2.2 I2V A14B): the MP4 as lossless
  // RGB (libx264rgb -qp 0) instead of H.264 crf 18. The router's ComfyUI
  // adapter sets it for the chunks of a chained I2V workflow.
  bool lossless{false};
  // Live preview hook (unset: gufo 2.0 has no preview service yet).
  PreviewHook preview;
};

/// Decodes `request` (as prepared by PrepareRequest) into `job`; video and
/// mask attachments are written next to `request.output_path` (guide.mp4,
/// mask.mp4 / mask.ppm) and removed with the job directory.
[[nodiscard]] bool BuildJobRequest(Family family,
                                   const ext::VideoRequest& request,
                                   JobRequest* job, std::string* error);

/// Whether one expert's step-distill LoRA applies, from the normalized
/// "gufo.i2v" / "gufo.vace" options: `key` ("lora_high" / "lora_low") when
/// set, else "lora" (both experts), else true. `key` "lora": that flag only.
[[nodiscard]] bool ExpertLoraEnabled(const json::Value& options,
                                     const char* key);

/// parameters.json of a job: preset, size, frames, steps, seed, prompt hash.
[[nodiscard]] std::string ParametersJson(const ext::VideoParameters& parameters,
                                         std::uint64_t seed,
                                         std::string_view prompt_sha256);

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_REQUEST_HPP_
