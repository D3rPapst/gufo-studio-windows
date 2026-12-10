#ifndef GUFO_MODELS_WAN22_PIPELINE_HPP_
#define GUFO_MODELS_WAN22_PIPELINE_HPP_

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/wan22/fun_camera.hpp"
#include "src/models/wan22/preview_hook.hpp"
#include "src/models/wan22/vae.hpp"

namespace gufo::models::wan22 {

/// Text-to-video with Wan 2.2 TI2V-5B, as Diffusers' WanPipeline does it:
/// umT5 prompt and negative prompt (default "", the pipeline default), UniPC
/// flow sampling with classifier-free guidance, VAE decode. With a first
/// frame it is image-to-video as Diffusers' WanImageToVideoPipeline with
/// expand_timesteps: the VAE-encoded image replaces the first latent frame
/// of every transformer input, whose tokens get timestep 0, and of the final
/// latents.
struct VideoRequest {
  std::filesystem::path model_root;  // Diffusers layout
  std::string prompt;
  std::string negative_prompt;
  int width{1280};
  int height{704};
  int frames{121};
  int steps{50};
  float guidance{5.0F};
  std::uint64_t seed{42};
  /// Optional initial latents [48, (frames - 1) / 4 + 1, height / 16,
  /// width / 16]; otherwise standard normal noise from `seed`.
  std::span<const float> noise;
  /// Image-to-video: the first frame as RGB8 [height, width, 3] at the video
  /// size (see FitImage). Empty: text-to-video.
  std::span<const std::uint8_t> first_frame;
  /// Wan 2.2 Fun 5B Control Camera (VideoX-Fun pipeline_wan2_2_fun_control
  /// with control_camera_video): the transformer from this original-layout
  /// safetensors file instead of `model_root/transformer` (text encoder,
  /// VAE and scheduler still from model_root). Needs `first_frame` and one
  /// camera per frame. The model input gets the 52 conditioning channels
  /// (mask + start-image latent; later latent frames the latent of a grey
  /// frame encoded alone, an approximation of VideoX-Fun's video encode) and
  /// the first latent frame is replaced as in TI2V.
  std::filesystem::path fun_camera_file;
  std::span<const FunCameraFrame> cameras;
  /// DMD few-step sampling (FastVideo WanDMDPipeline, e.g. FastWan2.2-TI2V-5B
  /// with {1000, 757, 522}): descending timesteps in 1..1000, see
  /// ValidateDmdTimesteps. Non-empty: replaces UniPC, `steps` and
  /// `guidance` are ignored (no classifier-free guidance). Empty: UniPC.
  std::vector<int> dmd_timesteps;
  /// Without DMD: "unipc" (Diffusers WanPipeline, default) or "euler" (flow
  /// Euler on the same shifted sigmas, as VideoX-Fun's "Flow" sampler:
  /// x += (sigma_next - sigma) * v).
  std::string sampler{"unipc"};
  /// Decode with TAEW2.2-Super (`<model_root>/vae/taew2_2_super.safetensors`,
  /// TaeDecoder) instead of the Wan 2.2 VAE decoder.
  bool fast_decode{false};
};

struct VideoTelemetry {
  double text_ms{0};
  double image_ms{0};              // VAE encoder load + first-frame encode
  std::vector<double> forward_ms;  // every transformer call
  double transformer_load_ms{0};
  double denoise_ms{0};
  double vae_load_ms{0};
  double vae_ms{0};
  double total_ms{0};
  int prompt_tokens{0};
  int negative_tokens{0};
  std::size_t peak_device_bytes{0};
  std::vector<double> step_ms;
};

struct VideoCallbacks {
  /// Phases: "prompt", "denoiser", "video_vae".
  std::function<void(std::string_view phase, int done, int total)> progress;
  /// Returning false cancels between steps / frames.
  std::function<bool()> keep_going;
  /// Latents after each step (step index from 0).
  std::function<void(int step, std::span<const float> latents)> on_step;
  /// Oracle replay: may replace the latents fed to a step (step from 0).
  std::function<void(int step, std::vector<float>& latents)> before_step;
  /// The guided noise prediction of each step, before the scheduler step.
  std::function<void(int step, std::span<const float> noise)> on_noise;
  /// Live preview: the denoised estimate x0 = x - sigma * v of a step,
  /// channel-major [48][latent frames][height / 16][width / 16].
  PreviewHook preview;
};

/// Checks width/height (multiples of 32) and frames (4k + 1).
[[nodiscard]] bool ValidateVideoShape(int width, int height, int frames,
                                      std::string* error = nullptr);

/// Places an RGB8 image on a width x height canvas: scale to cover, crop the
/// centre, Lanczos-3 (antialiased when shrinking). Returns RGB8
/// [height, width, 3]; empty on invalid input.
[[nodiscard]] std::vector<std::uint8_t> FitImage(
    std::span<const std::uint8_t> rgb, int source_width, int source_height,
    int width, int height);

/// Deterministic standard normal noise (splitmix64 + Box-Muller).
[[nodiscard]] std::vector<float> GaussianNoise(std::size_t count,
                                               std::uint64_t seed);

/// Runs the pipeline. Fills `final_latents` (model space) and/or `video`
/// (8-bit RGB; float RGB too when `float_video` is set) when non-null.
/// Each model is loaded for its stage and released afterwards.
bool GenerateVideo(const VideoRequest& request, const VideoCallbacks& callbacks,
                   std::vector<float>* final_latents, DecodedVideo* video,
                   bool float_video, VideoTelemetry* telemetry,
                   std::string* error);

/// Encodes 8-bit RGB frames to H.264 MP4 through FFmpeg (GUFO_FFMPEG or
/// `ffmpeg` beside the executable / on PATH); writes `path` atomically.
bool WriteMp4(const std::filesystem::path& path, const DecodedVideo& video,
              int fps, std::string* error);
/// `lossless`: RGB H.264 (libx264rgb -qp 0, rgb24) instead of crf 18
/// yuv420p, the frames exactly as decoded ("gufo.lossless").
bool WriteMp4(const std::filesystem::path& path, const DecodedVideo& video,
              int fps, bool lossless, std::string* error);

/// WriteMp4 with a second input muxed as the audio track (`audio`: a WAV or
/// any file FFmpeg reads; AAC 192 kb/s, cut to the video with -shortest).
/// An empty `audio` writes the video alone.
bool WriteMp4WithAudio(const std::filesystem::path& path,
                       const DecodedVideo& video, int fps,
                       const std::filesystem::path& audio,
                       std::string* error);

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_PIPELINE_HPP_
