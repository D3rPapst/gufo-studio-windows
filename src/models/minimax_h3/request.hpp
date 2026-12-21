// MiniMax H3 requests as a gufo video provider (gufo-studio-windows, 2.0):
// the 1.4.9 /v1/videos rules for H3 (keyframes, guide frames and clips, audio
// anchor, LoRA, steps, presets) as `VideoProvider::prepare_request`, and the
// decoding of the prepared job back into a GenerationRequest.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_MINIMAX_H3_REQUEST_HPP_
#define GUFO_MODELS_MINIMAX_H3_REQUEST_HPP_

#include <filesystem>
#include <gufo/ext/video.hpp>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/generation.hpp"

namespace gufo::minimax_h3 {

/// A LoRA the operator registered with
/// `--lora NAME=PATH[,steps=N][,strength=S][,base=PATH][,max_t=X]`.
/// A pi-H3 adapter (Lakonik/pi-H3, detected from its tensors) runs its own
/// sampler: `steps` is the distilled step count (default 2 when the path
/// names "2step", else 4), `base` the pi-h3-base.safetensors and `max_t`
/// overrides max_raw_t (default 0.93 for 2 steps, 0.96 for 4).
struct RegisteredLora {
  std::filesystem::path path;
  int steps{0};  // 0 keeps the preset's evaluations
  float strength{1.0F};
  bool pi_flow{false};
  std::filesystem::path base;
  float max_raw_t{0.0F};
  // Sigma shifts the adapter was distilled with (lightx2v's 768p turbo
  // LoRAs: video 6, audio 3); 0 keeps kH3VideoSigmaShift /
  // kH3AudioSigmaShift. A request's "gufo.sigma_shift" wins.
  float video_shift{0.0F};
  float audio_shift{0.0F};
  // Startup check of the file (header, CheckLoraTargets): what the provider
  // logs as a warning; empty when every module merges.
  std::string warning;
};

/// Provider options of `serve video` (in order): "lora",
/// "vision-projector", "control-model", "h3-sparse" (on|off) and
/// "h3-latent-upscaler". Unknown names fail.
struct ProviderOptions {
  std::map<std::string, RegisteredLora, std::less<>> loras;
  // --h3-sparse: block-sparse attention for long H3 videos (default on);
  // off keeps every job dense whatever "gufo.sparse_attention" says.
  // GUFO_H3_SPARSE overrides both (sparse_plan.hpp).
  bool sparse_attention{true};
  std::filesystem::path vision_projector;
  // Fun-ControlNet-Union checkpoint for "gufo.control".
  std::filesystem::path control_model;
  // --h3-latent-upscaler: the 2D latent upscaler checkpoint
  // (latent_upscaler.hpp) for "gufo.latent_upscale"; empty refuses it.
  std::filesystem::path latent_upscaler;
};
[[nodiscard]] bool ParseProviderOptions(
    const std::vector<std::pair<std::string, std::string>>& options,
    ProviderOptions* parsed, std::string* error);

/// The process-wide options of the running provider (one `serve video` per
/// process): prepare_request checks LoRA names and their default steps.
void SetActiveProviderOptions(ProviderOptions options);
[[nodiscard]] ProviderOptions ActiveProviderOptions();

/// `VideoProvider::prepare_request` for minimax-h3.
bool PrepareRequest(const ext::VideoRequestInput& input,
                    ext::VideoPreparedRequest* prepared,
                    ext::VideoRequestError* error);

/// Fills keyframes, audio guides, guide clips and the LoRA of `generation`
/// from a prepared job (`options_json` + `attachments`). Guide clips are
/// decoded with FFmpeg into `work_directory`.
[[nodiscard]] bool DecodePreparedRequest(const ext::VideoRequest& request,
                                         const ProviderOptions& options,
                                         const std::filesystem::path& work_directory,
                                         GenerationRequest* generation,
                                         std::string* error);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_REQUEST_HPP_
