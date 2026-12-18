#ifndef GUFO_MODELS_MINIMAX_H3_IMAGE_LORA_HPP_
#define GUFO_MODELS_MINIMAX_H3_IMAGE_LORA_HPP_

// LoRA adapters for the H3 image model (provider "minimax-h3-image") on the
// generic image-server LoRA API of Qwen-Image-2.1: startup options
// `--lora NAME=PATH[;NAME=PATH...]` and `--lora-default NAME:SCALE[;...]`,
// the request's "loras" member (ImageRequest::extension_json) and
// `GET /sdapi/v1/loras`. The DiT is loaded from the checkpoint for every
// request and the request's adapters are merged while it loads
// (LoraAdapter::Stack), so no merged weight outlives a request.
// AI-assisted (Claude Code).

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/lora.hpp"

namespace gufo::minimax_h3 {

/// Most adapters one request applies.
inline constexpr std::size_t kImageMaximumLoras = 16;
/// Largest scale magnitude.
inline constexpr float kImageMaximumLoraScale = 10.0F;

/// A registered adapter selected by name; `scale` multiplies alpha / rank.
struct ImageLora {
  std::string name;
  float scale{1.0F};
  bool operator==(const ImageLora&) const = default;
};

/// `--lora` and `--lora-default` of `serve image`.
struct ImageLoraOptions {
  std::vector<std::pair<std::string, std::filesystem::path>> loras;
  std::vector<ImageLora> defaults;
};
/// Parses the two option values (empty: not given). Names are 1-64 of
/// [A-Za-z0-9._-] and unique; defaults name registered adapters, at most
/// 16, scales finite and at most 10 in magnitude. Throws
/// std::invalid_argument.
[[nodiscard]] ImageLoraOptions ParseImageLoraOptions(
    std::string_view loras, std::string_view defaults);

/// What `GET /sdapi/v1/loras` lists for an adapter, checked at startup.
struct ImageLoraInfo {
  std::string format;
  std::size_t targets{0};    // transformer projections it patches
  std::size_t unmatched{0};  // modules it carries that match none
  std::uint64_t min_rank{0};
  std::uint64_t max_rank{0};
  std::string warning;  // CheckLoraTargets; empty when fully covered
};
/// Reads the header of a registered adapter and checks it against the H3
/// transformer (CheckLoraTargets). A missing or unreadable file, a pi-H3
/// adapter (video only), a misshaped module or an adapter that matches no
/// projection throw std::invalid_argument naming `name` and the file.
[[nodiscard]] ImageLoraInfo InspectImageLora(std::string_view name,
                                             const std::filesystem::path& path);

/// The adapters of one request: the "loras" member of the request
/// extension JSON ([{"name": .., "scale": ..}], applied in order), the
/// startup defaults when it is absent, none for []. Names must be
/// registered (`known`) and unique, at most 16, scales finite and at most
/// 10 in magnitude (default 1). Throws std::invalid_argument (HTTP 400).
[[nodiscard]] std::vector<ImageLora> RequestImageLoras(
    std::string_view extension_json, const std::vector<std::string>& known,
    const std::vector<ImageLora>& defaults);

/// Opens the selected adapters in order with their scales as strength and
/// stacks them; entries with scale 0 are skipped. Null without error when
/// nothing remains.
[[nodiscard]] std::shared_ptr<const LoraAdapter> OpenImageLoras(
    const std::vector<std::pair<std::filesystem::path, float>>& selected,
    std::string* error);

/// `GET /sdapi/v1/loras`: the registered adapters in registration order,
/// in the Automatic1111 / stable-diffusion.cpp shape of Qwen-Image-2.1
/// (name, alias, path, display_path, metadata {format, targets, rank},
/// default_scale, active_scale; null when not in that set).
[[nodiscard]] std::string ImageLorasJson(
    const std::vector<std::pair<std::string, std::filesystem::path>>& files,
    const std::vector<ImageLoraInfo>& infos,
    const std::vector<ImageLora>& defaults,
    const std::vector<ImageLora>& active);

/// "name:scale,..." of the entries with a nonzero scale, "none" otherwise.
[[nodiscard]] std::string ImageLoraList(const std::vector<ImageLora>& loras);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_IMAGE_LORA_HPP_
