#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_OUTPUT_LORA_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_OUTPUT_LORA_HPP_

// A LoRA on the output head (lm_head, GGUF `output.weight`) of a qwen4exp
// model, applied as a low-rank correction to the logits:
//
//   logits[r][v] += scale * sum_k B[v][k] * (sum_i A[k][i] * x[r][i])
//
// with x the head input (the hidden row output.weight multiplies), A the
// GGUF tensor `output.weight.lora_a` (ne [hidden, rank]: `rank` rows of
// `hidden` values) and B `output.weight.lora_b` (ne [rank, vocab]: `vocab`
// rows of `rank` values), both F16 as llama.cpp writes adapters.
// scale = user scale * adapter.lora.alpha / rank (llama.cpp's rule; alpha
// defaults to rank). The 248320 x 2048 delta is never materialized.
//
// gufo-studio-windows (KI-unterstützt, Claude Code): the fork has no request
// adapters for text models (upstream #1533/#1681), so the adapter is chosen
// per server (provider option --output-lora) and holds for every request.
// HIP-free: loading, validation and the float64 reference live here.

#include <cstdint>
#include <filesystem>
#include <gufo/ext/options.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::core {
class GgufReader;
}  // namespace gufo::core

namespace gufo::models::qwen4exp {

inline constexpr std::string_view kOutputLoraA = "output.weight.lora_a";
inline constexpr std::string_view kOutputLoraB = "output.weight.lora_b";
/// The GGUF architecture an output adapter may name (absent is accepted).
inline constexpr std::string_view kOutputLoraArchitecture = "qwen4exp";
/// Highest rank the head kernel takes (upstream's dense-site bound).
inline constexpr std::uint32_t kMaxOutputLoraRank = 64;

struct OutputLora {
  std::uint32_t hidden{0};
  std::uint32_t rank{0};
  std::uint32_t vocab{0};
  /// adapter.lora.alpha, or rank when the file has none.
  float alpha{0};
  /// The scale the caller chose (--output-lora-scale).
  float user_scale{1};
  /// user_scale * alpha / rank: the factor the correction is applied with.
  float scale{0};
  /// F16 bits, A as [rank][hidden], B as [vocab][rank] (the GGUF order).
  std::vector<std::uint16_t> a;
  std::vector<std::uint16_t> b;
  /// SHA-256 of the adapter file (lowercase hex), empty for in-memory input.
  std::string fingerprint;

  /// The cache identity line value: `output:<sha256>:scale=<scale>`.
  [[nodiscard]] std::string Identity() const;
};

/// Reads and checks an output adapter from an open GGUF: exactly the two
/// tensors above, F16, A ne [hidden, r] and B ne [r, vocab] with
/// 1 <= r <= kMaxOutputLoraRank, a finite user scale, alpha finite and
/// positive, general.type "adapter" and adapter.type "lora" when present,
/// and general.architecture kOutputLoraArchitecture when present. Every
/// other tensor fails with its name (a trunk or MTP adapter is not an output
/// adapter).
[[nodiscard]] bool ParseOutputLora(const core::GgufReader& reader,
                                   std::uint32_t hidden, std::uint32_t vocab,
                                   float user_scale, OutputLora* out,
                                   std::string* error);

/// ParseOutputLora on a file, with its SHA-256 as fingerprint.
[[nodiscard]] bool LoadOutputLora(const std::filesystem::path& path,
                                  std::uint32_t hidden, std::uint32_t vocab,
                                  float user_scale, OutputLora* out,
                                  std::string* error);

/// The provider options naming the adapter (extension.json of the model):
/// --output-lora PATH and --output-lora-scale S (default 1; needs
/// --output-lora). Leaves `path` empty when none is given or the scale is 0
/// (the stock head, nothing loaded).
inline constexpr std::string_view kOutputLoraOption = "--output-lora";
inline constexpr std::string_view kOutputLoraScaleOption =
    "--output-lora-scale";
[[nodiscard]] bool OutputLoraFromOptions(const ext::ParsedOptions& options,
                                         std::string* path, float* scale,
                                         std::string* error);

/// The correction in float64, added to `logits` ([rows][vocab], F32):
/// the oracle the HIP kernel is checked against.
void ApplyOutputLoraReference(const OutputLora& lora, const float* x,
                              float* logits, std::uint32_t rows);

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_OUTPUT_LORA_HPP_
