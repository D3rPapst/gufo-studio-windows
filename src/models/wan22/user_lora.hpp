#ifndef GUFO_MODELS_WAN22_USER_LORA_HPP_
#define GUFO_MODELS_WAN22_USER_LORA_HPP_

// Written with AI assistance (Claude Code).
// Registered LoRAs of Wan 2.2 I2V A14B (`serve video --lora`, one router
// preset line `lora = ...`): parsing of the provider option, key mapping of
// the common LoRA layouts onto the Wan checkpoint names, the coverage check
// against the transformer (startup) and the per-request choice
// ("gufo.lora" / "gufo.lora_strength"). CPU only; Transformer21::Load merges
// the files (transformer21.hip). Unit-tested in
// tests/models/wan22/user_lora_test.cpp.

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::wan22 {

/// The Wan checkpoint name of one LoRA tensor, `<module>.<kind>` with kind
/// `lora_up.weight`, `lora_down.weight`, `alpha`, `diff` or `diff_b`, or ""
/// when the key is no LoRA tensor this loader knows. Accepted:
///  - factors `lora_A` / `lora_B` (PEFT), `.lora_A.default` /
///    `.lora_B.default` (PEFT adapters named "default", DiffSynth),
///    `lora_down` / `lora_up` (kohya, lightx2v), `lora.down` / `lora.up`,
///    `.alpha`, full differences `.diff` / `.diff_b`;
///  - prefixes `diffusion_model.`, `model.diffusion_model.`, `transformer.`,
///    `base_model.model.` (repeatable) and kohya `lora_unet_` with '_' for
///    '.' (`lora_unet_blocks_7_cross_attn_k` -> `blocks.7.cross_attn.k`);
///  - module names of the original Wan checkpoint (`blocks.N.self_attn.q`,
///    `blocks.N.ffn.0`, ...) or of diffusers' WanTransformer3DModel
///    (`blocks.N.attn1.to_q` -> `blocks.N.self_attn.q`, `attn2.add_k_proj`
///    -> `cross_attn.k_img`, `ffn.net.0.proj` -> `ffn.0`, `norm2` -> `norm3`,
///    `condition_embedder.time_embedder.linear_1` -> `time_embedding.0`,
///    `proj_out` -> `head.head`, ...).
[[nodiscard]] std::string MapWanLoraKey(std::string_view key);

/// What a Wan 2.2 I2V A14B expert (Transformer21, 40 blocks, no image
/// cross-attention) merges of a LoRA file: `merged` low-rank factors and
/// full differences land on a weight the transformer loads, with its
/// shape; `unmatched` (sorted) name none (e.g. image cross-attention
/// k_img / v_img, a `.diff` of an FP8 block linear, unknown keys) and
/// `misshaped` (sorted) name one with another shape.
struct WanLoraCoverage {
  std::size_t merged{0};
  std::vector<std::string> unmatched;
  std::vector<std::string> misshaped;
  // "peft", "peft-default", "kohya", "lora-down-up" or "diffusers-names",
  // "+alpha" when alphas are present, "+diff" with full differences.
  std::string format;
};
/// Reads the safetensors header of `file` (only the header) and fills
/// `coverage`. False with `error` when the header is unreadable, a module
/// is named twice (two layouts mapping onto one name) or a factor lacks
/// its partner.
[[nodiscard]] bool ReadWanLoraCoverage(const std::filesystem::path& file,
                                       WanLoraCoverage* coverage,
                                       std::string* error);
/// ReadWanLoraCoverage, then: false with `error` when nothing would merge
/// or a module has the wrong shape; unmatched modules beside merged ones
/// only fill `warning` (count and first names). `merged` (may be null)
/// gets the merged count.
[[nodiscard]] bool CheckWanLoraTargets(const std::filesystem::path& file,
                                       std::string* warning,
                                       std::string* error,
                                       std::size_t* merged = nullptr);

/// One registered LoRA: a file for the high-noise expert, one for the
/// low-noise expert (either may be empty, not both) and their strengths.
struct UserLora {
  std::filesystem::path high;
  std::filesystem::path low;
  float high_strength{1.0F};
  float low_strength{1.0F};
  // Startup check (CheckWanLoraTargets): what the provider logs as a
  // warning; empty when every module merges.
  std::string warning;
};

/// `serve video` provider options of wan2.2-i2v-a14b: only "lora", each
/// value one or more entries separated by ';' (a router preset allows one
/// `lora =` line):
///   NAME=high:PATH_HIGH|low:PATH_LOW[,strength=S][,high_strength=S]
///        [,low_strength=S]
/// `high:` / `low:` give one expert's file (either may be left out); a
/// plain `NAME=PATH` applies one file to both experts. ',' separates the
/// entry's attributes (no ',' or '|' inside paths). Strengths are in
/// -4..4, default 1. Every file must exist and pass CheckWanLoraTargets
/// (when `check_files`).
struct UserLoraOptions {
  std::map<std::string, UserLora, std::less<>> loras;
};
[[nodiscard]] bool ParseUserLoraOptions(
    const std::vector<std::pair<std::string, std::string>>& options,
    UserLoraOptions* parsed, std::string* error, bool check_files = true);

/// The process-wide options of the running wan2.2-i2v-a14b provider (one
/// `serve video` per process): PrepareRequest checks "gufo.lora" against
/// them (unknown name: HTTP 400).
void SetActiveUserLoras(UserLoraOptions options);
[[nodiscard]] UserLoraOptions ActiveUserLoras();

/// The LoRA one job runs with: files and strengths per expert (empty
/// files: none).
struct ResolvedUserLora {
  std::string name;
  std::filesystem::path high;
  std::filesystem::path low;
  float high_strength{1.0F};
  float low_strength{1.0F};
};
/// From the normalized "gufo.i2v" options of a prepared request
/// ("user_lora" name, optional "user_lora_high_strength" /
/// "user_lora_low_strength" overriding the registered strengths). Without
/// "user_lora" `resolved` stays empty and the call succeeds. False with
/// `error` for a name `options` does not register.
[[nodiscard]] bool ResolveUserLora(const UserLoraOptions& options,
                                   std::string_view i2v_json,
                                   ResolvedUserLora* resolved,
                                   std::string* error);

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_USER_LORA_HPP_
