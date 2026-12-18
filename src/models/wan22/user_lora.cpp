// Written with AI assistance (Claude Code).
#include "src/models/wan22/user_lora.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <system_error>

#include <gufo/ext/json.hpp>

namespace gufo::models::wan22 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

// Wan 2.2 I2V A14B expert (Transformer21: dim 5120, 40 blocks, FFN 13824,
// 36 input channels, no image cross-attention).
constexpr std::uint64_t kWidth = 5120;
constexpr std::uint64_t kFeedForward = 13824;
constexpr std::uint64_t kBlocks = 40;
constexpr std::uint64_t kPatchIn = 36 * 4;
constexpr std::uint64_t kPatchOut = 16 * 4;
constexpr std::uint64_t kFrequencies = 256;
constexpr std::uint64_t kTextWidth = 4096;
constexpr std::uint64_t kMaximumHeaderBytes = 64ULL << 20U;
constexpr float kMaximumStrength = 4.0F;

// Original Wan module names beside their diffusers names (WanTransformer3D
// Model). Block modules without the `blocks.N.` prefix.
struct ModuleName {
  std::string_view original;
  std::string_view diffusers;
};
constexpr std::array<ModuleName, 18> kBlockModules = {{
    {"self_attn.q", "attn1.to_q"},
    {"self_attn.k", "attn1.to_k"},
    {"self_attn.v", "attn1.to_v"},
    {"self_attn.o", "attn1.to_out.0"},
    {"self_attn.norm_q", "attn1.norm_q"},
    {"self_attn.norm_k", "attn1.norm_k"},
    {"cross_attn.q", "attn2.to_q"},
    {"cross_attn.k", "attn2.to_k"},
    {"cross_attn.v", "attn2.to_v"},
    {"cross_attn.o", "attn2.to_out.0"},
    {"cross_attn.norm_q", "attn2.norm_q"},
    {"cross_attn.norm_k", "attn2.norm_k"},
    {"cross_attn.k_img", "attn2.add_k_proj"},
    {"cross_attn.v_img", "attn2.add_v_proj"},
    {"cross_attn.norm_k_img", "attn2.norm_added_k"},
    {"ffn.0", "ffn.net.0.proj"},
    {"ffn.2", "ffn.net.2"},
    {"norm3", "norm2"},
}};
constexpr std::array<ModuleName, 9> kGlobalModules = {{
    {"patch_embedding", "patch_embedding"},
    {"time_embedding.0", "condition_embedder.time_embedder.linear_1"},
    {"time_embedding.2", "condition_embedder.time_embedder.linear_2"},
    {"time_projection.1", "condition_embedder.time_proj"},
    {"text_embedding.0", "condition_embedder.text_embedder.linear_1"},
    {"text_embedding.2", "condition_embedder.text_embedder.linear_2"},
    {"head.head", "proj_out"},
    {"img_emb.proj.1", "condition_embedder.image_embedder.ff.net.0.proj"},
    {"img_emb.proj.3", "condition_embedder.image_embedder.ff.net.2"},
}};

std::string Underscored(std::string_view name) {
  std::string text(name);
  std::ranges::replace(text, '.', '_');
  return text;
}

// Leading decimal block index of `*name` followed by `separator`; removes
// both. nullopt (and `*name` unchanged) otherwise.
std::optional<std::uint64_t> TakeBlockIndex(std::string_view* name,
                                            char separator) {
  const std::size_t end = name->find(separator);
  if (end == 0 || end == std::string_view::npos || end > 3)
    return std::nullopt;
  std::uint64_t block = 0;
  for (const char digit : name->substr(0, end)) {
    if (digit < '0' || digit > '9')
      return std::nullopt;
    block = block * 10U + static_cast<std::uint64_t>(digit - '0');
  }
  name->remove_prefix(end + 1);
  return block;
}

// `rest` (after the block index) against the block table: original or
// diffusers name, dotted or (kohya) underscored.
std::optional<std::string_view> BlockModule(std::string_view rest,
                                            bool kohya) {
  for (const ModuleName& module : kBlockModules) {
    if (kohya ? (rest == Underscored(module.original) ||
                 rest == Underscored(module.diffusers))
              : (rest == module.original || rest == module.diffusers))
      return module.original;
  }
  return std::nullopt;
}

std::optional<std::string_view> GlobalModule(std::string_view name,
                                             bool kohya) {
  for (const ModuleName& module : kGlobalModules) {
    if (kohya ? (name == Underscored(module.original) ||
                 name == Underscored(module.diffusers))
              : (name == module.original || name == module.diffusers))
      return module.original;
  }
  return std::nullopt;
}

// Our module name, or "" when `module` names none of the tables.
std::string MapModule(std::string_view module, bool kohya,
                      bool* diffusers_name) {
  *diffusers_name = false;
  const char separator = kohya ? '_' : '.';
  const std::string_view blocks = kohya ? "blocks_" : "blocks.";
  if (module.starts_with(blocks)) {
    std::string_view rest = module.substr(blocks.size());
    const auto block = TakeBlockIndex(&rest, separator);
    if (!block.has_value())
      return {};
    const auto name = BlockModule(rest, kohya);
    if (!name.has_value())
      return {};
    *diffusers_name = rest != *name && rest != Underscored(*name);
    return "blocks." + std::to_string(*block) + "." + std::string(*name);
  }
  const auto name = GlobalModule(module, kohya);
  if (!name.has_value())
    return {};
  *diffusers_name = module != *name && module != Underscored(*name);
  return std::string(*name);
}

struct MappedKey {
  std::string module;
  std::string kind;  // lora_up.weight, lora_down.weight, alpha, diff, diff_b
  bool kohya{false};
  bool diffusers_name{false};
  bool peft{false};
  bool peft_default{false};
};

std::optional<MappedKey> Map(std::string_view key) {
  for (bool stripped = true; stripped;) {
    stripped = false;
    for (const std::string_view prefix :
         {"model.diffusion_model.", "diffusion_model.", "transformer.",
          "base_model.model."}) {
      if (key.starts_with(prefix)) {
        key.remove_prefix(prefix.size());
        stripped = true;
      }
    }
  }
  struct Suffix {
    std::string_view text;
    std::string_view kind;
    int style;  // 1 peft, 2 peft-default
  };
  constexpr std::array<Suffix, 11> kSuffixes = {{
      {".lora_A.default.weight", "lora_down.weight", 2},
      {".lora_B.default.weight", "lora_up.weight", 2},
      {".lora_A.weight", "lora_down.weight", 1},
      {".lora_B.weight", "lora_up.weight", 1},
      {".lora_down.weight", "lora_down.weight", 0},
      {".lora_up.weight", "lora_up.weight", 0},
      {".lora.down.weight", "lora_down.weight", 0},
      {".lora.up.weight", "lora_up.weight", 0},
      {".alpha", "alpha", 0},
      {".diff_b", "diff_b", 0},
      {".diff", "diff", 0},
  }};
  MappedKey mapped;
  std::string_view module;
  bool found = false;
  for (const Suffix& suffix : kSuffixes) {
    if (key.ends_with(suffix.text)) {
      module = key.substr(0, key.size() - suffix.text.size());
      mapped.kind = suffix.kind;
      mapped.peft = suffix.style == 1;
      mapped.peft_default = suffix.style == 2;
      found = true;
      break;
    }
  }
  if (!found || module.empty())
    return std::nullopt;
  constexpr std::string_view kKohya = "lora_unet_";
  mapped.kohya = module.starts_with(kKohya);
  if (mapped.kohya)
    module.remove_prefix(kKohya.size());
  mapped.module = MapModule(module, mapped.kohya, &mapped.diffusers_name);
  if (mapped.module.empty())
    return std::nullopt;
  return mapped;
}

// What Transformer21::Load does with a module: an FP8 block linear (LoRA
// factors at unpack, bias differences; a weight `.diff` is never read), a
// dense matrix (factors and differences) or a vector (differences only).
enum class TargetKind { kFp8, kDense, kVector };
struct Target {
  TargetKind kind{TargetKind::kVector};
  std::uint64_t rows{0};
  std::uint64_t columns{1};
  bool bias{false};
};

std::optional<Target> FindTarget(std::string_view module) {
  if (module.starts_with("blocks.")) {
    std::string_view rest = module.substr(7);
    const auto block = TakeBlockIndex(&rest, '.');
    if (!block.has_value() || *block >= kBlocks)
      return std::nullopt;
    for (const std::string_view linear :
         {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
          "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"})
      if (rest == linear)
        return Target{TargetKind::kFp8, kWidth, kWidth, true};
    if (rest == "ffn.0")
      return Target{TargetKind::kFp8, kFeedForward, kWidth, true};
    if (rest == "ffn.2")
      return Target{TargetKind::kFp8, kWidth, kFeedForward, true};
    for (const std::string_view norm :
         {"self_attn.norm_q", "self_attn.norm_k", "cross_attn.norm_q",
          "cross_attn.norm_k"})
      if (rest == norm)
        return Target{TargetKind::kVector, kWidth, 1, false};
    if (rest == "norm3")
      return Target{TargetKind::kVector, kWidth, 1, true};
    // k_img / v_img / norm_k_img: the A14B experts have no image
    // cross-attention.
    return std::nullopt;
  }
  if (module == "patch_embedding")
    return Target{TargetKind::kDense, kWidth, kPatchIn, true};
  if (module == "time_embedding.0")
    return Target{TargetKind::kDense, kWidth, kFrequencies, true};
  if (module == "time_embedding.2" || module == "text_embedding.2")
    return Target{TargetKind::kDense, kWidth, kWidth, true};
  if (module == "time_projection.1")
    return Target{TargetKind::kDense, 6 * kWidth, kWidth, true};
  if (module == "text_embedding.0")
    return Target{TargetKind::kDense, kWidth, kTextWidth, true};
  if (module == "head.head")
    return Target{TargetKind::kDense, kPatchOut, kWidth, true};
  return std::nullopt;
}

struct HeaderTensor {
  std::vector<std::uint64_t> shape;
  std::uint64_t elements{1};
};

bool ReadHeader(const std::filesystem::path& file,
                std::vector<std::pair<std::string, HeaderTensor>>* tensors,
                std::string* error) {
  std::ifstream input(file, std::ios::binary);
  unsigned char length[8] = {};
  if (!input || !input.read(reinterpret_cast<char*>(length), 8)) {
    SetError(error, "cannot read Wan LoRA " + file.string());
    return false;
  }
  std::uint64_t bytes = 0;
  for (int index = 7; index >= 0; --index)
    bytes = (bytes << 8U) | length[index];
  if (bytes == 0 || bytes > kMaximumHeaderBytes) {
    SetError(error, "Wan LoRA has an invalid safetensors header: " +
                        file.string());
    return false;
  }
  std::string text(static_cast<std::size_t>(bytes), '\0');
  if (!input.read(text.data(), static_cast<std::streamsize>(bytes))) {
    SetError(error, "short read of the Wan LoRA header: " + file.string());
    return false;
  }
  try {
    const json::Value header = json::parse(text);
    for (const auto& [name, entry] : header.members()) {
      if (name == "__metadata__")
        continue;
      const json::Value* shape = entry.find("shape");
      const std::string dtype = entry.member_str("dtype");
      if (shape == nullptr ||
          (dtype != "F16" && dtype != "BF16" && dtype != "F32")) {
        SetError(error, "Wan LoRA " + file.string() + ": tensor " + name +
                            " is not F16, BF16 or F32");
        return false;
      }
      HeaderTensor tensor;
      for (const json::Value& dimension : shape->items()) {
        tensor.shape.push_back(dimension.as_size());
        tensor.elements *= tensor.shape.back();
      }
      tensors->emplace_back(name, std::move(tensor));
    }
  } catch (const std::exception& exception) {
    SetError(error, "Wan LoRA header of " + file.string() +
                        " failed: " + exception.what());
    return false;
  }
  return true;
}

std::string FirstNames(const std::vector<std::string>& names) {
  std::string text;
  for (std::size_t index = 0; index < names.size() && index < 3U; ++index)
    text += (index == 0 ? "" : ", ") + names[index];
  return names.size() > 3U ? text + ", ..." : text;
}

std::optional<float> ParseStrength(std::string_view text) {
  try {
    std::size_t used = 0;
    const std::string value(text);
    const float strength = std::stof(value, &used);
    if (used != value.size() || !std::isfinite(strength) ||
        std::fabs(strength) > kMaximumStrength)
      return std::nullopt;
    return strength;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

bool ParseEntry(std::string_view entry, UserLoraOptions* parsed,
                std::string* error) {
  const std::size_t equals = entry.find('=');
  if (equals == 0 || equals == std::string_view::npos) {
    SetError(error,
             "--lora expects NAME=high:PATH|low:PATH[,strength=S] or "
             "NAME=PATH (got '" + std::string(entry) + "')");
    return false;
  }
  const std::string name(entry.substr(0, equals));
  std::string_view rest = entry.substr(equals + 1);
  std::size_t comma = rest.find(',');
  const std::string_view spec = rest.substr(0, comma);
  UserLora lora;
  bool high_set = false;
  bool low_set = false;
  std::vector<std::string_view> parts;
  for (std::size_t start = 0;;) {
    const std::size_t bar = spec.find('|', start);
    parts.push_back(spec.substr(start, bar == std::string_view::npos
                                           ? std::string_view::npos
                                           : bar - start));
    if (bar == std::string_view::npos)
      break;
    start = bar + 1;
  }
  for (const std::string_view part : parts) {
    if (part.starts_with("high:") && !high_set) {
      lora.high = std::filesystem::path(std::string(part.substr(5)));
      high_set = true;
    } else if (part.starts_with("low:") && !low_set) {
      lora.low = std::filesystem::path(std::string(part.substr(4)));
      low_set = true;
    } else if (parts.size() == 1U && !part.empty()) {
      lora.high = lora.low = std::filesystem::path(std::string(part));
      high_set = low_set = true;
    } else {
      SetError(error, "--lora '" + name +
                          "': expected high:PATH and/or low:PATH separated "
                          "by '|', or one PATH for both experts");
      return false;
    }
  }
  if ((high_set && lora.high.empty()) || (low_set && lora.low.empty()) ||
      (!high_set && !low_set)) {
    SetError(error, "--lora '" + name + "' needs a file path");
    return false;
  }
  while (comma != std::string_view::npos) {
    rest.remove_prefix(comma + 1);
    comma = rest.find(',');
    const std::string_view item = rest.substr(0, comma);
    const std::size_t is = item.find('=');
    const std::string_view key = item.substr(0, is);
    const auto strength = is == std::string_view::npos
                              ? std::nullopt
                              : ParseStrength(item.substr(is + 1));
    if (!strength.has_value() ||
        (key != "strength" && key != "high_strength" &&
         key != "low_strength")) {
      SetError(error, "--lora '" + name + "' option '" + std::string(item) +
                          "' is not strength=S, high_strength=S or "
                          "low_strength=S with S in -4..4");
      return false;
    }
    if (key != "low_strength")
      lora.high_strength = *strength;
    if (key != "high_strength")
      lora.low_strength = *strength;
  }
  if (!parsed->loras.emplace(name, std::move(lora)).second) {
    SetError(error, "--lora name '" + name + "' is registered twice");
    return false;
  }
  return true;
}

std::mutex& ActiveMutex() {
  static std::mutex* mutex = new std::mutex;
  return *mutex;
}

UserLoraOptions& Active() {
  static UserLoraOptions* options = new UserLoraOptions;
  return *options;
}

}  // namespace

std::string MapWanLoraKey(std::string_view key) {
  const auto mapped = Map(key);
  return mapped.has_value() ? mapped->module + "." + mapped->kind
                            : std::string();
}

bool ReadWanLoraCoverage(const std::filesystem::path& file,
                         WanLoraCoverage* coverage, std::string* error) {
  *coverage = {};
  std::vector<std::pair<std::string, HeaderTensor>> tensors;
  if (!ReadHeader(file, &tensors, error))
    return false;
  // Per module: its tensors by kind.
  std::map<std::string, std::map<std::string, const HeaderTensor*>> modules;
  std::set<std::string> unmatched;
  bool kohya = false, diffusers = false, peft = false, peft_default = false;
  bool alpha = false, diff = false;
  for (const auto& [key, tensor] : tensors) {
    const auto mapped = Map(key);
    if (!mapped.has_value()) {
      unmatched.insert(key);
      continue;
    }
    kohya = kohya || mapped->kohya;
    diffusers = diffusers || mapped->diffusers_name;
    peft = peft || mapped->peft;
    peft_default = peft_default || mapped->peft_default;
    alpha = alpha || mapped->kind == "alpha";
    diff = diff || mapped->kind == "diff" || mapped->kind == "diff_b";
    if (!modules[mapped->module].emplace(mapped->kind, &tensor).second) {
      SetError(error, "Wan LoRA " + file.string() + " names " +
                          mapped->module + "." + mapped->kind +
                          " twice (last as " + key + ")");
      return false;
    }
  }
  coverage->format = kohya            ? "kohya"
                     : peft_default   ? "peft-default"
                     : peft           ? "peft"
                                      : "lora-down-up";
  if (diffusers)
    coverage->format += "+diffusers-names";
  if (alpha)
    coverage->format += "+alpha";
  if (diff)
    coverage->format += "+diff";
  std::set<std::string> misshaped;
  for (const auto& [module, kinds] : modules) {
    const auto up = kinds.find("lora_up.weight");
    const auto down = kinds.find("lora_down.weight");
    if ((up == kinds.end()) != (down == kinds.end())) {
      SetError(error, "Wan LoRA " + file.string() + ": " + module +
                          " has only one of its two factors");
      return false;
    }
    if (kinds.contains("alpha") && up == kinds.end()) {
      unmatched.insert(module + ".alpha");
    }
    const auto target = FindTarget(module);
    if (up != kinds.end()) {
      const auto& u = up->second->shape;
      const auto& d = down->second->shape;
      if (!target.has_value() || target->kind == TargetKind::kVector) {
        unmatched.insert(module);
      } else if (u.size() != 2 || d.size() != 2 || u[1] != d[0] ||
                 u[0] != target->rows || d[1] != target->columns) {
        misshaped.insert(module);
      } else {
        ++coverage->merged;
      }
    }
    if (const auto it = kinds.find("diff"); it != kinds.end()) {
      if (!target.has_value() || target->kind == TargetKind::kFp8)
        unmatched.insert(module + ".diff");
      else if (it->second->elements != target->rows * target->columns)
        misshaped.insert(module + ".diff");
      else
        ++coverage->merged;
    }
    if (const auto it = kinds.find("diff_b"); it != kinds.end()) {
      if (!target.has_value() || !target->bias)
        unmatched.insert(module + ".diff_b");
      else if (it->second->elements != target->rows)
        misshaped.insert(module + ".diff_b");
      else
        ++coverage->merged;
    }
  }
  coverage->unmatched.assign(unmatched.begin(), unmatched.end());
  coverage->misshaped.assign(misshaped.begin(), misshaped.end());
  return true;
}

bool CheckWanLoraTargets(const std::filesystem::path& file,
                         std::string* warning, std::string* error,
                         std::size_t* merged) {
  if (warning != nullptr)
    warning->clear();
  WanLoraCoverage coverage;
  if (!ReadWanLoraCoverage(file, &coverage, error))
    return false;
  if (merged != nullptr)
    *merged = coverage.merged;
  const std::string name = file.string();
  if (!coverage.misshaped.empty()) {
    SetError(error, "Wan LoRA " + name + ": " +
                        std::to_string(coverage.misshaped.size()) +
                        " module(s) differ in shape from the Wan 2.2 I2V "
                        "A14B transformer: " +
                        FirstNames(coverage.misshaped));
    return false;
  }
  if (coverage.merged == 0) {
    SetError(error, "Wan LoRA " + name + ": none of its " +
                        std::to_string(coverage.unmatched.size()) +
                        " tensor(s) matches a Wan 2.2 I2V A14B transformer "
                        "weight, first " +
                        FirstNames(coverage.unmatched));
    return false;
  }
  if (!coverage.unmatched.empty() && warning != nullptr)
    *warning = "Wan LoRA " + name + " (" + coverage.format + "): " +
               std::to_string(coverage.unmatched.size()) + " of " +
               std::to_string(coverage.unmatched.size() + coverage.merged) +
               " module(s) match no Wan 2.2 I2V A14B transformer weight and "
               "are not applied: " +
               FirstNames(coverage.unmatched);
  return true;
}

bool ParseUserLoraOptions(
    const std::vector<std::pair<std::string, std::string>>& options,
    UserLoraOptions* parsed, std::string* error, bool check_files) {
  *parsed = {};
  for (const auto& [option, value] : options) {
    if (option != "lora") {
      SetError(error, "wan2.2-i2v-a14b does not take --" + option);
      return false;
    }
    std::string_view rest = value;
    bool any = false;
    while (true) {
      const std::size_t semicolon = rest.find(';');
      const std::string_view entry = rest.substr(0, semicolon);
      if (!entry.empty()) {
        if (!ParseEntry(entry, parsed, error))
          return false;
        any = true;
      }
      if (semicolon == std::string_view::npos)
        break;
      rest.remove_prefix(semicolon + 1);
    }
    if (!any) {
      SetError(error, "--lora needs a value");
      return false;
    }
  }
  if (!check_files)
    return true;
  for (auto& [name, lora] : parsed->loras) {
    std::string combined;
    for (const auto* file : {&lora.high, &lora.low}) {
      if (file->empty() || (file == &lora.low && lora.low == lora.high))
        continue;
      std::error_code ignored;
      if (!std::filesystem::is_regular_file(*file, ignored)) {
        SetError(error, "--lora '" + name +
                            "' file not found: " + file->string());
        return false;
      }
      std::string warning;
      std::string check_error;
      if (!CheckWanLoraTargets(*file, &warning, &check_error)) {
        SetError(error, "--lora '" + name + "': " + check_error);
        return false;
      }
      if (!warning.empty())
        combined += (combined.empty() ? "" : "; ") + warning;
    }
    lora.warning = std::move(combined);
  }
  return true;
}

void SetActiveUserLoras(UserLoraOptions options) {
  const std::lock_guard<std::mutex> lock(ActiveMutex());
  Active() = std::move(options);
}

UserLoraOptions ActiveUserLoras() {
  const std::lock_guard<std::mutex> lock(ActiveMutex());
  return Active();
}

bool ResolveUserLora(const UserLoraOptions& options,
                     std::string_view i2v_json, ResolvedUserLora* resolved,
                     std::string* error) {
  *resolved = {};
  json::Value i2v;
  try {
    i2v = i2v_json.empty() ? json::Value::object() : json::parse(i2v_json);
  } catch (const std::exception& exception) {
    SetError(error, std::string("gufo.i2v: ") + exception.what());
    return false;
  }
  const json::Value* name = i2v.find("user_lora");
  if (name == nullptr)
    return true;
  const auto found = options.loras.find(name->str());
  if (!name->is_string() || found == options.loras.end()) {
    SetError(error, "unknown LoRA '" + name->str() + "'");
    return false;
  }
  resolved->name = found->first;
  resolved->high = found->second.high;
  resolved->low = found->second.low;
  resolved->high_strength = static_cast<float>(i2v.member_double(
      "user_lora_high_strength", found->second.high_strength));
  resolved->low_strength = static_cast<float>(i2v.member_double(
      "user_lora_low_strength", found->second.low_strength));
  // An expert without a file keeps strength 1: its ExpertKey stays equal to
  // that of a job without the LoRA (no reload of a resident expert).
  if (resolved->high.empty())
    resolved->high_strength = 1.0F;
  if (resolved->low.empty())
    resolved->low_strength = 1.0F;
  return true;
}

}  // namespace gufo::models::wan22
