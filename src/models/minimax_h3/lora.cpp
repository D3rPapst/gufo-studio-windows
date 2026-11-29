#include "src/models/minimax_h3/lora.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <algorithm>
#include <initializer_list>
#include <limits>
#include <optional>
#include <unordered_set>
#include <utility>

#include "src/models/minimax_h3/json.hpp"

namespace gufo::minimax_h3 {
namespace {

constexpr std::uint8_t kBf16 = 1;
constexpr std::uint8_t kF16 = 2;
constexpr std::uint8_t kF32 = 3;
constexpr std::uint64_t kMaximumHeaderBytes = 64ULL << 20U;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::uint8_t ParseDtype(const std::string& dtype) {
  if (dtype == "BF16") {
    return kBf16;
  }
  if (dtype == "F16") {
    return kF16;
  }
  if (dtype == "F32") {
    return kF32;
  }
  return 0;
}

std::size_t DtypeBytes(std::uint8_t dtype) {
  return dtype == kF32 ? 4U : 2U;
}

float HalfToFloat(std::uint16_t half) {
  const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000U) << 16U;
  const std::uint32_t exponent = (half >> 10U) & 0x1FU;
  const std::uint32_t mantissa = half & 0x3FFU;
  if (exponent == 0) {
    const float value = std::ldexp(static_cast<float>(mantissa), -24);
    return sign != 0 ? -value : value;
  }
  if (exponent == 31) {
    return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13U));
  }
  return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) |
                              (mantissa << 13U));
}

void Widen(const std::vector<unsigned char>& bytes, std::uint8_t dtype,
           std::vector<float>* output) {
  const std::size_t count = bytes.size() / DtypeBytes(dtype);
  output->resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    if (dtype == kF32) {
      std::memcpy(&(*output)[index], bytes.data() + index * 4U, 4U);
    } else {
      std::uint16_t value = 0;
      std::memcpy(&value, bytes.data() + index * 2U, 2U);
      (*output)[index] =
          dtype == kBf16
              ? std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U)
              : HalfToFloat(value);
    }
  }
}

void RoundValuesToBf16(std::vector<float>* values) {
  for (float& value : *values) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7F800000U) != 0x7F800000U) {
      bits += 0x7FFFU + ((bits >> 16U) & 1U);
    }
    value = std::bit_cast<float>(bits & 0xFFFF0000U);
  }
}

bool ReadAt(const std::filesystem::path& path, std::uint64_t offset,
            std::size_t bytes, std::vector<unsigned char>* output) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return false;
  }
  input.seekg(static_cast<std::streamoff>(offset));
  output->resize(bytes);
  input.read(reinterpret_cast<char*>(output->data()),
             static_cast<std::streamsize>(bytes));
  return static_cast<std::size_t>(input.gcount()) == bytes;
}

struct RawTensor {
  std::uint8_t dtype{0};
  std::vector<std::uint64_t> shape;
  std::uint64_t begin{0};
  std::uint64_t end{0};
};

bool StripSuffix(std::string_view* name, std::string_view suffix) {
  if (name->ends_with(suffix)) {
    name->remove_suffix(suffix.size());
    return true;
  }
  return false;
}

// pi-H3 shapes (MiniMax H3: hidden 5376, 18 / 2 AdaLN chunks, rank 8).
constexpr std::uint64_t kPiHidden = 5376;
constexpr std::uint64_t kPiBlocks = 50;
constexpr std::uint64_t kPiRank = 8;
constexpr std::uint64_t kPiBlockModulation = 18 * kPiHidden;
constexpr std::uint64_t kPiFinalModulation = 2 * kPiHidden;
constexpr std::uint64_t kPiTableRows = 1025;

// Parses a safetensors header: tensor entries with payload-relative
// offsets, and the absolute payload offset.
bool ReadSafetensorsHeader(const std::filesystem::path& path,
                           std::vector<std::pair<std::string, RawTensor>>* out,
                           std::uint64_t* payload_offset, std::string* error) {
  std::vector<unsigned char> length_bytes;
  if (!ReadAt(path, 0, 8, &length_bytes)) {
    SetError(error, "cannot read MiniMax H3 LoRA " + path.string());
    return false;
  }
  std::uint64_t header_bytes = 0;
  for (int index = 7; index >= 0; --index) {
    header_bytes =
        (header_bytes << 8U) | length_bytes[static_cast<std::size_t>(index)];
  }
  std::vector<unsigned char> header;
  if (header_bytes == 0 || header_bytes > kMaximumHeaderBytes ||
      !ReadAt(path, 8, static_cast<std::size_t>(header_bytes), &header)) {
    SetError(error, "MiniMax H3 LoRA has an invalid safetensors header: " +
                        path.string());
    return false;
  }
  *payload_offset = 8U + header_bytes;
  try {
    const json::Value root = json::Parse(std::string_view(
        reinterpret_cast<const char*>(header.data()), header.size()));
    for (const auto& [key, value] : root.AsObject()) {
      if (key == "__metadata__") {
        continue;
      }
      const json::Value* dtype = value.Find("dtype");
      const json::Value* shape = value.Find("shape");
      const json::Value* data_offsets = value.Find("data_offsets");
      if (dtype == nullptr || shape == nullptr || data_offsets == nullptr) {
        throw json::Error("incomplete tensor entry " + key);
      }
      RawTensor tensor;
      tensor.dtype = ParseDtype(dtype->AsString());
      for (const json::Value& dimension : shape->AsArray()) {
        tensor.shape.push_back(dimension.AsUint64());
      }
      const auto& offsets = data_offsets->AsArray();
      if (offsets.size() != 2 || tensor.dtype == 0) {
        throw json::Error("unsupported tensor " + key);
      }
      tensor.begin = offsets[0].AsUint64();
      tensor.end = offsets[1].AsUint64();
      std::uint64_t elements = 1;
      for (const std::uint64_t dimension : tensor.shape) {
        elements *= dimension;
      }
      if (tensor.end < tensor.begin ||
          tensor.end - tensor.begin != elements * DtypeBytes(tensor.dtype)) {
        throw json::Error("tensor size differs from its shape: " + key);
      }
      out->emplace_back(key, std::move(tensor));
    }
  } catch (const std::exception& exception) {
    SetError(error,
             "MiniMax H3 LoRA header failed: " + std::string(exception.what()));
    return false;
  }
  return true;
}

std::string_view StripModelPrefix(std::string_view module) {
  for (const std::string_view prefix :
       {"model.diffusion_model.", "diffusion_model.", "transformer."}) {
    if (module.starts_with(prefix)) {
      module.remove_prefix(prefix.size());
      break;
    }
  }
  return module;
}

// `transformer_blocks.N.rest` -> (N, rest), or nullopt.
std::optional<std::pair<std::uint64_t, std::string_view>> DiffusersBlock(
    std::string_view name) {
  constexpr std::string_view prefix = "transformer_blocks.";
  if (!name.starts_with(prefix)) {
    return std::nullopt;
  }
  name.remove_prefix(prefix.size());
  const std::size_t dot = name.find('.');
  if (dot == 0 || dot == std::string_view::npos || dot > 3) {
    return std::nullopt;
  }
  std::uint64_t block = 0;
  for (const char digit : name.substr(0, dot)) {
    if (digit < '0' || digit > '9') {
      return std::nullopt;
    }
    block = block * 10U + static_cast<std::uint64_t>(digit - '0');
  }
  if (block >= kPiBlocks) {
    return std::nullopt;
  }
  return std::pair{block, name.substr(dot + 1)};
}

bool HasShape(const AdapterTensor& tensor,
              std::initializer_list<std::uint64_t> shape) {
  return std::equal(tensor.shape.begin(), tensor.shape.end(), shape.begin(),
                    shape.end());
}

std::filesystem::path ResolvePiFlowBase(const std::filesystem::path& adapter,
                                        const std::filesystem::path& given) {
  if (!given.empty()) {
    return given;
  }
  constexpr const char* kName = "pi-h3-base.safetensors";
  std::error_code ignored;
  const std::filesystem::path beside = adapter.parent_path() / kName;
  if (std::filesystem::is_regular_file(beside, ignored)) {
    return beside;
  }
  return adapter.parent_path().parent_path() / kName;
}

bool IsPiFlowEntry(const std::pair<std::string, RawTensor>& entry) {
  return StripModelPrefix(entry.first) == "norm_out.linear.weight";
}

}  // namespace

std::string MapDiffusersLoraModule(std::string_view module,
                                   bool* swap_up_halves) {
  *swap_up_halves = false;
  const auto block = DiffusersBlock(module);
  if (!block.has_value()) {
    return std::string(module);
  }
  const std::string prefix = "blocks." + std::to_string(block->first) + ".";
  if (block->second == "attn.to_out.0") {
    return prefix + "attn.out_proj";
  }
  if (block->second == "ff.net.0.proj") {
    *swap_up_halves = true;
    return prefix + "mlp.fc1";
  }
  if (block->second == "ff.net.2") {
    return prefix + "mlp.fc2";
  }
  return std::string(module);
}

std::string MapPiFlowFullTensor(std::string_view name) {
  if (const auto block = DiffusersBlock(name);
      block.has_value() && block->second == "adaln_proj.linear.weight") {
    return "blocks." + std::to_string(block->first) +
           ".adaln_proj.rank8.weight";
  }
  if (name == "norm_out.linear.weight") {
    return "final_layer.adaln_proj.rank8.weight";
  }
  if (name == "norm_out.linear.bias") {
    return "final_layer.adaln_proj.rank8.bias";
  }
  if (name == "norm_out.norm.weight") {
    return "final_layer.norm.weight";
  }
  if (name == "proj_out.weight") {
    return "final_layer.video_out.weight";
  }
  if (name == "proj_out.bias") {
    return "final_layer.video_out.bias";
  }
  if (name == "audio_proj_out.weight") {
    return "final_layer.audio_out.weight";
  }
  if (name == "audio_proj_out.bias") {
    return "final_layer.audio_out.bias";
  }
  return {};
}

void SwapRowHalves(std::vector<float>* values, std::uint64_t rows,
                   std::uint64_t columns) {
  const auto half = static_cast<std::ptrdiff_t>(rows / 2U * columns);
  std::swap_ranges(values->begin(), values->begin() + half,
                   values->begin() + half);
}

bool LoraAdapter::IsPiFlowFile(const std::filesystem::path& path) {
  std::vector<std::pair<std::string, RawTensor>> entries;
  std::uint64_t payload = 0;
  return ReadSafetensorsHeader(path, &entries, &payload, nullptr) &&
         std::ranges::any_of(entries, IsPiFlowEntry);
}

std::shared_ptr<const LoraAdapter> LoraAdapter::Open(
    const std::filesystem::path& path, float strength, std::string* error,
    const LoraOpenOptions& options) {
  if (!std::isfinite(strength)) {
    SetError(error, "MiniMax H3 LoRA strength must be finite");
    return nullptr;
  }
  auto adapter = std::make_shared<LoraAdapter>();
  std::vector<std::pair<std::string, RawTensor>> entries;
  if (!ReadSafetensorsHeader(path, &entries, &adapter->payload_offset_,
                             error)) {
    return nullptr;
  }
  adapter->path_ = path;
  adapter->strength_ = strength;
  adapter->pi_flow_ = std::ranges::any_of(entries, IsPiFlowEntry);
  std::unordered_map<std::string, RawTensor> downs;
  std::unordered_map<std::string, RawTensor> ups;
  std::unordered_map<std::string, RawTensor> alphas;
  std::unordered_set<std::string> swapped;
  for (auto& [key, tensor] : entries) {
    const std::string_view name = StripModelPrefix(key);
    if (adapter->pi_flow_) {
      std::string full = MapPiFlowFullTensor(name);
      if (!full.empty()) {
        AdapterTensor entry;
        entry.dtype = tensor.dtype;
        entry.shape = tensor.shape;
        entry.offset = adapter->payload_offset_ + tensor.begin;
        entry.bytes = tensor.end - tensor.begin;
        adapter->full_.emplace(std::move(full), std::move(entry));
        continue;
      }
    }
    std::string_view module = name;
    std::unordered_map<std::string, RawTensor>* target = nullptr;
    if (StripSuffix(&module, ".lora_A.weight") ||
        StripSuffix(&module, ".lora_down.weight")) {
      target = &downs;
    } else if (StripSuffix(&module, ".lora_B.weight") ||
               StripSuffix(&module, ".lora_up.weight")) {
      target = &ups;
    } else if (StripSuffix(&module, ".alpha")) {
      target = &alphas;
    } else {
      SetError(error,
               "MiniMax H3 LoRA header failed: unsupported LoRA tensor " + key +
                   (adapter->pi_flow_
                        ? " (pi-H3: only the VAE adapters without DWD are "
                          "supported)"
                        : " (only lora_A/lora_B/alpha factors are applied)"));
      return nullptr;
    }
    std::string mapped(module);
    if (adapter->pi_flow_) {
      bool swap = false;
      mapped = MapDiffusersLoraModule(module, &swap);
      if (swap) {
        swapped.insert(mapped);
      }
    }
    target->emplace(std::move(mapped), std::move(tensor));
  }
  for (auto& [module, down] : downs) {
    const auto up = ups.find(module);
    if (up == ups.end() || down.shape.size() != 2 ||
        up->second.shape.size() != 2 || down.shape[0] != up->second.shape[1] ||
        down.shape[0] == 0 ||
        (swapped.contains(module) && up->second.shape[0] % 2U != 0)) {
      SetError(error, "MiniMax H3 LoRA factor pair is malformed: " + module);
      return nullptr;
    }
    LoraFactor factor;
    factor.rank = down.shape[0];
    factor.input = down.shape[1];
    factor.output = up->second.shape[0];
    factor.down_offset = adapter->payload_offset_ + down.begin;
    factor.up_offset = adapter->payload_offset_ + up->second.begin;
    factor.down_dtype = down.dtype;
    factor.up_dtype = up->second.dtype;
    factor.swap_up_halves = swapped.contains(module);
    factor.round_bf16 = adapter->pi_flow_;
    float alpha = static_cast<float>(factor.rank);
    if (const auto found = alphas.find(module); found != alphas.end()) {
      std::vector<unsigned char> bytes;
      std::vector<float> value;
      if (found->second.end - found->second.begin !=
              DtypeBytes(found->second.dtype) ||
          !ReadAt(path, adapter->payload_offset_ + found->second.begin,
                  DtypeBytes(found->second.dtype), &bytes)) {
        SetError(error, "MiniMax H3 LoRA alpha is malformed: " + module);
        return nullptr;
      }
      Widen(bytes, found->second.dtype, &value);
      alpha = value.front();
    }
    factor.scale = strength * alpha / static_cast<float>(factor.rank);
    adapter->factors_.emplace(module, factor);
  }
  if (adapter->factors_.empty() || adapter->factors_.size() != ups.size()) {
    SetError(error, "MiniMax H3 LoRA has no complete lora_A/lora_B pairs: " +
                        path.string());
    return nullptr;
  }
  if (!adapter->pi_flow_) {
    return adapter;
  }

  // pi-H3: strength 1 (the adapter replaces AdaLN and heads outright), every
  // replacement present with its shape, and the base table and biases.
  if (strength != 1.0F) {
    SetError(error, "pi-H3 adapters only run at strength 1");
    return nullptr;
  }
  const auto require = [&](const std::string& name,
                           std::initializer_list<std::uint64_t> shape) {
    const auto found = adapter->full_.find(name);
    if (found == adapter->full_.end() || !HasShape(found->second, shape)) {
      SetError(error, "pi-H3 tensor missing or misshaped: " + name);
      return false;
    }
    return true;
  };
  for (std::uint64_t block = 0; block < kPiBlocks; ++block) {
    if (!require("blocks." + std::to_string(block) + ".adaln_proj.rank8.weight",
                 {kPiBlockModulation, kPiRank})) {
      return nullptr;
    }
  }
  if (!require("final_layer.adaln_proj.rank8.weight",
               {kPiFinalModulation, kPiRank}) ||
      !require("final_layer.adaln_proj.rank8.bias", {kPiFinalModulation}) ||
      !require("final_layer.norm.weight", {kPiHidden}) ||
      !require("final_layer.video_out.weight", {96, kPiHidden}) ||
      !require("final_layer.video_out.bias", {96}) ||
      !require("final_layer.audio_out.weight", {32, kPiHidden}) ||
      !require("final_layer.audio_out.bias", {32})) {
    return nullptr;
  }
  adapter->base_path_ = ResolvePiFlowBase(path, options.base_path);
  std::vector<std::pair<std::string, RawTensor>> base_entries;
  std::uint64_t base_payload = 0;
  std::string base_error;
  if (!ReadSafetensorsHeader(adapter->base_path_, &base_entries, &base_payload,
                             &base_error)) {
    SetError(error,
             "pi-H3 needs pi-h3-base.safetensors (time table and folded "
             "AdaLN biases): " +
                 base_error);
    return nullptr;
  }
  for (auto& [key, tensor] : base_entries) {
    std::string name;
    if (key == "time_embedder.table") {
      name = key;
    } else if (const auto block = DiffusersBlock(key);
               block.has_value() &&
               block->second == "adaln_proj.folded_bias") {
      name = "blocks." + std::to_string(block->first) +
             ".adaln_proj.folded_bias";
    } else {
      continue;
    }
    AdapterTensor entry;
    entry.dtype = tensor.dtype;
    entry.shape = tensor.shape;
    entry.offset = base_payload + tensor.begin;
    entry.bytes = tensor.end - tensor.begin;
    entry.base_file = true;
    adapter->full_.emplace(std::move(name), std::move(entry));
  }
  if (!require("time_embedder.table", {kPiTableRows, kPiRank})) {
    return nullptr;
  }
  for (std::uint64_t block = 0; block < kPiBlocks; ++block) {
    if (!require("blocks." + std::to_string(block) + ".adaln_proj.folded_bias",
                 {kPiBlockModulation})) {
      return nullptr;
    }
  }
  const int adapter_steps =
      options.adapter_steps == 0 ? 4 : options.adapter_steps;
  adapter->max_raw_t_ = options.max_raw_t > 0.0F
                            ? options.max_raw_t
                            : (adapter_steps == 2 ? 0.93F : 0.96F);
  return adapter;
}

const AdapterTensor* LoraAdapter::FindTensor(
    std::string_view name) const noexcept {
  const auto found = full_.find(std::string(name));
  return found == full_.end() ? nullptr : &found->second;
}

bool LoraAdapter::ReadTensor(std::string_view name, std::uint64_t elements,
                             std::vector<float>* values,
                             std::string* error) const {
  const AdapterTensor* tensor = FindTensor(name);
  if (tensor == nullptr ||
      tensor->bytes != elements * DtypeBytes(tensor->dtype)) {
    SetError(error, "pi-H3 tensor missing or misshaped: " + std::string(name));
    return false;
  }
  std::vector<unsigned char> bytes;
  if (!ReadAt(tensor->base_file ? base_path_ : path_, tensor->offset,
              static_cast<std::size_t>(tensor->bytes), &bytes)) {
    SetError(error, "short read in pi-H3 tensor " + std::string(name));
    return false;
  }
  Widen(bytes, tensor->dtype, values);
  RoundValuesToBf16(values);
  return true;
}

const LoraFactor* LoraAdapter::Find(std::string_view module) const noexcept {
  const auto found = factors_.find(std::string(module));
  return found == factors_.end() ? nullptr : &found->second;
}

bool LoraAdapter::Read(const LoraFactor& factor, std::vector<float>* down,
                       std::vector<float>* up, std::string* error) const {
  std::vector<unsigned char> bytes;
  const std::size_t down_bytes =
      factor.rank * factor.input * DtypeBytes(factor.down_dtype);
  const std::size_t up_bytes =
      factor.output * factor.rank * DtypeBytes(factor.up_dtype);
  if (!ReadAt(path_, factor.down_offset, down_bytes, &bytes)) {
    SetError(error, "short read in MiniMax H3 LoRA " + path_.string());
    return false;
  }
  Widen(bytes, factor.down_dtype, down);
  if (!ReadAt(path_, factor.up_offset, up_bytes, &bytes)) {
    SetError(error, "short read in MiniMax H3 LoRA " + path_.string());
    return false;
  }
  Widen(bytes, factor.up_dtype, up);
  if (factor.swap_up_halves) {
    SwapRowHalves(up, factor.output, factor.rank);
  }
  if (factor.round_bf16) {
    RoundValuesToBf16(down);
    RoundValuesToBf16(up);
  }
  return true;
}

std::uint16_t RoundToBf16(float value) noexcept {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7F800000U) != 0x7F800000U) {
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
  }
  return static_cast<std::uint16_t>(bits >> 16U);
}

namespace {
float Bf16Value(float value) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(RoundToBf16(value))
                              << 16U);
}
}  // namespace

void PiFlowTimeCoordinates(std::span<const float> table,
                           std::span<const float> times,
                           std::vector<float>* coordinates) {
  const std::size_t last = table.size() / kPiRank - 1U;
  coordinates->assign(times.size() * kPiRank, 0.0F);
  for (std::size_t row = 0; row < times.size(); ++row) {
    const float position =
        std::clamp(times[row], 0.0F, 1.0F) * static_cast<float>(last);
    const std::size_t lower =
        std::min(static_cast<std::size_t>(position), last - 1U);
    const float weight = position - static_cast<float>(lower);
    for (std::size_t rank = 0; rank < kPiRank; ++rank) {
      const float first = Bf16Value(table[lower * kPiRank + rank]);
      const float second = Bf16Value(table[(lower + 1U) * kPiRank + rank]);
      (*coordinates)[row * kPiRank + rank] =
          Bf16Value(std::fma(weight, second - first, first));
    }
  }
}

void PiFlowModulationRows(std::span<const float> weight,
                          std::span<const float> bias,
                          std::span<const float> coordinates, std::size_t width,
                          std::vector<std::uint16_t>* output) {
  const std::size_t rows = coordinates.size() / kPiRank;
  output->resize(rows * width);
  std::vector<float> rounded_weight(width * kPiRank);
  for (std::size_t index = 0; index < rounded_weight.size(); ++index) {
    rounded_weight[index] = Bf16Value(weight[index]);
  }
  for (std::size_t row = 0; row < rows; ++row) {
    const float* coordinate = coordinates.data() + row * kPiRank;
    std::uint16_t* destination = output->data() + row * width;
    for (std::size_t column = 0; column < width; ++column) {
      float sum = Bf16Value(bias[column]);
      const float* w = rounded_weight.data() + column * kPiRank;
      for (std::size_t rank = 0; rank < kPiRank; ++rank) {
        sum = std::fma(w[rank], coordinate[rank], sum);
      }
      destination[column] = RoundToBf16(sum);
    }
  }
}

bool PiFlowModulation(const LoraAdapter& adapter, std::size_t slot,
                      std::span<const float> times,
                      std::vector<std::uint16_t>* output, std::string* error) {
  if (!adapter.pi_flow() || slot > kPiBlocks) {
    SetError(error, "invalid pi-H3 modulation request");
    return false;
  }
  const bool final_layer = slot == kPiBlocks;
  const std::uint64_t width =
      final_layer ? kPiFinalModulation : kPiBlockModulation;
  const std::string prefix =
      final_layer ? std::string("final_layer.adaln_proj")
                  : "blocks." + std::to_string(slot) + ".adaln_proj";
  std::vector<float> table;
  std::vector<float> weight;
  std::vector<float> bias;
  if (!adapter.ReadTensor("time_embedder.table", kPiTableRows * kPiRank,
                          &table, error) ||
      !adapter.ReadTensor(prefix + ".rank8.weight", width * kPiRank, &weight,
                          error) ||
      !adapter.ReadTensor(final_layer ? prefix + ".rank8.bias"
                                      : prefix + ".folded_bias",
                          width, &bias, error)) {
    return false;
  }
  std::vector<float> coordinates;
  PiFlowTimeCoordinates(table, times, &coordinates);
  PiFlowModulationRows(weight, bias, coordinates,
                       static_cast<std::size_t>(width), output);
  return true;
}

bool MergeLoraModule(const LoraAdapter* adapter, std::string_view module,
                     void* weight, std::uint64_t output, std::uint64_t input,
                     void* stream, std::string* error) {
  if (adapter == nullptr) {
    return true;
  }
  const LoraFactor* factor = adapter->Find(module);
  if (factor == nullptr) {
    return true;
  }
  if (factor->output != output || factor->input != input) {
    SetError(error, "MiniMax H3 LoRA shape differs for " + std::string(module));
    return false;
  }
  std::vector<float> down;
  std::vector<float> up;
  return adapter->Read(*factor, &down, &up, error) &&
         HipMergeLoraBf16(weight, *factor, down, up, stream, error);
}

#if !defined(ENGINE_ENABLE_HIP)
bool HipMergeLoraBf16(void*, const LoraFactor&, const std::vector<float>&,
                      const std::vector<float>&, void*, std::string* error) {
  SetError(error, "MiniMax H3 LoRA merging requires ENGINE_ENABLE_HIP");
  return false;
}
#endif

}  // namespace gufo::minimax_h3
