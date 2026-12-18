#include "src/models/minimax_h3/image_lora.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <system_error>

#include <gufo/ext/json.hpp>

namespace gufo::minimax_h3 {
namespace cj = ::gufo::json;
namespace {

// "a;b" -> {"a", "b"}; empty items are skipped.
std::vector<std::string_view> SplitList(std::string_view text) {
  std::vector<std::string_view> items;
  while (!text.empty()) {
    const std::size_t end = text.find(';');
    const std::string_view item = text.substr(0, end);
    if (!item.empty()) {
      items.push_back(item);
    }
    if (end == std::string_view::npos) {
      break;
    }
    text.remove_prefix(end + 1);
  }
  return items;
}

bool ValidName(std::string_view name) {
  return !name.empty() && name.size() <= 64 &&
         name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrs"
                                "tuvwxyz0123456789._-") ==
             std::string_view::npos;
}

void CheckScale(double scale) {
  if (!std::isfinite(scale) || std::abs(scale) > kImageMaximumLoraScale) {
    throw std::invalid_argument(
        "LoRA scale must be finite and at most 10 in magnitude");
  }
}

void CheckSelection(const std::vector<ImageLora>& loras) {
  if (loras.size() > kImageMaximumLoras) {
    throw std::invalid_argument("image requests apply at most 16 LoRAs");
  }
  for (std::size_t index = 0; index < loras.size(); ++index) {
    for (std::size_t other = 0; other < index; ++other) {
      if (loras[other].name == loras[index].name) {
        throw std::invalid_argument("duplicate LoRA " + loras[index].name);
      }
    }
    CheckScale(loras[index].scale);
  }
}

// Shortest decimal text of a float, read back as double (0.8 stays 0.8).
double ShortestDouble(float value) {
  char text[32];
  const auto end = std::to_chars(text, text + sizeof(text), value).ptr;
  double result = value;
  std::from_chars(text, end, result);
  return result;
}

}  // namespace

ImageLoraOptions ParseImageLoraOptions(std::string_view loras,
                                       std::string_view defaults) {
  ImageLoraOptions out;
  for (const std::string_view item : SplitList(loras)) {
    const std::size_t separator = item.find('=');
    if (separator == std::string_view::npos || separator == 0 ||
        separator + 1 == item.size()) {
      throw std::invalid_argument("--lora expects NAME=PATH[;NAME=PATH...]");
    }
    const std::string name(item.substr(0, separator));
    if (!ValidName(name)) {
      throw std::invalid_argument("LoRA name '" + name +
                                  "' must be 1-64 of [A-Za-z0-9._-]");
    }
    if (std::ranges::any_of(out.loras, [&](const auto& entry) {
          return entry.first == name;
        })) {
      throw std::invalid_argument("duplicate --lora name '" + name + "'");
    }
    out.loras.emplace_back(name,
                           std::filesystem::path(std::string(
                               item.substr(separator + 1))));
  }
  for (const std::string_view item : SplitList(defaults)) {
    const std::size_t separator = item.rfind(':');
    if (separator == std::string_view::npos || separator == 0) {
      throw std::invalid_argument(
          "--lora-default expects NAME:SCALE[;NAME:SCALE...]");
    }
    const std::string_view text = item.substr(separator + 1);
    float scale = 0.0F;
    const auto [end, code] =
        std::from_chars(text.data(), text.data() + text.size(), scale);
    if (text.empty() || code != std::errc{} ||
        end != text.data() + text.size()) {
      throw std::invalid_argument(
          "--lora-default expects NAME:SCALE[;NAME:SCALE...]");
    }
    const std::string name(item.substr(0, separator));
    if (!std::ranges::any_of(out.loras, [&](const auto& entry) {
          return entry.first == name;
        })) {
      throw std::invalid_argument("--lora-default names unknown adapter '" +
                                  name + "'");
    }
    out.defaults.push_back({name, scale});
  }
  CheckSelection(out.defaults);
  return out;
}

ImageLoraInfo InspectImageLora(std::string_view name,
                               const std::filesystem::path& path) {
  const std::string label =
      "--lora '" + std::string(name) + "' (" + path.string() + "): ";
  std::error_code ignored;
  if (!std::filesystem::is_regular_file(path, ignored)) {
    throw std::invalid_argument(label + "file not found");
  }
  if (LoraAdapter::IsPiFlowFile(path)) {
    throw std::invalid_argument(
        label + "pi-H3 adapters only run on the MiniMax H3 video model");
  }
  std::string error;
  const auto adapter = LoraAdapter::Open(path, 1.0F, &error);
  ImageLoraInfo info;
  if (adapter == nullptr ||
      !CheckLoraTargets(*adapter, &info.warning, &error)) {
    throw std::invalid_argument(label + error);
  }
  const LoraCoverage coverage = CheckLoraCoverage(*adapter);
  info.format = adapter->format();
  info.targets = coverage.merged;
  info.unmatched = coverage.unmatched.size();
  for (const std::string& module : adapter->ModuleNames()) {
    const LoraFactor* factor = adapter->Find(module);
    if (factor == nullptr || !FindLoraTarget(module).has_value()) {
      continue;
    }
    info.min_rank = info.min_rank == 0 ? factor->rank
                                       : std::min(info.min_rank, factor->rank);
    info.max_rank = std::max(info.max_rank, factor->rank);
  }
  return info;
}

std::vector<ImageLora> RequestImageLoras(
    std::string_view extension_json, const std::vector<std::string>& known,
    const std::vector<ImageLora>& defaults) {
  if (extension_json.empty()) {
    return defaults;
  }
  const cj::Value root = cj::parse(extension_json);
  const cj::Value* value = root.is_object() ? root.find("loras") : nullptr;
  if (value == nullptr) {
    return defaults;
  }
  if (!value->is_array()) {
    throw std::invalid_argument("loras must be an array");
  }
  std::vector<ImageLora> loras;
  for (const cj::Value& entry : value->items()) {
    if (!entry.is_object()) {
      throw std::invalid_argument("loras entries must be objects");
    }
    for (const auto& [key, member] : entry.members()) {
      (void)member;
      if (key != "name" && key != "scale") {
        throw std::invalid_argument("unsupported LoRA parameter: " + key);
      }
    }
    const cj::Value* name = entry.find("name");
    if (name == nullptr || !name->is_string()) {
      throw std::invalid_argument("LoRA name must be a string");
    }
    if (std::ranges::find(known, name->str()) == known.end()) {
      throw std::invalid_argument(
          "unknown LoRA adapter: " + name->str() +
          (known.empty() ? " (the server registers none; --lora NAME=PATH)"
                         : ""));
    }
    ImageLora& lora = loras.emplace_back(ImageLora{name->str()});
    if (const cj::Value* scale = entry.find("scale")) {
      if (!scale->is_number()) {
        throw std::invalid_argument("LoRA scale must be a number");
      }
      // Converting an out-of-range double to float is undefined.
      const double number = scale->as_double();
      CheckScale(number);
      lora.scale = static_cast<float>(number);
    }
  }
  CheckSelection(loras);
  return loras;
}

std::shared_ptr<const LoraAdapter> OpenImageLoras(
    const std::vector<std::pair<std::filesystem::path, float>>& selected,
    std::string* error) {
  std::vector<std::shared_ptr<const LoraAdapter>> adapters;
  for (const auto& [path, scale] : selected) {
    if (scale == 0.0F) {
      continue;
    }
    auto adapter = LoraAdapter::Open(path, scale, error);
    if (adapter == nullptr) {
      return nullptr;
    }
    adapters.push_back(std::move(adapter));
  }
  if (adapters.empty()) {
    if (error != nullptr) {
      error->clear();
    }
    return nullptr;
  }
  return LoraAdapter::Stack(std::move(adapters), error);
}

std::string ImageLorasJson(
    const std::vector<std::pair<std::string, std::filesystem::path>>& files,
    const std::vector<ImageLoraInfo>& infos,
    const std::vector<ImageLora>& defaults,
    const std::vector<ImageLora>& active) {
  const auto scale = [](const std::vector<ImageLora>& loras,
                        const std::string& name) -> cj::Value {
    for (const ImageLora& lora : loras) {
      if (lora.name == name) {
        return ShortestDouble(lora.scale);
      }
    }
    return nullptr;
  };
  cj::Value body = cj::Value::array();
  for (std::size_t index = 0; index < files.size(); ++index) {
    const auto& [name, path] = files[index];
    const ImageLoraInfo info =
        index < infos.size() ? infos[index] : ImageLoraInfo{};
    const std::string file = path.filename().string();
    const bool shared =
        std::ranges::count_if(files, [&](const auto& entry) {
          return entry.second.filename().string() == file;
        }) > 1;
    cj::Value metadata = cj::Value::object();
    metadata["format"] = info.format;
    metadata["targets"] = static_cast<double>(info.targets);
    metadata["rank"] =
        std::to_string(info.min_rank) + '-' + std::to_string(info.max_rank);
    cj::Value item = cj::Value::object();
    item["name"] = name;
    item["alias"] = name;
    item["path"] = shared ? name + "/" + file : file;
    item["display_path"] = shared ? path.string() : file;
    item["metadata"] = std::move(metadata);
    item["default_scale"] = scale(defaults, name);
    item["active_scale"] = scale(active, name);
    body.push_back(std::move(item));
  }
  return body.dump();
}

std::string ImageLoraList(const std::vector<ImageLora>& loras) {
  std::ostringstream list;
  bool any = false;
  for (const ImageLora& lora : loras) {
    if (lora.scale != 0.0F) {
      list << (any ? "," : "") << lora.name << ':' << lora.scale;
      any = true;
    }
  }
  return any ? list.str() : "none";
}

}  // namespace gufo::minimax_h3
