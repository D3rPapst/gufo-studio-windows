#include "src/families/qwen/qwen4exp_engine/output_lora.hpp"

#include <charconv>
#include <cmath>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace gufo::models::qwen4exp {
namespace {

bool Fail(std::string* error, std::string message) {
  if (error != nullptr)
    *error = "output LoRA: " + std::move(message);
  return false;
}

std::string Dims(const core::GgufTensorInfo& t) {
  std::string out = "[";
  for (std::size_t i = 0; i < t.dimensions.size(); ++i) {
    if (i != 0)
      out += ", ";
    out += std::to_string(t.dimensions[i]);
  }
  return out + "]";
}

bool CopyF16(const core::GgufTensorInfo& t, std::size_t count,
             std::vector<std::uint16_t>* out, std::string* error) {
  if (t.data == nullptr || t.size_bytes < count * sizeof(std::uint16_t))
    return Fail(error, std::string(t.name) + " is truncated");
  out->resize(count);
  std::memcpy(out->data(), t.data, count * sizeof(std::uint16_t));
  return true;
}

}  // namespace

std::string OutputLora::Identity() const {
  char buffer[64];
  const auto [end, ec] = std::to_chars(buffer, buffer + sizeof(buffer), scale);
  const std::string text =
      ec == std::errc{} ? std::string(buffer, end) : std::to_string(scale);
  return "output:" + (fingerprint.empty() ? std::string("memory") : fingerprint) +
         ":rank=" + std::to_string(rank) + ":scale=" + text;
}

bool ParseOutputLora(const core::GgufReader& reader, std::uint32_t hidden,
                     std::uint32_t vocab, float user_scale, OutputLora* out,
                     std::string* error) {
  if (out == nullptr)
    return Fail(error, "no output");
  if (!std::isfinite(user_scale))
    return Fail(error, "scale must be finite");
  if (const auto type = reader.GetMetadataString("general.type");
      type.has_value() && *type != "adapter")
    return Fail(error, "general.type is '" + std::string(*type) +
                           "', expected 'adapter'");
  if (const auto type = reader.GetMetadataString("adapter.type");
      type.has_value() && *type != "lora")
    return Fail(error, "adapter.type is '" + std::string(*type) +
                           "', expected 'lora'");
  if (const auto arch = reader.GetMetadataString("general.architecture");
      arch.has_value() && *arch != kOutputLoraArchitecture)
    return Fail(error, "adapter is for architecture '" + std::string(*arch) +
                           "', expected '" +
                           std::string(kOutputLoraArchitecture) + "'");
  const core::GgufTensorInfo* a = nullptr;
  const core::GgufTensorInfo* b = nullptr;
  for (const auto& tensor : reader.GetTensors()) {
    if (tensor.name == kOutputLoraA) {
      a = &tensor;
    } else if (tensor.name == kOutputLoraB) {
      b = &tensor;
    } else {
      return Fail(error, "tensor " + std::string(tensor.name) +
                             " is not an output-head factor (only " +
                             std::string(kOutputLoraA) + " and " +
                             std::string(kOutputLoraB) + " are supported)");
    }
  }
  if (a == nullptr || b == nullptr)
    return Fail(error, "the adapter needs both " + std::string(kOutputLoraA) +
                           " and " + std::string(kOutputLoraB));
  for (const auto* t : {a, b}) {
    if (t->type != core::GgmlType::kF16)
      return Fail(error, std::string(t->name) + " is " +
                             std::string(core::ToString(t->type)) +
                             ", expected F16");
    if (t->dimensions.size() != 2)
      return Fail(error, std::string(t->name) + " has shape " + Dims(*t) +
                             ", expected two dimensions");
  }
  const std::uint64_t rank = a->dimensions[1];
  if (a->dimensions[0] != hidden || rank == 0 || rank > kMaxOutputLoraRank)
    return Fail(error, std::string(kOutputLoraA) + " has shape " + Dims(*a) +
                           ", expected [" + std::to_string(hidden) +
                           ", r] with 1 <= r <= " +
                           std::to_string(kMaxOutputLoraRank));
  if (b->dimensions[0] != rank || b->dimensions[1] != vocab)
    return Fail(error, std::string(kOutputLoraB) + " has shape " + Dims(*b) +
                           ", expected [" + std::to_string(rank) + ", " +
                           std::to_string(vocab) + "]");
  float alpha = static_cast<float>(rank);
  if (reader.FindMetadata("adapter.lora.alpha") != nullptr) {
    const auto value = reader.GetMetadataFloat32("adapter.lora.alpha");
    if (!value.has_value() || !std::isfinite(*value) || *value <= 0.0F)
      return Fail(error, "adapter.lora.alpha must be a positive float32");
    alpha = *value;
  }
  OutputLora lora;
  lora.hidden = hidden;
  lora.rank = static_cast<std::uint32_t>(rank);
  lora.vocab = vocab;
  lora.alpha = alpha;
  lora.user_scale = user_scale;
  lora.scale = user_scale * alpha / static_cast<float>(rank);
  if (!CopyF16(*a, std::size_t{hidden} * rank, &lora.a, error) ||
      !CopyF16(*b, std::size_t{vocab} * rank, &lora.b, error))
    return false;
  *out = std::move(lora);
  return true;
}

bool LoadOutputLora(const std::filesystem::path& path, std::uint32_t hidden,
                    std::uint32_t vocab, float user_scale, OutputLora* out,
                    std::string* error) {
  std::string open_error;
  const auto reader = core::GgufReader::OpenFile(path, &open_error);
  if (!reader)
    return Fail(error, "cannot open " + path.string() + ": " + open_error);
  if (!ParseOutputLora(*reader, hidden, vocab, user_scale, out, error))
    return false;
  try {
    out->fingerprint = crypto::Sha256FileHex(path);
  } catch (const std::exception& e) {
    return Fail(error, "cannot hash " + path.string() + ": " + e.what());
  }
  return true;
}

bool OutputLoraFromOptions(const ext::ParsedOptions& options,
                           std::string* path, float* scale,
                           std::string* error) {
  path->clear();
  *scale = 1.0F;
  const auto* given = ext::FindOption<std::string>(options, kOutputLoraOption);
  const auto* factor = ext::FindOption<double>(options, kOutputLoraScaleOption);
  if (given == nullptr || given->empty()) {
    if (factor != nullptr)
      return Fail(error, std::string(kOutputLoraScaleOption) + " needs " +
                             std::string(kOutputLoraOption));
    return true;
  }
  if (factor != nullptr) {
    if (!std::isfinite(*factor) || *factor < -16.0 || *factor > 16.0)
      return Fail(error, std::string(kOutputLoraScaleOption) +
                             " must be between -16 and 16");
    *scale = static_cast<float>(*factor);
    // Scale 0 is the stock head: load nothing, so logits stay bit-identical.
    if (*scale == 0.0F) {
      *scale = 1.0F;
      return true;
    }
  }
  *path = *given;
  return true;
}

void ApplyOutputLoraReference(const OutputLora& lora, const float* x,
                              float* logits, std::uint32_t rows) {
  std::vector<double> t(lora.rank);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + std::size_t{r} * lora.hidden;
    for (std::uint32_t k = 0; k < lora.rank; ++k) {
      double sum = 0;
      const std::uint16_t* ak = lora.a.data() + std::size_t{k} * lora.hidden;
      for (std::uint32_t i = 0; i < lora.hidden; ++i)
        sum += double{quant::Fp16ToFloat(ak[i])} * double{xr[i]};
      t[k] = sum * double{lora.scale};
    }
    float* out = logits + std::size_t{r} * lora.vocab;
    for (std::uint32_t v = 0; v < lora.vocab; ++v) {
      double sum = 0;
      const std::uint16_t* bv = lora.b.data() + std::size_t{v} * lora.rank;
      for (std::uint32_t k = 0; k < lora.rank; ++k)
        sum += double{quant::Fp16ToFloat(bv[k])} * t[k];
      out[v] = static_cast<float>(double{out[v]} + sum);
    }
  }
}

}  // namespace gufo::models::qwen4exp
