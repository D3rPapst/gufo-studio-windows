// Written with AI assistance (Claude Code).
#include "src/models/wan22/lightvae.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <fstream>
#include <mutex>
#include <set>
#include <utility>

#include <gufo/ext/json.hpp>

namespace gufo::models::wan22 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

bool EndsWith(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() &&
         text.substr(text.size() - suffix.size()) == suffix;
}

// Wan 2.1 decoder widths (base_dim 96, dim_mult [1, 2, 4, 4]): up block b
// starts at kStageIn[b] (blocks 1..3 at half width: every upsampler halves
// the channels) and ends at kStageOut[b].
constexpr int kStageIn[4] = {384, 192, 192, 96};
constexpr int kStageOut[4] = {384, 384, 192, 96};

bool IsInteger(const json::Value& value) {
  return value.is_number() && value.as_double() >= 0 &&
         value.as_double() == static_cast<double>(value.as_size());
}

}  // namespace

bool LightVaeArchitecture::Kept(int block) const {
  return std::binary_search(kept.begin(), kept.end(), block);
}

const LightVaeConv* LightVaeArchitecture::Find(std::string_view path) const {
  for (const auto& conv : convs)
    if (conv.path == path)
      return &conv;
  return nullptr;
}

std::string Wan21ResidualBlockPath(int index) {
  if (index == 0)
    return "middle.0";
  if (index == 1)
    return "middle.2";
  if (index < 2 || index >= kWan21ResidualBlocks)
    return {};
  const int stage = (index - 2) / 3;
  const int r = (index - 2) % 3;
  return "upsamples." + std::to_string(stage * 4 + r);
}

void Wan21ResidualBlockChannels(int index, int* cin, int* cout) {
  if (index < 2) {
    *cin = *cout = 384;
    return;
  }
  const int stage = std::min((index - 2) / 3, 3);
  const int r = (index - 2) % 3;
  *cout = kStageOut[stage];
  *cin = r == 0 ? kStageIn[stage] : kStageOut[stage];
}

std::vector<LightVaeConv> Wan21TemporalConvs(const std::vector<int>& kept) {
  std::vector<LightVaeConv> convs;
  convs.push_back({"conv1", 384, 16, 3, 3, 3, 1});
  for (const int block : kept) {
    if (block < 0 || block >= kWan21ResidualBlocks)
      continue;
    int cin = 0, cout = 0;
    Wan21ResidualBlockChannels(block, &cin, &cout);
    const std::string path = Wan21ResidualBlockPath(block);
    convs.push_back({path + ".residual.2", cout, cin, 3, 3, 3, 1});
    convs.push_back({path + ".residual.6", cout, cout, 3, 3, 3, 1});
  }
  convs.push_back({"upsamples.3.time_conv", 768, 384, 3, 1, 1, 0});
  convs.push_back({"upsamples.7.time_conv", 768, 384, 3, 1, 1, 0});
  convs.push_back({"head.2", 3, 96, 3, 3, 3, 1});
  return convs;
}

bool ParseLightVaeHeader(std::string_view header_json,
                         LightVaeArchitecture* architecture,
                         std::string* error) {
  *architecture = {};
  try {
    const json::Value header = json::parse(std::string(header_json));
    const json::Value* metadata = header.find("__metadata__");
    const json::Value* text =
        metadata != nullptr ? metadata->find("checkpoint_metadata") : nullptr;
    if (text == nullptr || !text->is_string()) {
      SetError(error,
               "not a LightVAE checkpoint (no __metadata__."
               "checkpoint_metadata)");
      return false;
    }
    const json::Value config = json::parse(text->str());
    if (config.member_str("family") != "wan21") {
      SetError(error, "LightVAE family '" + config.member_str("family") +
                          "' (only wan21 decoders are supported)");
      return false;
    }
    const json::Value* kept = config.find("kept");
    const json::Value* records = config.find("packed_records");
    if (kept == nullptr || !kept->is_array() || records == nullptr ||
        !records->is_array()) {
      SetError(error, "LightVAE metadata needs kept and packed_records");
      return false;
    }
    for (const auto& value : kept->items()) {
      if (!IsInteger(value)) {
        SetError(error, "LightVAE kept entries must be block indices");
        return false;
      }
      architecture->kept.push_back(static_cast<int>(value.as_size()));
    }
    for (const auto& record : records->items()) {
      const json::Value* shape = record.find("shape");
      const json::Value* padding = record.find("padding");
      const json::Value* rank = record.find("rank");
      const json::Value* bias = record.find("bias");
      if (!record.is_object() || shape == nullptr || !shape->is_array() ||
          shape->size() != 5 || padding == nullptr || !IsInteger(*padding) ||
          rank == nullptr || !IsInteger(*rank) ||
          record.member_str("path").empty()) {
        SetError(error, "malformed LightVAE packed record");
        return false;
      }
      LightVaeConv conv;
      conv.path = record.member_str("path");
      int dims[5];
      for (int i = 0; i < 5; ++i) {
        if (!IsInteger(shape->items()[i])) {
          SetError(error, "malformed LightVAE shape of " + conv.path);
          return false;
        }
        dims[i] = static_cast<int>(shape->items()[i].as_size());
      }
      conv.co = dims[0];
      conv.ci = dims[1];
      conv.kt = dims[2];
      conv.kh = dims[3];
      conv.kw = dims[4];
      conv.padding = static_cast<int>(padding->as_size());
      conv.rank = static_cast<int>(rank->as_size());
      conv.bias = bias == nullptr || bias->as_bool(true);
      architecture->convs.push_back(std::move(conv));
    }
    for (const auto& [name, entry] : header.members()) {
      (void)entry;
      if (EndsWith(name, ".packed_bias")) {
        architecture->folded = true;
        break;
      }
    }
  } catch (const std::exception& e) {
    SetError(error, std::string("LightVAE header: ") + e.what());
    return false;
  }
  return true;
}

bool ReadLightVaeArchitecture(const std::filesystem::path& path,
                              LightVaeArchitecture* architecture,
                              std::string* error) {
  std::ifstream file(path, std::ios::binary);
  std::uint64_t length = 0;
  if (!file.read(reinterpret_cast<char*>(&length), 8) || length == 0 ||
      length > (64ULL << 20U)) {
    SetError(error, "invalid safetensors header in " + path.string());
    return false;
  }
  std::string text(static_cast<std::size_t>(length), '\0');
  if (!file.read(text.data(), static_cast<std::streamsize>(text.size()))) {
    SetError(error, "short read of " + path.string());
    return false;
  }
  return ParseLightVaeHeader(text, architecture, error);
}

bool CheckWan21LightVae(const LightVaeArchitecture& architecture,
                        std::string* error) {
  const auto& kept = architecture.kept;
  if (!std::is_sorted(kept.begin(), kept.end()) ||
      std::adjacent_find(kept.begin(), kept.end()) != kept.end() ||
      (!kept.empty() && (kept.front() < 0 ||
                         kept.back() >= kWan21ResidualBlocks))) {
    SetError(error, "LightVAE kept must be ascending unique block indices");
    return false;
  }
  const auto expected = Wan21TemporalConvs(kept);
  if (expected.size() != architecture.convs.size()) {
    SetError(error, "LightVAE records do not match the kept blocks");
    return false;
  }
  std::set<std::string> seen;
  for (const auto& want : expected) {
    const LightVaeConv* have = architecture.Find(want.path);
    if (have == nullptr || !seen.insert(want.path).second) {
      SetError(error, "LightVAE record missing: " + want.path);
      return false;
    }
    if (have->co != want.co || have->ci != want.ci || have->kt != want.kt ||
        have->kh != want.kh || have->kw != want.kw ||
        have->padding != want.padding || !have->bias) {
      SetError(error,
               "LightVAE record differs from the Wan 2.1 geometry: " +
                   want.path);
      return false;
    }
    if (have->rank < 0 ||
        have->rank > std::min(have->co, 2 * have->ci * have->kh * have->kw)) {
      SetError(error, "LightVAE rank out of range: " + want.path);
      return false;
    }
  }
  return true;
}

namespace {
std::mutex& DecoderFileMutex() {
  static std::mutex mutex;
  return mutex;
}
std::filesystem::path& DecoderFile() {
  static std::filesystem::path file;
  return file;
}
}  // namespace

void SetLightVaeDecoderFile(std::filesystem::path file) {
  const std::lock_guard<std::mutex> lock(DecoderFileMutex());
  DecoderFile() = std::move(file);
}

std::filesystem::path LightVaeDecoderFile() {
  const std::lock_guard<std::mutex> lock(DecoderFileMutex());
  return DecoderFile();
}

void FoldTlr(std::span<float> down, std::span<const float> up, int co, int ci,
             int kh, int kw, int rank) {
  if (rank == 0)
    return;
  const std::size_t plane = static_cast<std::size_t>(ci) * kh * kw;
  for (int o = 0; o < co; ++o) {
    float* row = down.data() + static_cast<std::size_t>(o) * plane;
    for (int r = 0; r < rank; ++r) {
      const float u = up[static_cast<std::size_t>(o) * rank + r];
      const float* first =
          down.data() + static_cast<std::size_t>(co + r) * plane;
      const float* second =
          down.data() + static_cast<std::size_t>(co + rank + r) * plane;
      for (std::size_t k = 0; k < plane; ++k)
        row[k] -= u * (first[k] + second[k]);
    }
  }
}

void TlrReference(std::span<const float> in, int frames, int height, int width,
                  int ci, std::span<const float> down,
                  std::span<const float> packed_bias, std::span<const float> up,
                  int co, int rank, int kernel, std::vector<float>* history,
                  std::vector<float>* out) {
  const int rows = co + 2 * rank;
  const std::size_t pixels = static_cast<std::size_t>(height) * width;
  const int half = kernel / 2;
  // P [frames, H, W, rows]: the spatial convolution of every frame.
  std::vector<float> projected(frames * pixels * rows);
  for (int f = 0; f < frames; ++f)
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        float* p = projected.data() + ((f * pixels) + y * width + x) * rows;
        for (int o = 0; o < rows; ++o) {
          double sum = packed_bias[o];
          for (int dy = 0; dy < kernel; ++dy)
            for (int dx = 0; dx < kernel; ++dx) {
              const int yy = y + dy - half, xx = x + dx - half;
              if (yy < 0 || yy >= height || xx < 0 || xx >= width)
                continue;
              const float* source =
                  in.data() + ((f * pixels) + yy * width + xx) * ci;
              for (int c = 0; c < ci; ++c)
                sum += static_cast<double>(
                           down[((static_cast<std::size_t>(o) * ci + c) *
                                     kernel +
                                 dy) *
                                    kernel +
                                dx]) *
                       source[c];
            }
          p[o] = static_cast<float>(sum);
        }
      }
  out->assign(frames * pixels * co, 0.0F);
  const std::size_t z = 2 * static_cast<std::size_t>(rank);
  if (history->size() != 2 * pixels * z)
    history->assign(2 * pixels * z, 0.0F);
  // Z of stream frame t (t < 0: history frame t + 2), channel j.
  const auto zvalue = [&](int t, std::size_t pixel, std::size_t j) {
    if (t >= 0)
      return projected[(t * pixels + pixel) * rows + co + j];
    return (*history)[((t + 2) * pixels + pixel) * z + j];
  };
  for (int f = 0; f < frames; ++f)
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
      const float* p = projected.data() + (f * pixels + pixel) * rows;
      float* o = out->data() + (f * pixels + pixel) * co;
      std::vector<float> q(rank);
      for (int r = 0; r < rank; ++r)
        q[r] = zvalue(f - 1, pixel, r) + zvalue(f - 2, pixel, rank + r);
      for (int c = 0; c < co; ++c) {
        double sum = p[c];
        for (int r = 0; r < rank; ++r)
          sum += static_cast<double>(up[static_cast<std::size_t>(c) * rank + r]) *
                 q[r];
        o[c] = static_cast<float>(sum);
      }
    }
  if (rank == 0)
    return;
  // history = Z of the last two frames of (history ++ chunk).
  std::vector<float> next(2 * pixels * z);
  for (int slot = 0; slot < 2; ++slot) {
    const int t = frames - 2 + slot;
    for (std::size_t pixel = 0; pixel < pixels; ++pixel)
      for (std::size_t j = 0; j < z; ++j)
        next[(slot * pixels + pixel) * z + j] = zvalue(t, pixel, j);
  }
  *history = std::move(next);
}

}  // namespace gufo::models::wan22
