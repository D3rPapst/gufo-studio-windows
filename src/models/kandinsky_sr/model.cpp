// Kandinsky-ImageSR-2.0 host side: bundle configs, safetensors access, the
// FP32 CPU forward (test oracle) and the tiling of pipeline.py (see
// model.hpp). Written with AI assistance (Claude Code).
#include "src/models/kandinsky_sr/model.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "src/core/json.hpp"

namespace gufo::models::kandinsky_sr {
namespace {

constexpr std::uint64_t kMaximumHeaderBytes = 64ULL << 20U;

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

float Bf16ToFloat(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

float HalfToFloat(std::uint16_t bits) {
  const std::uint32_t sign = (bits & 0x8000U) << 16U;
  std::uint32_t exponent = (bits >> 10U) & 0x1FU;
  std::uint32_t mantissa = bits & 0x3FFU;
  if (exponent == 0) {
    if (mantissa == 0)
      return std::bit_cast<float>(sign);
    while ((mantissa & 0x400U) == 0) {
      mantissa <<= 1U;
      --exponent;
    }
    ++exponent;
    mantissa &= 0x3FFU;
  } else if (exponent == 31) {
    return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13U));
  }
  return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) |
                              (mantissa << 13U));
}

bool ReadJson(const std::filesystem::path& path, json::Value* value,
              std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    SetError(error, "cannot open " + path.string());
    return false;
  }
  std::stringstream text;
  text << in.rdbuf();
  try {
    *value = json::parse(text.str());
  } catch (const std::exception& e) {
    SetError(error, path.string() + ": " + e.what());
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// FP32 operators (row-major, OpenMP where it pays).

// y[n][o] = b[o] + sum_k x[n][k] w[o][k]
void Linear(const float* x, const float* w, const float* b, float* y, int rows,
            int out, int in) {
#pragma omp parallel for schedule(static)
  for (std::int64_t flat = 0; flat < static_cast<std::int64_t>(rows) * out;
       ++flat) {
    const int n = static_cast<int>(flat / out);
    const int o = static_cast<int>(flat % out);
    const float* xr = x + static_cast<std::size_t>(n) * in;
    const float* wr = w + static_cast<std::size_t>(o) * in;
    double sum = 0.0;
    float partial[8] = {};
    int k = 0;
    for (; k + 8 <= in; k += 8)
      for (int j = 0; j < 8; ++j)
        partial[j] += xr[k + j] * wr[k + j];
    for (; k < in; ++k)
      partial[0] += xr[k] * wr[k];
    for (float p : partial)
      sum += p;
    y[flat] = static_cast<float>(sum) + (b != nullptr ? b[o] : 0.0F);
  }
}

void LayerNormRows(float* x, int rows, int cols) {
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    float* row = x + static_cast<std::size_t>(r) * cols;
    double mean = 0.0;
    for (int c = 0; c < cols; ++c)
      mean += row[c];
    mean /= cols;
    double var = 0.0;
    for (int c = 0; c < cols; ++c)
      var += (row[c] - mean) * (row[c] - mean);
    var /= cols;
    const double inv = 1.0 / std::sqrt(var + kLayerEpsilon);
    for (int c = 0; c < cols; ++c)
      row[c] = static_cast<float>((row[c] - mean) * inv);
  }
}

float Gelu(float x) {
  return static_cast<float>(0.5 * x *
                            (1.0 + std::erf(x / std::numbers::sqrt2)));
}

float Silu(float x) { return x / (1.0F + std::exp(-x)); }

// Planar [C][H][W] tensors.
struct Planar {
  int c{0}, h{0}, w{0};
  std::vector<float> v;
  Planar() = default;
  Planar(int channels, int height, int width)
      : c(channels), h(height), w(width),
        v(static_cast<std::size_t>(channels) * height * width, 0.0F) {}
  float* plane(int i) { return v.data() + static_cast<std::size_t>(i) * h * w; }
  const float* plane(int i) const {
    return v.data() + static_cast<std::size_t>(i) * h * w;
  }
};

void GroupNorm(Planar* x, const std::vector<float>& weight,
               const std::vector<float>& bias, bool silu) {
  const int per = x->c / kGroups;
  const std::size_t hw = static_cast<std::size_t>(x->h) * x->w;
#pragma omp parallel for schedule(static)
  for (int g = 0; g < kGroups; ++g) {
    double mean = 0.0;
    for (int c = g * per; c < (g + 1) * per; ++c) {
      const float* p = x->plane(c);
      for (std::size_t i = 0; i < hw; ++i)
        mean += p[i];
    }
    mean /= static_cast<double>(per) * hw;
    double var = 0.0;
    for (int c = g * per; c < (g + 1) * per; ++c) {
      const float* p = x->plane(c);
      for (std::size_t i = 0; i < hw; ++i)
        var += (p[i] - mean) * (p[i] - mean);
    }
    var /= static_cast<double>(per) * hw;
    const double inv = 1.0 / std::sqrt(var + kVaeEpsilon);
    for (int c = g * per; c < (g + 1) * per; ++c) {
      float* p = x->plane(c);
      for (std::size_t i = 0; i < hw; ++i) {
        float y = static_cast<float>((p[i] - mean) * inv) * weight[c] + bias[c];
        p[i] = silu ? Silu(y) : y;
      }
    }
  }
}

// kernel 1 or 3; stride 1 (padding k / 2) or 2 (padding (0, 1, 0, 1)).
Planar Conv(const Planar& x, const std::vector<float>& weight,
            const std::vector<float>& bias, int out_channels, int kernel,
            int stride) {
  const int pad = stride == 1 ? kernel / 2 : 0;
  const int oh = stride == 1 ? x.h : x.h / 2;
  const int ow = stride == 1 ? x.w : x.w / 2;
  Planar y(out_channels, oh, ow);
#pragma omp parallel for schedule(static)
  for (int o = 0; o < out_channels; ++o) {
    float* out = y.plane(o);
    std::vector<double> acc(static_cast<std::size_t>(oh) * ow, bias[o]);
    for (int c = 0; c < x.c; ++c) {
      const float* in = x.plane(c);
      for (int ky = 0; ky < kernel; ++ky)
        for (int kx = 0; kx < kernel; ++kx) {
          const float wv =
              weight[((static_cast<std::size_t>(o) * x.c + c) * kernel + ky) *
                         kernel +
                     kx];
          for (int yy = 0; yy < oh; ++yy) {
            const int sy = yy * stride + ky - pad;
            if (sy < 0 || sy >= x.h)
              continue;
            const float* row = in + static_cast<std::size_t>(sy) * x.w;
            double* arow = acc.data() + static_cast<std::size_t>(yy) * ow;
            for (int xx = 0; xx < ow; ++xx) {
              const int sx = xx * stride + kx - pad;
              if (sx < 0 || sx >= x.w)
                continue;
              arow[xx] += static_cast<double>(wv) * row[sx];
            }
          }
        }
    }
    for (std::size_t i = 0; i < acc.size(); ++i)
      out[i] = static_cast<float>(acc[i]);
  }
  return y;
}

Planar Upsample2(const Planar& x) {
  Planar y(x.c, x.h * 2, x.w * 2);
  for (int c = 0; c < x.c; ++c)
    for (int yy = 0; yy < y.h; ++yy)
      for (int xx = 0; xx < y.w; ++xx)
        y.plane(c)[static_cast<std::size_t>(yy) * y.w + xx] =
            x.plane(c)[static_cast<std::size_t>(yy / 2) * x.w + xx / 2];
  return y;
}

class Loader {
public:
  Loader(const TensorSource& source, std::string* error)
      : source_(source), error_(error) {}
  const std::vector<float>& operator()(const std::string& name) {
    auto& slot = cache_[name];
    if (slot.empty() && !source_(name, &slot, error_))
      throw std::runtime_error(error_ != nullptr && !error_->empty()
                                   ? *error_
                                   : "missing tensor " + name);
    return slot;
  }
  void Clear() { cache_.clear(); }

private:
  const TensorSource& source_;
  std::string* error_;
  std::map<std::string, std::vector<float>, std::less<>> cache_;
};

Planar ConvNamed(Loader& get, const Planar& x, const std::string& prefix,
                 int out_channels, int kernel = 3, int stride = 1) {
  return Conv(x, get(prefix + ".weight"), get(prefix + ".bias"), out_channels,
              kernel, stride);
}

Planar Resnet(Loader& get, const Planar& x, const std::string& prefix,
              int out_channels) {
  Planar h = x;
  GroupNorm(&h, get(prefix + "norm1.weight"), get(prefix + "norm1.bias"), true);
  h = ConvNamed(get, h, prefix + "conv1", out_channels);
  GroupNorm(&h, get(prefix + "norm2.weight"), get(prefix + "norm2.bias"), true);
  h = ConvNamed(get, h, prefix + "conv2", out_channels);
  Planar skip = x.c != out_channels
                    ? ConvNamed(get, x, prefix + "conv_shortcut", out_channels, 1)
                    : x;
  for (std::size_t i = 0; i < h.v.size(); ++i)
    h.v[i] += skip.v[i];
  return h;
}

Planar VaeAttention(Loader& get, const Planar& x, const std::string& prefix) {
  const int c = x.c;
  const int n = x.h * x.w;
  Planar normed = x;
  GroupNorm(&normed, get(prefix + "group_norm.weight"),
            get(prefix + "group_norm.bias"), false);
  std::vector<float> tokens(static_cast<std::size_t>(n) * c);
  for (int ch = 0; ch < c; ++ch)
    for (int i = 0; i < n; ++i)
      tokens[static_cast<std::size_t>(i) * c + ch] = normed.plane(ch)[i];
  std::vector<float> q(tokens.size()), k(tokens.size()), v(tokens.size()),
      o(tokens.size()), y(tokens.size());
  Linear(tokens.data(), get(prefix + "to_q.weight").data(),
         get(prefix + "to_q.bias").data(), q.data(), n, c, c);
  Linear(tokens.data(), get(prefix + "to_k.weight").data(),
         get(prefix + "to_k.bias").data(), k.data(), n, c, c);
  Linear(tokens.data(), get(prefix + "to_v.weight").data(),
         get(prefix + "to_v.bias").data(), v.data(), n, c, c);
  const double scale = 1.0 / std::sqrt(static_cast<double>(c));
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    std::vector<double> s(static_cast<std::size_t>(n));
    double best = -1e300;
    for (int j = 0; j < n; ++j) {
      double dot = 0.0;
      for (int d = 0; d < c; ++d)
        dot += static_cast<double>(q[static_cast<std::size_t>(i) * c + d]) *
               k[static_cast<std::size_t>(j) * c + d];
      s[j] = dot * scale;
      best = std::max(best, s[j]);
    }
    double total = 0.0;
    for (double& value : s) {
      value = std::exp(value - best);
      total += value;
    }
    for (int d = 0; d < c; ++d) {
      double acc = 0.0;
      for (int j = 0; j < n; ++j)
        acc += s[j] * v[static_cast<std::size_t>(j) * c + d];
      o[static_cast<std::size_t>(i) * c + d] = static_cast<float>(acc / total);
    }
  }
  Linear(o.data(), get(prefix + "to_out.0.weight").data(),
         get(prefix + "to_out.0.bias").data(), y.data(), n, c, c);
  Planar result = x;
  for (int ch = 0; ch < c; ++ch)
    for (int i = 0; i < n; ++i)
      result.plane(ch)[i] += y[static_cast<std::size_t>(i) * c + ch];
  return result;
}

double CubicNear(double x) {  // |x| <= 1, A = -0.75
  constexpr double a = -0.75;
  return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
}
double CubicFar(double x) {  // 1 < |x| < 2
  constexpr double a = -0.75;
  return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
}

}  // namespace

// ---------------------------------------------------------------------------
// Bundle

bool IsBundleFolder(const std::filesystem::path& root) {
  std::error_code ec;
  return std::filesystem::is_directory(root, ec) &&
         std::filesystem::is_regular_file(root / "transformer" / "config.json",
                                          ec) &&
         std::filesystem::is_regular_file(root / "vae" / "config.json", ec);
}

std::optional<Bundle> OpenBundle(const std::filesystem::path& root,
                                 std::string* error) {
  Bundle bundle;
  bundle.root = root;
  bundle.transformer = root / "transformer" / "diffusion_pytorch_model.safetensors";
  bundle.vae = root / "vae" / "diffusion_pytorch_model.safetensors";
  json::Value transformer, vae;
  if (!ReadJson(root / "transformer" / "config.json", &transformer, error) ||
      !ReadJson(root / "vae" / "config.json", &vae, error))
    return std::nullopt;
  if (transformer.member_str("_class_name") !=
      "KandinskyImageSRBakedTransformer3DModel") {
    SetError(error, root.string() +
                        ": transformer is not a baked Kandinsky ImageSR model");
    return std::nullopt;
  }
  if (const json::Value* flash = transformer.find("flash_layout");
      flash != nullptr && !flash->is_null()) {
    SetError(error, "the Kandinsky ImageSR Flash variant is not supported");
    return std::nullopt;
  }
  if (const json::Value* baked = transformer.find("baked_visual_modulation");
      baked == nullptr || !baked->as_bool(false)) {
    SetError(error, "Kandinsky ImageSR bundle without baked modulation");
    return std::nullopt;
  }
  if (transformer.member_str("attention_type", "regular") != "regular" ||
      (transformer.find("visual_cond") != nullptr &&
       transformer.find("visual_cond")->as_bool(false))) {
    SetError(error, "unsupported Kandinsky ImageSR attention / conditioning");
    return std::nullopt;
  }
  DitConfig& dit = bundle.dit;
  dit.model_dim = static_cast<int>(transformer.member_double("model_dim", 2560));
  dit.ff_dim = static_cast<int>(transformer.member_double("ff_dim", 10240));
  dit.blocks =
      static_cast<int>(transformer.member_double("num_visual_blocks", 50));
  dit.time_dim = static_cast<int>(transformer.member_double("time_dim", 512));
  dit.baked_latent =
      static_cast<int>(transformer.member_double("baked_latent_size", 128));
  if (const json::Value* t = transformer.find("baked_timesteps");
      t != nullptr && t->is_array())
    for (const json::Value& value : t->items())
      dit.timesteps.push_back(static_cast<float>(value.as_double()));
  bool axes_ok = true;
  if (const json::Value* axes = transformer.find("axes_dims");
      axes != nullptr && axes->is_array() && axes->size() == 3) {
    for (int i = 0; i < 3; ++i)
      axes_ok = axes_ok && static_cast<int>(axes->items()[i].as_double()) ==
                               kRopeAxes[i];
  }
  if (!axes_ok || dit.timesteps.empty() || dit.model_dim % kHeadDim != 0 ||
      static_cast<int>(transformer.member_double("in_visual_dim", 16)) !=
          kLatentChannels) {
    SetError(error, "unexpected Kandinsky ImageSR transformer config");
    return std::nullopt;
  }
  bundle.vae_config.channels.clear();
  if (const json::Value* ch = vae.find("block_out_channels");
      ch != nullptr && ch->is_array())
    for (const json::Value& value : ch->items())
      bundle.vae_config.channels.push_back(static_cast<int>(value.as_double()));
  bundle.vae_config.layers =
      static_cast<int>(vae.member_double("layers_per_block", 2));
  if (bundle.vae_config.channels.size() != 4 ||
      static_cast<int>(vae.member_double("latent_channels", 0)) !=
          kLatentChannels ||
      std::abs(vae.member_double("scaling_factor", 0) - kScaling) > 1e-6 ||
      static_cast<int>(vae.member_double("norm_num_groups", 32)) != kGroups) {
    SetError(error, "unexpected FLUX VAE config in " + root.string());
    return std::nullopt;
  }
  json::Value index;
  std::string ignored;
  if (ReadJson(root / "model_index.json", &index, &ignored)) {
    bundle.tile_size = static_cast<int>(index.member_double("tile_size", 1024));
    bundle.overlap = index.member_double("overlap", 0.25);
    if (const json::Value* f = index.find("upscale_factors");
        f != nullptr && f->is_array()) {
      bundle.factors.clear();
      for (const json::Value& value : f->items())
        bundle.factors.push_back(static_cast<int>(value.as_double()));
    }
  }
  if (bundle.tile_size != dit.baked_latent * kVaeFactor) {
    SetError(error, "tile_size must be baked_latent_size * 8");
    return std::nullopt;
  }
  std::error_code ec;
  for (const auto& file : {bundle.transformer, bundle.vae})
    if (!std::filesystem::is_regular_file(file, ec)) {
      SetError(error, "missing " + file.string());
      return std::nullopt;
    }
  return bundle;
}

std::optional<float> CreativityTimestep(int factor, int creativity) {
  static constexpr float kX1[9] = {0.005F, 0.015F, 0.025F, 0.035F, 0.05F,
                                   0.07F,  0.086F, 0.10F,  0.118F};
  static constexpr float kX2[9] = {0.07F, 0.086F, 0.118F, 0.134F, 0.15F,
                                   0.18F, 0.21F,  0.27F,  0.30F};
  static constexpr float kX4[9] = {0.17F,  0.1885F, 0.207F, 0.2255F, 0.244F,
                                   0.278F, 0.312F,  0.346F, 0.38F};
  if (creativity < 0)
    creativity = 4;
  if (creativity > 8)
    return std::nullopt;
  if (factor == 1)
    return kX1[creativity];
  if (factor == 2)
    return kX2[creativity];
  if (factor == 4)
    return kX4[creativity];
  return std::nullopt;
}

int TimestepIndex(const DitConfig& config, float t) {
  for (std::size_t i = 0; i < config.timesteps.size(); ++i)
    if (std::abs(config.timesteps[i] - t) <= 1e-6F)
      return static_cast<int>(i);
  return -1;
}

// ---------------------------------------------------------------------------
// Safetensors

std::uint64_t SafetensorsFile::Entry::count() const {
  std::uint64_t n = 1;
  for (std::uint64_t d : shape)
    n *= d;
  return n;
}

std::unique_ptr<SafetensorsFile> SafetensorsFile::Open(
    const std::filesystem::path& path, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    SetError(error, "cannot open " + path.string());
    return nullptr;
  }
  unsigned char length_bytes[8] = {};
  in.read(reinterpret_cast<char*>(length_bytes), 8);
  std::uint64_t header_bytes = 0;
  for (int i = 7; i >= 0; --i)
    header_bytes = (header_bytes << 8U) | length_bytes[i];
  if (in.gcount() != 8 || header_bytes == 0 ||
      header_bytes > kMaximumHeaderBytes) {
    SetError(error, path.string() + " is not a safetensors file");
    return nullptr;
  }
  std::string header(static_cast<std::size_t>(header_bytes), '\0');
  in.read(header.data(), static_cast<std::streamsize>(header_bytes));
  if (static_cast<std::uint64_t>(in.gcount()) != header_bytes) {
    SetError(error, path.string() + ": truncated header");
    return nullptr;
  }
  in.seekg(0, std::ios::end);
  const auto file_size = static_cast<std::uint64_t>(in.tellg());
  auto file = std::make_unique<SafetensorsFile>();
  file->path_ = path;
  const std::uint64_t payload = 8 + header_bytes;
  try {
    const json::Value root = json::parse(header);
    for (const auto& [key, value] : root.members()) {
      if (key == "__metadata__")
        continue;
      const json::Value* dtype = value.find("dtype");
      const json::Value* shape = value.find("shape");
      const json::Value* offsets = value.find("data_offsets");
      if (dtype == nullptr || shape == nullptr || offsets == nullptr ||
          offsets->size() != 2)
        throw std::runtime_error("incomplete tensor entry " + key);
      Entry entry;
      entry.dtype = dtype->str();
      for (const json::Value& d : shape->items())
        entry.shape.push_back(static_cast<std::uint64_t>(d.as_double()));
      const auto begin = static_cast<std::uint64_t>(offsets->items()[0].as_double());
      const auto end = static_cast<std::uint64_t>(offsets->items()[1].as_double());
      const std::uint64_t width =
          entry.dtype == "F32" ? 4 : (entry.dtype == "BF16" || entry.dtype == "F16") ? 2 : 0;
      if (width == 0)
        throw std::runtime_error(key + ": unsupported dtype " + entry.dtype);
      if (end < begin || end - begin != entry.count() * width ||
          payload + end > file_size)
        throw std::runtime_error(key + ": bad data offsets");
      entry.offset = payload + begin;
      entry.bytes = end - begin;
      file->entries_.emplace(key, std::move(entry));
    }
  } catch (const std::exception& e) {
    SetError(error, path.string() + ": " + e.what());
    return nullptr;
  }
  return file;
}

const SafetensorsFile::Entry* SafetensorsFile::Find(std::string_view name) const {
  const auto it = entries_.find(name);
  return it == entries_.end() ? nullptr : &it->second;
}

bool SafetensorsFile::ReadRaw(const Entry& entry, void* destination,
                              std::string* error) const {
  std::ifstream in(path_, std::ios::binary);
  in.seekg(static_cast<std::streamoff>(entry.offset));
  in.read(static_cast<char*>(destination),
          static_cast<std::streamsize>(entry.bytes));
  if (!in || static_cast<std::uint64_t>(in.gcount()) != entry.bytes) {
    SetError(error, "read failed in " + path_.string());
    return false;
  }
  return true;
}

bool SafetensorsFile::ReadFloat(std::string_view name,
                                std::vector<float>* values,
                                std::string* error) const {
  const Entry* entry = Find(name);
  if (entry == nullptr) {
    SetError(error, path_.string() + ": missing tensor " + std::string(name));
    return false;
  }
  values->resize(entry->count());
  if (entry->dtype == "F32")
    return ReadRaw(*entry, values->data(), error);
  std::vector<std::uint16_t> raw(entry->count());
  if (!ReadRaw(*entry, raw.data(), error))
    return false;
  const bool bf16 = entry->dtype == "BF16";
  for (std::size_t i = 0; i < raw.size(); ++i)
    (*values)[i] = bf16 ? Bf16ToFloat(raw[i]) : HalfToFloat(raw[i]);
  return true;
}

TensorSource FileSource(const SafetensorsFile& file) {
  return [&file](std::string_view name, std::vector<float>* values,
                 std::string* error) { return file.ReadFloat(name, values, error); };
}

std::vector<NamedShape> DitTensors(const DitConfig& c) {
  using S = std::vector<std::uint64_t>;
  const auto d = static_cast<std::uint64_t>(c.model_dim);
  const auto f = static_cast<std::uint64_t>(c.ff_dim);
  const auto t = static_cast<std::uint64_t>(c.timesteps.size());
  const auto td = static_cast<std::uint64_t>(c.time_dim);
  std::vector<NamedShape> out = {
      {"visual_embeddings.in_layer.weight", S{d, kPatchValues}},
      {"visual_embeddings.in_layer.bias", S{d}},
      {"time_embed_table", S{t, td}}};
  for (int b = 0; b < c.blocks; ++b) {
    const std::string p = "visual_transformer_blocks." + std::to_string(b) + ".";
    out.push_back({p + "visual_modulation_table", S{t, 6 * d}});
    out.push_back({p + "xattn_bias_table", S{t, d}});
    for (const char* proj : {"to_query", "to_key", "to_value"}) {
      out.push_back({p + "self_attention." + proj + ".weight", S{d, d}});
      out.push_back({p + "self_attention." + proj + ".bias", S{d}});
    }
    out.push_back({p + "self_attention.query_norm.weight", S{kHeadDim}});
    out.push_back({p + "self_attention.key_norm.weight", S{kHeadDim}});
    out.push_back({p + "self_attention.out_layer.weight", S{d, d}});
    out.push_back({p + "self_attention.out_layer.bias", S{d}});
    out.push_back({p + "feed_forward.in_layer.weight", S{f, d}});
    out.push_back({p + "feed_forward.out_layer.weight", S{d, f}});
  }
  out.push_back({"out_layer.modulation.out_layer.weight", S{2 * d, td}});
  out.push_back({"out_layer.modulation.out_layer.bias", S{2 * d}});
  out.push_back({"out_layer.out_layer.weight", S{kPatchValues, d}});
  out.push_back({"out_layer.out_layer.bias", S{kPatchValues}});
  return out;
}

namespace {
void AddResnet(std::vector<NamedShape>* out, const std::string& p, int cin,
               int cout) {
  using S = std::vector<std::uint64_t>;
  const auto i = static_cast<std::uint64_t>(cin);
  const auto o = static_cast<std::uint64_t>(cout);
  out->push_back({p + "norm1.weight", S{i}});
  out->push_back({p + "norm1.bias", S{i}});
  out->push_back({p + "conv1.weight", S{o, i, 3, 3}});
  out->push_back({p + "conv1.bias", S{o}});
  out->push_back({p + "norm2.weight", S{o}});
  out->push_back({p + "norm2.bias", S{o}});
  out->push_back({p + "conv2.weight", S{o, o, 3, 3}});
  out->push_back({p + "conv2.bias", S{o}});
  if (cin != cout) {
    out->push_back({p + "conv_shortcut.weight", S{o, i, 1, 1}});
    out->push_back({p + "conv_shortcut.bias", S{o}});
  }
}
void AddAttention(std::vector<NamedShape>* out, const std::string& p, int ch) {
  using S = std::vector<std::uint64_t>;
  const auto c = static_cast<std::uint64_t>(ch);
  out->push_back({p + "group_norm.weight", S{c}});
  out->push_back({p + "group_norm.bias", S{c}});
  for (const char* proj : {"to_q", "to_k", "to_v", "to_out.0"}) {
    out->push_back({p + proj + ".weight", S{c, c}});
    out->push_back({p + proj + ".bias", S{c}});
  }
}
}  // namespace

std::vector<NamedShape> VaeTensors(const VaeConfig& config) {
  using S = std::vector<std::uint64_t>;
  const std::vector<int>& ch = config.channels;
  const int n = static_cast<int>(ch.size());
  std::vector<NamedShape> out;
  out.push_back({"encoder.conv_in.weight",
                 S{static_cast<std::uint64_t>(ch[0]), 3, 3, 3}});
  out.push_back({"encoder.conv_in.bias", S{static_cast<std::uint64_t>(ch[0])}});
  int prev = ch[0];
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < config.layers; ++j)
      AddResnet(&out,
                "encoder.down_blocks." + std::to_string(i) + ".resnets." +
                    std::to_string(j) + ".",
                j == 0 ? prev : ch[i], ch[i]);
    prev = ch[i];
    if (i < n - 1) {
      const auto c = static_cast<std::uint64_t>(ch[i]);
      const std::string p =
          "encoder.down_blocks." + std::to_string(i) + ".downsamplers.0.conv.";
      out.push_back({p + "weight", S{c, c, 3, 3}});
      out.push_back({p + "bias", S{c}});
    }
  }
  const int top = ch.back();
  const auto t = static_cast<std::uint64_t>(top);
  AddResnet(&out, "encoder.mid_block.resnets.0.", top, top);
  AddAttention(&out, "encoder.mid_block.attentions.0.", top);
  AddResnet(&out, "encoder.mid_block.resnets.1.", top, top);
  out.push_back({"encoder.conv_norm_out.weight", S{t}});
  out.push_back({"encoder.conv_norm_out.bias", S{t}});
  out.push_back({"encoder.conv_out.weight", S{2 * kLatentChannels, t, 3, 3}});
  out.push_back({"encoder.conv_out.bias", S{2 * kLatentChannels}});
  out.push_back({"decoder.conv_in.weight", S{t, kLatentChannels, 3, 3}});
  out.push_back({"decoder.conv_in.bias", S{t}});
  AddResnet(&out, "decoder.mid_block.resnets.0.", top, top);
  AddAttention(&out, "decoder.mid_block.attentions.0.", top);
  AddResnet(&out, "decoder.mid_block.resnets.1.", top, top);
  prev = top;
  for (int i = 0; i < n; ++i) {
    const int c = ch[n - 1 - i];
    for (int j = 0; j < config.layers + 1; ++j)
      AddResnet(&out,
                "decoder.up_blocks." + std::to_string(i) + ".resnets." +
                    std::to_string(j) + ".",
                j == 0 ? prev : c, c);
    prev = c;
    if (i < n - 1) {
      const auto cc = static_cast<std::uint64_t>(c);
      const std::string p =
          "decoder.up_blocks." + std::to_string(i) + ".upsamplers.0.conv.";
      out.push_back({p + "weight", S{cc, cc, 3, 3}});
      out.push_back({p + "bias", S{cc}});
    }
  }
  const auto last = static_cast<std::uint64_t>(ch.front());
  out.push_back({"decoder.conv_norm_out.weight", S{last}});
  out.push_back({"decoder.conv_norm_out.bias", S{last}});
  out.push_back({"decoder.conv_out.weight", S{3, last, 3, 3}});
  out.push_back({"decoder.conv_out.bias", S{3}});
  return out;
}

bool CheckBundleWeights(const Bundle& bundle, std::string* error) {
  for (int part = 0; part < 2; ++part) {
    const std::filesystem::path& path = part == 0 ? bundle.transformer : bundle.vae;
    std::unique_ptr<SafetensorsFile> file = SafetensorsFile::Open(path, error);
    if (file == nullptr)
      return false;
    const std::vector<NamedShape> expected =
        part == 0 ? DitTensors(bundle.dit) : VaeTensors(bundle.vae_config);
    for (const auto& [name, shape] : expected) {
      const SafetensorsFile::Entry* entry = file->Find(name);
      if (entry == nullptr) {
        SetError(error, path.string() + ": missing " + name);
        return false;
      }
      if (entry->shape != shape) {
        SetError(error, path.string() + ": unexpected shape of " + name);
        return false;
      }
    }
    if (file->entries().size() != expected.size()) {
      SetError(error, path.string() + ": " +
                          std::to_string(file->entries().size()) +
                          " tensors, expected " +
                          std::to_string(expected.size()));
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// DiT

double RopeAngle(int pair, int row, int col) {
  const int t_pairs = kRopeAxes[0] / 2;  // 16, position 0
  const int h_pairs = kRopeAxes[1] / 2;  // 24
  if (pair < t_pairs)
    return 0.0;
  int k = pair - t_pairs;
  int position = row;
  if (k >= h_pairs) {
    k -= h_pairs;
    position = col;
  }
  const double freq =
      std::exp(-std::log(10000.0) * static_cast<double>(k) / h_pairs);
  return position * freq;
}

bool DitReference(const DitConfig& config, const TensorSource& weights,
                  std::span<const float> latent, int height, int width,
                  int t_index, std::vector<float>* velocity,
                  std::string* error) {
  if (height % 2 != 0 || width % 2 != 0 ||
      latent.size() != static_cast<std::size_t>(kLatentChannels) * height * width ||
      t_index < 0 || t_index >= static_cast<int>(config.timesteps.size())) {
    SetError(error, "DiT input shape or timestep index out of range");
    return false;
  }
  try {
    Loader get(weights, error);
    const int d = config.model_dim;
    const int heads = config.heads();
    const int h = height / 2, w = width / 2, n = h * w;
    std::vector<float> patches(static_cast<std::size_t>(n) * kPatchValues);
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < w; ++j)
        for (int ph = 0; ph < 2; ++ph)
          for (int pw = 0; pw < 2; ++pw)
            for (int c = 0; c < kLatentChannels; ++c)
              patches[static_cast<std::size_t>(i * w + j) * kPatchValues +
                      (ph * 2 + pw) * kLatentChannels + c] =
                  latent[(static_cast<std::size_t>(c) * height + 2 * i + ph) *
                             width +
                         2 * j + pw];
    std::vector<float> x(static_cast<std::size_t>(n) * d);
    Linear(patches.data(), get("visual_embeddings.in_layer.weight").data(),
           get("visual_embeddings.in_layer.bias").data(), x.data(), n, d,
           kPatchValues);
    std::vector<float> cosv(static_cast<std::size_t>(n) * (kHeadDim / 2)),
        sinv(cosv.size());
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < w; ++j)
        for (int p = 0; p < kHeadDim / 2; ++p) {
          const double a = RopeAngle(p, i, j);
          cosv[static_cast<std::size_t>(i * w + j) * (kHeadDim / 2) + p] =
              static_cast<float>(std::cos(a));
          sinv[static_cast<std::size_t>(i * w + j) * (kHeadDim / 2) + p] =
              static_cast<float>(std::sin(a));
        }
    std::vector<float> hdn(x.size()), q(x.size()), k(x.size()), v(x.size()),
        y(x.size()), ff(static_cast<std::size_t>(n) * config.ff_dim);
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    for (int b = 0; b < config.blocks; ++b) {
      get.Clear();
      const std::string p = "visual_transformer_blocks." + std::to_string(b) + ".";
      const float* m = get(p + "visual_modulation_table").data() +
                       static_cast<std::size_t>(t_index) * 6 * d;
      const float* xbias = get(p + "xattn_bias_table").data() +
                           static_cast<std::size_t>(t_index) * d;
      auto modulate = [&](int shift, int scl) {
        hdn = x;
        LayerNormRows(hdn.data(), n, d);
        for (int r = 0; r < n; ++r)
          for (int c = 0; c < d; ++c) {
            float& value = hdn[static_cast<std::size_t>(r) * d + c];
            value = value * (1.0F + m[scl * d + c]) + m[shift * d + c];
          }
      };
      modulate(0, 1);
      Linear(hdn.data(), get(p + "self_attention.to_query.weight").data(),
             get(p + "self_attention.to_query.bias").data(), q.data(), n, d, d);
      Linear(hdn.data(), get(p + "self_attention.to_key.weight").data(),
             get(p + "self_attention.to_key.bias").data(), k.data(), n, d, d);
      Linear(hdn.data(), get(p + "self_attention.to_value.weight").data(),
             get(p + "self_attention.to_value.bias").data(), v.data(), n, d, d);
      const std::vector<float>& qn = get(p + "self_attention.query_norm.weight");
      const std::vector<float>& kn = get(p + "self_attention.key_norm.weight");
      auto norm_rope = [&](std::vector<float>& t, const std::vector<float>& nw) {
        for (int r = 0; r < n; ++r)
          for (int hh = 0; hh < heads; ++hh) {
            float* head = t.data() + static_cast<std::size_t>(r) * d + hh * kHeadDim;
            double ss = 0.0;
            for (int c = 0; c < kHeadDim; ++c)
              ss += static_cast<double>(head[c]) * head[c];
            const double inv = 1.0 / std::sqrt(ss / kHeadDim + kRmsEpsilon);
            for (int c = 0; c < kHeadDim; ++c)
              head[c] = static_cast<float>(head[c] * inv) * nw[c];
            for (int pp = 0; pp < kHeadDim / 2; ++pp) {
              const float cs = cosv[static_cast<std::size_t>(r) * (kHeadDim / 2) + pp];
              const float sn = sinv[static_cast<std::size_t>(r) * (kHeadDim / 2) + pp];
              const float a = head[2 * pp], bb = head[2 * pp + 1];
              head[2 * pp] = cs * a - sn * bb;
              head[2 * pp + 1] = sn * a + cs * bb;
            }
          }
      };
      norm_rope(q, qn);
      norm_rope(k, kn);
#pragma omp parallel for schedule(static)
      for (int flat = 0; flat < n * heads; ++flat) {
        const int r = flat / heads, hh = flat % heads;
        std::vector<double> s(static_cast<std::size_t>(n));
        double best = -1e300;
        const float* qr = q.data() + static_cast<std::size_t>(r) * d + hh * kHeadDim;
        for (int j = 0; j < n; ++j) {
          const float* kr = k.data() + static_cast<std::size_t>(j) * d + hh * kHeadDim;
          double dot = 0.0;
          for (int c = 0; c < kHeadDim; ++c)
            dot += static_cast<double>(qr[c]) * kr[c];
          s[j] = dot * scale;
          best = std::max(best, s[j]);
        }
        double total = 0.0;
        for (double& value : s) {
          value = std::exp(value - best);
          total += value;
        }
        float* out = y.data() + static_cast<std::size_t>(r) * d + hh * kHeadDim;
        for (int c = 0; c < kHeadDim; ++c) {
          double acc = 0.0;
          for (int j = 0; j < n; ++j)
            acc += s[j] * v[static_cast<std::size_t>(j) * d + hh * kHeadDim + c];
          out[c] = static_cast<float>(acc / total);
        }
      }
      Linear(y.data(), get(p + "self_attention.out_layer.weight").data(),
             get(p + "self_attention.out_layer.bias").data(), hdn.data(), n, d, d);
      for (int r = 0; r < n; ++r)
        for (int c = 0; c < d; ++c) {
          float& value = x[static_cast<std::size_t>(r) * d + c];
          value += m[2 * d + c] * hdn[static_cast<std::size_t>(r) * d + c];
          value += xbias[c];
        }
      modulate(3, 4);
      Linear(hdn.data(), get(p + "feed_forward.in_layer.weight").data(), nullptr,
             ff.data(), n, config.ff_dim, d);
      for (float& value : ff)
        value = Gelu(value);
      Linear(ff.data(), get(p + "feed_forward.out_layer.weight").data(), nullptr,
             y.data(), n, d, config.ff_dim);
      for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += m[5 * d + static_cast<int>(i % d)] * y[i];
    }
    get.Clear();
    const std::vector<float>& table = get("time_embed_table");
    std::vector<float> te(table.begin() + static_cast<std::ptrdiff_t>(t_index) * config.time_dim,
                          table.begin() + static_cast<std::ptrdiff_t>(t_index + 1) * config.time_dim);
    for (float& value : te)
      value = Silu(value);
    std::vector<float> mod(static_cast<std::size_t>(2) * d);
    Linear(te.data(), get("out_layer.modulation.out_layer.weight").data(),
           get("out_layer.modulation.out_layer.bias").data(), mod.data(), 1,
           2 * d, config.time_dim);
    hdn = x;
    LayerNormRows(hdn.data(), n, d);
    for (int r = 0; r < n; ++r)
      for (int c = 0; c < d; ++c) {
        float& value = hdn[static_cast<std::size_t>(r) * d + c];
        value = value * (1.0F + mod[d + c]) + mod[c];
      }
    std::vector<float> o(static_cast<std::size_t>(n) * kPatchValues);
    Linear(hdn.data(), get("out_layer.out_layer.weight").data(),
           get("out_layer.out_layer.bias").data(), o.data(), n, kPatchValues, d);
    velocity->assign(latent.size(), 0.0F);
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < w; ++j)
        for (int c = 0; c < kLatentChannels; ++c)
          for (int ph = 0; ph < 2; ++ph)
            for (int pw = 0; pw < 2; ++pw)
              (*velocity)[(static_cast<std::size_t>(c) * height + 2 * i + ph) *
                              width +
                          2 * j + pw] =
                  o[static_cast<std::size_t>(i * w + j) * kPatchValues + c * 4 +
                    ph * 2 + pw];
  } catch (const std::exception& e) {
    SetError(error, e.what());
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// VAE

bool VaeEncodeReference(const VaeConfig& config, const TensorSource& weights,
                        std::span<const float> rgb, int height, int width,
                        std::vector<float>* latent, std::string* error) {
  if (height % kVaeFactor != 0 || width % kVaeFactor != 0 ||
      rgb.size() != static_cast<std::size_t>(3) * height * width) {
    SetError(error, "VAE encode input must be [3][8k][8m]");
    return false;
  }
  try {
    Loader get(weights, error);
    const std::vector<int>& ch = config.channels;
    const int n = static_cast<int>(ch.size());
    Planar x(3, height, width);
    for (std::size_t i = 0; i < rgb.size(); ++i)
      x.v[i] = rgb[i] * 2.0F - 1.0F;
    x = ConvNamed(get, x, "encoder.conv_in", ch[0]);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < config.layers; ++j)
        x = Resnet(get, x,
                   "encoder.down_blocks." + std::to_string(i) + ".resnets." +
                       std::to_string(j) + ".",
                   ch[i]);
      if (i < n - 1)
        x = ConvNamed(get, x,
                      "encoder.down_blocks." + std::to_string(i) +
                          ".downsamplers.0.conv",
                      ch[i], 3, 2);
      get.Clear();
    }
    x = Resnet(get, x, "encoder.mid_block.resnets.0.", ch.back());
    x = VaeAttention(get, x, "encoder.mid_block.attentions.0.");
    x = Resnet(get, x, "encoder.mid_block.resnets.1.", ch.back());
    GroupNorm(&x, get("encoder.conv_norm_out.weight"),
              get("encoder.conv_norm_out.bias"), true);
    x = ConvNamed(get, x, "encoder.conv_out", 2 * kLatentChannels);
    latent->assign(x.v.begin(),
                   x.v.begin() + static_cast<std::ptrdiff_t>(kLatentChannels) * x.h * x.w);
    for (float& value : *latent)
      value *= kScaling;
  } catch (const std::exception& e) {
    SetError(error, e.what());
    return false;
  }
  return true;
}

bool VaeDecodeReference(const VaeConfig& config, const TensorSource& weights,
                        std::span<const float> latent, int height, int width,
                        std::vector<float>* rgb, std::string* error) {
  if (latent.size() != static_cast<std::size_t>(kLatentChannels) * height * width) {
    SetError(error, "VAE decode input must be [16][h][w]");
    return false;
  }
  try {
    Loader get(weights, error);
    const std::vector<int>& ch = config.channels;
    const int n = static_cast<int>(ch.size());
    Planar x(kLatentChannels, height, width);
    for (std::size_t i = 0; i < latent.size(); ++i)
      x.v[i] = latent[i] / kScaling;
    x = ConvNamed(get, x, "decoder.conv_in", ch.back());
    x = Resnet(get, x, "decoder.mid_block.resnets.0.", ch.back());
    x = VaeAttention(get, x, "decoder.mid_block.attentions.0.");
    x = Resnet(get, x, "decoder.mid_block.resnets.1.", ch.back());
    get.Clear();
    for (int i = 0; i < n; ++i) {
      const int c = ch[n - 1 - i];
      for (int j = 0; j < config.layers + 1; ++j)
        x = Resnet(get, x,
                   "decoder.up_blocks." + std::to_string(i) + ".resnets." +
                       std::to_string(j) + ".",
                   c);
      if (i < n - 1)
        x = ConvNamed(get, Upsample2(x),
                      "decoder.up_blocks." + std::to_string(i) +
                          ".upsamplers.0.conv",
                      c);
      get.Clear();
    }
    GroupNorm(&x, get("decoder.conv_norm_out.weight"),
              get("decoder.conv_norm_out.bias"), true);
    x = ConvNamed(get, x, "decoder.conv_out", 3);
    rgb->resize(x.v.size());
    for (std::size_t i = 0; i < x.v.size(); ++i)
      (*rgb)[i] = (std::clamp(x.v[i], -1.0F, 1.0F) + 1.0F) * 0.5F;
  } catch (const std::exception& e) {
    SetError(error, e.what());
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Tiling

std::vector<int> TilePositions(int length, int tile, int stride) {
  if (length <= tile)
    return {0};
  std::vector<int> positions;
  for (int p = 0; p < length - tile; p += stride)
    positions.push_back(p);
  if (positions.back() + tile < length)
    positions.push_back(length - tile);
  return positions;
}

TilePlan PlanTiles(int width, int height, int factor, int tile_size,
                   double overlap) {
  TilePlan plan;
  plan.factor = factor;
  plan.tile_size = tile_size;
  plan.lq_tile = tile_size / factor;
  const int stride =
      std::max(1, static_cast<int>(plan.lq_tile * (1.0 - overlap)));
  plan.padded_width = std::max(width, plan.lq_tile);
  plan.padded_height = std::max(height, plan.lq_tile);
  plan.tops = TilePositions(plan.padded_height, plan.lq_tile, stride);
  plan.lefts = TilePositions(plan.padded_width, plan.lq_tile, stride);
  return plan;
}

std::vector<float> HannWindow(int height, int width, bool top, bool bottom,
                              bool left, bool right) {
  auto axis = [](int n, bool first, bool last) {
    std::vector<float> w(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      // torch: 0.5 - 0.5 * cos(2 pi * arange(n) / n) in FP32
      const float arg = 2.0F * static_cast<float>(std::numbers::pi) *
                        static_cast<float>(i) / static_cast<float>(n);
      w[i] = 0.5F - 0.5F * std::cos(arg);
    }
    if (first)
      std::fill(w.begin(), w.begin() + n / 2, 1.0F);
    if (last)
      std::fill(w.begin() + n / 2, w.end(), 1.0F);
    return w;
  };
  const std::vector<float> wy = axis(height, top, bottom);
  const std::vector<float> wx = axis(width, left, right);
  std::vector<float> out(static_cast<std::size_t>(height) * width);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      out[static_cast<std::size_t>(y) * width + x] = wy[y] * wx[x];
  return out;
}

BicubicAxis ResolveBicubicAxis(int input, int output) {
  BicubicAxis axis;
  axis.index.resize(static_cast<std::size_t>(output) * 4);
  axis.weight.resize(static_cast<std::size_t>(output) * 4);
  const float scale = static_cast<float>(input) / static_cast<float>(output);
  for (int o = 0; o < output; ++o) {
    // PyTorch: real = scale * (o + 0.5) - 0.5 in FP32 (no clamp for cubic)
    const float real = scale * (static_cast<float>(o) + 0.5F) - 0.5F;
    const int i0 = static_cast<int>(std::floor(real));
    const float t = real - static_cast<float>(i0);
    const double w[4] = {CubicFar(t + 1.0), CubicNear(t), CubicNear(1.0 - t),
                         CubicFar(2.0 - t)};
    for (int k = 0; k < 4; ++k) {
      axis.index[static_cast<std::size_t>(o) * 4 + k] =
          std::clamp(i0 - 1 + k, 0, input - 1);
      axis.weight[static_cast<std::size_t>(o) * 4 + k] = static_cast<float>(w[k]);
    }
  }
  return axis;
}

std::vector<float> PlanarFromRgb8(const std::uint8_t* rgb24, int width,
                                  int height) {
  const std::size_t hw = static_cast<std::size_t>(width) * height;
  std::vector<float> out(3 * hw);
  for (std::size_t i = 0; i < hw; ++i)
    for (int c = 0; c < 3; ++c)
      out[c * hw + i] = static_cast<float>(rgb24[i * 3 + c]) / 255.0F;
  return out;
}

void PrepareTile(const float* image, int width, int height,
                 const TilePlan& plan, int row, int col, float* tile) {
  const int lq = plan.lq_tile;
  const int top = plan.tops[static_cast<std::size_t>(row)];
  const int left = plan.lefts[static_cast<std::size_t>(col)];
  const std::size_t hw = static_cast<std::size_t>(width) * height;
  // Replicate padding: the padded image clamps to the last row / column.
  auto sample = [&](int c, int y, int x) {
    y = std::min(y, height - 1);
    x = std::min(x, width - 1);
    return image[c * hw + static_cast<std::size_t>(y) * width + x];
  };
  const int ts = plan.tile_size;
  if (plan.factor == 1) {
    for (int c = 0; c < 3; ++c)
      for (int y = 0; y < ts; ++y)
        for (int x = 0; x < ts; ++x)
          tile[(static_cast<std::size_t>(c) * ts + y) * ts + x] =
              std::clamp(sample(c, top + y, left + x), 0.0F, 1.0F);
    return;
  }
  const BicubicAxis axis = ResolveBicubicAxis(lq, ts);
  std::vector<float> rows(static_cast<std::size_t>(lq) * ts);
  for (int c = 0; c < 3; ++c) {
    // Width pass, then height pass (PyTorch evaluates the 4x4 taps as rows
    // of x interpolations combined along y).
    for (int y = 0; y < lq; ++y)
      for (int x = 0; x < ts; ++x) {
        float acc = 0.0F;
        for (int k = 0; k < 4; ++k)
          acc += axis.weight[static_cast<std::size_t>(x) * 4 + k] *
                 sample(c, top + y, left + axis.index[static_cast<std::size_t>(x) * 4 + k]);
        rows[static_cast<std::size_t>(y) * ts + x] = acc;
      }
    for (int y = 0; y < ts; ++y)
      for (int x = 0; x < ts; ++x) {
        float acc = 0.0F;
        for (int k = 0; k < 4; ++k)
          acc += axis.weight[static_cast<std::size_t>(y) * 4 + k] *
                 rows[static_cast<std::size_t>(axis.index[static_cast<std::size_t>(y) * 4 + k]) * ts + x];
        tile[(static_cast<std::size_t>(c) * ts + y) * ts + x] =
            std::clamp(acc, 0.0F, 1.0F);
      }
  }
}

TileBlender::TileBlender(const TilePlan& plan)
    : plan_(plan),
      out_w_(plan.padded_width * plan.factor),
      out_h_(plan.padded_height * plan.factor),
      acc_(static_cast<std::size_t>(3) * out_w_ * out_h_, 0.0F),
      weight_(static_cast<std::size_t>(out_w_) * out_h_, 0.0F) {}

void TileBlender::Add(int row, int col, const float* planar) {
  const int ts = plan_.tile_size;
  const std::vector<float> win = HannWindow(
      ts, ts, row == 0, row == static_cast<int>(plan_.tops.size()) - 1,
      col == 0, col == static_cast<int>(plan_.lefts.size()) - 1);
  const int top = plan_.tops[static_cast<std::size_t>(row)] * plan_.factor;
  const int left = plan_.lefts[static_cast<std::size_t>(col)] * plan_.factor;
  const std::size_t plane = static_cast<std::size_t>(out_w_) * out_h_;
  for (int y = 0; y < ts; ++y)
    for (int x = 0; x < ts; ++x) {
      const float w = win[static_cast<std::size_t>(y) * ts + x];
      const std::size_t o = static_cast<std::size_t>(top + y) * out_w_ + left + x;
      for (int c = 0; c < 3; ++c)
        acc_[c * plane + o] +=
            planar[(static_cast<std::size_t>(c) * ts + y) * ts + x] * w;
      weight_[o] += w;
    }
}

std::vector<float> TileBlender::Finish(int width, int height) const {
  const int ow = width * plan_.factor, oh = height * plan_.factor;
  const std::size_t plane = static_cast<std::size_t>(out_w_) * out_h_;
  std::vector<float> out(static_cast<std::size_t>(3) * ow * oh);
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < oh; ++y)
      for (int x = 0; x < ow; ++x) {
        const std::size_t o = static_cast<std::size_t>(y) * out_w_ + x;
        out[(static_cast<std::size_t>(c) * oh + y) * ow + x] =
            acc_[c * plane + o] / std::max(weight_[o], 1e-6F);
      }
  return out;
}

std::vector<std::uint8_t> TileBlender::FinishRgb8(int width, int height) const {
  const std::vector<float> planar = Finish(width, height);
  const std::size_t hw = static_cast<std::size_t>(width) * plan_.factor * height *
                         plan_.factor;
  std::vector<std::uint8_t> out(hw * 3);
  for (std::size_t i = 0; i < hw; ++i)
    for (int c = 0; c < 3; ++c)
      out[i * 3 + c] = static_cast<std::uint8_t>(
          std::clamp(planar[c * hw + i] * 255.0F, 0.0F, 255.0F));
  return out;
}

TileRunner ReferenceTileRunner(const DitConfig& dit, const VaeConfig& vae,
                               TensorSource dit_weights,
                               TensorSource vae_weights, int tile_size) {
  return [dit, vae, dw = std::move(dit_weights), vw = std::move(vae_weights),
          tile_size](const float* tile, float t, int t_index, float* output,
                     std::string* error) {
    const std::size_t pixels = static_cast<std::size_t>(3) * tile_size * tile_size;
    std::vector<float> z, v, rgb;
    const int lat = tile_size / kVaeFactor;
    if (!VaeEncodeReference(vae, vw, std::span<const float>(tile, pixels),
                            tile_size, tile_size, &z, error) ||
        !DitReference(dit, dw, z, lat, lat, t_index, &v, error))
      return false;
    for (std::size_t i = 0; i < z.size(); ++i)
      z[i] -= t * v[i];
    if (!VaeDecodeReference(vae, vw, z, lat, lat, &rgb, error))
      return false;
    std::copy(rgb.begin(), rgb.end(), output);
    return true;
  };
}

bool UpscaleWithRunner(std::span<const float> image, int width, int height,
                       int factor, int tile_size, double overlap, float t,
                       int t_index, const TileRunner& run_tile,
                       std::unique_ptr<TileBlender>* blender,
                       std::string* error) {
  if (factor < 1 || tile_size % factor != 0 || width < 1 || height < 1 ||
      image.size() != static_cast<std::size_t>(3) * width * height) {
    SetError(error, "invalid upscale input");
    return false;
  }
  const TilePlan plan = PlanTiles(width, height, factor, tile_size, overlap);
  *blender = std::make_unique<TileBlender>(plan);
  std::vector<float> tile(static_cast<std::size_t>(3) * tile_size * tile_size);
  std::vector<float> out(tile.size());
  for (int r = 0; r < static_cast<int>(plan.tops.size()); ++r)
    for (int c = 0; c < static_cast<int>(plan.lefts.size()); ++c) {
      PrepareTile(image.data(), width, height, plan, r, c, tile.data());
      if (!run_tile(tile.data(), t, t_index, out.data(), error))
        return false;
      (*blender)->Add(r, c, out.data());
    }
  return true;
}

}  // namespace gufo::models::kandinsky_sr
