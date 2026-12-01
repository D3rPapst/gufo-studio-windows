// Architecture and FP32 weights of the voice isolator (see weights.hpp).
// Written with AI assistance (Claude Code).
#include "src/models/voice_isolator/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>

#include "src/core/json.hpp"

namespace gufo::models::voice_isolator {
namespace {

bool Fail(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
  return false;
}

// Python's round(): half to even.
int RoundHalfEven(double value) {
  const double floor = std::floor(value);
  const double fraction = value - floor;
  if (fraction > 0.5)
    return static_cast<int>(floor) + 1;
  if (fraction < 0.5)
    return static_cast<int>(floor);
  const int f = static_cast<int>(floor);
  return (f % 2 == 0) ? f : f + 1;
}

struct TensorInfo {
  std::vector<std::int64_t> shape;
  std::uint64_t begin{0};
  std::uint64_t end{0};
  std::string dtype;
};

class Reader {
public:
  bool Open(const std::filesystem::path& path, std::string* header_config,
            std::string* error) {
    file_.open(path, std::ios::binary);
    if (!file_)
      return Fail(error, "cannot open " + path.string());
    std::uint64_t length = 0;
    file_.read(reinterpret_cast<char*>(&length), 8);
    if (!file_ || length == 0 || length > (64ULL << 20))
      return Fail(error, path.string() + ": not a safetensors file");
    std::string text(static_cast<std::size_t>(length), '\0');
    file_.read(text.data(), static_cast<std::streamsize>(length));
    if (!file_)
      return Fail(error, path.string() + ": truncated safetensors header");
    base_ = 8 + length;
    file_.seekg(0, std::ios::end);
    const std::uint64_t size = static_cast<std::uint64_t>(file_.tellg());
    json::Value root;
    try {
      root = json::parse(text);
    } catch (const std::exception& e) {
      return Fail(error, path.string() + ": bad safetensors header: " +
                             e.what());
    }
    if (!root.is_object())
      return Fail(error, path.string() + ": bad safetensors header");
    for (const auto& [name, value] : root.members()) {
      if (name == "__metadata__") {
        *header_config = value.member_str("config");
        continue;
      }
      TensorInfo info;
      info.dtype = value.member_str("dtype");
      const json::Value* shape = value.find("shape");
      const json::Value* offsets = value.find("data_offsets");
      if (shape == nullptr || offsets == nullptr || !shape->is_array() ||
          !offsets->is_array() || offsets->size() != 2)
        return Fail(error, path.string() + ": tensor " + name +
                               " lacks shape / data_offsets");
      for (const json::Value& dim : shape->items())
        info.shape.push_back(static_cast<std::int64_t>(dim.as_double()));
      info.begin = static_cast<std::uint64_t>(offsets->items()[0].as_double());
      info.end = static_cast<std::uint64_t>(offsets->items()[1].as_double());
      if (info.end < info.begin || base_ + info.end > size)
        return Fail(error, path.string() + ": tensor " + name +
                               " lies outside the file");
      tensors_[name] = std::move(info);
    }
    path_ = path.string();
    return true;
  }

  /// Reads `name` as FP32; `shape` must match exactly.
  bool Read(const std::string& name, std::vector<std::int64_t> shape,
            std::vector<float>* out, std::string* error) {
    const auto it = tensors_.find(name);
    if (it == tensors_.end())
      return Fail(error, path_ + ": missing tensor " + name);
    const TensorInfo& info = it->second;
    if (info.dtype != "F32")
      return Fail(error, path_ + ": tensor " + name + " is " + info.dtype +
                             ", expected F32");
    if (info.shape != shape) {
      std::string want, got;
      for (auto v : shape)
        want += std::to_string(v) + ",";
      for (auto v : info.shape)
        got += std::to_string(v) + ",";
      return Fail(error, path_ + ": tensor " + name + " has shape [" + got +
                             "], expected [" + want + "]");
    }
    std::uint64_t count = 1;
    for (auto v : shape)
      count *= static_cast<std::uint64_t>(v);
    if (info.end - info.begin != count * 4)
      return Fail(error, path_ + ": tensor " + name + " has a wrong size");
    out->resize(static_cast<std::size_t>(count));
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(base_ + info.begin));
    file_.read(reinterpret_cast<char*>(out->data()),
               static_cast<std::streamsize>(count * 4));
    if (!file_)
      return Fail(error, path_ + ": cannot read tensor " + name);
    ++used_;
    return true;
  }

  [[nodiscard]] std::size_t tensors() const { return tensors_.size(); }
  [[nodiscard]] std::size_t used() const { return used_; }

private:
  std::ifstream file_;
  std::uint64_t base_{0};
  std::string path_;
  std::map<std::string, TensorInfo> tensors_;
  std::size_t used_{0};
};

bool ReadLinear(Reader& r, const std::string& prefix, int out, int in,
                bool bias, Linear* linear, std::string* error) {
  linear->out = out;
  linear->in = in;
  if (!r.Read(prefix + ".weight", {out, in}, &linear->weight, error))
    return false;
  if (bias && !r.Read(prefix + ".bias", {out}, &linear->bias, error))
    return false;
  return true;
}

bool ReadNorm(Reader& r, const std::string& prefix, int width, Norm* norm,
              std::string* error) {
  return r.Read(prefix + ".weight", {width}, &norm->weight, error) &&
         r.Read(prefix + ".bias", {width}, &norm->bias, error);
}

bool ReadMamba(Reader& r, const std::string& prefix, const Config& c,
               MambaLayer* m, std::string* error) {
  const int w = c.width, inner = c.inner(), rank = c.dt_rank();
  const int state = c.mamba_state;
  if (!ReadLinear(r, prefix + ".in_proj", 2 * inner, w, false, &m->in_proj,
                  error) ||
      !r.Read(prefix + ".conv1d.weight", {inner, 1, c.mamba_conv},
              &m->conv_weight, error) ||
      !r.Read(prefix + ".conv1d.bias", {inner}, &m->conv_bias, error) ||
      !ReadLinear(r, prefix + ".x_proj", rank + 2 * state, inner, false,
                  &m->x_proj, error) ||
      !ReadLinear(r, prefix + ".dt_proj", inner, rank, true, &m->dt_proj,
                  error) ||
      !r.Read(prefix + ".D", {inner}, &m->d, error) ||
      !ReadLinear(r, prefix + ".out_proj", w, inner, false, &m->out_proj,
                  error))
    return false;
  std::vector<float> a_log;
  if (!r.Read(prefix + ".A_log", {inner, state}, &a_log, error))
    return false;
  m->a_t.assign(static_cast<std::size_t>(state) * inner, 0.0f);
  for (int ch = 0; ch < inner; ++ch)
    for (int s = 0; s < state; ++s)
      m->a_t[static_cast<std::size_t>(s) * inner + ch] =
          -std::exp(a_log[static_cast<std::size_t>(ch) * state + s]);
  return true;
}

bool ReadBiMamba(Reader& r, const std::string& prefix, const Config& c,
                 BidirectionalMamba* m, std::string* error) {
  return ReadMamba(r, prefix + ".forward_blocks", c, &m->forward, error) &&
         ReadMamba(r, prefix + ".backward_blocks", c, &m->backward, error) &&
         ReadLinear(r, prefix + ".output_proj", c.width, 2 * c.width, true,
                    &m->output_proj, error) &&
         ReadNorm(r, prefix + ".norm", c.width, &m->norm, error);
}

}  // namespace

bool ParseConfig(std::string_view json_text, Config* config,
                 std::string* error) {
  json::Value raw;
  try {
    raw = json::parse(json_text);
  } catch (const std::exception& e) {
    return Fail(error, std::string("bad config JSON: ") + e.what());
  }
  if (!raw.is_object() || !raw.contains("width"))
    return Fail(error, "the safetensors metadata has no architecture config");
  Config c;
  auto integer = [&](const char* key, int fallback) {
    return static_cast<int>(raw.member_double(key, fallback));
  };
  auto flag = [&](const char* key, bool fallback) {
    const json::Value* v = raw.find(key);
    return v != nullptr && v->is_bool() ? v->as_bool() : fallback;
  };
  if (raw.member_str("representation", "bands") != "bands" ||
      raw.member_str("decoder_type", "complex_mask_residual") !=
          "complex_mask_residual")
    return Fail(error, "only the band / complex_mask_residual isolator is "
                       "implemented");
  if (const json::Value* hint = raw.find("hint_checkpoint");
      hint != nullptr && !hint->is_null())
    return Fail(error, "hint checkpoints are not implemented");
  c.width = integer("width", 320);
  c.num_heads = integer("num_heads", 8);
  c.n_fft = integer("n_fft", 2048);
  c.hop_length = integer("hop_length", 480);
  c.sample_rate = integer("sample_rate", 48000);
  c.correction_bound =
      static_cast<float>(raw.member_double("correction_bound", 0.5));
  c.chunk_seconds = raw.member_double("chunk_seconds", 12.0);
  c.overlap_seconds = raw.member_double("overlap_seconds", 2.0);
  c.mamba_state = integer("mamba_state", 16);
  c.mamba_conv = integer("mamba_conv", 4);
  c.mamba_expand = integer("mamba_expand", 2);
  c.offline_passes = integer("offline_passes", 1);
  const bool exclusive = flag("exclusive_self_attention", true);
  const std::string axes = raw.member_str("exclusive_axes", "time");
  if (axes != "time" && axes != "band" && axes != "both")
    return Fail(error, "unknown exclusive_axes " + axes);
  c.exclusive_time = exclusive && (axes == "time" || axes == "both");
  c.exclusive_band = exclusive && (axes == "band" || axes == "both");
  if (flag("causal", false) || flag("dual_mode", false) ||
      flag("mode_film", false) || integer("lookahead_frames", 0) != 0 ||
      integer("attention_window_frames", 0) != 0)
    return Fail(error,
                "this is a causal / streaming checkpoint; gufo serves the "
                "offline voice-isolator v1 (denoiser.safetensors)");
  if (const json::Value* choices = raw.find("lookahead_frames_choices");
      choices != nullptr && choices->is_array() && !choices->empty())
    return Fail(error, "streaming look-ahead checkpoints are not implemented");
  if (const json::Value* plan = raw.find("band_plan");
      plan != nullptr && plan->is_array()) {
    for (const json::Value& pair : plan->items()) {
      if (!pair.is_array() || pair.size() != 2)
        return Fail(error, "band_plan entries must be [width, upto]");
      c.band_plan.emplace_back(static_cast<int>(pair.items()[0].as_double()),
                               static_cast<int>(pair.items()[1].as_double()));
    }
  } else {
    c.band_plan = {{100, 1000}, {250, 4000}, {500, 8000}, {1000, 16000},
                   {2000, 24000}};
  }
  if (const json::Value* types = raw.find("block_types");
      types != nullptr && types->is_array()) {
    for (const json::Value& t : types->items()) {
      if (t.str() == "transformer")
        c.block_is_attention.push_back(true);
      else if (t.str() == "mamba")
        c.block_is_attention.push_back(false);
      else
        return Fail(error, "unknown block type " + t.str());
    }
  } else {
    c.block_is_attention = {true, false, true, false, true, false, true};
  }
  if (c.width < 16 || c.num_heads < 1 || c.width % (2 * c.num_heads) != 0 ||
      c.n_fft < 4 || c.n_fft % 2 != 0 || c.hop_length < 1 ||
      c.hop_length > c.n_fft / 2 || (c.n_fft & (c.n_fft - 1)) != 0)
    return Fail(error, "unsupported width / heads / n_fft / hop_length");
  if (c.mamba_state != kStates)
    return Fail(error, "the scan kernels hold " + std::to_string(kStates) +
                           " states, the checkpoint has " +
                           std::to_string(c.mamba_state));
  if (c.inner() % 16 != 0 || c.mamba_conv < 1 || c.mamba_conv > 16)
    return Fail(error, "unsupported Mamba expand / conv size");
  if (c.offline_passes < 1 || c.offline_passes > 4)
    return Fail(error, "offline_passes must be 1..4");
  if (!(c.chunk_seconds * c.sample_rate >= c.n_fft) ||
      !(c.overlap_seconds > 0 && c.overlap_seconds <= c.chunk_seconds / 2))
    return Fail(error, "bad chunk_seconds / overlap_seconds");
  *config = std::move(c);
  return true;
}

std::vector<std::pair<int, int>> BandEdges(const Config& config) {
  const int bins = config.bins();
  const double hz_per_bin =
      static_cast<double>(config.sample_rate) / config.n_fft;
  std::vector<std::pair<int, int>> edges;
  int start = 0;
  for (const auto& [width_hz, upto_hz] : config.band_plan) {
    const int width = std::max(1, RoundHalfEven(width_hz / hz_per_bin));
    const int upto = std::min(bins, RoundHalfEven(upto_hz / hz_per_bin));
    while (start < upto) {
      const int end = std::min(start + width, upto);
      edges.emplace_back(start, end);
      start = end;
    }
  }
  if (start < bins)
    edges.emplace_back(start, bins);
  return edges;
}

bool LoadWeights(const std::filesystem::path& path, Weights* weights,
                 std::string* error) {
  Reader r;
  std::string config_text;
  if (!r.Open(path, &config_text, error))
    return false;
  if (config_text.empty())
    return Fail(error, path.string() +
                           ": the safetensors metadata lacks 'config'");
  Weights w;
  if (!ParseConfig(config_text, &w.config, error))
    return Fail(error, path.string() + ": " + *error);
  const Config& c = w.config;
  w.edges = BandEdges(c);
  const int width = c.width, bands = w.bands();
  for (int b = 0; b < bands; ++b) {
    const int n = 2 * (w.edges[b].second - w.edges[b].first);
    const std::string p = "encoders." + std::to_string(b);
    Norm norm;
    Linear linear;
    if (!ReadNorm(r, p + ".0", n, &norm, error) ||
        !ReadLinear(r, p + ".1", width, n, true, &linear, error))
      return false;
    w.encoder_norms.push_back(std::move(norm));
    w.encoder_linears.push_back(std::move(linear));
  }
  if (!r.Read("band_embedding", {bands, width}, &w.band_embedding, error))
    return false;
  for (std::size_t i = 0; i < c.block_is_attention.size(); ++i) {
    const std::string p = "blocks." + std::to_string(i);
    if (c.block_is_attention[i]) {
      AttentionBlock a;
      const std::string t = p + ".time_transformer";
      const std::string f = p + ".band_transformer";
      if (!ReadNorm(r, t + ".norm1", width, &a.time_norm1, error) ||
          !ReadNorm(r, t + ".norm2", width, &a.time_norm2, error) ||
          !ReadLinear(r, t + ".attn.qkv", 3 * width, width, true, &a.time_qkv,
                      error) ||
          !ReadLinear(r, t + ".attn.proj", width, width, true, &a.time_proj,
                      error) ||
          !ReadLinear(r, t + ".ffn.0", 4 * width, width, true, &a.time_ffn1,
                      error) ||
          !ReadLinear(r, t + ".ffn.3", width, 4 * width, true, &a.time_ffn2,
                      error) ||
          !ReadNorm(r, f + ".norm1", width, &a.band_norm1, error) ||
          !ReadNorm(r, f + ".norm2", width, &a.band_norm2, error) ||
          !r.Read(f + ".self_attn.in_proj_weight", {3 * width, width},
                  &a.band_qkv.weight, error) ||
          !r.Read(f + ".self_attn.in_proj_bias", {3 * width},
                  &a.band_qkv.bias, error) ||
          !ReadLinear(r, f + ".self_attn.out_proj", width, width, true,
                      &a.band_out, error) ||
          !ReadLinear(r, f + ".linear1", 4 * width, width, true, &a.band_ffn1,
                      error) ||
          !ReadLinear(r, f + ".linear2", width, 4 * width, true, &a.band_ffn2,
                      error))
        return false;
      a.band_qkv.out = 3 * width;
      a.band_qkv.in = width;
      w.block_index.push_back(static_cast<int>(w.attention.size()));
      w.attention.push_back(std::move(a));
    } else {
      MambaBlock m;
      if (!ReadBiMamba(r, p + ".time_mamba", c, &m.time, error) ||
          !ReadBiMamba(r, p + ".freq_mamba", c, &m.band, error))
        return false;
      w.block_index.push_back(static_cast<int>(w.mamba.size()));
      w.mamba.push_back(std::move(m));
    }
  }
  std::vector<float> cond_w, cond_b;
  if (!r.Read("denoise_decoder.condition.weight", {2 * width, 2}, &cond_w,
              error) ||
      !r.Read("denoise_decoder.condition.bias", {2 * width}, &cond_b, error))
    return false;
  // condition(controls = (1, 0)) = W[:, 0] + b, split into scale | shift.
  w.decoder_scale.resize(width);
  w.decoder_shift.resize(width);
  for (int i = 0; i < width; ++i) {
    w.decoder_scale[i] = cond_w[static_cast<std::size_t>(i) * 2] * 1.0f +
                         cond_w[static_cast<std::size_t>(i) * 2 + 1] * 0.0f +
                         cond_b[i];
    const int j = width + i;
    w.decoder_shift[i] = cond_w[static_cast<std::size_t>(j) * 2] * 1.0f +
                         cond_w[static_cast<std::size_t>(j) * 2 + 1] * 0.0f +
                         cond_b[j];
  }
  for (int b = 0; b < bands; ++b) {
    const int n = w.edges[b].second - w.edges[b].first;
    const std::string p = "denoise_decoder.heads." + std::to_string(b);
    BandHead head;
    if (!ReadNorm(r, p + ".0", width, &head.norm, error) ||
        !ReadLinear(r, p + ".1", width, width, true, &head.hidden, error) ||
        !ReadLinear(r, p + ".3", 4 * n, width, true, &head.out, error))
      return false;
    w.heads.push_back(std::move(head));
  }
  if (r.used() != r.tensors())
    return Fail(error, path.string() + ": " +
                           std::to_string(r.tensors() - r.used()) +
                           " tensors this port does not know (another "
                           "architecture?)");
  *weights = std::move(w);
  return true;
}

}  // namespace gufo::models::voice_isolator
