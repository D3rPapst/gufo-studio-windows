// Configuration, mel bands and FP32 weights of the Mel-Band RoFormer (see
// weights.hpp).
// Written with AI assistance (Claude Code).
#include "src/models/music_separator/weights.hpp"

#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <map>

#include "src/core/json.hpp"

namespace gufo::models::music_separator {
namespace {

bool Fail(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
  return false;
}

// librosa.hz_to_mel / mel_to_hz, Slaney scale (htk = False).
constexpr double kFSp = 200.0 / 3.0;
constexpr double kMinLogHz = 1000.0;
constexpr double kMinLogMel = kMinLogHz / kFSp;

double LogStep() { return std::log(6.4) / 27.0; }

double HzToMel(double hz) {
  if (hz >= kMinLogHz)
    return kMinLogMel + std::log(hz / kMinLogHz) / LogStep();
  return hz / kFSp;
}

double MelToHz(double mel) {
  if (mel >= kMinLogMel)
    return kMinLogHz * std::exp(LogStep() * (mel - kMinLogMel));
  return kFSp * mel;
}

struct TensorInfo {
  std::vector<std::int64_t> shape;
  std::uint64_t begin{0}, end{0};
  std::string dtype;
};

class Reader {
public:
  bool Open(const std::filesystem::path& path, std::string* config,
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
    const auto size = static_cast<std::uint64_t>(file_.tellg());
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
        *config = value.member_str("config");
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

  [[nodiscard]] bool Has(const std::string& name) const {
    return tensors_.count(name) != 0;
  }

  bool Read(const std::string& name, std::vector<std::int64_t> shape,
            std::vector<float>* out, std::string* error) {
    const auto it = tensors_.find(name);
    if (it == tensors_.end())
      return Fail(error, path_ + ": missing tensor " + name);
    const TensorInfo& info = it->second;
    if (info.dtype != "F32")
      return Fail(error, path_ + ": tensor " + name + " is " + info.dtype +
                             ", expected F32 (convert with "
                             "tools/separate/melband_ckpt_to_safetensors.py)");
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

  bool ReadLinear(const std::string& prefix, int out, int in, bool bias,
                  Linear* l, std::string* error) {
    l->out = out;
    l->in = in;
    if (!Read(prefix + ".weight", {out, in}, &l->weight, error))
      return false;
    l->bias.clear();
    return !bias || Read(prefix + ".bias", {out}, &l->bias, error);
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

int IntMember(const json::Value& root, const char* key, int def) {
  const json::Value* v = root.find(key);
  return v != nullptr && v->is_number() ? static_cast<int>(v->as_double())
                                        : def;
}

}  // namespace

bool ParseConfig(std::string_view json_text, Config* c, std::string* error) {
  json::Value root;
  try {
    root = json::parse(std::string(json_text));
  } catch (const std::exception& e) {
    return Fail(error, std::string("bad config JSON: ") + e.what());
  }
  if (!root.is_object())
    return Fail(error, "the config is not a JSON object");
  const std::string arch = root.member_str("architecture");
  if (!arch.empty() && arch != "mel_band_roformer")
    return Fail(error, "architecture '" + arch + "' is not mel_band_roformer");
  c->dim = IntMember(root, "dim", c->dim);
  c->depth = IntMember(root, "depth", c->depth);
  c->time_depth = IntMember(root, "time_transformer_depth", c->time_depth);
  c->freq_depth = IntMember(root, "freq_transformer_depth", c->freq_depth);
  c->heads = IntMember(root, "heads", c->heads);
  c->dim_head = IntMember(root, "dim_head", c->dim_head);
  c->ff_mult = IntMember(root, "ff_mult", c->ff_mult);
  c->num_bands = IntMember(root, "num_bands", c->num_bands);
  c->num_stems = IntMember(root, "num_stems", c->num_stems);
  c->mask_depth = IntMember(root, "mask_estimator_depth", c->mask_depth);
  c->mlp_expansion = IntMember(root, "mlp_expansion_factor", c->mlp_expansion);
  if (const json::Value* s = root.find("stereo"); s != nullptr)
    c->stereo = s->as_bool(c->stereo);
  c->sample_rate = IntMember(root, "sample_rate", c->sample_rate);
  c->n_fft = IntMember(root, "stft_n_fft", c->n_fft);
  c->hop = IntMember(root, "stft_hop_length", c->hop);
  const int win = IntMember(root, "stft_win_length", c->n_fft);
  c->chunk_size = IntMember(root, "chunk_size", c->chunk_size);
  c->num_overlap = IntMember(root, "num_overlap", c->num_overlap);
  if (const std::string t = root.member_str("target_instrument"); !t.empty())
    c->target = t;
  if (const std::string o = root.member_str("other_instrument"); !o.empty())
    c->other = o;
  if (win != c->n_fft)
    return Fail(error, "stft_win_length must equal stft_n_fft");
  if (c->n_fft < 16 || (c->n_fft & (c->n_fft - 1)) != 0)
    return Fail(error, "stft_n_fft must be a power of two");
  if (c->hop <= 0 || c->chunk_size <= 0 || c->chunk_size % c->hop != 0)
    return Fail(error, "chunk_size must be a positive multiple of the hop");
  if (c->num_overlap < 1 || c->chunk_size / c->num_overlap <= 0 ||
      c->chunk_size < 10)
    return Fail(error, "num_overlap must be >= 1");
  if (c->dim <= 0 || c->depth <= 0 || c->heads <= 0 || c->dim_head <= 0 ||
      c->dim_head % 2 != 0 || c->num_bands <= 0 || c->num_stems <= 0 ||
      c->mask_depth < 1 || c->time_depth <= 0 || c->freq_depth <= 0 ||
      c->sample_rate <= 0)
    return Fail(error, "invalid Mel-Band RoFormer dimensions");
  return true;
}

std::vector<std::vector<int>> MelBandBins(const Config& c) {
  const int bins = c.bins();
  const int n_mels = c.num_bands;
  // np.fft.rfftfreq(n_fft, 1 / sr).
  const double val = 1.0 / (static_cast<double>(c.n_fft) *
                            (1.0 / static_cast<double>(c.sample_rate)));
  std::vector<double> fft(bins);
  for (int i = 0; i < bins; ++i)
    fft[i] = static_cast<double>(i) * val;
  // mel_frequencies(n_mels + 2, fmin = 0, fmax = sr / 2): np.linspace.
  const double min_mel = HzToMel(0.0);
  const double max_mel = HzToMel(static_cast<double>(c.sample_rate) / 2.0);
  const int points = n_mels + 2;
  std::vector<double> mel_f(points);
  const double step = (max_mel - min_mel) / static_cast<double>(points - 1);
  for (int i = 0; i < points; ++i)
    mel_f[i] = MelToHz(static_cast<double>(i) * step + min_mel);
  mel_f[points - 1] = MelToHz(max_mel);
  std::vector<std::vector<int>> out(n_mels);
  for (int m = 0; m < n_mels; ++m) {
    const double fdiff0 = mel_f[m + 1] - mel_f[m];
    const double fdiff1 = mel_f[m + 2] - mel_f[m + 1];
    const double enorm = 2.0 / (mel_f[m + 2] - mel_f[m]);
    for (int k = 0; k < bins; ++k) {
      const double lower = -(mel_f[m] - fft[k]) / fdiff0;
      const double upper = (mel_f[m + 2] - fft[k]) / fdiff1;
      const double w = std::max(0.0, std::min(lower, upper));
      // weights are float32 (librosa's default dtype); `weights *= enorm`
      // multiplies in float64 and stores float32.
      const float weight = static_cast<float>(
          static_cast<double>(static_cast<float>(w)) * enorm);
      const bool forced = (m == 0 && k == 0) || (m == n_mels - 1 && k == bins - 1);
      if (forced || weight > 0.0f)
        out[m].push_back(k);
    }
  }
  return out;
}

bool LoadWeights(const std::filesystem::path& path, Weights* w,
                 std::string* error) {
  Reader r;
  std::string config_text;
  if (!r.Open(path, &config_text, error))
    return false;
  if (config_text.empty())
    return Fail(error, path.string() +
                           ": the safetensors metadata lacks 'config' (convert "
                           "the checkpoint with "
                           "tools/separate/melband_ckpt_to_safetensors.py)");
  if (!ParseConfig(config_text, &w->config, error))
    return false;
  const Config& c = w->config;
  const int ch = c.channels();
  w->band_bins = MelBandBins(c);
  const int bands = w->bands();
  w->band_offset.resize(bands);
  w->band_width.resize(bands);
  w->bands_per_bin.assign(c.bins(), 0);
  w->features = 0;
  for (int b = 0; b < bands; ++b) {
    w->band_offset[b] = w->features;
    w->band_width[b] = static_cast<int>(w->band_bins[b].size()) * 2 * ch;
    w->features += w->band_width[b];
    for (int k : w->band_bins[b])
      ++w->bands_per_bin[k];
  }
  for (int k = 0; k < c.bins(); ++k)
    if (w->bands_per_bin[k] == 0)
      return Fail(error, "mel bands leave bin " + std::to_string(k) +
                             " uncovered");
  w->split_norm.resize(bands);
  w->split.resize(bands);
  for (int b = 0; b < bands; ++b) {
    const std::string p = "band_split.to_features." + std::to_string(b);
    if (!r.Has(p + ".1.weight"))
      return Fail(error, "missing band " + std::to_string(b) +
                             " (num_bands " + std::to_string(bands) + ")");
    if (!r.Read(p + ".0.gamma", {w->band_width[b]}, &w->split_norm[b],
                error) ||
        !r.ReadLinear(p + ".1", c.dim, w->band_width[b], true, &w->split[b],
                      error))
      return Fail(error, *error + " (the mel bands do not match the "
                                  "checkpoint: check sample_rate / n_fft / "
                                  "num_bands / stereo)");
  }
  auto read_transformer = [&](const std::string& p, int depth,
                              Transformer* t) {
    t->layers.resize(depth);
    for (int l = 0; l < depth; ++l) {
      const std::string q = p + ".layers." + std::to_string(l);
      TransformerLayer& L = t->layers[l];
      if (!r.Read(q + ".0.norm.gamma", {c.dim}, &L.attn_norm, error) ||
          !r.ReadLinear(q + ".0.to_qkv", 3 * c.inner(), c.dim, false, &L.qkv,
                        error) ||
          !r.ReadLinear(q + ".0.to_gates", c.heads, c.dim, true, &L.gates,
                        error) ||
          !r.ReadLinear(q + ".0.to_out.0", c.dim, c.inner(), false, &L.out,
                        error) ||
          !r.Read(q + ".1.net.0.gamma", {c.dim}, &L.ff_norm, error) ||
          !r.ReadLinear(q + ".1.net.1", c.ff_inner(), c.dim, true, &L.ff1,
                        error) ||
          !r.ReadLinear(q + ".1.net.4", c.dim, c.ff_inner(), true, &L.ff2,
                        error))
        return false;
    }
    const std::string rot = p + ".layers.0.0.rotary_embed.freqs";
    if (r.Has(rot)) {
      if (!r.Read(rot, {c.dim_head / 2}, &t->rotary_freqs, error))
        return false;
    } else {
      // RotaryEmbedding(dim_head): 1 / 10000^(2i / dim_head) in FP32.
      t->rotary_freqs.resize(c.dim_head / 2);
      for (int i = 0; i < c.dim_head / 2; ++i)
        t->rotary_freqs[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) /
                                                           static_cast<float>(c.dim_head));
    }
    return r.Read(p + ".norm.gamma", {c.dim}, &t->norm, error);
  };
  w->time.resize(c.depth);
  w->freq.resize(c.depth);
  for (int d = 0; d < c.depth; ++d) {
    const std::string p = "layers." + std::to_string(d);
    if (!read_transformer(p + ".0", c.time_depth, &w->time[d]) ||
        !read_transformer(p + ".1", c.freq_depth, &w->freq[d]))
      return false;
  }
  w->masks.assign(c.num_stems, {});
  for (int s = 0; s < c.num_stems; ++s) {
    w->masks[s].resize(bands);
    for (int b = 0; b < bands; ++b) {
      std::vector<Linear>& mlp = w->masks[s][b];
      mlp.resize(c.mask_depth + 1);
      const std::string p = "mask_estimators." + std::to_string(s) +
                            ".to_freqs." + std::to_string(b) + ".0.";
      for (int l = 0; l <= c.mask_depth; ++l) {
        const int in = l == 0 ? c.dim : c.hidden();
        const int out = l == c.mask_depth ? 2 * w->band_width[b] : c.hidden();
        if (!r.ReadLinear(p + std::to_string(2 * l), out, in, true, &mlp[l],
                          error))
          return false;
      }
    }
  }
  // Shared rotary tensors appear once per layer; every other tensor is used.
  std::size_t expected = r.used();
  std::size_t rotary_copies = 0;
  for (int d = 0; d < c.depth; ++d)
    for (int t = 0; t < 2; ++t)
      for (int l = 0; l < (t == 0 ? c.time_depth : c.freq_depth); ++l)
        if (r.Has("layers." + std::to_string(d) + "." + std::to_string(t) +
                  ".layers." + std::to_string(l) + ".0.rotary_embed.freqs"))
          ++rotary_copies;
  for (int d = 0; d < c.depth; ++d)
    for (int t = 0; t < 2; ++t)
      if (r.Has("layers." + std::to_string(d) + "." + std::to_string(t) +
                ".layers.0.0.rotary_embed.freqs"))
        --rotary_copies;  // the one read above
  expected += rotary_copies;
  if (expected != r.tensors())
    return Fail(error, path.string() + ": " +
                           std::to_string(r.tensors() - expected) +
                           " tensors of the checkpoint are not used (another "
                           "RoFormer variant?)");
  return true;
}

}  // namespace gufo::models::music_separator
