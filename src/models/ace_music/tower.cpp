// Written with AI assistance (Claude Code).
#include "src/models/ace_music/tower.hpp"

#include <hip/hip_runtime.h>

#include <cmath>

#include "src/models/ace_music/kernels.hpp"

namespace gufo::models::ace_music {
namespace {

bool Hip(hipError_t s, const char* what, std::string* error) {
  return ace_step::Check(s, what, error);
}

bool ReadF32(SafetensorsFile& f, const std::string& name, std::size_t count,
             std::vector<float>* out, std::string* error) {
  if (!f.ReadHost(name, count, out, error)) {
    if (error && error->empty()) *error = "missing tensor " + name;
    return false;
  }
  return true;
}

bool NormPlusOne(SafetensorsFile& f, const std::string& name, std::size_t n,
                 DeviceBuffer& b, std::string* error) {
  std::vector<float> v;
  if (!ReadF32(f, name, n, &v, error)) return false;
  for (float& x : v) x += 1.0f;
  return UploadF32(v, b, error);
}

bool Plain(SafetensorsFile& f, const std::string& name, std::size_t n,
           DeviceBuffer& b, std::string* error) {
  std::vector<float> v;
  return ReadF32(f, name, n, &v, error) && UploadF32(v, b, error);
}

/// Uploads the BF16 matrices `names` (rows each, `columns` wide) one after
/// another into one buffer.
bool Stack(SafetensorsFile& f, const std::vector<std::pair<std::string, int>>& parts,
           int columns, DeviceBuffer& b, int* total_rows, std::string* error) {
  int rows = 0;
  for (const auto& p : parts) rows += p.second;
  if (!b.Allocate(static_cast<std::size_t>(rows) * columns * 2, error))
    return false;
  std::size_t offset = 0;
  for (const auto& [name, r] : parts) {
    const std::size_t count = static_cast<std::size_t>(r) * columns;
    if (!f.Upload(name, count, b.bf16() + offset, true, error)) {
      if (error && error->empty()) *error = "cannot load " + name;
      return false;
    }
    offset += count;
  }
  if (total_rows) *total_rows = rows;
  return true;
}

}  // namespace

bool UploadF32(const std::vector<float>& values, DeviceBuffer& buffer,
               std::string* error) {
  if (!buffer.Allocate(values.size() * 4, error)) return false;
  return Hip(hipMemcpy(buffer.get(), values.data(), values.size() * 4,
                       hipMemcpyHostToDevice),
             "upload", error);
}

bool Tower::Load(SafetensorsFile& f, const std::string& prefix,
                 const std::string& norm_name, const TowerShape& shape,
                 hipStream_t stream, std::string* error) {
  (void)stream;
  shape_ = shape;
  const int W = shape.hidden, F = shape.intermediate, H = shape.heads,
            KV = shape.kv_heads, D = shape.head_dim;
  const int key = shape.lin_heads * shape.lin_dim;  // 2048
  const int channels = 3 * key;
  layers_.resize(shape.layers);
  for (int i = 0; i < shape.layers; ++i) {
    TowerLayer& l = layers_[i];
    const std::string p = prefix + std::to_string(i) + ".";
    l.full = (i + 1) % shape.full_interval == 0;
    if (!NormPlusOne(f, p + "input_layernorm.weight", W, l.norm1, error) ||
        !NormPlusOne(f, p + "post_attention_layernorm.weight", W, l.norm2, error))
      return false;
    if (!Stack(f, {{p + "mlp.gate_proj.weight", F}, {p + "mlp.up_proj.weight", F}},
               W, l.w_gate_up, nullptr, error) ||
        !Stack(f, {{p + "mlp.down_proj.weight", W}}, F, l.w_down, nullptr, error))
      return false;
    if (l.full) {
      const std::string a = p + "self_attn.";
      if (!Stack(f, {{a + "q_proj.weight", 2 * H * D}, {a + "k_proj.weight", KV * D},
                     {a + "v_proj.weight", KV * D}},
                 W, l.w_in, &l.in_rows, error) ||
          !Stack(f, {{a + "o_proj.weight", W}}, H * D, l.w_out, nullptr, error) ||
          !NormPlusOne(f, a + "q_norm.weight", D, l.q_norm, error) ||
          !NormPlusOne(f, a + "k_norm.weight", D, l.k_norm, error))
        return false;
    } else {
      const std::string g = p + "linear_attn.";
      const int LH = shape.lin_heads;
      if (!Stack(f, {{g + "in_proj_qkv.weight", channels}, {g + "in_proj_z.weight", key},
                     {g + "in_proj_a.weight", LH}, {g + "in_proj_b.weight", LH}},
                 W, l.w_in, &l.in_rows, error) ||
          !Stack(f, {{g + "out_proj.weight", W}}, key, l.w_out, nullptr, error) ||
          !Plain(f, g + "conv1d.weight", static_cast<std::size_t>(channels) * 4, l.conv, error) ||
          !Plain(f, g + "dt_bias", LH, l.dt_bias, error) ||
          !Plain(f, g + "norm.weight", shape.lin_dim, l.gate_norm, error))
        return false;
      std::vector<float> a;
      if (!ReadF32(f, g + "A_log", LH, &a, error)) return false;
      for (float& v : a) v = -std::exp(v);
      if (!UploadF32(a, l.decay, error)) return false;
    }
    if (f.Has(p + "refiner_key")) {
      l.refiner = true;
      std::vector<float> s;
      if (!Stack(f, {{p + "refiner_key", 16}}, W, l.ref_key, nullptr, error) ||
          !Stack(f, {{p + "refiner_value", 16}}, W, l.ref_value, nullptr, error) ||
          !ReadF32(f, p + "refiner_scale", 1, &s, error))
        return false;
      l.ref_scale = s[0];
    }
  }
  if (!norm_name.empty() && !NormPlusOne(f, norm_name, W, final_norm_, error))
    return false;
  return f.Finish(error);
}

bool Tower::Reserve(TowerScratch& s, int rows, std::string* error) const {
  if (rows <= s.rows) return true;
  const std::size_t R = rows;
  const int W = shape_.hidden, F = shape_.intermediate;
  const int key = shape_.lin_heads * shape_.lin_dim, channels = 3 * key;
  int in_rows = 2 * F;
  for (const auto& l : layers_) in_rows = std::max(in_rows, l.in_rows);
  const std::size_t qd = static_cast<std::size_t>(shape_.heads) * shape_.head_dim;
  const std::size_t kd = static_cast<std::size_t>(shape_.kv_heads) * shape_.head_dim;
  const std::size_t wide = std::max<std::size_t>({qd, static_cast<std::size_t>(W),
                                                  static_cast<std::size_t>(key)});
  bool ok = s.normed.Reserve(R * W * 2, error) &&
            s.y.Reserve(R * in_rows * 2, error) &&
            s.q.Reserve(R * qd * 2, error) && s.k.Reserve(R * kd * 2, error) &&
            s.attn.Reserve(R * wide * 2, error) &&
            s.out.Reserve(R * W * 2, error) &&
            s.conv.Reserve(R * channels * 4, error) &&
            s.qn.Reserve(R * key * 4, error) && s.kn.Reserve(R * key * 4, error) &&
            s.gb.Reserve(R * shape_.lin_heads * 2 * 4, error) &&
            s.go.Reserve(R * key * 4, error) &&
            s.gout.Reserve(R * key * 2, error) &&
            s.swi.Reserve(R * F * 2, error) &&
            s.refq.Reserve(R * wide * 2, error) &&
            s.refo.Reserve(R * wide * 2, error);
  if (ok) s.rows = rows;
  return ok;
}

bool Tower::InitCache(LayerCache& c, int layer, int capacity,
                      std::string* error) const {
  const TowerLayer& l = layers_[layer];
  c.capacity = capacity;
  if (l.full) {
    const std::size_t kd = static_cast<std::size_t>(shape_.kv_heads) * shape_.head_dim;
    return c.keys.Allocate(capacity * kd * 2, error) &&
           c.values.Allocate(capacity * kd * 2, error);
  }
  const std::size_t key = static_cast<std::size_t>(shape_.lin_heads) * shape_.lin_dim;
  return c.conv.Allocate(3 * 3 * key * 4, error) &&
         c.ssm.Allocate(static_cast<std::size_t>(shape_.lin_heads) *
                            shape_.lin_dim * shape_.lin_dim * 4,
                        error);
}

void Tower::ResetCache(LayerCache& c, hipStream_t stream) const {
  if (c.conv.get()) (void)hipMemsetAsync(c.conv.get(), 0, c.conv.bytes(), stream);
  if (c.ssm.get()) (void)hipMemsetAsync(c.ssm.get(), 0, c.ssm.bytes(), stream);
}

void Tower::FinalNorm(const float* x, int rows, std::uint16_t* ob, float* of,
                      hipStream_t stream) const {
  LaunchRmsNorm(x, static_cast<const float*>(final_norm_.get()), rows,
                shape_.hidden, shape_.eps, ob, of, stream);
}

bool Tower::Layer(Gemm& gemm, TowerScratch& s, int index, float* x, int S,
                  int pos0, LayerCache* cache, bool causal, bool reverse,
                  int audio_start, hipStream_t st, std::string* error) const {
  const TowerLayer& l = layers_[index];
  const TowerShape& sh = shape_;
  const int W = sh.hidden, F = sh.intermediate, H = sh.heads, KV = sh.kv_heads,
            D = sh.head_dim;
  const int key = sh.lin_heads * sh.lin_dim, channels = 3 * key;
  if (S > s.rows) return ace_step::Fail(error, "ACE Music scratch too small");
  LaunchRmsNorm(x, l.norm1.f32(), S, W, sh.eps, s.normed.bf16(), nullptr, st);
  if (!gemm.Bf16(l.w_in.bf16(), s.normed.bf16(), s.y.bf16(), S, l.in_rows, W, error))
    return false;
  std::uint16_t* y = s.y.bf16();
  const std::uint16_t* query = nullptr;  // refiner query, BF16 [S][W]
  int query_dim = D;
  if (l.full) {
    LaunchQkPrep(y, l.in_rows, S, H, KV, D, l.q_norm.f32(), l.k_norm.f32(),
                 sh.rope_dims, sh.theta, pos0, sh.eps, s.q.bf16(), s.k.bf16(), st);
    const std::size_t kd = static_cast<std::size_t>(KV) * D;
    const std::uint16_t* v_src = y + 2 * H * D + kd;
    AttentionArgs a;
    a.q = s.q.bf16();
    a.q_row = H * D;
    a.q_head = D;
    if (cache) {
      if (pos0 + S > cache->capacity)
        return ace_step::Fail(error, "ACE Music context is full");
      if (!Hip(hipMemcpyAsync(cache->keys.bf16() + pos0 * kd, s.k.bf16(),
                              S * kd * 2, hipMemcpyDeviceToDevice, st),
               "cache keys", error) ||
          !Hip(hipMemcpy2DAsync(cache->values.bf16() + pos0 * kd, kd * 2, v_src,
                                static_cast<std::size_t>(l.in_rows) * 2, kd * 2, S,
                                hipMemcpyDeviceToDevice, st),
               "cache values", error))
        return false;
      a.k = cache->keys.bf16();
      a.k_row = static_cast<long>(kd);
      a.v = cache->values.bf16();
      a.v_row = static_cast<long>(kd);
      a.keys = pos0 + S;
    } else {
      a.k = s.k.bf16();
      a.k_row = static_cast<long>(kd);
      a.v = v_src;
      a.v_row = l.in_rows;
      a.keys = S;
    }
    a.k_head = D;
    a.v_head = D;
    a.out = s.attn.bf16();
    a.out_row = H * D;
    a.gate = y + D;
    a.gate_row = l.in_rows;
    a.gate_head = 2 * D;
    a.rows = S;
    a.heads = H;
    a.kv_heads = KV;
    a.head_dim = D;
    a.causal = causal;
    a.causal_offset = pos0;
    a.scale = 1.0f / std::sqrt(static_cast<float>(D));
    LaunchAttention(a, st);
    if (!gemm.Bf16(l.w_out.bf16(), s.attn.bf16(), s.out.bf16(), S, W, H * D, error))
      return false;
    query = s.q.bf16();
  } else {
    LaunchGdnConv(y, l.in_rows, S, channels, l.conv.f32(),
                  cache ? cache->conv.f32() : nullptr, reverse, s.conv.f32(), st);
    if (cache)
      LaunchGdnConvState(y, l.in_rows, S, channels, cache->conv.f32(), reverse, st);
    LaunchGdnPrep(s.conv.f32(), S, sh.lin_heads, sh.lin_dim, y, l.in_rows,
                  channels + key, channels + key + sh.lin_heads, l.decay.f32(),
                  l.dt_bias.f32(), s.qn.f32(), s.kn.f32(), s.gb.f32(), st);
    LaunchGdnScan(s.qn.f32(), s.kn.f32(), s.gb.f32(), s.conv.f32(), channels,
                  2 * key, S, sh.lin_heads, sh.lin_dim, reverse,
                  cache ? cache->ssm.f32() : nullptr, s.go.f32(), st);
    LaunchGdnOut(s.go.f32(), S, sh.lin_heads, sh.lin_dim, l.gate_norm.f32(),
                 sh.eps, y, l.in_rows, channels, s.gout.bf16(), st);
    if (!gemm.Bf16(l.w_out.bf16(), s.gout.bf16(), s.out.bf16(), S, W, key, error))
      return false;
    if (l.refiner && audio_start >= 0) {
      LaunchChannelSlice(s.conv.f32(), S, channels, 0, key, s.go.f32(), st);
      LaunchToBf16(s.go.f32(), static_cast<std::size_t>(S) * key, s.refq.bf16(), st);
      query = s.refq.bf16();
      query_dim = sh.lin_dim;
    }
  }
  LaunchAddBf16(x, s.out.bf16(), W, S, W, 1.0f, st);
  if (l.refiner && audio_start >= 0 && audio_start < S) {
    const int rows = S - audio_start, heads = W / query_dim;
    AttentionArgs r;
    r.q = query + static_cast<std::size_t>(audio_start) * W;
    r.q_row = W;
    r.q_head = query_dim;
    r.k = l.ref_key.bf16();
    r.k_row = W;
    r.k_head = query_dim;
    r.v = l.ref_value.bf16();
    r.v_row = W;
    r.v_head = query_dim;
    r.out = s.refo.bf16();
    r.out_row = W;
    r.rows = rows;
    r.keys = 16;
    r.heads = heads;
    r.kv_heads = heads;
    r.head_dim = query_dim;
    r.scale = 1.0f / std::sqrt(static_cast<float>(query_dim));
    LaunchAttention(r, st);
    LaunchAddBf16(x + static_cast<std::size_t>(audio_start) * W, s.refo.bf16(), W,
                  rows, W, l.ref_scale, st);
  }
  LaunchRmsNorm(x, l.norm2.f32(), S, W, sh.eps, s.normed.bf16(), nullptr, st);
  if (!gemm.Bf16(l.w_gate_up.bf16(), s.normed.bf16(), s.y.bf16(), S, 2 * F, W, error))
    return false;
  LaunchSwiGlu(s.y.bf16(), S, F, s.swi.bf16(), st);
  if (!gemm.Bf16(l.w_down.bf16(), s.swi.bf16(), s.out.bf16(), S, W, F, error))
    return false;
  LaunchAddBf16(x, s.out.bf16(), W, S, W, 1.0f, st);
  return true;
}

}  // namespace gufo::models::ace_music
