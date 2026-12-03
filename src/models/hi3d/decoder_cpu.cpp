// Hi3D: PTv3 mesh decoder, FP32 CPU reference (see decoder.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include "src/models/hi3d/decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "src/models/wan22/tensor_file.hpp"

namespace gufo::hi3d {
namespace {

using models::wan22::TensorFile;

bool rd(const TensorFile& tf, const std::string& name, std::size_t count, std::vector<float>* out, std::string* error) {
    return tf.ReadF32("decoder." + name, count, out, error);
}
bool rd_t(const TensorFile& tf, const std::string& name, std::size_t rows, std::size_t cols, std::vector<float>* out,
          std::string* error) {
    std::vector<float> m;
    if (!rd(tf, name, rows * cols, &m, error)) return false;
    *out = transpose(m.data(), rows, cols);
    return true;
}
bool rd_gn(const TensorFile& tf, const std::string& p, std::size_t c, GroupNormWeights* g, std::string* error) {
    return rd(tf, p + ".weights", c, &g->w, error) && rd(tf, p + ".bias", c, &g->b, error);
}
bool rd_conv(const TensorFile& tf, const std::string& p, std::size_t ci, std::size_t co, std::vector<float>* wt,
             std::vector<float>* b, std::string* error) {
    return rd_t(tf, p + ".weight", co, 27 * ci, wt, error) && rd(tf, p + ".bias", co, b, error);
}
bool rd_res(const TensorFile& tf, const std::string& p, int in, int out, ResBlockWeights* r, std::string* error) {
    r->in = in;
    r->out = out;
    const auto I = static_cast<std::size_t>(in), O = static_cast<std::size_t>(out);
    if (!rd_gn(tf, p + ".block.0", I, &r->gn1, error) || !rd_conv(tf, p + ".block.2", I, O, &r->conv1_wt, &r->conv1_b, error) ||
        !rd_gn(tf, p + ".block.3", O, &r->gn2, error) || !rd_conv(tf, p + ".block.5", O, O, &r->conv2_wt, &r->conv2_b, error))
        return false;
    if (in != out)
        return rd_t(tf, p + ".res_conv.weight", O, I, &r->res_wt, error) && rd(tf, p + ".res_conv.bias", O, &r->res_b, error);
    return true;
}
bool rd_attn(const TensorFile& tf, const std::string& p, int c, AttnBlockWeights* a, std::string* error) {
    a->channels = c;
    const auto C = static_cast<std::size_t>(c);
    const std::size_t M = C * DecoderConfig::mlp_ratio;
    return rd_conv(tf, p + ".cpe.0", C, C, &a->cpe_conv_wt, &a->cpe_conv_b, error) &&
           rd_t(tf, p + ".cpe.1.weight", C, C, &a->cpe_lin_wt, error) && rd(tf, p + ".cpe.1.bias", C, &a->cpe_lin_b, error) &&
           rd(tf, p + ".cpe.2.weight", C, &a->cpe_ln_w, error) && rd(tf, p + ".cpe.2.bias", C, &a->cpe_ln_b, error) &&
           rd(tf, p + ".norm1.0.weight", C, &a->norm1_w, error) && rd(tf, p + ".norm1.0.bias", C, &a->norm1_b, error) &&
           rd(tf, p + ".norm2.0.weight", C, &a->norm2_w, error) && rd(tf, p + ".norm2.0.bias", C, &a->norm2_b, error) &&
           rd_t(tf, p + ".attn.qkv.weight", 3 * C, C, &a->qkv_wt, error) && rd(tf, p + ".attn.qkv.bias", 3 * C, &a->qkv_b, error) &&
           rd_t(tf, p + ".attn.proj.weight", C, C, &a->proj_wt, error) && rd(tf, p + ".attn.proj.bias", C, &a->proj_b, error) &&
           rd_t(tf, p + ".mlp.0.fc1.weight", M, C, &a->fc1_wt, error) && rd(tf, p + ".mlp.0.fc1.bias", M, &a->fc1_b, error) &&
           rd_t(tf, p + ".mlp.0.fc2.weight", C, M, &a->fc2_wt, error) && rd(tf, p + ".mlp.0.fc2.bias", C, &a->fc2_b, error);
}

int groups_for(int channels) {
    int g = DecoderConfig::group_norm_groups;
    if (4 * g > channels) g = channels / 4;
    return g;
}

void gn_swish(const GroupNormWeights& g, const float* x, std::size_t n, int c, float* y) {
    group_norm_points(x, n, c, groups_for(c), g.w.data(), g.b.data(), DecoderConfig::group_norm_eps, y);
    silu(y, n * static_cast<std::size_t>(c));
}

// SparseResnetBlock in place: x [n, in] -> [n, out].
void res_block(const ResBlockWeights& r, std::vector<float>* x, std::size_t n, const std::vector<std::int32_t>& nbr) {
    if (n > DecoderConfig::resnet_skip_points) return;
    const int I = r.in, O = r.out;
    std::vector<float> h(n * static_cast<std::size_t>(I)), h1(n * static_cast<std::size_t>(O)),
        out(n * static_cast<std::size_t>(O));
    gn_swish(r.gn1, x->data(), n, I, h.data());
    sparse_conv3(h.data(), static_cast<int>(n), I, nbr.data(), r.conv1_wt.data(), r.conv1_b.data(), O, h1.data());
    h.assign(n * static_cast<std::size_t>(O), 0.f);
    gn_swish(r.gn2, h1.data(), n, O, h.data());
    sparse_conv3(h.data(), static_cast<int>(n), O, nbr.data(), r.conv2_wt.data(), r.conv2_b.data(), O, out.data());
    if (r.res_wt.empty()) {
        for (std::size_t i = 0; i < out.size(); ++i) out[i] += (*x)[i];
    } else {
        gemm(x->data(), static_cast<int>(n), I, r.res_wt.data(), r.res_b.data(), O, out.data(), /*accumulate=*/true);
    }
    *x = std::move(out);
}

void attn_block(const AttnBlockWeights& a, std::vector<float>* x, std::size_t n, const std::vector<std::int32_t>& nbr,
                const std::vector<std::int32_t>& order) {
    const int C = a.channels, N = static_cast<int>(n);
    const std::size_t NC = n * static_cast<std::size_t>(C);
    std::vector<float> h(NC), h2(NC);
    // cpe: SubM conv -> Linear -> LayerNorm, residual.
    sparse_conv3(x->data(), N, C, nbr.data(), a.cpe_conv_wt.data(), a.cpe_conv_b.data(), C, h.data());
    gemm(h.data(), N, C, a.cpe_lin_wt.data(), a.cpe_lin_b.data(), C, h2.data());
    layer_norm(h2.data(), N, C, a.cpe_ln_w.data(), a.cpe_ln_b.data(), DecoderConfig::layer_norm_eps, h2.data());
    for (std::size_t i = 0; i < NC; ++i) (*x)[i] += h2[i];
    // Window attention.
    layer_norm(x->data(), N, C, a.norm1_w.data(), a.norm1_b.data(), DecoderConfig::layer_norm_eps, h.data());
    std::vector<float> qkv(n * 3 * static_cast<std::size_t>(C));
    gemm(h.data(), N, C, a.qkv_wt.data(), a.qkv_b.data(), 3 * C, qkv.data());
    window_attention(qkv.data(), N, C, DecoderConfig::mid_heads, DecoderConfig::patch, order, h.data());
    qkv.clear();
    gemm(h.data(), N, C, a.proj_wt.data(), a.proj_b.data(), C, h2.data());
    for (std::size_t i = 0; i < NC; ++i) (*x)[i] += h2[i];
    // MLP (GELU erf).
    layer_norm(x->data(), N, C, a.norm2_w.data(), a.norm2_b.data(), DecoderConfig::layer_norm_eps, h.data());
    const int M = C * DecoderConfig::mlp_ratio;
    std::vector<float> m(n * static_cast<std::size_t>(M));
    gemm(h.data(), N, C, a.fc1_wt.data(), a.fc1_b.data(), M, m.data());
    gelu_erf(m.data(), m.size());
    gemm(m.data(), N, M, a.fc2_wt.data(), a.fc2_b.data(), C, x->data(), /*accumulate=*/true);
}

// SerializedUnpooling: children of the active parents, features proj(x) of the parent.
void unpool(const UnpoolWeights& u, std::vector<float>* x, std::vector<Coord>* coords,
            const std::vector<std::int32_t>& nbr) {
    const int C = u.channels;
    const std::size_t n = coords->size();
    std::vector<float> h(n * static_cast<std::size_t>(C)), logits(n * 8);
    gn_swish(u.gn, x->data(), n, C, h.data());
    sparse_conv3(h.data(), static_cast<int>(n), C, nbr.data(), u.cls_wt.data(), u.cls_b.data(), 8, logits.data());
    // Children in parent order, k ascending (mask over the flattened [n, 8]).
    std::vector<std::size_t> first(n + 1, 0);
    for (std::size_t i = 0; i < n; ++i) {
        int c = 0;
        for (int k = 0; k < 8; ++k) c += logits[i * 8 + static_cast<std::size_t>(k)] > 0.f;
        first[i + 1] = first[i] + static_cast<std::size_t>(c);
    }
    const std::size_t m = first[n];
    std::vector<Coord> child(m);
    std::vector<float> feat(m * static_cast<std::size_t>(C));
    constexpr std::size_t kRows = 1024;   // parents per projection block (bounds the [rows, 8C] buffer)
    std::vector<float> proj(kRows * 8 * static_cast<std::size_t>(C));
    for (std::size_t p0 = 0; p0 < n; p0 += kRows) {
        const std::size_t rows = std::min(kRows, n - p0);
        gemm(x->data() + p0 * static_cast<std::size_t>(C), static_cast<int>(rows), C, u.proj_wt.data(), nullptr, 8 * C,
             proj.data());
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t i = p0 + r;
            std::size_t out = first[i];
            const Coord& p = (*coords)[i];
            for (int k = 0; k < 8; ++k) {
                if (!(logits[i * 8 + static_cast<std::size_t>(k)] > 0.f)) continue;
                child[out] = Coord{2 * p.x + (k >> 2), 2 * p.y + ((k >> 1) & 1), 2 * p.z + (k & 1)};
                std::memcpy(feat.data() + out * static_cast<std::size_t>(C),
                            proj.data() + (r * 8 + static_cast<std::size_t>(k)) * static_cast<std::size_t>(C),
                            sizeof(float) * static_cast<std::size_t>(C));
                ++out;
            }
        }
    }
    *coords = std::move(child);
    *x = std::move(feat);
}

}  // namespace

bool DecoderWeights::FromFile(const std::filesystem::path& file, DecoderWeights* out, std::string* error) {
    TensorFile tf;
    if (!tf.Open(file, error)) return false;
    if (!tf.Has("decoder.z_to_f.conv.0.weight")) {
        if (error) *error = "not a Hi3D VAE decoder file (decoder.z_to_f missing): " + file.string();
        return false;
    }
    const int top = DecoderConfig::channels[DecoderConfig::stages - 1];
    if (!rd_conv(tf, "z_to_f.conv.0", DecoderConfig::z_channels, static_cast<std::size_t>(top), &out->z_to_f_wt,
                 &out->z_to_f_b, error) ||
        !rd_res(tf, "mid.block_in", top, top, &out->mid_in, error) || !rd_res(tf, "mid.block_out", top, top, &out->mid_out, error))
        return false;
    for (int i = 0; i < DecoderConfig::mid_depth; ++i)
        if (!rd_attn(tf, "mid.block" + std::to_string(i), top, &out->mid_attn[i], error)) return false;
    for (int s = DecoderConfig::stages - 1; s >= 0; --s) {
        int in = DecoderConfig::channels[s];
        const int o = s > 0 ? DecoderConfig::channels[s - 1] : DecoderConfig::channels[0];
        const std::string p = "dec.dec" + std::to_string(s);
        for (int i = 0; i < DecoderConfig::depth; ++i) {
            if (!rd_res(tf, p + ".block" + std::to_string(i), in, o, &out->stage_blocks[s][i], error)) return false;
            in = o;
        }
        if (s != 0) {
            UnpoolWeights& u = out->unpool[s];
            u.channels = o;
            const auto C = static_cast<std::size_t>(o);
            if (!rd_gn(tf, p + ".up.upsample.cls_head.fc.0", C, &u.gn, error) ||
                !rd_conv(tf, p + ".up.upsample.cls_head.fc.2", C, 8, &u.cls_wt, &u.cls_b, error) ||
                !rd_t(tf, p + ".up.upsample.proj.weight", 8 * C, C, &u.proj_wt, error))
                return false;
        }
    }
    const auto C0 = static_cast<std::size_t>(DecoderConfig::channels[0]);
    return rd_gn(tf, "conv_out.conv.0", C0, &out->out_gn, error) &&
           rd_conv(tf, "conv_out.conv.2", C0, DecoderConfig::out_channels, &out->out_wt, &out->out_b, error);
}

std::size_t DecoderWeights::parameter_count() const {
    std::size_t n = z_to_f_wt.size() + z_to_f_b.size() + out_gn.w.size() + out_gn.b.size() + out_wt.size() + out_b.size();
    auto res = [](const ResBlockWeights& r) {
        return r.gn1.w.size() + r.gn1.b.size() + r.gn2.w.size() + r.gn2.b.size() + r.conv1_wt.size() + r.conv1_b.size() +
               r.conv2_wt.size() + r.conv2_b.size() + r.res_wt.size() + r.res_b.size();
    };
    n += res(mid_in) + res(mid_out);
    for (const auto& a : mid_attn)
        n += a.cpe_conv_wt.size() + a.cpe_conv_b.size() + a.cpe_lin_wt.size() + a.cpe_lin_b.size() + a.cpe_ln_w.size() +
             a.cpe_ln_b.size() + a.norm1_w.size() + a.norm1_b.size() + a.norm2_w.size() + a.norm2_b.size() +
             a.qkv_wt.size() + a.qkv_b.size() + a.proj_wt.size() + a.proj_b.size() + a.fc1_wt.size() + a.fc1_b.size() +
             a.fc2_wt.size() + a.fc2_b.size();
    for (const auto& stage : stage_blocks)
        for (const auto& r : stage) n += res(r);
    for (const auto& u : unpool) n += u.gn.w.size() + u.gn.b.size() + u.cls_wt.size() + u.cls_b.size() + u.proj_wt.size();
    return n;
}

void grid_matrix(const std::vector<Coord>& coords, float m[16]) {
    double c[3] = {0, 0, 0};
    for (const Coord& p : coords) {
        c[0] += p.x;
        c[1] += p.y;
        c[2] += p.z;
    }
    const double n = static_cast<double>(std::max<std::size_t>(1, coords.size()));
    for (double& v : c) v /= n;
    double r = 0;
    for (const Coord& p : coords) {
        const double dx = p.x - c[0], dy = p.y - c[1], dz = p.z - c[2];
        r = std::max(r, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    const double scale = r + 1e-8;
    for (int i = 0; i < 16; ++i) m[i] = 0.f;
    for (int i = 0; i < 3; ++i) {
        m[i * 4 + i] = static_cast<float>(1.0 / scale);
        m[i * 4 + 3] = static_cast<float>(-c[i] / scale);
    }
    m[15] = 1.f;
}

std::vector<std::int32_t> serialized_order(const std::vector<Coord>& coords, bool transposed) {
    std::vector<std::uint64_t> code(coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i) {
        const Coord& c = coords[i];
        code[i] = transposed ? morton_code(c.y, c.x, c.z) : morton_code(c.x, c.y, c.z);
    }
    std::vector<std::int32_t> order(coords.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&code](std::int32_t a, std::int32_t b) {
        return code[static_cast<std::size_t>(a)] < code[static_cast<std::size_t>(b)];
    });
    return order;
}

void window_attention(const float* qkv, int n, int channels, int heads, int patch, const std::vector<std::int32_t>& order,
                      float* out) {
    const int d = channels / heads;
    const float scale = 1.f / std::sqrt(static_cast<float>(d));
    const int full = n <= patch ? 1 : (n + patch - 1) / patch;
#pragma omp parallel
    {
        std::vector<float> q(static_cast<std::size_t>(patch) * channels), k(q.size()), v(q.size()), o(q.size());
#pragma omp for schedule(dynamic, 4)
        for (int w = 0; w < full; ++w) {
            // Keys: positions [k0, k1) of the order; queries: [q0, k1).
            int k0 = w * patch, k1 = std::min(n, k0 + patch), q0 = k0;
            if (n > patch && k1 - k0 < patch) {
                k0 = n - patch;   // last partial window: attend over the last `patch` points
                k1 = n;
            }
            const int nk = k1 - k0;
            for (int j = 0; j < nk; ++j) {
                const float* row = qkv + static_cast<std::size_t>(order[static_cast<std::size_t>(k0 + j)]) * 3 * channels;
                std::memcpy(q.data() + static_cast<std::size_t>(j) * channels, row, sizeof(float) * static_cast<std::size_t>(channels));
                std::memcpy(k.data() + static_cast<std::size_t>(j) * channels, row + channels,
                            sizeof(float) * static_cast<std::size_t>(channels));
                std::memcpy(v.data() + static_cast<std::size_t>(j) * channels, row + 2 * channels,
                            sizeof(float) * static_cast<std::size_t>(channels));
            }
            const int first_query = q0 - k0;   // > 0 only in the shifted last window
            attention(q.data() + static_cast<std::size_t>(first_query) * channels, nk - first_query, channels, k.data(),
                      v.data(), nk, channels, heads, d, scale, o.data(), channels);
            for (int j = 0; j < nk - first_query; ++j)
                std::memcpy(out + static_cast<std::size_t>(order[static_cast<std::size_t>(q0 + j)]) * channels,
                            o.data() + static_cast<std::size_t>(j) * channels, sizeof(float) * static_cast<std::size_t>(channels));
        }
    }
}

bool decode_cpu(const DecoderWeights& w, const std::vector<Coord>& coords_in, const float* latents, int resolution,
                DecodedPoints* out, std::string* error, DecoderTrace* trace) {
    if (coords_in.empty()) {
        if (error) *error = "Hi3D decoder: no voxels";
        return false;
    }
    std::vector<Coord> coords = coords_in;
    grid_matrix(coords, out->matrix);
    const int top = DecoderConfig::channels[DecoderConfig::stages - 1];
    std::size_t n = coords.size();
    std::vector<std::int32_t> nbr = neighbour_table(coords);
    std::vector<float> x(n * static_cast<std::size_t>(top));
    sparse_conv3(latents, static_cast<int>(n), DecoderConfig::z_channels, nbr.data(), w.z_to_f_wt.data(),
                 w.z_to_f_b.data(), top, x.data());
    if (trace) trace->points_per_level.push_back(n);
    // Mid: the serialization of the latent grid (orders "z", "z-trans").
    const std::vector<std::int32_t> orders[2] = {serialized_order(coords, false), serialized_order(coords, true)};
    res_block(w.mid_in, &x, n, nbr);
    for (int i = 0; i < DecoderConfig::mid_depth; ++i) attn_block(w.mid_attn[i], &x, n, nbr, orders[i % 2]);
    res_block(w.mid_out, &x, n, nbr);
    int res = resolution;
    for (int s = DecoderConfig::stages - 1; s >= 0; --s) {
        for (int i = 0; i < DecoderConfig::depth; ++i) res_block(w.stage_blocks[s][i], &x, n, nbr);
        if (s == 0) break;
        unpool(w.unpool[s], &x, &coords, nbr);
        n = coords.size();
        res *= 2;
        if (n == 0) {
            if (error) *error = "Hi3D decoder: unpooling kept no voxel";
            return false;
        }
        if (res > trellis2::kMaxCoord) {
            if (error) *error = "Hi3D decoder: resolution above 1536";
            return false;
        }
        nbr = neighbour_table(coords);
        if (trace) trace->points_per_level.push_back(n);
    }
    // conv_out: GroupNorm, Swish, conv -> 40; sign logits | tanh(attributes).
    const int C0 = DecoderConfig::channels[0];
    std::vector<float> h(n * static_cast<std::size_t>(C0)), y(n * DecoderConfig::out_channels);
    gn_swish(w.out_gn, x.data(), n, C0, h.data());
    x.clear();
    x.shrink_to_fit();
    sparse_conv3(h.data(), static_cast<int>(n), C0, nbr.data(), w.out_wt.data(), w.out_b.data(),
                 DecoderConfig::out_channels, y.data());
    out->resolution = res;
    out->coords = std::move(coords);
    out->sign.resize(n * 8);
    out->feat.resize(n * 32);
    for (std::size_t i = 0; i < n; ++i) {
        const float* row = y.data() + i * DecoderConfig::out_channels;
        for (int c = 0; c < 8; ++c) out->sign[i * 8 + static_cast<std::size_t>(c)] = row[c];
        for (int c = 0; c < 32; ++c) out->feat[i * 32 + static_cast<std::size_t>(c)] = std::tanh(row[8 + c]);
    }
    return true;
}

}  // namespace gufo::hi3d
