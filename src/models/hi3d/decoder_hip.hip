// Hi3D: PTv3 decoder on HIP (see decoder.hpp). Same maths as decoder_cpu.cpp.
// AI-assisted (Claude Code), 2026-11-29.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/models/hi3d/decoder.hpp"
#include "src/models/hi3d/hip_ops.hpp"

namespace gufo::hi3d {
namespace {

struct GnDev {
    gpu::F32 w, b;
};
struct ResDev {
    int in = 0, out = 0;
    GnDev gn1, gn2;
    gpu::Linear conv1, conv2, res;
    bool has_res = false;
};
struct AttnDev {
    int c = 0;
    gpu::Linear cpe_conv, cpe_lin, qkv, proj, fc1, fc2;
    gpu::F32 cpe_ln_w, cpe_ln_b, n1w, n1b, n2w, n2b;
};
struct UnpoolDev {
    int c = 0;
    GnDev gn;
    gpu::Linear cls, proj;
};

void up_gn(GnDev* d, const GroupNormWeights& g) {
    d->w.upload(g.w);
    d->b.upload(g.b);
}
void up_res(ResDev* d, const ResBlockWeights& r) {
    d->in = r.in;
    d->out = r.out;
    up_gn(&d->gn1, r.gn1);
    up_gn(&d->gn2, r.gn2);
    gpu::make_linear(&d->conv1, r.conv1_wt, r.conv1_b, 27 * r.in, r.out, false);
    gpu::make_linear(&d->conv2, r.conv2_wt, r.conv2_b, 27 * r.out, r.out, false);
    d->has_res = !r.res_wt.empty();
    if (d->has_res) gpu::make_linear(&d->res, r.res_wt, r.res_b, r.in, r.out, false);
}
int groups_for(int channels) {
    int g = DecoderConfig::group_norm_groups;
    if (4 * g > channels) g = channels / 4;
    return g;
}

}  // namespace

struct DecoderHip::Impl {
    std::unique_ptr<gpu::Context> ctx;
    gpu::Linear z_to_f, out_conv;
    ResDev mid_in, mid_out, stage[DecoderConfig::stages][DecoderConfig::depth];
    AttnDev attn[DecoderConfig::mid_depth];
    UnpoolDev unpool[DecoderConfig::stages];
    GnDev out_gn;
    std::size_t bytes = 0;

    void GnSwish(const GnDev& g, const float* x, std::size_t n, int c, float* y) {
        gpu::group_norm_points(x, n, c, groups_for(c), g.w.data(), g.b.data(), DecoderConfig::group_norm_eps, y);
        gpu::silu(y, n * static_cast<std::size_t>(c));
    }
    void Res(const ResDev& r, gpu::F32* x, std::size_t n, const std::int32_t* nbr) {
        if (n > DecoderConfig::resnet_skip_points) return;
        const int N = static_cast<int>(n);
        gpu::F32 h(n * r.in), h1(n * r.out), out(n * r.out);
        GnSwish(r.gn1, x->data(), n, r.in, h.data());
        gpu::sparse_conv3(*ctx, h.data(), N, r.in, nbr, r.conv1, h1.data());
        h.resize(n * r.out);
        GnSwish(r.gn2, h1.data(), n, r.out, h.data());
        gpu::sparse_conv3(*ctx, h.data(), N, r.out, nbr, r.conv2, out.data());
        if (r.has_res) gpu::linear(*ctx, x->data(), N, r.res, out.data(), /*accumulate=*/true);
        else gpu::add_gated(out.data(), x->data(), out.size(), r.out, nullptr);
        *x = std::move(out);
    }
    void Attn(const AttnDev& a, gpu::F32* x, std::size_t n, const std::int32_t* nbr, const std::vector<std::int32_t>& order) {
        const int C = a.c, N = static_cast<int>(n);
        const std::size_t NC = n * C;
        gpu::F32 h(NC), h2(NC);
        gpu::sparse_conv3(*ctx, x->data(), N, C, nbr, a.cpe_conv, h.data());
        gpu::linear(*ctx, h.data(), N, a.cpe_lin, h2.data());
        gpu::layer_norm(h2.data(), N, C, a.cpe_ln_w.data(), a.cpe_ln_b.data(), DecoderConfig::layer_norm_eps, h2.data());
        gpu::add_gated(x->data(), h2.data(), NC, C, nullptr);
        gpu::layer_norm(x->data(), N, C, a.n1w.data(), a.n1b.data(), DecoderConfig::layer_norm_eps, h.data());
        gpu::F32 qkv(NC * 3);
        gpu::linear(*ctx, h.data(), N, a.qkv, qkv.data());
        // Windows along `order` (see window_attention in decoder_cpu.cpp).
        const int patch = DecoderConfig::patch;
        std::vector<std::int32_t> begin(n), count(n);
        for (int pos = 0; pos < N; ++pos) {
            int k0 = (pos / patch) * patch, k1 = std::min(N, k0 + patch);
            if (N <= patch) {
                k0 = 0;
                k1 = N;
            } else if (k1 - k0 < patch) {
                k0 = N - patch;
                k1 = N;
            }
            begin[static_cast<std::size_t>(pos)] = k0;
            count[static_cast<std::size_t>(pos)] = k1 - k0;
        }
        gpu::I32 ord, kb, kc;
        ord.upload(order);
        kb.upload(begin);
        kc.upload(count);
        gpu::AttentionArgs w;
        w.q = qkv.data();
        w.q_stride = 3 * C;
        w.k = qkv.data() + C;
        w.v = qkv.data() + 2 * C;
        w.kv_stride = 3 * C;
        w.out = h.data();
        w.out_stride = C;
        w.tq = N;
        w.tk = N;
        w.heads = DecoderConfig::mid_heads;
        w.d = C / DecoderConfig::mid_heads;
        w.scale = 1.f / std::sqrt(static_cast<float>(w.d));
        w.q_index = ord.data();
        w.k_index = ord.data();
        w.k_begin = kb.data();
        w.k_count = kc.data();
        gpu::attention(w);
        qkv.reset();
        gpu::linear(*ctx, h.data(), N, a.proj, h2.data());
        gpu::add_gated(x->data(), h2.data(), NC, C, nullptr);
        gpu::layer_norm(x->data(), N, C, a.n2w.data(), a.n2b.data(), DecoderConfig::layer_norm_eps, h.data());
        gpu::F32 m(n * C * DecoderConfig::mlp_ratio);
        gpu::linear(*ctx, h.data(), N, a.fc1, m.data());
        gpu::gelu_erf(m.data(), m.size());
        gpu::linear(*ctx, m.data(), N, a.fc2, x->data(), /*accumulate=*/true);
        gpu::synchronize();   // index arrays go out of scope
    }
    void Unpool(const UnpoolDev& u, gpu::F32* x, std::vector<Coord>* coords, const std::int32_t* nbr) {
        const int C = u.c;
        const std::size_t n = coords->size();
        gpu::F32 h(n * C), logits(n * 8);
        GnSwish(u.gn, x->data(), n, C, h.data());
        gpu::sparse_conv3(*ctx, h.data(), static_cast<int>(n), C, nbr, u.cls, logits.data());
        h.reset();
        const std::vector<float> lg = logits.download();
        std::vector<std::size_t> first(n + 1, 0);
        for (std::size_t i = 0; i < n; ++i) {
            int c = 0;
            for (int k = 0; k < 8; ++k) c += lg[i * 8 + static_cast<std::size_t>(k)] > 0.f;
            first[i + 1] = first[i] + static_cast<std::size_t>(c);
        }
        const std::size_t m = first[n];
        std::vector<Coord> child(m);
        gpu::F32 feat(m * C);
        constexpr std::size_t kRows = 65536;   // parents per projection block
        gpu::F32 proj(std::min(n, kRows) * 8 * C);
        gpu::I32 idx;
        for (std::size_t p0 = 0; p0 < n; p0 += kRows) {
            const std::size_t rows = std::min(kRows, n - p0);
            gpu::linear(*ctx, x->data() + p0 * C, static_cast<int>(rows), u.proj, proj.data());
            std::vector<std::int32_t> src;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t i = p0 + r;
                std::size_t o = first[i];
                const Coord& p = (*coords)[i];
                for (int k = 0; k < 8; ++k) {
                    if (!(lg[i * 8 + static_cast<std::size_t>(k)] > 0.f)) continue;
                    child[o++] = Coord{2 * p.x + (k >> 2), 2 * p.y + ((k >> 1) & 1), 2 * p.z + (k & 1)};
                    src.push_back(static_cast<std::int32_t>(r * 8 + static_cast<std::size_t>(k)));
                }
            }
            if (src.empty()) continue;
            idx.upload(src);
            gpu::gather_rows(proj.data(), C, idx.data(), static_cast<int>(src.size()), feat.data() + first[p0] * C);
            gpu::synchronize();
        }
        *coords = std::move(child);
        *x = std::move(feat);
    }
};

DecoderHip::DecoderHip(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DecoderHip::~DecoderHip() = default;
std::size_t DecoderHip::device_bytes() const { return impl_->bytes; }

std::unique_ptr<DecoderHip> DecoderHip::Create(const std::filesystem::path& file, std::string* error) {
    try {
        DecoderWeights w;
        if (!DecoderWeights::FromFile(file, &w, error)) return nullptr;
        auto impl = std::make_unique<Impl>();
        Impl& m = *impl;
        m.ctx = gpu::Context::Create(error);
        if (!m.ctx) return nullptr;
        const int top = DecoderConfig::channels[DecoderConfig::stages - 1];
        gpu::make_linear(&m.z_to_f, w.z_to_f_wt, w.z_to_f_b, 27 * DecoderConfig::z_channels, top, false);
        up_res(&m.mid_in, w.mid_in);
        up_res(&m.mid_out, w.mid_out);
        for (int i = 0; i < DecoderConfig::mid_depth; ++i) {
            const AttnBlockWeights& a = w.mid_attn[i];
            AttnDev& d = m.attn[i];
            const int C = a.channels;
            d.c = C;
            gpu::make_linear(&d.cpe_conv, a.cpe_conv_wt, a.cpe_conv_b, 27 * C, C, false);
            gpu::make_linear(&d.cpe_lin, a.cpe_lin_wt, a.cpe_lin_b, C, C, false);
            gpu::make_linear(&d.qkv, a.qkv_wt, a.qkv_b, C, 3 * C, false);
            gpu::make_linear(&d.proj, a.proj_wt, a.proj_b, C, C, false);
            gpu::make_linear(&d.fc1, a.fc1_wt, a.fc1_b, C, C * DecoderConfig::mlp_ratio, false);
            gpu::make_linear(&d.fc2, a.fc2_wt, a.fc2_b, C * DecoderConfig::mlp_ratio, C, false);
            d.cpe_ln_w.upload(a.cpe_ln_w);
            d.cpe_ln_b.upload(a.cpe_ln_b);
            d.n1w.upload(a.norm1_w);
            d.n1b.upload(a.norm1_b);
            d.n2w.upload(a.norm2_w);
            d.n2b.upload(a.norm2_b);
        }
        for (int s = 0; s < DecoderConfig::stages; ++s) {
            for (int i = 0; i < DecoderConfig::depth; ++i) up_res(&m.stage[s][i], w.stage_blocks[s][i]);
            if (s > 0) {
                const UnpoolWeights& u = w.unpool[s];
                m.unpool[s].c = u.channels;
                up_gn(&m.unpool[s].gn, u.gn);
                gpu::make_linear(&m.unpool[s].cls, u.cls_wt, u.cls_b, 27 * u.channels, 8, false);
                gpu::make_linear(&m.unpool[s].proj, u.proj_wt, {}, u.channels, 8 * u.channels, false);
            }
        }
        up_gn(&m.out_gn, w.out_gn);
        gpu::make_linear(&m.out_conv, w.out_wt, w.out_b, 27 * DecoderConfig::channels[0], DecoderConfig::out_channels, false);
        m.bytes = w.parameter_count() * 4;
        gpu::synchronize();
        return std::unique_ptr<DecoderHip>(new DecoderHip(std::move(impl)));
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return nullptr;
    }
}

bool DecoderHip::Decode(const std::vector<Coord>& coords_in, const float* latents, int resolution, DecodedPoints* out,
                        std::string* error, DecoderTrace* trace) {
    try {
        Impl& m = *impl_;
        if (coords_in.empty()) {
            if (error) *error = "Hi3D decoder: no voxels";
            return false;
        }
        std::vector<Coord> coords = coords_in;
        grid_matrix(coords, out->matrix);
        const int top = DecoderConfig::channels[DecoderConfig::stages - 1];
        std::size_t n = coords.size();
        gpu::I32 nbr;
        nbr.upload(neighbour_table(coords));
        gpu::F32 z, x(n * top);
        z.upload(latents, n * DecoderConfig::z_channels);
        gpu::sparse_conv3(*m.ctx, z.data(), static_cast<int>(n), DecoderConfig::z_channels, nbr.data(), m.z_to_f, x.data());
        z.reset();
        if (trace) trace->points_per_level.push_back(n);
        const std::vector<std::int32_t> orders[2] = {serialized_order(coords, false), serialized_order(coords, true)};
        m.Res(m.mid_in, &x, n, nbr.data());
        for (int i = 0; i < DecoderConfig::mid_depth; ++i) m.Attn(m.attn[i], &x, n, nbr.data(), orders[i % 2]);
        m.Res(m.mid_out, &x, n, nbr.data());
        int res = resolution;
        for (int s = DecoderConfig::stages - 1; s >= 0; --s) {
            for (int i = 0; i < DecoderConfig::depth; ++i) m.Res(m.stage[s][i], &x, n, nbr.data());
            if (s == 0) break;
            m.Unpool(m.unpool[s], &x, &coords, nbr.data());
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
            nbr.upload(neighbour_table(coords));
            if (trace) trace->points_per_level.push_back(n);
        }
        const int C0 = DecoderConfig::channels[0];
        gpu::F32 h(n * C0), y(n * DecoderConfig::out_channels);
        m.GnSwish(m.out_gn, x.data(), n, C0, h.data());
        x.reset();
        gpu::sparse_conv3(*m.ctx, h.data(), static_cast<int>(n), C0, nbr.data(), m.out_conv, y.data());
        h.reset();
        const std::vector<float> yh = y.download();
        out->resolution = res;
        out->coords = std::move(coords);
        out->sign.resize(n * 8);
        out->feat.resize(n * 32);
        for (std::size_t i = 0; i < n; ++i) {
            const float* row = yh.data() + i * DecoderConfig::out_channels;
            for (int c = 0; c < 8; ++c) out->sign[i * 8 + static_cast<std::size_t>(c)] = row[c];
            for (int c = 0; c < 32; ++c) out->feat[i * 32 + static_cast<std::size_t>(c)] = std::tanh(row[8 + c]);
        }
        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
}

}  // namespace gufo::hi3d
