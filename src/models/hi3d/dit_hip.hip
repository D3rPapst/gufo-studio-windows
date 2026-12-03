// Hi3D: flow transformer on HIP (see dit.hpp). Same maths as dit_cpu.cpp; coordinates,
// neighbour tables, the downsampling map and the RoPE tables are built on the host (once
// per voxel set) and uploaded.
// AI-assisted (Claude Code), 2026-11-29.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/models/hi3d/dit.hpp"
#include "src/models/hi3d/hip_ops.hpp"
#include "src/models/trellis2/scheduler.hpp"

namespace gufo::hi3d {
namespace {

struct IoDev {
    int channels = 0, out = 0, hidden = 0;
    gpu::F32 norm1_w, norm1_b;
    gpu::Linear conv1, conv2, emb, lin, skip;
    bool has_skip = false;
};

struct BlockDev {
    gpu::F32 modulation, norm2_w, norm2_b, q_gamma, k_gamma;
    gpu::Linear qkv, self_out, cq, ckv, cross_out;
    gpu::Linear mlp0, mlp2;
    gpu::F32 kv_cache;      // [cond_tokens, 2W] of the image condition
    gpu::F32 neg_cross;     // [W] = to_out(v_bias): the branch output under the zero condition
};

void upload_io(IoDev* d, const IoBlockWeights& w, int width) {
    d->channels = w.channels;
    d->out = w.out_channels;
    d->hidden = w.hidden;
    d->norm1_w.upload(w.norm1_w);
    d->norm1_b.upload(w.norm1_b);
    gpu::make_linear(&d->conv1, w.conv1_wt, w.conv1_b, 27 * w.channels, w.hidden, true);
    gpu::make_linear(&d->conv2, w.conv2_wt, w.conv2_b, 27 * w.hidden, w.hidden, true);
    gpu::make_linear(&d->emb, w.emb_wt, w.emb_b, width, 2 * w.hidden, true);
    gpu::make_linear(&d->lin, w.lin_wt, w.lin_b, w.hidden, w.out_channels, true);
    d->has_skip = !w.skip_wt.empty();
    if (d->has_skip) gpu::make_linear(&d->skip, w.skip_wt, w.skip_b, w.channels, w.out_channels, true);
}

}  // namespace

struct DitHip::Impl {
    std::unique_ptr<gpu::Context> ctx;
    DitShape shape;
    gpu::Linear t0, t2, ada, in_layer, out_layer;
    IoDev input[2], output[2];
    std::vector<BlockDev> blocks;
    int cond_tokens = 0;
    std::size_t bytes = 0;

    // Per voxel set (one pass): tables on the device.
    std::vector<Coord> coords;
    Downsampled down;
    gpu::I32 nbr_fine, nbr_coarse, inverse;
    gpu::F32 inv_count, cos_t, sin_t;

    void PrepareCoords(const std::vector<Coord>& c) {
        if (c == coords && nbr_fine.size()) return;
        coords = c;
        nbr_fine.upload(neighbour_table(coords));
        down = downsample_coords(coords);
        nbr_coarse.upload(neighbour_table(down.coords));
        inverse.upload(down.inverse);
        std::vector<float> inv(down.coords.size(), kDownsampleMeanIncludesZero ? 1.f : 0.f);
        for (std::int32_t u : down.inverse) inv[static_cast<std::size_t>(u)] += 1.f;
        for (float& e : inv) e = 1.f / e;
        inv_count.upload(inv);
        const int D = shape.head_dim(), fd = D / 6, pairs = D / 2;
        int mx = 0;
        for (const Coord& q : down.coords) mx = std::max({mx, q.x, q.y, q.z});
        const std::vector<float> f = rope_frequencies(fd, mx);
        std::vector<float> cs(down.coords.size() * pairs), sn(cs.size());
        for (std::size_t i = 0; i < down.coords.size(); ++i) {
            const int a[3] = {down.coords[i].x, down.coords[i].y, down.coords[i].z};
            for (int p = 0; p < pairs; ++p) {
                const float ang = static_cast<float>(a[p / fd]) * f[static_cast<std::size_t>(p % fd)];
                cs[i * pairs + static_cast<std::size_t>(p)] = static_cast<float>(std::cos(static_cast<double>(ang)));
                sn[i * pairs + static_cast<std::size_t>(p)] = static_cast<float>(std::sin(static_cast<double>(ang)));
            }
        }
        cos_t.upload(cs);
        sin_t.upload(sn);
    }

    // SparseResBlock3d on the device: x [n, channels] -> out [n, out].
    void IoBlock(const IoDev& b, const float* x, int n, const std::int32_t* nbr, const gpu::F32& temb_silu, gpu::F32* out) {
        gpu::F32 ss(2 * static_cast<std::size_t>(b.hidden)), h(static_cast<std::size_t>(n) * b.channels),
            h1(static_cast<std::size_t>(n) * b.hidden), h2(h1.size());
        gpu::linear(*ctx, temb_silu.data(), 1, b.emb, ss.data());
        gpu::layer_norm(x, n, b.channels, b.norm1_w.data(), b.norm1_b.data(), DitConfig::block_norm_eps, h.data());
        gpu::silu(h.data(), h.size());
        gpu::sparse_conv3(*ctx, h.data(), n, b.channels, nbr, b.conv1, h1.data());
        gpu::layer_norm(h1.data(), n, b.hidden, nullptr, nullptr, DitConfig::block_norm_eps, h2.data());
        gpu::modulate(h2.data(), n, b.hidden, ss.data() + b.hidden, ss.data());
        gpu::silu(h2.data(), h2.size());
        gpu::sparse_conv3(*ctx, h2.data(), n, b.hidden, nbr, b.conv2, h1.data());
        gpu::silu(h1.data(), h1.size());
        out->resize(static_cast<std::size_t>(n) * b.out);
        if (b.has_skip) gpu::linear(*ctx, x, n, b.skip, out->data());
        else gpu::copy(out->data(), x, out->size());
        gpu::linear(*ctx, h1.data(), n, b.lin, out->data(), /*accumulate=*/true);
    }

    void Block(const BlockDev& b, float* hidden, int n, const float* mod, bool negative) {
        const int W = shape.width, H = shape.heads, D = shape.head_dim(), M = shape.mlp;
        const std::size_t NW = static_cast<std::size_t>(n) * W;
        gpu::F32 bmod(6 * static_cast<std::size_t>(W));
        gpu::copy(bmod.data(), mod, bmod.size());
        gpu::add_gated(bmod.data(), b.modulation.data(), bmod.size(), static_cast<int>(bmod.size()), nullptr);
        const float* shift_msa = bmod.data();
        const float* scale_msa = bmod.data() + W;
        const float* gate_msa = bmod.data() + 2 * W;
        const float* shift_mlp = bmod.data() + 3 * W;
        const float* scale_mlp = bmod.data() + 4 * W;
        const float* gate_mlp = bmod.data() + 5 * W;
        gpu::F32 normed(NW), qkv(NW * 3), attn(NW), proj(NW);
        gpu::layer_norm(hidden, n, W, nullptr, nullptr, DitConfig::block_norm_eps, normed.data());
        gpu::modulate(normed.data(), n, W, shift_msa, scale_msa);
        gpu::linear(*ctx, normed.data(), n, b.qkv, qkv.data());
        gpu::rope_rms(qkv.data(), n, W, H, cos_t.data(), sin_t.data(), b.q_gamma.data(), b.k_gamma.data());
        gpu::AttentionArgs a;
        a.q = qkv.data();
        a.q_stride = 3 * W;
        a.k = qkv.data() + W;
        a.v = qkv.data() + 2 * W;
        a.kv_stride = 3 * W;
        a.out = attn.data();
        a.out_stride = W;
        a.tq = n;
        a.tk = n;
        a.heads = H;
        a.d = D;
        a.scale = 1.f / std::sqrt(static_cast<float>(D));
        a.half = true;   // F16 operands like the probe's flash-attn / SDPA
        gpu::attention(*ctx, a);
        gpu::linear(*ctx, attn.data(), n, b.self_out, proj.data());
        gpu::add_gated(hidden, proj.data(), NW, W, gate_msa);
        if (negative) {
            gpu::add_vector(hidden, b.neg_cross.data(), NW, W);
        } else {
            gpu::layer_norm(hidden, n, W, b.norm2_w.data(), b.norm2_b.data(), DitConfig::block_norm_eps, normed.data());
            gpu::linear(*ctx, normed.data(), n, b.cq, attn.data());
            gpu::AttentionArgs c = a;
            c.q = attn.data();
            c.q_stride = W;
            c.k = b.kv_cache.data();
            c.v = b.kv_cache.data() + W;
            c.kv_stride = 2 * W;
            c.out = proj.data();
            c.tk = cond_tokens;
            gpu::attention(*ctx, c);
            gpu::linear(*ctx, proj.data(), n, b.cross_out, attn.data());
            gpu::add_gated(hidden, attn.data(), NW, W, nullptr);
        }
        gpu::layer_norm(hidden, n, W, nullptr, nullptr, DitConfig::block_norm_eps, normed.data());
        gpu::modulate(normed.data(), n, W, shift_mlp, scale_mlp);
        gpu::F32 mlp(static_cast<std::size_t>(n) * M);
        gpu::linear(*ctx, normed.data(), n, b.mlp0, mlp.data());
        gpu::gelu_tanh(mlp.data(), mlp.size());
        gpu::linear(*ctx, mlp.data(), n, b.mlp2, proj.data());
        gpu::add_gated(hidden, proj.data(), NW, W, gate_mlp);
    }
};

DitHip::DitHip(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DitHip::~DitHip() = default;
std::size_t DitHip::device_bytes() const { return impl_->bytes; }
const DitShape& DitHip::shape() const { return impl_->shape; }

std::unique_ptr<DitHip> DitHip::Create(const std::filesystem::path& file, std::string* error) {
    try {
        DitWeights w;
        if (!DitWeights::FromFile(file, &w, error)) return nullptr;
        auto impl = std::make_unique<Impl>();
        Impl& m = *impl;
        m.ctx = gpu::Context::Create(error);
        if (!m.ctx) return nullptr;
        m.shape = w.shape;
        const DitShape& s = w.shape;
        const DitStemWeights& st = w.stem;
        gpu::make_linear(&m.t0, st.t0_wt, st.t0_b, s.time_freq, s.width, false);
        gpu::make_linear(&m.t2, st.t2_wt, st.t2_b, s.width, s.width, false);
        gpu::make_linear(&m.ada, st.ada_wt, st.ada_b, s.width, 6 * s.width, false);
        gpu::make_linear(&m.in_layer, st.in_wt, st.in_b, s.latent, s.io, false);
        gpu::make_linear(&m.out_layer, st.out_wt, st.out_b, s.io, s.latent, false);
        for (int i = 0; i < 2; ++i) {
            upload_io(&m.input[i], st.input[i], s.width);
            upload_io(&m.output[i], st.output[i], s.width);
        }
        m.blocks.resize(static_cast<std::size_t>(s.layers));
        const int W = s.width;
        for (int l = 0; l < s.layers; ++l) {
            DitBlockWeights b;
            if (!w.load_block(l, &b, error)) return nullptr;
            BlockDev& d = m.blocks[static_cast<std::size_t>(l)];
            d.modulation.upload(b.modulation);
            d.norm2_w.upload(b.norm2_w);
            d.norm2_b.upload(b.norm2_b);
            d.q_gamma.upload(b.q_gamma);
            d.k_gamma.upload(b.k_gamma);
            gpu::make_linear(&d.qkv, b.qkv_wt, b.qkv_b, W, 3 * W, true);
            gpu::make_linear(&d.self_out, b.self_out_wt, b.self_out_b, W, W, true);
            gpu::make_linear(&d.cq, b.cq_wt, b.cq_b, W, W, true);
            gpu::make_linear(&d.ckv, b.ckv_wt, b.ckv_b, s.cond_dim, 2 * W, true);
            gpu::make_linear(&d.cross_out, b.cross_out_wt, b.cross_out_b, W, W, true);
            gpu::make_linear(&d.mlp0, b.mlp0_wt, b.mlp0_b, W, s.mlp, true);
            gpu::make_linear(&d.mlp2, b.mlp2_wt, b.mlp2_b, s.mlp, W, true);
            // Zero condition: K = k_bias, V = v_bias for every key -> output v_bias.
            gpu::F32 vb, out(static_cast<std::size_t>(W));
            vb.upload(b.ckv_b.data() + W, static_cast<std::size_t>(W));
            gpu::linear(*m.ctx, vb.data(), 1, d.cross_out, out.data());
            d.neg_cross = std::move(out);
            m.bytes += d.qkv.bytes() + d.self_out.bytes() + d.cq.bytes() + d.ckv.bytes() + d.cross_out.bytes() +
                       d.mlp0.bytes() + d.mlp2.bytes();
        }
        gpu::synchronize();
        return std::unique_ptr<DitHip>(new DitHip(std::move(impl)));
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return nullptr;
    }
}

bool DitHip::SetCondition(const float* cond, int tokens, std::string* error) {
    try {
        Impl& m = *impl_;
        gpu::F32 c;
        c.upload(cond, static_cast<std::size_t>(tokens) * m.shape.cond_dim);
        for (BlockDev& b : m.blocks) {
            b.kv_cache.resize(static_cast<std::size_t>(tokens) * 2 * m.shape.width);
            gpu::linear(*m.ctx, c.data(), tokens, b.ckv, b.kv_cache.data());
        }
        m.cond_tokens = tokens;
        gpu::synchronize();
        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
}

bool DitHip::Forward(const float* x, const std::vector<Coord>& coords, float t, bool negative, std::vector<float>* v,
                     DitTrace* trace, std::string* error, const DitForwardOptions& options) {
    try {
        Impl& m = *impl_;
        const DitShape& s = m.shape;
        if (!negative && m.cond_tokens == 0) {
            if (error) *error = "Hi3D DiT: SetCondition first";
            return false;
        }
        const int n = static_cast<int>(coords.size()), W = s.width;
        {
            gpu::ProfileScope prof("host: voxel tables + RoPE (new coordinates only)");
            m.PrepareCoords(coords);
        }
        const int nc = static_cast<int>(m.down.coords.size());
        // Time embedding, its SiLU (IO blocks) and the shared modulation.
        gpu::F32 sinus, temb(static_cast<std::size_t>(W)), h(static_cast<std::size_t>(W)), mod(6 * static_cast<std::size_t>(W));
        sinus.upload(trellis2::timestep_embedding(t, s.time_freq));
        gpu::linear(*m.ctx, sinus.data(), 1, m.t0, h.data());
        gpu::silu(h.data(), h.size());
        gpu::linear(*m.ctx, h.data(), 1, m.t2, temb.data());
        gpu::copy(h.data(), temb.data(), h.size());
        gpu::silu(h.data(), h.size());        // h = SiLU(t_emb)
        gpu::linear(*m.ctx, h.data(), 1, m.ada, mod.data());
        // Input path.
        gpu::F32 xd, a(static_cast<std::size_t>(n) * s.io), skip0, coarse(static_cast<std::size_t>(nc) * s.io), skip1;
        xd.upload(x, static_cast<std::size_t>(n) * s.latent);
        gpu::linear(*m.ctx, xd.data(), n, m.in_layer, a.data());
        m.IoBlock(m.input[0], a.data(), n, m.nbr_fine.data(), h, &skip0);
        gpu::scatter_mean(skip0.data(), s.io, m.inverse.data(), n, m.inv_count.data(), nc, coarse.data());
        m.IoBlock(m.input[1], coarse.data(), nc, m.nbr_coarse.data(), h, &skip1);
        gpu::F32 hidden(skip1.size());
        gpu::copy(hidden.data(), skip1.data(), hidden.size());
        if (trace) {
            trace->coarse_coords = m.down.coords;
            trace->block0_in = hidden.download();
            trace->mod = mod.download();
        }
        const int layers = options.layer_limit >= 0 ? std::min(options.layer_limit, s.layers) : s.layers;
        for (int l = 0; l < layers; ++l) {
            m.Block(m.blocks[static_cast<std::size_t>(l)], hidden.data(), nc, mod.data(), negative);
            if (trace && l == 0) trace->block0_out = hidden.download();
        }
        if (options.layer_limit >= 0 && options.stop_after_blocks) {
            if (v) v->clear();
            return true;
        }
        // Out path.
        gpu::F32 cat(static_cast<std::size_t>(nc) * 2 * W), up(static_cast<std::size_t>(n) * 2 * W), o0, o1;
        gpu::copy_columns(cat.data(), 2 * W, 0, hidden.data(), W, nc);
        gpu::copy_columns(cat.data(), 2 * W, W, skip1.data(), W, nc);
        gpu::gather_rows(cat.data(), 2 * W, m.inverse.data(), n, up.data());
        cat.reset();
        m.IoBlock(m.output[0], up.data(), n, m.nbr_fine.data(), h, &o0);
        up.reset();
        gpu::F32 cat2(static_cast<std::size_t>(n) * 2 * s.io);
        gpu::copy_columns(cat2.data(), 2 * s.io, 0, o0.data(), s.io, n);
        gpu::copy_columns(cat2.data(), 2 * s.io, s.io, skip0.data(), s.io, n);
        m.IoBlock(m.output[1], cat2.data(), n, m.nbr_fine.data(), h, &o1);
        gpu::layer_norm(o1.data(), n, s.io, nullptr, nullptr, DitConfig::final_norm_eps, o1.data());
        gpu::F32 out(static_cast<std::size_t>(n) * s.latent);
        gpu::linear(*m.ctx, o1.data(), n, m.out_layer, out.data());
        *v = out.download();
        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
}

}  // namespace gufo::hi3d
