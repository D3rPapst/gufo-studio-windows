// Hi3D: flow transformer, FP32 CPU reference (see dit.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include "src/models/hi3d/dit.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "src/models/trellis2/scheduler.hpp"
#include "src/models/wan22/tensor_file.hpp"

namespace gufo::hi3d {
namespace {

using models::wan22::TensorFile;

// Reads a [rows, cols] matrix (any float dtype) and stores it transposed.
bool read_t(const TensorFile& tf, const std::string& name, std::size_t rows, std::size_t cols, std::vector<float>* out,
            std::string* error) {
    std::vector<float> m;
    if (!tf.ReadF32(name, rows * cols, &m, error)) return false;
    *out = transpose(m.data(), rows, cols);
    return true;
}

bool read_v(const TensorFile& tf, const std::string& name, std::size_t count, std::vector<float>* out,
            std::string* error) {
    return tf.ReadF32(name, count, out, error);
}

bool read_io_block(const TensorFile& tf, const std::string& p, const IoBlockShape& shape, int width,
                   IoBlockWeights* b, std::string* error) {
    b->channels = shape.channels;
    b->out_channels = shape.out_channels;
    b->hidden = shape.hidden();
    b->downsample = shape.downsample;
    b->upsample = shape.upsample;
    const auto C = static_cast<std::size_t>(b->channels), O = static_cast<std::size_t>(b->out_channels),
               H = static_cast<std::size_t>(b->hidden), W = static_cast<std::size_t>(width);
    if (!read_v(tf, p + "norm1.weight", C, &b->norm1_w, error) || !read_v(tf, p + "norm1.bias", C, &b->norm1_b, error) ||
        !read_t(tf, p + "conv1.conv.weight", H, 27 * C, &b->conv1_wt, error) ||
        !read_v(tf, p + "conv1.conv.bias", H, &b->conv1_b, error) ||
        !read_t(tf, p + "conv2.conv.weight", H, 27 * H, &b->conv2_wt, error) ||
        !read_v(tf, p + "conv2.conv.bias", H, &b->conv2_b, error) ||
        !read_t(tf, p + "emb_layers.1.weight", 2 * H, W, &b->emb_wt, error) ||
        !read_v(tf, p + "emb_layers.1.bias", 2 * H, &b->emb_b, error) ||
        !read_t(tf, p + "linear.weight", O, H, &b->lin_wt, error) || !read_v(tf, p + "linear.bias", O, &b->lin_b, error))
        return false;
    if (C != O) {
        if (!read_t(tf, p + "skip_connection.weight", O, C, &b->skip_wt, error) ||
            !read_v(tf, p + "skip_connection.bias", O, &b->skip_b, error))
            return false;
    }
    return true;
}

std::uint64_t rng_state;
float uniform() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    const std::uint64_t r = rng_state * 0x2545F4914F6CDD1DULL;
    return static_cast<float>(static_cast<double>(r >> 11) / 9007199254740992.0) * 2.f - 1.f;
}
void fill(std::vector<float>* v, std::size_t n, float s) {
    v->resize(n);
    for (auto& x : *v) x = uniform() * s;
}
void random_io(IoBlockWeights* b, const IoBlockShape& shape, int width, float s) {
    b->channels = shape.channels;
    b->out_channels = shape.out_channels;
    b->hidden = shape.hidden();
    b->downsample = shape.downsample;
    b->upsample = shape.upsample;
    const auto C = static_cast<std::size_t>(b->channels), O = static_cast<std::size_t>(b->out_channels),
               H = static_cast<std::size_t>(b->hidden), W = static_cast<std::size_t>(width);
    b->norm1_w.assign(C, 1.f);
    fill(&b->norm1_b, C, s);
    fill(&b->conv1_wt, 27 * C * H, s);
    fill(&b->conv1_b, H, s);
    fill(&b->conv2_wt, 27 * H * H, s);
    fill(&b->conv2_b, H, s);
    fill(&b->emb_wt, W * 2 * H, s);
    fill(&b->emb_b, 2 * H, s);
    fill(&b->lin_wt, H * O, s);
    fill(&b->lin_b, O, s);
    if (C != O) {
        fill(&b->skip_wt, C * O, s);
        fill(&b->skip_b, O, s);
    } else {
        b->skip_wt.clear();
        b->skip_b.clear();
    }
}

// IO shapes scaled to a test DiT: io / width keep the published ratios.
IoBlockShape scaled(const IoBlockShape& s, const DitShape& d) {
    auto map = [&](int c) {
        if (c == DitConfig::io_channels) return d.io;
        if (c == DitConfig::width) return d.width;
        if (c == 2 * DitConfig::width) return 2 * d.width;
        if (c == 2 * DitConfig::io_channels) return 2 * d.io;
        return c;
    };
    return IoBlockShape{map(s.channels), map(s.out_channels), s.downsample, s.upsample};
}

// SparseResBlock3d.forward. `x` [n, channels] at `coords` (after any resampling,
// which the caller applies), t_emb [width] (SiLU is applied here). Output [n, out].
void io_block(const IoBlockWeights& b, const float* x, int n, const std::vector<std::int32_t>& nbr,
              const std::vector<float>& t_emb, int width, std::vector<float>* out) {
    const int C = b.channels, H = b.hidden, O = b.out_channels;
    std::vector<float> e(t_emb);
    silu(e.data(), e.size());
    std::vector<float> ss(2 * static_cast<std::size_t>(H));
    gemm(e.data(), 1, width, b.emb_wt.data(), b.emb_b.data(), 2 * H, ss.data());
    const float* scale = ss.data();
    const float* shift = ss.data() + H;
    std::vector<float> h(static_cast<std::size_t>(n) * C), h1(static_cast<std::size_t>(n) * H),
        h2(static_cast<std::size_t>(n) * H);
    layer_norm(x, n, C, b.norm1_w.data(), b.norm1_b.data(), DitConfig::block_norm_eps, h.data());
    silu(h.data(), h.size());
    sparse_conv3(h.data(), n, C, nbr.data(), b.conv1_wt.data(), b.conv1_b.data(), H, h1.data());
    layer_norm(h1.data(), n, H, nullptr, nullptr, DitConfig::block_norm_eps, h2.data());
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < H; ++c) {
            float& v = h2[static_cast<std::size_t>(i) * H + c];
            v = v * (1.f + scale[c]) + shift[c];
        }
    silu(h2.data(), h2.size());
    sparse_conv3(h2.data(), n, H, nbr.data(), b.conv2_wt.data(), b.conv2_b.data(), H, h1.data());
    silu(h1.data(), h1.size());
    out->resize(static_cast<std::size_t>(n) * O);
    if (b.skip_wt.empty()) std::memcpy(out->data(), x, sizeof(float) * out->size());
    else gemm(x, n, C, b.skip_wt.data(), b.skip_b.data(), O, out->data());
    gemm(h1.data(), n, H, b.lin_wt.data(), b.lin_b.data(), O, out->data(), /*accumulate=*/true);
}

void apply_rope(float* v, const float* cs, const float* sn, int pairs) {
    for (int p = 0; p < pairs; ++p) {
        const float a = v[2 * p], b = v[2 * p + 1];
        v[2 * p] = a * cs[p] - b * sn[p];
        v[2 * p + 1] = a * sn[p] + b * cs[p];
    }
}

}  // namespace

bool DitWeights::FromFile(const std::filesystem::path& file, DitWeights* out, std::string* error) {
    auto tf = std::make_shared<TensorFile>();
    if (!tf->Open(file, error)) return false;
    if (!tf->Has("input_layer.weight") || !tf->Has("blocks.0.self_attn.to_qkv.weight")) {
        if (error) *error = "not a Hi3D transformer file (input_layer / blocks.0 missing): " + file.string();
        return false;
    }
    out->shape = DitShape{};
    const DitShape& s = out->shape;
    const auto W = static_cast<std::size_t>(s.width), M = static_cast<std::size_t>(s.mlp),
               C = static_cast<std::size_t>(s.cond_dim), L = static_cast<std::size_t>(s.latent),
               IO = static_cast<std::size_t>(s.io);
    DitStemWeights& st = out->stem;
    if (!read_t(*tf, "t_embedder.mlp.0.weight", W, static_cast<std::size_t>(s.time_freq), &st.t0_wt, error) ||
        !read_v(*tf, "t_embedder.mlp.0.bias", W, &st.t0_b, error) ||
        !read_t(*tf, "t_embedder.mlp.2.weight", W, W, &st.t2_wt, error) ||
        !read_v(*tf, "t_embedder.mlp.2.bias", W, &st.t2_b, error) ||
        !read_t(*tf, "adaLN_modulation.1.weight", 6 * W, W, &st.ada_wt, error) ||
        !read_v(*tf, "adaLN_modulation.1.bias", 6 * W, &st.ada_b, error) ||
        !read_t(*tf, "input_layer.weight", IO, L, &st.in_wt, error) ||
        !read_v(*tf, "input_layer.bias", IO, &st.in_b, error) ||
        !read_t(*tf, "out_layer.weight", L, IO, &st.out_wt, error) || !read_v(*tf, "out_layer.bias", L, &st.out_b, error))
        return false;
    for (int i = 0; i < 2; ++i) {
        if (!read_io_block(*tf, "input_blocks." + std::to_string(i) + ".", kInputBlocks[i], s.width, &st.input[i], error) ||
            !read_io_block(*tf, "out_blocks." + std::to_string(i) + ".", kOutBlocks[i], s.width, &st.output[i], error))
            return false;
    }
    out->load_block = [tf, W, M, C](int layer, DitBlockWeights* b, std::string* err) {
        const std::string p = "blocks." + std::to_string(layer) + ".";
        const TensorFile& f = *tf;
        return read_v(f, p + "modulation", 6 * W, &b->modulation, err) && read_v(f, p + "norm2.weight", W, &b->norm2_w, err) &&
               read_v(f, p + "norm2.bias", W, &b->norm2_b, err) &&
               read_t(f, p + "self_attn.to_qkv.weight", 3 * W, W, &b->qkv_wt, err) &&
               read_v(f, p + "self_attn.to_qkv.bias", 3 * W, &b->qkv_b, err) &&
               read_v(f, p + "self_attn.q_rms_norm.gamma", W, &b->q_gamma, err) &&
               read_v(f, p + "self_attn.k_rms_norm.gamma", W, &b->k_gamma, err) &&
               read_t(f, p + "self_attn.to_out.weight", W, W, &b->self_out_wt, err) &&
               read_v(f, p + "self_attn.to_out.bias", W, &b->self_out_b, err) &&
               read_t(f, p + "cross_attn.to_q.weight", W, W, &b->cq_wt, err) &&
               read_v(f, p + "cross_attn.to_q.bias", W, &b->cq_b, err) &&
               read_t(f, p + "cross_attn.to_kv.weight", 2 * W, C, &b->ckv_wt, err) &&
               read_v(f, p + "cross_attn.to_kv.bias", 2 * W, &b->ckv_b, err) &&
               read_t(f, p + "cross_attn.to_out.weight", W, W, &b->cross_out_wt, err) &&
               read_v(f, p + "cross_attn.to_out.bias", W, &b->cross_out_b, err) &&
               read_t(f, p + "mlp.mlp.0.weight", M, W, &b->mlp0_wt, err) && read_v(f, p + "mlp.mlp.0.bias", M, &b->mlp0_b, err) &&
               read_t(f, p + "mlp.mlp.2.weight", W, M, &b->mlp2_wt, err) && read_v(f, p + "mlp.mlp.2.bias", W, &b->mlp2_b, err);
    };
    return true;
}

DitWeights DitWeights::Random(const DitShape& shape, std::uint32_t seed, float s) {
    DitWeights w;
    w.shape = shape;
    rng_state = seed * 0x9E3779B97F4A7C15ULL + 11;
    const auto W = static_cast<std::size_t>(shape.width), M = static_cast<std::size_t>(shape.mlp),
               C = static_cast<std::size_t>(shape.cond_dim), L = static_cast<std::size_t>(shape.latent),
               IO = static_cast<std::size_t>(shape.io);
    DitStemWeights& st = w.stem;
    fill(&st.t0_wt, static_cast<std::size_t>(shape.time_freq) * W, s);
    fill(&st.t0_b, W, s);
    fill(&st.t2_wt, W * W, s);
    fill(&st.t2_b, W, s);
    fill(&st.ada_wt, W * 6 * W, s);
    fill(&st.ada_b, 6 * W, s);
    fill(&st.in_wt, L * IO, s);
    fill(&st.in_b, IO, s);
    fill(&st.out_wt, IO * L, s);
    fill(&st.out_b, L, s);
    for (int i = 0; i < 2; ++i) {
        random_io(&st.input[i], scaled(kInputBlocks[i], shape), shape.width, s);
        random_io(&st.output[i], scaled(kOutBlocks[i], shape), shape.width, s);
    }
    auto blocks = std::make_shared<std::vector<DitBlockWeights>>(static_cast<std::size_t>(shape.layers));
    for (auto& b : *blocks) {
        fill(&b.modulation, 6 * W, s);
        b.norm2_w.assign(W, 1.f);
        fill(&b.norm2_b, W, s);
        fill(&b.qkv_wt, W * 3 * W, s);
        fill(&b.qkv_b, 3 * W, s);
        fill(&b.q_gamma, W, 1.f);
        fill(&b.k_gamma, W, 1.f);
        fill(&b.self_out_wt, W * W, s);
        fill(&b.self_out_b, W, s);
        fill(&b.cq_wt, W * W, s);
        fill(&b.cq_b, W, s);
        fill(&b.ckv_wt, C * 2 * W, s);
        fill(&b.ckv_b, 2 * W, s);
        fill(&b.cross_out_wt, W * W, s);
        fill(&b.cross_out_b, W, s);
        fill(&b.mlp0_wt, W * M, s);
        fill(&b.mlp0_b, M, s);
        fill(&b.mlp2_wt, M * W, s);
        fill(&b.mlp2_b, W, s);
    }
    w.load_block = [blocks](int layer, DitBlockWeights* out, std::string*) {
        *out = (*blocks)[static_cast<std::size_t>(layer)];
        return true;
    };
    return w;
}

std::vector<float> dit_time_embedding(const DitWeights& w, float t) {
    const DitShape& s = w.shape;
    const std::vector<float> sinus = trellis2::timestep_embedding(t, s.time_freq);
    std::vector<float> h(static_cast<std::size_t>(s.width)), e(static_cast<std::size_t>(s.width));
    gemm(sinus.data(), 1, s.time_freq, w.stem.t0_wt.data(), w.stem.t0_b.data(), s.width, h.data());
    silu(h.data(), h.size());
    gemm(h.data(), 1, s.width, w.stem.t2_wt.data(), w.stem.t2_b.data(), s.width, e.data());
    return e;
}

std::vector<float> dit_modulation(const DitWeights& w, const std::vector<float>& t_emb) {
    const int W = w.shape.width;
    std::vector<float> e(t_emb), mod(6 * static_cast<std::size_t>(W));
    silu(e.data(), e.size());
    gemm(e.data(), 1, W, w.stem.ada_wt.data(), w.stem.ada_b.data(), 6 * W, mod.data());
    return mod;
}

std::vector<float> rope_frequencies(int freq_dim, int max_coord) {
    std::vector<float> f(static_cast<std::size_t>(freq_dim));
    for (int j = 0; j < freq_dim; ++j) {
        const float e = static_cast<float>(j) / static_cast<float>(freq_dim);
        f[static_cast<std::size_t>(j)] = 1.f / std::pow(DitConfig::rope_base, e);
    }
    if (max_coord < DitConfig::rope_train_length) return f;
    const float train = static_cast<float>(DitConfig::rope_train_length);
    const float infer = static_cast<float>((DitConfig::rope_train_length + max_coord) / 2);
    const float two_pi = static_cast<float>(2.0 * 3.14159265358979323846);
    for (float& v : f) {
        const float wl = v * train / two_pi;
        float ratio = (wl - 1.f) / (DitConfig::rope_threshold - 1.f);
        ratio = ratio + (1.f - ratio) * train / infer;
        if (wl > DitConfig::rope_threshold) ratio = 1.f;
        if (wl < 1.f) ratio = train / infer;
        v *= ratio;
    }
    return f;
}

bool dit_block_cpu(const DitShape& s, const DitBlockWeights& b, float* hidden, const std::vector<Coord>& coords,
                   const float* mod, const float* cond, int cond_tokens, std::string* error) {
    const int N = static_cast<int>(coords.size()), W = s.width, H = s.heads, D = s.head_dim(), M = s.mlp, C = s.cond_dim;
    if (D % 6 != 0) {
        if (error) *error = "head_dim must split into 3 axes of complex pairs";
        return false;
    }
    const std::size_t NW = static_cast<std::size_t>(N) * W;
    std::vector<float> bmod(6 * static_cast<std::size_t>(W));
    for (std::size_t i = 0; i < bmod.size(); ++i) bmod[i] = mod[i] + b.modulation[i];
    const float* shift_msa = bmod.data();
    const float* scale_msa = bmod.data() + W;
    const float* gate_msa = bmod.data() + 2 * W;
    const float* shift_mlp = bmod.data() + 3 * W;
    const float* scale_mlp = bmod.data() + 4 * W;
    const float* gate_mlp = bmod.data() + 5 * W;

    // RoPE tables [N, D/2]: pair p -> axis p / fd, frequency p % fd.
    const int fd = D / 6, pairs = D / 2;
    int max_coord = 0;
    for (const Coord& c : coords) max_coord = std::max({max_coord, c.x, c.y, c.z});
    const std::vector<float> freqs = rope_frequencies(fd, max_coord);
    std::vector<float> cs(static_cast<std::size_t>(N) * pairs), sn(static_cast<std::size_t>(N) * pairs);
    for (int i = 0; i < N; ++i) {
        const int axis_c[3] = {coords[static_cast<std::size_t>(i)].x, coords[static_cast<std::size_t>(i)].y,
                               coords[static_cast<std::size_t>(i)].z};
        for (int p = 0; p < pairs; ++p) {
            const float angle = static_cast<float>(axis_c[p / fd]) * freqs[static_cast<std::size_t>(p % fd)];
            cs[static_cast<std::size_t>(i) * pairs + p] = static_cast<float>(std::cos(static_cast<double>(angle)));
            sn[static_cast<std::size_t>(i) * pairs + p] = static_cast<float>(std::sin(static_cast<double>(angle)));
        }
    }

    std::vector<float> normed(NW), qkv(static_cast<std::size_t>(N) * 3 * W), attn(NW), proj(NW);
    // Self-attention branch.
    layer_norm(hidden, N, W, nullptr, nullptr, DitConfig::block_norm_eps, normed.data());
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < W; ++c) {
            float& v = normed[static_cast<std::size_t>(i) * W + c];
            v = v * (1.f + scale_msa[c]) + shift_msa[c];
        }
    gemm(normed.data(), N, W, b.qkv_wt.data(), b.qkv_b.data(), 3 * W, qkv.data());
    const float rms_scale = std::sqrt(static_cast<float>(D));
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float* row = qkv.data() + static_cast<std::size_t>(i) * 3 * W;
        for (int part = 0; part < 2; ++part) {
            const float* gamma = part == 0 ? b.q_gamma.data() : b.k_gamma.data();
            for (int h = 0; h < H; ++h) {
                float* v = row + static_cast<std::size_t>(part) * W + static_cast<std::size_t>(h) * D;
                apply_rope(v, cs.data() + static_cast<std::size_t>(i) * pairs, sn.data() + static_cast<std::size_t>(i) * pairs,
                           pairs);
                double sq = 0;
                for (int c = 0; c < D; ++c) sq += static_cast<double>(v[c]) * v[c];
                const float inv = static_cast<float>(1.0 / std::max(std::sqrt(sq), 1e-12));
                for (int c = 0; c < D; ++c) v[c] = v[c] * inv * gamma[static_cast<std::size_t>(h) * D + c] * rms_scale;
            }
        }
    }
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    attention(qkv.data(), N, 3 * W, qkv.data() + W, qkv.data() + 2 * W, N, 3 * W, H, D, scale, attn.data(), W);
    gemm(attn.data(), N, W, b.self_out_wt.data(), b.self_out_b.data(), W, proj.data());
    for (std::size_t i = 0; i < NW; ++i) hidden[i] += gate_msa[i % static_cast<std::size_t>(W)] * proj[i];
    // Cross-attention branch (norm2 affine, no modulation, no qk norm).
    layer_norm(hidden, N, W, b.norm2_w.data(), b.norm2_b.data(), DitConfig::block_norm_eps, normed.data());
    gemm(normed.data(), N, W, b.cq_wt.data(), b.cq_b.data(), W, attn.data());
    std::vector<float> kv(static_cast<std::size_t>(cond_tokens) * 2 * W);
    gemm(cond, cond_tokens, C, b.ckv_wt.data(), b.ckv_b.data(), 2 * W, kv.data());
    attention(attn.data(), N, W, kv.data(), kv.data() + W, cond_tokens, 2 * W, H, D, scale, proj.data(), W);
    gemm(proj.data(), N, W, b.cross_out_wt.data(), b.cross_out_b.data(), W, attn.data());
    for (std::size_t i = 0; i < NW; ++i) hidden[i] += attn[i];
    // MLP branch.
    layer_norm(hidden, N, W, nullptr, nullptr, DitConfig::block_norm_eps, normed.data());
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < W; ++c) {
            float& v = normed[static_cast<std::size_t>(i) * W + c];
            v = v * (1.f + scale_mlp[c]) + shift_mlp[c];
        }
    std::vector<float> mlp(static_cast<std::size_t>(N) * M);
    gemm(normed.data(), N, W, b.mlp0_wt.data(), b.mlp0_b.data(), M, mlp.data());
    gelu_tanh(mlp.data(), mlp.size());
    gemm(mlp.data(), N, M, b.mlp2_wt.data(), b.mlp2_b.data(), W, proj.data());
    for (std::size_t i = 0; i < NW; ++i) hidden[i] += gate_mlp[i % static_cast<std::size_t>(W)] * proj[i];
    return true;
}

bool dit_forward_cpu(const DitWeights& w, const float* x, const std::vector<Coord>& coords, const float* cond,
                     int cond_tokens, float t, std::vector<float>* v, DitTrace* trace, std::string* error,
                     const DitForwardOptions& options) {
    const DitShape& s = w.shape;
    if (!w.load_block) {
        if (error) *error = "Hi3D DiT weights not loaded";
        return false;
    }
    const int n = static_cast<int>(coords.size()), W = s.width;
    const std::vector<float> t_emb = dit_time_embedding(w, t);
    const std::vector<std::int32_t> nbr_fine = neighbour_table(coords);

    // input_layer (F32) and input_blocks.0 at the structure resolution.
    std::vector<float> h(static_cast<std::size_t>(n) * s.io), skip0, skip1;
    gemm(x, n, s.latent, w.stem.in_wt.data(), w.stem.in_b.data(), s.io, h.data());
    io_block(w.stem.input[0], h.data(), n, nbr_fine, t_emb, W, &skip0);
    // input_blocks.1: downsample first, then the block on the coarse voxels.
    const Downsampled down = downsample_coords(coords);
    const int nc = static_cast<int>(down.coords.size());
    std::vector<float> coarse(static_cast<std::size_t>(nc) * s.io);
    downsample_feats(skip0.data(), s.io, down, coarse.data());
    const std::vector<std::int32_t> nbr_coarse = neighbour_table(down.coords);
    io_block(w.stem.input[1], coarse.data(), nc, nbr_coarse, t_emb, W, &skip1);

    const std::vector<float> mod = dit_modulation(w, t_emb);
    std::vector<float> hidden = skip1;
    if (trace) {
        trace->coarse_coords = down.coords;
        trace->block0_in = hidden;
        trace->mod = mod;
    }
    const int layers = options.layer_limit >= 0 ? std::min(options.layer_limit, s.layers) : s.layers;
    DitBlockWeights b;
    for (int layer = 0; layer < layers; ++layer) {
        if (!w.load_block(layer, &b, error)) return false;
        if (!dit_block_cpu(s, b, hidden.data(), down.coords, mod.data(), cond, cond_tokens, error)) return false;
        if (trace && layer == 0) trace->block0_out = hidden;
    }
    if (options.layer_limit >= 0 && options.stop_after_blocks) {
        if (v) v->clear();
        return true;
    }

    // out_blocks.0: [hidden | skip1] (2 * width) on the coarse voxels, upsampled, -> io.
    std::vector<float> cat(static_cast<std::size_t>(nc) * 2 * W);
    for (int i = 0; i < nc; ++i) {
        std::memcpy(cat.data() + static_cast<std::size_t>(i) * 2 * W, hidden.data() + static_cast<std::size_t>(i) * W,
                    sizeof(float) * static_cast<std::size_t>(W));
        std::memcpy(cat.data() + static_cast<std::size_t>(i) * 2 * W + W, skip1.data() + static_cast<std::size_t>(i) * W,
                    sizeof(float) * static_cast<std::size_t>(W));
    }
    std::vector<float> up(static_cast<std::size_t>(n) * 2 * W), o0, o1;
    upsample_feats(cat.data(), 2 * W, down.inverse, up.data());
    cat.clear();
    cat.shrink_to_fit();
    io_block(w.stem.output[0], up.data(), n, nbr_fine, t_emb, W, &o0);
    up.clear();
    up.shrink_to_fit();
    // out_blocks.1: [o0 | skip0] (2 * io) -> io.
    std::vector<float> cat2(static_cast<std::size_t>(n) * 2 * s.io);
    for (int i = 0; i < n; ++i) {
        std::memcpy(cat2.data() + static_cast<std::size_t>(i) * 2 * s.io, o0.data() + static_cast<std::size_t>(i) * s.io,
                    sizeof(float) * static_cast<std::size_t>(s.io));
        std::memcpy(cat2.data() + static_cast<std::size_t>(i) * 2 * s.io + s.io,
                    skip0.data() + static_cast<std::size_t>(i) * s.io, sizeof(float) * static_cast<std::size_t>(s.io));
    }
    io_block(w.stem.output[1], cat2.data(), n, nbr_fine, t_emb, W, &o1);
    layer_norm(o1.data(), n, s.io, nullptr, nullptr, DitConfig::final_norm_eps, o1.data());
    v->resize(static_cast<std::size_t>(n) * s.latent);
    gemm(o1.data(), n, s.io, w.stem.out_wt.data(), w.stem.out_b.data(), s.latent, v->data());
    return true;
}

}  // namespace gufo::hi3d
