// Hi3D: image conditioning, FP32 CPU reference (see encoder.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include "src/models/hi3d/encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "src/models/hi3d/ops_cpu.hpp"
#include "src/models/trellis2/preprocess.hpp"
#include "src/models/wan22/tensor_file.hpp"

namespace gufo::hi3d {
namespace {

using models::wan22::TensorFile;
using C = EncoderConfig;

bool rd(const TensorFile& tf, const std::string& name, std::size_t count, std::vector<float>* out, std::string* error) {
    return tf.ReadF32(name, count, out, error);
}
bool rd_t(const TensorFile& tf, const std::string& name, std::size_t rows, std::size_t cols, std::vector<float>* out,
          std::string* error) {
    std::vector<float> m;
    if (!tf.ReadF32(name, rows * cols, &m, error)) return false;
    *out = transpose(m.data(), rows, cols);
    return true;
}
// q / k / v [W, W] each -> fused transposed [W, 3W].
bool rd_qkv(const TensorFile& tf, const std::string& q, const std::string& k, const std::string& v,
            const std::string& suffix_w, const std::string& suffix_b, VitWeights::Layer* l, std::string* error) {
    const std::size_t W = C::width;
    std::vector<float> fused(3 * W * W), part, bias(3 * W), pb;
    const std::string names[3] = {q, k, v};
    for (int i = 0; i < 3; ++i) {
        if (!tf.ReadF32(names[i] + suffix_w, W * W, &part, error) || !tf.ReadF32(names[i] + suffix_b, W, &pb, error))
            return false;
        std::memcpy(fused.data() + static_cast<std::size_t>(i) * W * W, part.data(), sizeof(float) * W * W);
        std::memcpy(bias.data() + static_cast<std::size_t>(i) * W, pb.data(), sizeof(float) * W);
    }
    l->qkv_wt = transpose(fused.data(), 3 * W, W);
    l->qkv_b = std::move(bias);
    return true;
}

double cubic1(double x, double a) { return ((a + 2) * x - (a + 3)) * x * x + 1; }
double cubic2(double x, double a) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; }

}  // namespace

std::vector<float> interpolate_positions(const std::vector<float>& table, int n, int m, int width) {
    std::vector<float> out((1 + static_cast<std::size_t>(m) * m) * width);
    std::memcpy(out.data(), table.data(), sizeof(float) * static_cast<std::size_t>(width));
    // transformers >= 4.46 (pyproject: >=4.46,<5, weights verified on 4.46.3) calls F.interpolate with
    // size = (m, m), so torch uses scale = n / m. Older releases passed
    // scale_factor = (m + 0.1) / n instead; that gave rel L2 0.054 on the DINOv2 tokens.
    const float inv = static_cast<float>(n) / static_cast<float>(m);
    const double A = -0.75;
    auto weights = [&](int o, int* base, double w[4]) {
        const float real = inv * (static_cast<float>(o) + 0.5f) - 0.5f;
        const int i = static_cast<int>(std::floor(real));
        const double t = static_cast<double>(real) - i;
        *base = i;
        w[0] = cubic2(t + 1.0, A);
        w[1] = cubic1(t, A);
        w[2] = cubic1(1.0 - t, A);
        w[3] = cubic2(2.0 - t, A);
    };
    auto clampi = [n](int i) { return std::max(0, std::min(n - 1, i)); };
    const float* grid = table.data() + width;
#pragma omp parallel for schedule(static)
    for (int oy = 0; oy < m; ++oy) {
        int by;
        double wy[4];
        weights(oy, &by, wy);
        for (int ox = 0; ox < m; ++ox) {
            int bx;
            double wx[4];
            weights(ox, &bx, wx);
            float* dst = out.data() + (1 + static_cast<std::size_t>(oy) * m + ox) * width;
            for (int c = 0; c < width; ++c) {
                double acc = 0;
                for (int j = 0; j < 4; ++j) {
                    const int yy = clampi(by - 1 + j);
                    double row = 0;
                    for (int i = 0; i < 4; ++i)
                        row += wx[i] * grid[(static_cast<std::size_t>(yy) * n + clampi(bx - 1 + i)) * width + c];
                    acc += wy[j] * row;
                }
                dst[c] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

bool load_dinov2(const std::filesystem::path& dir, VitWeights* w, std::string* error, int image) {
    TensorFile tf;
    if (!tf.Open(dir / "model.safetensors", error)) return false;
    const std::size_t W = C::width, M = C::mlp, P = 3 * C::patch * C::patch;
    w->clip = false;
    w->eps = C::dino_eps;
    w->grid = image / C::patch;
    std::vector<float> pos;
    const int n = C::dino_trained_grid;
    if (!rd_t(tf, "embeddings.patch_embeddings.projection.weight", W, P, &w->patch_wt, error) ||
        !rd(tf, "embeddings.patch_embeddings.projection.bias", W, &w->patch_b, error) ||
        !rd(tf, "embeddings.cls_token", W, &w->cls, error) ||
        !rd(tf, "embeddings.position_embeddings", (1 + static_cast<std::size_t>(n) * n) * W, &pos, error) ||
        !rd(tf, "layernorm.weight", W, &w->final_w, error) || !rd(tf, "layernorm.bias", W, &w->final_b, error))
        return false;
    w->pos = w->grid == n ? pos : interpolate_positions(pos, n, w->grid, C::width);
    w->layers.resize(C::layers);
    for (int i = 0; i < C::layers; ++i) {
        const std::string p = "encoder.layer." + std::to_string(i) + ".";
        VitWeights::Layer& l = w->layers[static_cast<std::size_t>(i)];
        const std::string a = p + "attention.attention.";
        if (!rd(tf, p + "norm1.weight", W, &l.ln1_w, error) || !rd(tf, p + "norm1.bias", W, &l.ln1_b, error) ||
            !rd_qkv(tf, a + "query", a + "key", a + "value", ".weight", ".bias", &l, error) ||
            !rd_t(tf, p + "attention.output.dense.weight", W, W, &l.out_wt, error) ||
            !rd(tf, p + "attention.output.dense.bias", W, &l.out_b, error) ||
            !rd(tf, p + "layer_scale1.lambda1", W, &l.ls1, error) || !rd(tf, p + "layer_scale2.lambda1", W, &l.ls2, error) ||
            !rd(tf, p + "norm2.weight", W, &l.ln2_w, error) || !rd(tf, p + "norm2.bias", W, &l.ln2_b, error) ||
            !rd_t(tf, p + "mlp.fc1.weight", M, W, &l.fc1_wt, error) || !rd(tf, p + "mlp.fc1.bias", M, &l.fc1_b, error) ||
            !rd_t(tf, p + "mlp.fc2.weight", W, M, &l.fc2_wt, error) || !rd(tf, p + "mlp.fc2.bias", W, &l.fc2_b, error))
            return false;
    }
    return true;
}

bool load_clip_vision(const std::filesystem::path& dir, VitWeights* w, std::string* error) {
    TensorFile tf;
    if (!tf.Open(dir / "model.safetensors", error)) return false;
    const std::size_t W = C::width, M = C::mlp, P = 3 * C::patch * C::patch;
    const int g = C::clip_size / C::patch;
    w->clip = true;
    w->eps = C::clip_eps;
    w->grid = g;
    const std::string v = "vision_model.";
    if (!rd_t(tf, v + "embeddings.patch_embedding.weight", W, P, &w->patch_wt, error) ||
        !rd(tf, v + "embeddings.class_embedding", W, &w->cls, error) ||
        !rd(tf, v + "embeddings.position_embedding.weight", (1 + static_cast<std::size_t>(g) * g) * W, &w->pos, error) ||
        !rd(tf, v + "pre_layrnorm.weight", W, &w->pre_w, error) || !rd(tf, v + "pre_layrnorm.bias", W, &w->pre_b, error) ||
        !rd(tf, v + "post_layernorm.weight", W, &w->final_w, error) ||
        !rd(tf, v + "post_layernorm.bias", W, &w->final_b, error))
        return false;
    w->patch_b.assign(W, 0.f);
    w->layers.resize(C::layers);
    for (int i = 0; i < C::layers; ++i) {
        const std::string p = v + "encoder.layers." + std::to_string(i) + ".";
        VitWeights::Layer& l = w->layers[static_cast<std::size_t>(i)];
        const std::string a = p + "self_attn.";
        if (!rd(tf, p + "layer_norm1.weight", W, &l.ln1_w, error) || !rd(tf, p + "layer_norm1.bias", W, &l.ln1_b, error) ||
            !rd_qkv(tf, a + "q_proj", a + "k_proj", a + "v_proj", ".weight", ".bias", &l, error) ||
            !rd_t(tf, a + "out_proj.weight", W, W, &l.out_wt, error) || !rd(tf, a + "out_proj.bias", W, &l.out_b, error) ||
            !rd(tf, p + "layer_norm2.weight", W, &l.ln2_w, error) || !rd(tf, p + "layer_norm2.bias", W, &l.ln2_b, error) ||
            !rd_t(tf, p + "mlp.fc1.weight", M, W, &l.fc1_wt, error) || !rd(tf, p + "mlp.fc1.bias", M, &l.fc1_b, error) ||
            !rd_t(tf, p + "mlp.fc2.weight", W, M, &l.fc2_wt, error) || !rd(tf, p + "mlp.fc2.bias", W, &l.fc2_b, error))
            return false;
    }
    return true;
}

std::vector<std::uint8_t> prepare_image(const std::uint8_t* rgba, int width, int height, int* side_out) {
    // Alpha bounding box (getbbox: alpha != 0).
    int x0 = width, y0 = height, x1 = -1, y1 = -1;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            if (rgba[(static_cast<std::size_t>(y) * width + x) * 4 + 3] != 0) {
                x0 = std::min(x0, x);
                y0 = std::min(y0, y);
                x1 = std::max(x1, x);
                y1 = std::max(y1, y);
            }
    int left = 0, upper = 0, side = 0, sw = width, sh = height;
    if (x1 < 0) {
        // No alpha: the whole image (PIL keeps it as is, not square yet).
        sw = width;
        sh = height;
    } else {
        const int w = x1 + 1 - x0, h = y1 + 1 - y0;
        side = std::max(w, h);
        left = x0 - (side - w) / 2;
        upper = y0 - (side - h) / 2;
        sw = sh = side;
    }
    // Composite over white: DIV255(out * (255 - a) + in * a).
    std::vector<std::uint8_t> white(static_cast<std::size_t>(sw) * sh * 3, 255);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < sw; ++x) {
            const int sx = left + x, sy = upper + y;
            if (sx < 0 || sy < 0 || sx >= width || sy >= height) continue;
            const std::uint8_t* px = rgba + (static_cast<std::size_t>(sy) * width + sx) * 4;
            const unsigned a = px[3];
            for (int c = 0; c < 3; ++c) {
                const unsigned t = 255u * (255u - a) + px[c] * a + 128u;
                white[(static_cast<std::size_t>(y) * sw + x) * 3 + c] = static_cast<std::uint8_t>(((t >> 8) + t) >> 8);
            }
        }
    const int big = static_cast<int>(static_cast<double>(std::max(sw, sh)) * static_cast<double>(C::subject_padding));
    std::vector<std::uint8_t> out(static_cast<std::size_t>(big) * big * 3, 255);
    const int ox = (big - sw) / 2, oy = (big - sh) / 2;
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < sw; ++x) {
            const int dx = ox + x, dy = oy + y;
            if (dx < 0 || dy < 0 || dx >= big || dy >= big) continue;
            for (int c = 0; c < 3; ++c)
                out[(static_cast<std::size_t>(dy) * big + dx) * 3 + c] = white[(static_cast<std::size_t>(y) * sw + x) * 3 + c];
        }
    *side_out = big;
    return out;
}

std::vector<float> dino_pixels(const std::vector<std::uint8_t>& rgb, int side, int size) {
    std::vector<float> out(3 * static_cast<std::size_t>(size) * size);
    const float scale = static_cast<float>(side) / static_cast<float>(size);
    auto src = [&](int o, int* i0, int* i1, float* l1) {
        float s = scale * (static_cast<float>(o) + 0.5f) - 0.5f;
        if (s < 0.f) s = 0.f;
        *i0 = static_cast<int>(s);
        *i1 = *i0 + (*i0 < side - 1 ? 1 : 0);
        *l1 = s - static_cast<float>(*i0);
    };
#pragma omp parallel for schedule(static)
    for (int y = 0; y < size; ++y) {
        int ya, yb, xa, xb;
        float ly, lx;
        src(y, &ya, &yb, &ly);
        for (int x = 0; x < size; ++x) {
            src(x, &xa, &xb, &lx);
            for (int c = 0; c < 3; ++c) {
                auto p = [&](int yy, int xx) {
                    return static_cast<float>(rgb[(static_cast<std::size_t>(yy) * side + xx) * 3 + c]) / 255.f;
                };
                const float v = (1.f - ly) * ((1.f - lx) * p(ya, xa) + lx * p(ya, xb)) +
                                ly * ((1.f - lx) * p(yb, xa) + lx * p(yb, xb));
                out[(static_cast<std::size_t>(c) * size + y) * size + x] = (v - C::dino_mean[c]) / C::dino_std[c];
            }
        }
    }
    return out;
}

std::vector<float> clip_pixels(const std::vector<std::uint8_t>& rgb, int side, int size) {
    const std::vector<std::uint8_t> r = trellis2::resize_pil_lanczos(rgb.data(), 3, side, side, size, size);
    std::vector<float> out(3 * static_cast<std::size_t>(size) * size);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x)
            for (int c = 0; c < 3; ++c)
                out[(static_cast<std::size_t>(c) * size + y) * size + x] =
                    (static_cast<float>(r[(static_cast<std::size_t>(y) * size + x) * 3 + c]) / 255.f - C::clip_mean[c]) /
                    C::clip_std[c];
    return out;
}

bool vit_forward_cpu(const VitWeights& w, const float* pixels, int size, std::vector<float>* tokens,
                     std::vector<float>* pooled, std::string* error) {
    const int g = size / C::patch, W = C::width, H = C::heads, D = W / H, M = C::mlp, P = 3 * C::patch * C::patch;
    if (g != w.grid) {
        if (error) *error = "ViT position table is for " + std::to_string(w.grid) + " patches per side, input has " + std::to_string(g);
        return false;
    }
    const int N = 1 + g * g;
    std::vector<float> rows(static_cast<std::size_t>(g) * g * P);
#pragma omp parallel for schedule(static)
    for (int py = 0; py < g; ++py)
        for (int px = 0; px < g; ++px) {
            float* r = rows.data() + (static_cast<std::size_t>(py) * g + px) * P;
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < C::patch; ++ky)
                    for (int kx = 0; kx < C::patch; ++kx)
                        r[(c * C::patch + ky) * C::patch + kx] =
                            pixels[(static_cast<std::size_t>(c) * size + py * C::patch + ky) * size + px * C::patch + kx];
        }
    std::vector<float> x(static_cast<std::size_t>(N) * W);
    gemm(rows.data(), g * g, P, w.patch_wt.data(), w.patch_b.data(), W, x.data() + W);
    std::memcpy(x.data(), w.cls.data(), sizeof(float) * static_cast<std::size_t>(W));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += w.pos[i];
    if (w.clip) layer_norm(x.data(), N, W, w.pre_w.data(), w.pre_b.data(), w.eps, x.data());
    std::vector<float> h(x.size()), qkv(static_cast<std::size_t>(N) * 3 * W), a(x.size()), m(static_cast<std::size_t>(N) * M);
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    for (const VitWeights::Layer& l : w.layers) {
        layer_norm(x.data(), N, W, l.ln1_w.data(), l.ln1_b.data(), w.eps, h.data());
        gemm(h.data(), N, W, l.qkv_wt.data(), l.qkv_b.data(), 3 * W, qkv.data());
        attention(qkv.data(), N, 3 * W, qkv.data() + W, qkv.data() + 2 * W, N, 3 * W, H, D, scale, a.data(), W);
        gemm(a.data(), N, W, l.out_wt.data(), l.out_b.data(), W, h.data());
        if (w.clip) for (std::size_t i = 0; i < x.size(); ++i) x[i] += h[i];
        else for (std::size_t i = 0; i < x.size(); ++i) x[i] += l.ls1[i % static_cast<std::size_t>(W)] * h[i];
        layer_norm(x.data(), N, W, l.ln2_w.data(), l.ln2_b.data(), w.eps, h.data());
        gemm(h.data(), N, W, l.fc1_wt.data(), l.fc1_b.data(), M, m.data());
        if (w.clip) {
            for (auto& e : m) e = e / (1.f + std::exp(-1.702f * e));
        } else {
            gelu_erf(m.data(), m.size());
        }
        gemm(m.data(), N, M, l.fc2_wt.data(), l.fc2_b.data(), W, h.data());
        if (w.clip) for (std::size_t i = 0; i < x.size(); ++i) x[i] += h[i];
        else for (std::size_t i = 0; i < x.size(); ++i) x[i] += l.ls2[i % static_cast<std::size_t>(W)] * h[i];
    }
    if (w.clip) {
        if (pooled) {
            pooled->resize(static_cast<std::size_t>(W));
            layer_norm(x.data(), 1, W, w.final_w.data(), w.final_b.data(), w.eps, pooled->data());
        }
    } else {
        layer_norm(x.data(), N, W, w.final_w.data(), w.final_b.data(), w.eps, x.data());
    }
    *tokens = std::move(x);
    return true;
}

std::vector<float> build_condition(const std::vector<float>& dino, int tokens, const std::vector<float>& clip) {
    const int W = C::width;
    std::vector<float> out(static_cast<std::size_t>(tokens) * 2 * W);
    double cn = 0;
    for (int c = 0; c < W; ++c) cn += static_cast<double>(clip[static_cast<std::size_t>(c)]) * clip[static_cast<std::size_t>(c)];
    const float cinv = static_cast<float>(1.0 / std::max(std::sqrt(cn), 1e-12));
#pragma omp parallel for schedule(static)
    for (int t = 0; t < tokens; ++t) {
        const float* d = dino.data() + static_cast<std::size_t>(t) * W;
        double n = 0;
        for (int c = 0; c < W; ++c) n += static_cast<double>(d[c]) * d[c];
        const float inv = static_cast<float>(1.0 / std::max(std::sqrt(n), 1e-12));
        float* o = out.data() + static_cast<std::size_t>(t) * 2 * W;
        for (int c = 0; c < W; ++c) {
            o[c] = d[c] * inv;
            o[W + c] = clip[static_cast<std::size_t>(c)] * cinv;
        }
    }
    return out;
}

}  // namespace gufo::hi3d
