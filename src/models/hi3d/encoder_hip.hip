// Hi3D: DINOv2-L (756 px) and CLIP-L/14 (224 px) on HIP, F32 (see encoder.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>

#include "src/models/hi3d/encoder.hpp"
#include "src/models/hi3d/hip_ops.hpp"

namespace gufo::hi3d {
namespace {

struct VitDev {
    bool clip = false;
    float eps = 0;
    int grid = 0;
    gpu::Linear patch;
    gpu::F32 cls, pos, pre_w, pre_b, final_w, final_b;
    struct Layer {
        gpu::F32 ln1_w, ln1_b, ln2_w, ln2_b, ls1, ls2;
        gpu::Linear qkv, out, fc1, fc2;
    };
    std::vector<Layer> layers;
};

void upload_vit(VitDev* d, const VitWeights& w) {
    const int W = EncoderConfig::width, M = EncoderConfig::mlp, P = 3 * EncoderConfig::patch * EncoderConfig::patch;
    d->clip = w.clip;
    d->eps = w.eps;
    d->grid = w.grid;
    gpu::make_linear(&d->patch, w.patch_wt, w.patch_b, P, W, false);
    d->cls.upload(w.cls);
    d->pos.upload(w.pos);
    if (w.clip) {
        d->pre_w.upload(w.pre_w);
        d->pre_b.upload(w.pre_b);
    }
    d->final_w.upload(w.final_w);
    d->final_b.upload(w.final_b);
    d->layers.resize(w.layers.size());
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const VitWeights::Layer& l = w.layers[i];
        VitDev::Layer& o = d->layers[i];
        o.ln1_w.upload(l.ln1_w);
        o.ln1_b.upload(l.ln1_b);
        o.ln2_w.upload(l.ln2_w);
        o.ln2_b.upload(l.ln2_b);
        if (!w.clip) {
            o.ls1.upload(l.ls1);
            o.ls2.upload(l.ls2);
        }
        gpu::make_linear(&o.qkv, l.qkv_wt, l.qkv_b, W, 3 * W, false);
        gpu::make_linear(&o.out, l.out_wt, l.out_b, W, W, false);
        gpu::make_linear(&o.fc1, l.fc1_wt, l.fc1_b, W, M, false);
        gpu::make_linear(&o.fc2, l.fc2_wt, l.fc2_b, M, W, false);
    }
}

// tokens (device) [1 + g^2, W]; DINOv2: after the final LayerNorm. CLIP: pooled (device) [W].
void forward(gpu::Context& ctx, const VitDev& w, const float* pixels, int size, gpu::F32* x, gpu::F32* pooled) {
    const int g = size / EncoderConfig::patch, W = EncoderConfig::width, H = EncoderConfig::heads, D = W / H,
              M = EncoderConfig::mlp, P = 3 * EncoderConfig::patch * EncoderConfig::patch, N = 1 + g * g;
    if (g != w.grid) throw std::runtime_error("Hi3D encoder: input size does not match the position table");
    std::vector<float> rows(static_cast<std::size_t>(g) * g * P);
    for (int py = 0; py < g; ++py)
        for (int px = 0; px < g; ++px) {
            float* r = rows.data() + (static_cast<std::size_t>(py) * g + px) * P;
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < EncoderConfig::patch; ++ky)
                    for (int kx = 0; kx < EncoderConfig::patch; ++kx)
                        r[(c * EncoderConfig::patch + ky) * EncoderConfig::patch + kx] =
                            pixels[(static_cast<std::size_t>(c) * size + py * EncoderConfig::patch + ky) * size +
                                   px * EncoderConfig::patch + kx];
        }
    gpu::F32 rd;
    rd.upload(rows);
    x->resize(static_cast<std::size_t>(N) * W);
    gpu::linear(ctx, rd.data(), g * g, w.patch, x->data() + W);
    rd.reset();
    gpu::copy(x->data(), w.cls.data(), static_cast<std::size_t>(W));
    gpu::add_gated(x->data(), w.pos.data(), x->size(), static_cast<int>(x->size()), nullptr);
    if (w.clip) gpu::layer_norm(x->data(), N, W, w.pre_w.data(), w.pre_b.data(), w.eps, x->data());
    gpu::F32 h(x->size()), qkv(x->size() * 3), a(x->size()), m(static_cast<std::size_t>(N) * M);
    for (const VitDev::Layer& l : w.layers) {
        gpu::layer_norm(x->data(), N, W, l.ln1_w.data(), l.ln1_b.data(), w.eps, h.data());
        gpu::linear(ctx, h.data(), N, l.qkv, qkv.data());
        gpu::AttentionArgs at;
        at.q = qkv.data();
        at.q_stride = 3 * W;
        at.k = qkv.data() + W;
        at.v = qkv.data() + 2 * W;
        at.kv_stride = 3 * W;
        at.out = a.data();
        at.out_stride = W;
        at.tq = N;
        at.tk = N;
        at.heads = H;
        at.d = D;
        at.scale = 1.f / std::sqrt(static_cast<float>(D));
        gpu::attention(ctx, at);
        gpu::linear(ctx, a.data(), N, l.out, h.data());
        gpu::add_gated(x->data(), h.data(), x->size(), W, w.clip ? nullptr : l.ls1.data());
        gpu::layer_norm(x->data(), N, W, l.ln2_w.data(), l.ln2_b.data(), w.eps, h.data());
        gpu::linear(ctx, h.data(), N, l.fc1, m.data());
        if (w.clip) gpu::quick_gelu(m.data(), m.size());
        else gpu::gelu_erf(m.data(), m.size());
        gpu::linear(ctx, m.data(), N, l.fc2, h.data());
        gpu::add_gated(x->data(), h.data(), x->size(), W, w.clip ? nullptr : l.ls2.data());
    }
    if (w.clip) {
        pooled->resize(static_cast<std::size_t>(W));
        gpu::layer_norm(x->data(), 1, W, w.final_w.data(), w.final_b.data(), w.eps, pooled->data());
    } else {
        gpu::layer_norm(x->data(), N, W, w.final_w.data(), w.final_b.data(), w.eps, x->data());
    }
}

}  // namespace

struct EncoderHip::Impl {
    std::unique_ptr<gpu::Context> ctx;
    VitDev dino, clip;
    std::size_t bytes = 0;
};

EncoderHip::EncoderHip(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
EncoderHip::~EncoderHip() = default;
std::size_t EncoderHip::device_bytes() const { return impl_->bytes; }

std::unique_ptr<EncoderHip> EncoderHip::Create(const std::filesystem::path& dir, std::string* error) {
    try {
        auto impl = std::make_unique<Impl>();
        impl->ctx = gpu::Context::Create(error);
        if (!impl->ctx) return nullptr;
        {
            VitWeights w;
            if (!load_dinov2(dir / "dinov2-large", &w, error)) return nullptr;
            upload_vit(&impl->dino, w);
        }
        {
            VitWeights w;
            if (!load_clip_vision(dir / "clip-vit-large-patch14", &w, error)) return nullptr;
            upload_vit(&impl->clip, w);
        }
        impl->bytes = 2ull * 304u * 1000000u * 4u;   // ~304 M parameters per tower, F32
        gpu::synchronize();
        return std::unique_ptr<EncoderHip>(new EncoderHip(std::move(impl)));
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return nullptr;
    }
}

bool EncoderHip::Encode(const std::uint8_t* rgba, int width, int height, std::vector<float>* cond, int* tokens,
                        std::string* error) {
    try {
        int side = 0;
        const std::vector<std::uint8_t> square = prepare_image(rgba, width, height, &side);
        const std::vector<float> dp = dino_pixels(square, side), cp = clip_pixels(square, side);
        gpu::F32 dx, cx, pooled;
        forward(*impl_->ctx, impl_->dino, dp.data(), EncoderConfig::dino_size, &dx, nullptr);
        forward(*impl_->ctx, impl_->clip, cp.data(), EncoderConfig::clip_size, &cx, &pooled);
        const std::vector<float> dt = dx.download(), pv = pooled.download();
        *tokens = static_cast<int>(dt.size() / EncoderConfig::width);
        *cond = build_condition(dt, *tokens, pv);
        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
}

}  // namespace gufo::hi3d
