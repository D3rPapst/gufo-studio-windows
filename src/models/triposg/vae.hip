// TripoSG: VAE decoder on the qwen_image_21 HIP runtime (BF16).
// AI-assisted (Claude Code), 2026-11-12.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"
#include "src/models/qwen_image_21/weights.hpp"
#include "src/models/triposg/vae.hpp"

namespace gufo::triposg {
namespace {

using models::qwen_image_21::SafetensorsSource;
using models::qwen_image_21::Weights;
using models::qwen_image_21::hip::Activation;
using models::qwen_image_21::hip::Matrix;
using models::qwen_image_21::hip::Norm;
using models::qwen_image_21::hip::Runtime;

// out[r, h * to + d] = d < from ? scale * in[r, h * from + d] : 0   (to >= from), and back (to < from).
__global__ void RepackHeadsKernel(const hip_bfloat16* in, hip_bfloat16* out, int rows, int heads, int from, int to,
                                  float scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * to;
    if (i >= total) return;
    const int d = static_cast<int>(i % static_cast<std::size_t>(to));
    const std::size_t rh = i / static_cast<std::size_t>(to);  // r * heads + h
    out[i] = d < from ? models::qwen_image_21::hip::Bf16(scale * float(in[rh * static_cast<std::size_t>(from) + d]))
                      : models::qwen_image_21::hip::Bf16(0.f);
}

Matrix repack_heads(Runtime& rt, const Matrix& x, int heads, int from, int to, float scale) {
    Matrix out = rt.New(x.rows, heads * to);
    const std::size_t total = out.size();
    RepackHeadsKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, rt.stream()>>>(
        reinterpret_cast<const hip_bfloat16*>(x.data), reinterpret_cast<hip_bfloat16*>(out.data), x.rows, heads, from, to,
        scale);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(std::string("repack_heads: ") + hipGetErrorString(status));
    return out;
}

}  // namespace

struct VaeHip::Impl {
    explicit Impl(const std::filesystem::path& file)
        : weights(Weights::FromFiles(std::vector<SafetensorsSource>{{file, ""}})), rt(weights) {}
    Weights weights;
    Runtime rt;
    VaeShape shape;
    Matrix kv, keys, values;  // [tokens, width]
    Matrix keys_pad, values_pad;  // pad_heads_128: [tokens, heads * 128]
    bool uploaded{false};
    int tokens{0};
    std::string query_prefix() const { return "vae.decoder.blocks." + std::to_string(shape.layers) + "."; }
};

VaeHip::VaeHip(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VaeHip::~VaeHip() = default;

std::unique_ptr<VaeHip> VaeHip::Create(const std::filesystem::path& file, std::string* error, const VaeShape& shape) {
    try {
        auto impl = std::make_unique<Impl>(file);
        impl->shape = shape;
        if (!impl->weights.Contains("vae.post_quant.weight") || !impl->weights.Contains("vae.decoder.proj_out.weight")) {
            if (error) *error = "not a converted TripoSG file (vae.* tensors missing): " + file.string();
            return nullptr;
        }
        return std::unique_ptr<VaeHip>(new VaeHip(std::move(impl)));
    } catch (const std::exception& e) {
        if (error) *error = std::string("TripoSG VAE: ") + e.what();
        return nullptr;
    }
}

bool VaeHip::Prepare(const float* z, int tokens, std::string* error) {
    Impl& m = *impl_;
    Runtime& rt = m.rt;
    const VaeShape& s = m.shape;
    const int W = s.width, H = s.heads, D = s.head_dim();
    try {
        // Streamed upload of all vae.* tensors (see DitHip::Forward: no mapped-page working set).
        if (!m.uploaded) {
            if (!rt.UploadMissing("vae."))
                throw std::runtime_error("streamed weight upload unavailable (file not readable)");
            m.uploaded = true;
        }
        Matrix hidden = rt.Linear(rt.Upload(std::span<const float>(z, static_cast<std::size_t>(tokens) * s.latent_channels), tokens, s.latent_channels),
                                  "vae.post_quant");
        for (int layer = 0; layer < s.layers; ++layer) {
            const std::string p = "vae.decoder.blocks." + std::to_string(layer) + ".";
            Matrix normed = rt.Normalize(hidden, Norm::kLayer, p + "norm1", s.norm_eps);
            Matrix q = rt.Linear(normed, p + "attn1.to_q");
            Matrix k = rt.Linear(normed, p + "attn1.to_k");
            if (s.qk_norm) {
                q = rt.Normalize(q.Reshape(tokens * H, D), Norm::kLayer, p + "attn1.norm_q", s.qk_norm_eps).Reshape(tokens, W);
                k = rt.Normalize(k.Reshape(tokens * H, D), Norm::kLayer, p + "attn1.norm_k", s.qk_norm_eps).Reshape(tokens, W);
            }
            Matrix v = rt.Linear(normed, p + "attn1.to_v");
            hidden = rt.Add(hidden, rt.Linear(rt.Attention(q, k, v, H, H, D), p + "attn1.to_out.0"));
            normed = rt.Normalize(hidden, Norm::kLayer, p + "norm3", s.norm_eps);
            hidden = rt.Add(hidden, rt.Linear(rt.Activate(rt.Linear(normed, p + "ff.net.0.proj"), Activation::kGelu), p + "ff.net.2"));
        }
        m.kv = hidden;
        m.tokens = tokens;
        const std::string q = m.query_prefix();
        Matrix kvn = rt.Normalize(hidden, Norm::kLayer, q + "attn2.norm_cross", s.cross_norm_eps);
        m.keys = rt.Linear(kvn, q + "attn2.to_k");
        if (s.qk_norm)
            m.keys = rt.Normalize(m.keys.Reshape(tokens * H, D), Norm::kLayer, q + "attn2.norm_k", s.qk_norm_eps).Reshape(tokens, W);
        m.values = rt.Linear(kvn, q + "attn2.to_v");
        m.keys_pad = m.values_pad = Matrix{};
        if (s.pad_heads_128 && D < 128) {
            m.keys_pad = repack_heads(rt, m.keys, H, D, 128, 1.f);
            m.values_pad = repack_heads(rt, m.values, H, D, 128, 1.f);
        }
        rt.Synchronize();
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("TripoSG VAE prepare: ") + e.what();
        return false;
    }
}

std::vector<float> VaeHip::DownloadKv() { return impl_->rt.Download(impl_->kv); }
void VaeHip::set_pad_heads(bool on) { impl_->shape.pad_heads_128 = on; }

bool VaeHip::Query(const float* points, int count, std::vector<float>* logits, std::string* error, int chunk) {
    Impl& m = *impl_;
    Runtime& rt = m.rt;
    const VaeShape& s = m.shape;
    const int W = s.width, H = s.heads, D = s.head_dim();
    if (m.tokens == 0) {
        if (error) *error = "TripoSG VAE: Prepare() first";
        return false;
    }
    try {
        logits->resize(static_cast<std::size_t>(count));
        const std::string q = m.query_prefix();
        std::vector<float> embed;
        for (int start = 0; start < count; start += chunk) {
            const int n = std::min(chunk, count - start);
            vae_embed_points(points + static_cast<std::size_t>(start) * 3, n, s.freqs, &embed);
            Matrix hidden = rt.Linear(rt.Upload(embed, n, s.query_channels()), "vae.decoder.proj_query");
            Matrix normed = rt.Normalize(hidden, Norm::kLayer, q + "norm2", s.norm_eps);
            Matrix qq = rt.Linear(normed, q + "attn2.to_q");
            if (s.qk_norm)
                qq = rt.Normalize(qq.Reshape(n * H, D), Norm::kLayer, q + "attn2.norm_q", s.qk_norm_eps).Reshape(n, W);
            Matrix att;
            if (m.keys_pad.data) {  // fused 128 kernel: q * sqrt(128 / D) keeps the softmax scale 1/sqrt(D)
                Matrix qp = repack_heads(rt, qq, H, D, 128, std::sqrt(128.f / static_cast<float>(D)));
                att = repack_heads(rt, rt.Attention(qp, m.keys_pad, m.values_pad, H, H, 128), H, 128, D, 1.f);
            } else {
                att = rt.Attention(qq, m.keys, m.values, H, H, D);
            }
            hidden = rt.Add(hidden, rt.Linear(att, q + "attn2.to_out.0"));
            normed = rt.Normalize(hidden, Norm::kLayer, q + "norm3", s.norm_eps);
            hidden = rt.Add(hidden, rt.Linear(rt.Activate(rt.Linear(normed, q + "ff.net.0.proj"), Activation::kGelu), q + "ff.net.2"));
            Matrix out = rt.Linear(rt.Normalize(hidden, Norm::kLayer, "vae.decoder.norm_out", s.out_norm_eps), "vae.decoder.proj_out");
            const std::vector<float> values = rt.Download(out);
            const float sign = s.negate_output ? -1.f : 1.f;
            for (int i = 0; i < n; ++i) (*logits)[static_cast<std::size_t>(start + i)] = sign * values[static_cast<std::size_t>(i)];
            rt.Trim();
        }
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("TripoSG VAE query: ") + e.what();
        return false;
    }
}

}  // namespace gufo::triposg
