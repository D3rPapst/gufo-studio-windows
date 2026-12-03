// Hunyuan3D-2.1: fast CPU checks without weights - sampler (PyTorch-compatible noise,
// sigmas, float16 timestep), preprocessing building blocks, floater removal, MoE routing
// the DiT / VAE shapes on random weights, the decode grid levels and the progress weights.
// AI-assisted (Claude Code), 2026-12-03.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/hunyuan3d/config.hpp"
#include "src/models/hunyuan3d/mesh_clean.hpp"
#include "src/models/hunyuan3d/preprocess.hpp"
#include "src/models/hunyuan3d/sampler.hpp"
#include "src/models/triposg/dit.hpp"
#include "src/models/triposg/vae.hpp"

namespace hy = gufo::hunyuan3d;
namespace tp = gufo::triposg;

namespace {

int failures = 0;
void Expect(bool c, const std::string& what) {
    std::cout << (c ? "  ok    " : "  FAIL  ") << what << '\n';
    if (!c) ++failures;
}

void SamplerTest() {
    // torch.randn(1, 4096, 64, generator=torch.Generator('cpu').manual_seed(42))[0, 0, :4]
    const std::vector<float> f32 = hy::torch_randn(4096 * 64, 42, false);
    const float want[4] = {1.9269153f, 1.4872841f, 0.9007172f, -2.105521f};
    float worst = 0;
    for (int i = 0; i < 4; ++i) worst = std::max(worst, std::fabs(f32[static_cast<std::size_t>(i)] - want[i]));
    Expect(worst < 1e-5f, "torch.randn seed 42 (worst " + std::to_string(worst) + ")");
    const std::vector<float> f16 = hy::torch_randn(4096 * 64, 42, true);
    Expect(f16[0] == 1.9267578f && f16[1] == 1.4873047f && f16[3] == -2.1054688f, "float16 noise = rounded float32 noise");
    // ragged tail: torch.randn(1000, generator=manual_seed(7))[-3:]
    const std::vector<float> tail = hy::torch_randn(1000, 7, false);
    Expect(std::fabs(tail[997] - 2.4473994f) < 1e-5f && std::fabs(tail[999] + 0.8487755f) < 1e-5f, "ragged tail redraw");
    const std::vector<float> s = hy::flow_sigmas(50);
    Expect(s.size() == 51 && s[0] == 0.f && s[49] == 1.f && s[50] == 1.f && std::fabs(s[1] - 1.f / 49) < 1e-7f,
           "sigmas linspace(0, 1, 50) + 1");
    // t = fp16(fp16(sigma * 1000) / 1000): sigma 1/49 -> 20.40816 -> 20.40625 -> 0.0204...
    const float t = hy::flow_timestep(s, 1);
    Expect(t == hy::round_half(hy::round_half(1000.f / 49.f) / 1000.f) && std::fabs(t - 0.020406f) < 1e-5f, "float16 timestep");
    Expect(hy::round_half(1.f) == 1.f && hy::round_half(65504.f) == 65504.f && hy::round_half(1e-8f) == 0.f &&
               hy::round_half(1.00048828125f) == 1.f,
           "round_half edge cases (ties to even)");
    std::vector<float> x(4, 1.f), v(4, 2.f);
    hy::euler_step(x, v, s, 0);
    Expect(std::fabs(x[0] - (1.f + 2.f / 49)) < 1e-6f, "Euler step dt = sigma_{i+1} - sigma_i");
}

void PreprocessTest() {
    // Constant images stay constant through every resize.
    std::vector<std::uint8_t> flat(40 * 30 * 4, 77);
    auto down = hy::resize_area_u8(flat.data(), 40, 30, 4, 17, 13);
    auto up = hy::resize_area_u8(flat.data(), 40, 30, 4, 53, 41);
    auto cub = hy::resize_cubic_u8(flat.data(), 40, 30, 4, 12, 9);
    bool ok = down.size() == 17u * 13 * 4 && up.size() == 53u * 41 * 4 && cub.size() == 12u * 9 * 4;
    for (auto v : down) ok = ok && v == 77;
    for (auto v : up) ok = ok && v == 77;
    for (auto v : cub) ok = ok && v == 77;
    Expect(ok, "INTER_AREA / INTER_CUBIC keep a constant image");
    // INTER_AREA with integer factor 2 = 2x2 mean.
    std::vector<std::uint8_t> g(4 * 2);
    for (int i = 0; i < 8; ++i) g[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(i * 10);  // 4 x 2, 1 channel
    auto m = hy::resize_area_u8(g.data(), 4, 2, 1, 2, 1);
    Expect(m.size() == 2 && m[0] == 25 && m[1] == 45, "INTER_AREA 2x2 mean");
    std::vector<float> plane(2 * 512 * 512, 0.25f);
    auto r = hy::resize_bilinear_aa(plane.data(), 2, 512, 512, 518, 518);
    float worst = 0;
    for (float v : r) worst = std::max(worst, std::fabs(v - 0.25f));
    Expect(r.size() == 2u * 518 * 518 && worst < 1e-6f, "bilinear AA 512 -> 518 keeps a constant plane");
    // Ramp along x: 512 -> 518 upscale is plain half-pixel bilinear inside the image.
    for (int y = 0; y < 512; ++y)
        for (int x = 0; x < 512; ++x) plane[static_cast<std::size_t>(y) * 512 + x] = static_cast<float>(x);
    r = hy::resize_bilinear_aa(plane.data(), 1, 512, 512, 518, 518);
    const float src = (100 + 0.5f) * 512.f / 518.f - 0.5f;
    Expect(std::fabs(r[100] - src) < 1e-3f, "bilinear AA interior = bilinear (" + std::to_string(r[100]) + " vs " + std::to_string(src) + ")");

    // Whole preprocessing: a red square (alpha 255) on transparency -> centred, white border.
    const int W = 300, H = 200;
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(W) * H * 4, 0);
    for (int y = 50; y < 150; ++y)
        for (int x = 100; x < 220; ++x) {
            std::uint8_t* p = rgba.data() + (static_cast<std::size_t>(y) * W + x) * 4;
            p[0] = 200; p[1] = 10; p[2] = 10; p[3] = 255;
        }
    hy::Preprocessed pre;
    std::string error;
    Expect(hy::preprocess_rgba(rgba.data(), W, H, &pre, &error), "preprocess ok " + error);
    Expect(pre.bbox[0] == 100 && pre.bbox[1] == 50 && pre.bbox[2] == 119 && pre.bbox[3] == 99,
           "bbox with exclusive max (numpy slice of the reference)");
    Expect(pre.recentered_size == 300 && pre.rgb512.size() == 512u * 512 * 3 && pre.pixels.size() == 3u * 518 * 518,
           "sizes 300 / 512 / 518");
    const std::uint8_t* c = pre.rgb512.data() + (256u * 512 + 256) * 3;
    const std::uint8_t* corner = pre.rgb512.data();
    Expect(c[0] == 200 && c[1] == 10 && corner[0] == 255 && corner[2] == 255, "object centred on white");
    std::vector<std::uint8_t> empty(16 * 16 * 4, 0);
    Expect(!hy::preprocess_rgba(empty.data(), 16, 16, &pre, &error), "empty alpha rejected");
}

tp::Mesh Cube(float cx, float cy, float cz, float h) {
    tp::Mesh m;
    for (int i = 0; i < 8; ++i)
        m.vertices.push_back({cx + ((i & 1) ? h : -h), cy + ((i & 2) ? h : -h), cz + ((i & 4) ? h : -h)});
    const std::uint32_t f[12][3] = {{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4},
                                    {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}};
    for (auto& t : f) m.faces.push_back({t[0], t[1], t[2]});
    return m;
}

void FloaterTest() {
    tp::Mesh big;
    // A "big" piece: 300 cubes glued into one component by sharing vertex 0 of the first cube.
    for (int i = 0; i < 300; ++i) {
        tp::Mesh c = Cube(static_cast<float>(i), 0, 0, 0.4f);
        const std::uint32_t base = static_cast<std::uint32_t>(big.vertices.size());
        for (auto& v : c.vertices) big.vertices.push_back(v);
        for (auto f : c.faces) {
            for (auto& k : f) k = (i > 0 && k == 0) ? 0u : k + base;
            big.faces.push_back(f);
        }
    }
    const std::size_t big_faces = big.faces.size();  // 3600
    tp::Mesh floater = Cube(50, 50, 50, 0.1f);       // 12 faces < 0.5 % of 3600 (18)
    const std::uint32_t base = static_cast<std::uint32_t>(big.vertices.size());
    for (auto& v : floater.vertices) big.vertices.push_back(v);
    for (auto f : floater.faces) big.faces.push_back({f[0] + base, f[1] + base, f[2] + base});
    const hy::FloaterStats st = hy::remove_floaters(&big, 0.005f);
    Expect(st.components == 2 && st.removed_components == 1 && st.removed_faces == 12 && big.faces.size() == big_faces,
           "floater (12 faces) removed, big piece kept");
}

void MoeTest() {
    // softmax([0, ln 2, ln 3, 0]) = [1/7, 2/7, 3/7, 1/7]; top-2 = experts 2 and 1, weights not renormalised.
    const float logits[8] = {0.f, std::log(2.f), std::log(3.f), 0.f, 5.f, 0.f, 0.f, 0.f};
    const auto r = tp::moe_route(logits, 2, 4, 2);
    Expect(r[2].rows.size() == 1 && r[1].rows[0] == 0 && std::fabs(r[2].weights[0] - 3.f / 7) < 1e-6f &&
               std::fabs(r[1].weights[0] - 2.f / 7) < 1e-6f,
           "token 0 -> experts 2 (3/7) and 1 (2/7)");
    // token 1: expert 0 has logit 5 -> first; tie among 1..3 -> lowest index 1.
    Expect(r[0].rows.size() == 1 && r[0].rows[0] == 1 && r[1].rows.size() == 2 && r[1].rows[1] == 1,
           "token 1 -> experts 0 and 1 (tie -> lower index)");

    // Tiny DiT with MoE on random weights: finite, and the MoE blocks change the result.
    tp::DitShape s = hy::dit_shape();
    s.width = 64; s.heads = 2; s.layers = 5; s.mlp = 128; s.cross_dim = 32; s.in_channels = 8;
    s.moe_layers = 2; s.experts = 4; s.moe_top_k = 2;
    tp::DitShape plain = s;
    plain.moe_layers = 0;
    const tp::DitHostWeights wm = tp::DitHostWeights::Random(s, 3, 0.08f);
    const tp::DitHostWeights wp = tp::DitHostWeights::Random(plain, 3, 0.08f);
    std::vector<float> x(6 * 8), cond(5 * 32);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.3f * static_cast<float>(i));
    for (std::size_t i = 0; i < cond.size(); ++i) cond[i] = std::cos(0.2f * static_cast<float>(i));
    std::vector<float> vm, vp;
    std::string error;
    const bool ok = tp::dit_forward_cpu(wm, x.data(), 6, cond.data(), 5, 0.4f, &vm, nullptr, &error) &&
                    tp::dit_forward_cpu(wp, x.data(), 6, cond.data(), 5, 0.4f, &vp, nullptr, &error);
    bool finite = ok && vm.size() == x.size();
    double diff = 0;
    for (std::size_t i = 0; finite && i < vm.size(); ++i) {
        finite = std::isfinite(vm[i]);
        diff += std::fabs(vm[i] - vp[i]);
    }
    Expect(finite && diff > 1e-3, "MoE DiT forward finite and different from the plain FFN " + error);
}

void VaeTest() {
    tp::VaeShape s = hy::vae_shape();
    s.width = 64; s.heads = 4; s.layers = 2; s.mlp = 128; s.latent_channels = 8;
    tp::VaeHostWeights w = tp::VaeHostWeights::Random(s, 9, 0.05f);
    // Random() leaves the q/k norms empty; give them identity LayerNorms.
    const std::size_t D = static_cast<std::size_t>(s.head_dim());
    w.query.nq_w.assign(D, 1.f); w.query.nq_b.assign(D, 0.f); w.query.nk_w.assign(D, 1.f); w.query.nk_b.assign(D, 0.f);
    const auto inner = w.load_block;
    w.load_block = [inner, D](int layer, tp::VaeBlockWeights* b, std::string* e) {
        if (!inner(layer, b, e)) return false;
        b->nq_w.assign(D, 1.f); b->nq_b.assign(D, 0.f); b->nk_w.assign(D, 1.f); b->nk_b.assign(D, 0.f);
        return true;
    };
    std::vector<float> z(7 * 8), kv, logits;
    for (std::size_t i = 0; i < z.size(); ++i) z[i] = std::sin(static_cast<float>(i));
    const float pts[6] = {0.1f, -0.2f, 0.3f, 0.9f, 0.9f, -0.9f};
    std::string error;
    const bool ok = tp::vae_kv_cpu(w, z.data(), 7, &kv, &error) && tp::vae_query_cpu(w, kv.data(), 7, pts, 2, &logits, &error);
    Expect(ok && logits.size() == 2 && std::isfinite(logits[0]) && std::isfinite(logits[1]),
           "VAE with q/k LayerNorm on random weights " + error);
}

void GridAndProgressTest() {
    Expect(hy::grid_levels(512) == std::vector<int>({128, 256, 512}), "grid levels 512: 128 -> 256 -> 512");
    Expect(hy::grid_levels(384) == std::vector<int>({192, 384}), "grid levels 384: 192 -> 384");
    Expect(hy::grid_levels(256) == std::vector<int>({128, 256}), "grid levels 256: 128 -> 256");
    using W = hy::ProgressWeights;
    const W w(50, true, 512, true);
    int last = -1;
    bool monotonic = true;
    for (int s = W::kEncode; s <= W::kExport; ++s)
        for (double f : {0.0, 0.25, 1.0}) {
            const int pm = w.PerMille(static_cast<W::Stage>(s), f);
            monotonic = monotonic && pm >= last;
            last = pm;
        }
    Expect(monotonic && last == 1000, "progress monotonic up to 1000");
    // 512, 50 steps: sampling ~130 s of ~170 s -> ends around three quarters; decode follows.
    const int denoised = w.PerMille(W::kDenoise, 1);
    Expect(denoised > 700 && denoised < 820, "denoise ends at " + std::to_string(denoised) + " per mille");
    Expect(w.PerMille(W::kExport, 0) < 990, "export starts below 99 %");
}

}  // namespace

int main() {
    std::cout << "hunyuan3d sampler\n";
    SamplerTest();
    std::cout << "hunyuan3d preprocess\n";
    PreprocessTest();
    std::cout << "hunyuan3d floaters\n";
    FloaterTest();
    std::cout << "hunyuan3d moe\n";
    MoeTest();
    std::cout << "hunyuan3d vae\n";
    VaeTest();
    std::cout << "hunyuan3d grid levels + progress\n";
    GridAndProgressTest();
    std::cout << (failures ? "FAILED " : "passed ") << failures << '\n';
    return failures ? 1 : 0;
}
