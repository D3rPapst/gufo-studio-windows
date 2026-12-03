// Hunyuan3D-2.1: CPU FP32 reference (BF16 weights from the converted file) against the
// PyTorch CPU dumps of dump_cpu.py (official hy3dshape modules, FP32 weights).
// Environment: HUNYUAN3D_DUMP_DIR (the .npy dumps), HUNYUAN3D_WEIGHTS (converted
// hunyuan3d-2.1-shape.safetensors), HUNYUAN3D_OUT_DIR (stage "mesh": GLB output).
// Stages (arguments, default randn pre dino dit vae):
//   randn  torch_randn vs torch.randn dumps          pre   preprocessing vs ImageProcessorV2
//   dino   DINOv2-L 518 px vs dino_tokens            dit   one DiT call (256 latent tokens, t 0.3)
//   vae    decoder KV + 2000 query points            enc   real latents (VAE encoder of the
//          reference mesh): KV + probe points (sign/magnitude); ~3 TFLOP, minutes
//   mesh   enc latents -> 48^3 CPU grid -> marching cubes -> GLB (orientation, bbox)
// AI-assisted (Claude Code), 2026-12-03.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "src/models/hunyuan3d/config.hpp"
#include "src/models/hunyuan3d/mesh_clean.hpp"
#include "src/models/hunyuan3d/preprocess.hpp"
#include "src/models/hunyuan3d/sampler.hpp"
#include "src/models/triposg/dinov2.hpp"
#include "src/models/triposg/dit.hpp"
#include "src/models/triposg/glb_writer.hpp"
#include "src/models/triposg/marching_cubes.hpp"
#include "src/models/triposg/npy.hpp"
#include "src/models/triposg/vae.hpp"

namespace hy = gufo::hunyuan3d;
namespace tp = gufo::triposg;
namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path dumps, weights;

void Expect(bool c, const std::string& what) {
    std::cout << (c ? "  ok    " : "  FAIL  ") << what << '\n' << std::flush;
    if (!c) ++failures;
}
double RelL2(const float* a, const std::vector<float>& r, double* max_abs = nullptr) {
    double num = 0, den = 0, mx = 0;
    for (std::size_t i = 0; i < r.size(); ++i) {
        const double d = static_cast<double>(a[i]) - r[i];
        num += d * d;
        den += static_cast<double>(r[i]) * r[i];
        mx = std::max(mx, std::fabs(d));
    }
    if (max_abs) *max_abs = mx;
    return std::sqrt(num / std::max(den, 1e-30));
}
bool Compare(const std::string& what, const float* a, std::size_t n, const std::vector<float>& ref, double tol) {
    if (n != ref.size()) {
        Expect(false, what + ": size " + std::to_string(n) + " vs " + std::to_string(ref.size()));
        return false;
    }
    double mx = 0;
    const double e = RelL2(a, ref, &mx);
    Expect(e < tol, what + ": rel L2 " + std::to_string(e) + ", max abs " + std::to_string(mx) + " (limit " + std::to_string(tol) + ")");
    return e < tol;
}
std::vector<float> Load(const std::string& name, std::vector<std::size_t>* shape = nullptr) {
    std::vector<float> d;
    std::vector<std::size_t> s;
    std::string error;
    if (!tp::npy::read_f32(dumps / (name + ".npy"), &d, &s, &error)) {
        Expect(false, "load " + name + ": " + error);
        return {};
    }
    if (shape) *shape = s;
    return d;
}
double Seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void Randn() {
    std::cout << "randn\n";
    const auto r32 = Load("randn_s42_f32"), r16 = Load("randn_s42_f16"), r7 = Load("randn_s7_n1000");
    const auto a32 = hy::torch_randn(r32.size(), 42, false), a16 = hy::torch_randn(r16.size(), 42, true);
    const auto a7 = hy::torch_randn(r7.size(), 7, false);
    double m32 = 0, m7 = 0;
    std::size_t diff16 = 0;
    for (std::size_t i = 0; i < r32.size(); ++i) m32 = std::max(m32, static_cast<double>(std::fabs(a32[i] - r32[i])));
    for (std::size_t i = 0; i < r16.size(); ++i) diff16 += a16[i] != r16[i];
    for (std::size_t i = 0; i < r7.size(); ++i) m7 = std::max(m7, static_cast<double>(std::fabs(a7[i] - r7[i])));
    Expect(m32 < 1e-5, "float32 noise (262144 values) max abs " + std::to_string(m32));
    Expect(diff16 < 1000, "float16 noise: " + std::to_string(diff16) + " of 262144 values one float16 step apart (float32 values within 2e-6)");
    Expect(m7 < 1e-5, "ragged tail (1000 values) max abs " + std::to_string(m7));
}

void Pre() {
    std::cout << "pre\n";
    std::vector<std::size_t> shape;
    const auto in = Load("pre_input_rgba_f32", &shape);
    if (shape.size() != 3) return;
    const int H = static_cast<int>(shape[0]), W = static_cast<int>(shape[1]);
    std::vector<std::uint8_t> rgba(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) rgba[i] = static_cast<std::uint8_t>(in[i]);
    hy::Preprocessed pre;
    std::string error;
    const auto t0 = std::chrono::steady_clock::now();
    Expect(hy::preprocess_rgba(rgba.data(), W, H, &pre, &error), "preprocess " + error);
    std::cout << "  " << Seconds(t0) << " s\n";
    auto count_u8 = [](const std::vector<std::uint8_t>& a, const std::vector<float>& r, int* worst) {
        std::size_t n = 0;
        *worst = 0;
        for (std::size_t i = 0; i < r.size() && i < a.size(); ++i) {
            const int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(r[i]));
            n += d != 0;
            *worst = std::max(*worst, d);
        }
        return n;
    };
    const auto rec = Load("pre_recenter_rgb_f32"), r512 = Load("pre_512_rgb_f32");
    int worst = 0;
    std::size_t n = count_u8(pre.recentered, rec, &worst);
    Expect(pre.recentered.size() == rec.size() && worst <= 1 && n < rec.size() / 1000,
           "recentered (INTER_AREA + white): " + std::to_string(n) + " of " + std::to_string(rec.size()) + " differ, worst " + std::to_string(worst));
    n = count_u8(pre.rgb512, r512, &worst);
    Expect(pre.rgb512.size() == r512.size() && worst <= 1 && n < r512.size() / 1000,
           "512 (INTER_CUBIC): " + std::to_string(n) + " differ, worst " + std::to_string(worst));
    Compare("DINO pixels [3,518,518]", pre.pixels.data(), pre.pixels.size(), Load("dino_pixels"), 2e-3);
}

void Dino() {
    std::cout << "dino\n";
    tp::Dinov2Weights w;
    std::string error;
    if (!tp::Dinov2Weights::Load(weights, &w, &error, hy::Config::dino_grid)) {
        Expect(false, "load DINOv2: " + error);
        return;
    }
    const auto px = Load("dino_pixels");
    std::vector<float> tokens;
    const auto t0 = std::chrono::steady_clock::now();
    Expect(tp::dinov2_encode_cpu(w, px.data(), &tokens, &error), "encode " + error);
    std::cout << "  " << Seconds(t0) << " s\n";
    Compare("DINOv2 tokens [1370,1024] (BF16 matrices)", tokens.data(), tokens.size(), Load("dino_tokens"), 3e-2);
}

void Dit() {
    std::cout << "dit\n";
    tp::DitHostWeights w;
    std::string error;
    if (!tp::DitHostWeights::FromFile(weights, &w, &error, hy::dit_shape())) {
        Expect(false, "load DiT: " + error);
        return;
    }
    const auto x = Load("dit_x"), cond = Load("dino_tokens"), t = Load("dit_t");
    if (x.empty() || cond.empty() || t.empty()) return;
    const int tokens = static_cast<int>(x.size() / 64);
    tp::DitForwardOptions o;
    o.tap_layers = {0, 1, 9, 10, 11, 14, 15, 16, 20};
    std::map<int, std::vector<float>> taps;
    std::vector<float> v;
    const auto t0 = std::chrono::steady_clock::now();
    Expect(tp::dit_forward_cpu(w, x.data(), tokens, cond.data(), hy::Config::cond_tokens, t[0], &v, &taps, &error, o),
           "forward " + error);
    std::cout << "  " << Seconds(t0) << " s, " << tokens << " latent tokens, t " << t[0] << '\n';
    for (int layer : o.tap_layers) {
        const auto ref = Load("dit_block" + std::to_string(layer));
        // MoE blocks: the gates are near-uniform (top-2 vs top-3 margin < 0.01 for most tokens), so
        // BF16 weights alone flip routes - PyTorch itself with BF16-rounded weights deviates 0.017-0.032
        // there (moe_check.py, 03.12.).
        Compare("block " + std::to_string(layer) + (layer >= 15 ? " (MoE)" : ""), taps[layer].data(), taps[layer].size(), ref,
                layer >= 16 ? 6e-2 : 2e-2);
    }
    Compare("velocity [256,64]", v.data(), v.size(), Load("dit_v"), 5e-2);
}

void Vae(const std::string& prefix, const std::string& z_name, const std::string& latents_name) {
    std::cout << prefix << '\n';
    tp::VaeHostWeights w;
    std::string error;
    if (!tp::VaeHostWeights::FromFile(weights, &w, &error, hy::vae_shape())) {
        Expect(false, "load VAE: " + error);
        return;
    }
    const auto z = Load(z_name), pts = Load(prefix + "_points"), ref = Load(prefix + "_logits");
    const int tokens = static_cast<int>(z.size() / 64);
    std::vector<float> kv, logits;
    auto t0 = std::chrono::steady_clock::now();
    Expect(tp::vae_kv_cpu(w, z.data(), tokens, &kv, &error), "kv " + error);
    std::cout << "  kv " << Seconds(t0) << " s (" << tokens << " tokens)\n";
    Compare("decoder transformer output", kv.data(), kv.size(), Load(latents_name), 3e-2);
    t0 = std::chrono::steady_clock::now();
    Expect(tp::vae_query_cpu(w, kv.data(), tokens, pts.data(), static_cast<int>(pts.size() / 3), &logits, &error), "query " + error);
    std::cout << "  query " << Seconds(t0) << " s\n";
    double mx = 0;
    const double e = RelL2(logits.data(), ref, &mx);
    std::size_t sign = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) sign += (std::fabs(ref[i]) > 0.05f) && ((logits[i] > 0) != (ref[i] > 0));
    Expect(e < 5e-2 && mx < 0.1, "logits: rel L2 " + std::to_string(e) + ", max abs " + std::to_string(mx));
    Expect(sign == 0, "sign agrees wherever |ref| > 0.05 (" + std::to_string(sign) + " flips)");
    if (prefix == "enc") {  // probe layout: 500 surface, 500 outside (+0.02 n), 500 inside (-0.02 n)
        double out = 0, in = 0;
        for (int i = 0; i < 500; ++i) { out += logits[static_cast<std::size_t>(500 + i)]; in += logits[static_cast<std::size_t>(1000 + i)]; }
        Expect(in / 500 > 0.9 && out / 500 < -0.8, "inside ~ +1 (" + std::to_string(in / 500) + "), outside ~ -1 (" + std::to_string(out / 500) + ")");
    }
}

void MeshStage() {
    std::cout << "mesh\n";
    tp::VaeHostWeights w;
    std::string error;
    if (!tp::VaeHostWeights::FromFile(weights, &w, &error, hy::vae_shape())) {
        Expect(false, "load VAE: " + error);
        return;
    }
    const auto z = Load("enc_z");
    const int tokens = static_cast<int>(z.size() / 64);
    std::vector<float> kv;
    auto t0 = std::chrono::steady_clock::now();
    if (!tp::vae_kv_cpu(w, z.data(), tokens, &kv, &error)) { Expect(false, error); return; }
    const int n = 48;
    const float b = hy::Config::bounds;
    std::vector<float> pts(static_cast<std::size_t>(n) * n * n * 3), values;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k) {
                float* p = pts.data() + ((static_cast<std::size_t>(i) * n + j) * n + k) * 3;
                p[0] = -b + 2 * b * i / (n - 1); p[1] = -b + 2 * b * j / (n - 1); p[2] = -b + 2 * b * k / (n - 1);
            }
    if (!tp::vae_query_cpu(w, kv.data(), tokens, pts.data(), n * n * n, &values, &error)) { Expect(false, error); return; }
    std::cout << "  grid " << n << "^3 in " << Seconds(t0) << " s\n";
    tp::ScalarGrid g;
    g.values = values.data();
    g.nx = g.ny = g.nz = static_cast<std::size_t>(n);
    for (int a = 0; a < 3; ++a) { g.min[a] = -b; g.max[a] = b; }
    tp::MarchingCubesOptions mo;
    mo.inside_positive = true;
    tp::Mesh mesh = tp::marching_cubes(g, mo);
    const hy::FloaterStats fs = hy::remove_floaters(&mesh);
    float lo[3], hi[3];
    tp::bounding_box(mesh, lo, hi);
    const double vol = tp::signed_volume(mesh);
    std::cout << "  faces " << mesh.faces.size() << ", floaters removed " << fs.removed_components << ", volume " << vol
              << ", bbox [" << lo[0] << ' ' << lo[1] << ' ' << lo[2] << "] .. [" << hi[0] << ' ' << hi[1] << ' ' << hi[2] << "]\n";
    Expect(vol > 0, "outward faces (positive volume)");
    Expect(tp::count_open_edges(mesh) == 0, "closed mesh");
    // The reference mesh spans y -1.00 .. 0.99 and x -0.39 .. 0.39 (dump_cpu.py enc).
    Expect(lo[1] < -0.9f && hi[1] > 0.9f && lo[0] > -0.5f && hi[0] < 0.5f, "bbox like the reference mesh");
    const char* out = std::getenv("HUNYUAN3D_OUT_DIR");
    if (out) {
        std::string e;
        tp::write_glb_file(fs::path(out) / "enc-cpu-48.glb", mesh, &e);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* d = std::getenv("HUNYUAN3D_DUMP_DIR");
    const char* wf = std::getenv("HUNYUAN3D_WEIGHTS");
    if (!d) {
        std::cout << "skipped: HUNYUAN3D_DUMP_DIR not set\n";
        return 0;
    }
    dumps = d;
    if (wf) weights = wf;
    std::set<std::string> stages;
    for (int i = 1; i < argc; ++i) stages.insert(argv[i]);
    if (stages.empty()) stages = {"randn", "pre", "dino", "dit", "vae"};
    const bool have_weights = !weights.empty();
    if (stages.count("randn")) Randn();
    if (stages.count("pre")) Pre();
    if (!have_weights && (stages.count("dino") || stages.count("dit") || stages.count("vae") || stages.count("enc") || stages.count("mesh"))) {
        std::cout << "weight stages skipped: HUNYUAN3D_WEIGHTS not set\n";
    } else {
        if (stages.count("dino")) Dino();
        if (stages.count("dit")) Dit();
        if (stages.count("vae")) Vae("vae", "vae_z", "vae_latents");
        if (stages.count("enc")) Vae("enc", "enc_z", "enc_latents");
        if (stages.count("mesh")) MeshStage();
    }
    std::cout << (failures ? "FAILED " : "passed ") << failures << '\n';
    return failures ? 1 : 0;
}
