// Hunyuan3D-2.1 GPU path vs. the PyTorch CPU dumps, the whole image -> GLB run and a TripoSG
// regression run (the shared DiT / VAE / DINOv2 classes changed). Run only in a GPU pause
// (D:\claude\gufo-arbeit\hunyuan-port\pause-hunyuan-port.ps1).
// Environment: HUNYUAN3D_DUMP_DIR, HUNYUAN3D_WEIGHTS, HUNYUAN3D_OUT_DIR (GLB, latents),
// HUNYUAN3D_REF_GLB (reference mesh of the Python pipeline, same image, seed 42),
// TRIPOSG_WEIGHTS (stage triposg).
// Stages (arguments, default dino dit vae enc generate):
//   dino  Dinov2Hip (518 px) vs dino_tokens       dit   DitHip, 256 tokens, t 0.3, taps + velocity
//   vae   VaeHip KV + 2000 points                 enc   VaeHip on the real latents (4096 tokens)
//   generate  Pipeline: pre_input_rgba -> GLB (seed 42, 50 steps, 512), timings, points per grid level,
//             progress against the time, comparison with HUNYUAN3D_REF_GLB (bbox, faces, symmetric
//             Chamfer on vertex samples) and HUNYUAN3D_PREV_GLB (an older native GLB, same seed: the
//             form must not change); with py_latents_s42.npy in the dump folder also the final latents
//   triposg   TripoSG pipeline on the same image (20 steps, 256): closed mesh, timings
// AI-assisted (Claude Code), 2026-12-03.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <utility>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/models/hunyuan3d/config.hpp"
#include "src/models/hunyuan3d/pipeline.hpp"
#include "src/models/triposg/dinov2.hpp"
#include "src/models/triposg/dit.hpp"
#include "src/models/triposg/glb_writer.hpp"
#include "src/models/triposg/marching_cubes.hpp"
#include "src/models/triposg/npy.hpp"
#include "src/models/triposg/pipeline.hpp"
#include "src/models/triposg/vae.hpp"

namespace hy = gufo::hunyuan3d;
namespace tp = gufo::triposg;
namespace fs = std::filesystem;

namespace {

int failures = 0;
fs::path dumps, weights, out_dir;

void Expect(bool c, const std::string& what) {
    std::cout << (c ? "  ok    " : "  FAIL  ") << what << '\n' << std::flush;
    if (!c) ++failures;
}
double RelL2(const std::vector<float>& a, const std::vector<float>& r, double* max_abs = nullptr) {
    double num = 0, den = 0, mx = 0;
    for (std::size_t i = 0; i < r.size() && i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - r[i];
        num += d * d;
        den += static_cast<double>(r[i]) * r[i];
        mx = std::max(mx, std::fabs(d));
    }
    if (max_abs) *max_abs = mx;
    return std::sqrt(num / std::max(den, 1e-30));
}
void Compare(const std::string& what, const std::vector<float>& a, const std::vector<float>& ref, double tol) {
    double mx = 0;
    const double e = RelL2(a, ref, &mx);
    Expect(a.size() == ref.size() && e < tol,
           what + ": rel L2 " + std::to_string(e) + ", max abs " + std::to_string(mx) + " (limit " + std::to_string(tol) + ")");
}
std::vector<float> Load(const std::string& name, std::vector<std::size_t>* shape = nullptr) {
    std::vector<float> d;
    std::vector<std::size_t> s;
    std::string error;
    if (!tp::npy::read_f32(dumps / (name + ".npy"), &d, &s, &error)) return {};
    if (shape) *shape = s;
    return d;
}
double Seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool InputImage(std::vector<std::uint8_t>* rgba, int* w, int* h) {
    std::vector<std::size_t> shape;
    const auto in = Load("pre_input_rgba_f32", &shape);
    if (shape.size() != 3 || shape[2] != 4) return false;
    *h = static_cast<int>(shape[0]);
    *w = static_cast<int>(shape[1]);
    rgba->resize(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) (*rgba)[i] = static_cast<std::uint8_t>(in[i]);
    return true;
}

void Dino() {
    std::cout << "dino\n";
    tp::Dinov2Weights w;
    std::string error;
    if (!tp::Dinov2Weights::Load(weights, &w, &error, hy::Config::dino_grid)) { Expect(false, error); return; }
    auto dino = tp::Dinov2Hip::Create(w, &error);
    if (!dino) { Expect(false, error); return; }
    std::vector<float> tokens;
    const auto px = Load("dino_pixels");
    const auto t0 = std::chrono::steady_clock::now();
    Expect(dino->Encode(px.data(), &tokens, &error), "encode " + error);
    std::cout << "  " << Seconds(t0) << " s\n";
    Compare("DINOv2 tokens", tokens, Load("dino_tokens"), 3e-2);
}

void Dit() {
    std::cout << "dit\n";
    std::string error;
    auto dit = tp::DitHip::Create(weights, &error, hy::dit_shape());
    if (!dit) { Expect(false, error); return; }
    const auto x = Load("dit_x"), cond = Load("dino_tokens"), t = Load("dit_t");
    const int tokens = static_cast<int>(x.size() / 64);
    tp::DitForwardOptions o;
    o.tap_layers = {0, 10, 14, 15, 20};
    std::map<int, std::vector<float>> taps;
    std::vector<float> v;
    auto t0 = std::chrono::steady_clock::now();
    Expect(dit->Forward(x.data(), tokens, cond.data(), hy::Config::cond_tokens, t[0], &v, &taps, &error, o), "forward " + error);
    std::cout << "  first call (with weight upload) " << Seconds(t0) << " s\n";
    for (int layer : o.tap_layers)  // MoE routes flip easily (near-uniform gates), see hunyuan3d_dump_test
        Compare("block " + std::to_string(layer), taps[layer], Load("dit_block" + std::to_string(layer)), layer >= 16 ? 1e-1 : 6e-2);
    Compare("velocity", v, Load("dit_v"), 8e-2);
    // Timing at the real size: 4096 latent tokens, one call (CFG needs two per step).
    std::vector<float> big(static_cast<std::size_t>(hy::Config::latent_tokens) * 64);
    for (std::size_t i = 0; i < big.size(); ++i) big[i] = x[i % x.size()];
    t0 = std::chrono::steady_clock::now();
    Expect(dit->Forward(big.data(), hy::Config::latent_tokens, cond.data(), hy::Config::cond_tokens, t[0], &v, nullptr, &error),
           "4096-token call " + error);
    std::cout << "  4096 tokens: " << Seconds(t0) << " s per call (x2 CFG x 49 steps)\n";
}

void Vae(const std::string& prefix, const std::string& z_name, const std::string& latents_name) {
    std::cout << prefix << '\n';
    std::string error;
    auto vae = tp::VaeHip::Create(weights, &error, hy::vae_shape());
    if (!vae) { Expect(false, error); return; }
    const auto z = Load(z_name), pts = Load(prefix + "_points"), ref = Load(prefix + "_logits");
    const int tokens = static_cast<int>(z.size() / 64);
    for (const bool pad : {false, true}) {
        std::cout << "  heads " << (pad ? "padded to 128 (fused kernel)" : "64 (GEMM + softmax)") << '\n';
        vae->set_pad_heads(pad);
        auto t0 = std::chrono::steady_clock::now();
        Expect(vae->Prepare(z.data(), tokens, &error), "prepare " + error);
        std::cout << "  prepare " << Seconds(t0) << " s\n";
        if (!pad) Compare("decoder transformer output", vae->DownloadKv(), Load(latents_name), 5e-2);
        std::vector<float> logits;
        Expect(vae->Query(pts.data(), static_cast<int>(pts.size() / 3), &logits, &error), "query " + error);
        double mx = 0;
        const double e = RelL2(logits, ref, &mx);
        std::size_t flips = 0;
        for (std::size_t i = 0; i < ref.size() && i < logits.size(); ++i)
            flips += (std::fabs(ref[i]) > 0.05f) && ((logits[i] > 0) != (ref[i] > 0));
        Expect(e < 8e-2 && mx < 0.15, "logits rel L2 " + std::to_string(e) + ", max abs " + std::to_string(mx));
        Expect(flips == 0, "no sign flips where |ref| > 0.05 (" + std::to_string(flips) + ")");
        // Query speed at the grid chunk size.
        std::vector<float> many(32768 * 3);
        for (std::size_t i = 0; i < many.size(); ++i) many[i] = std::sin(0.37f * static_cast<float>(i));
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 4; ++r) vae->Query(many.data(), 32768, &logits, &error);
        const double s = Seconds(t0) / 4;
        std::cout << "  query: " << s * 1000 << " ms per 32768 points (" << 32768 / s / 1e6 << " M points/s)\n";
    }
}

// Symmetric Chamfer distance on up to n vertices of each mesh (brute force).
std::string Sci(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2e", v);
    return b;
}

// Distance of every vertex of `a` to the nearest vertex of `b` (uniform grid, cell 0.002; a
// distance >= 0.002 counts as "far" and is not searched further). Returns the far count;
// mean / max over the vertices found within one cell.
std::size_t NearestStats(const tp::Mesh& a, const tp::Mesh& b, double* mean, double* max) {
    constexpr float h = 0.002f;
    auto key = [](long x, long y, long z) { return (static_cast<std::uint64_t>(x & 0x1FFFFF) << 42) | (static_cast<std::uint64_t>(y & 0x1FFFFF) << 21) | static_cast<std::uint64_t>(z & 0x1FFFFF); };
    auto cell = [](float v) { return static_cast<long>(std::floor(v / h)); };
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> grid;
    for (std::uint32_t i = 0; i < b.vertices.size(); ++i)
        grid[key(cell(b.vertices[i].x), cell(b.vertices[i].y), cell(b.vertices[i].z))].push_back(i);
    std::size_t far = 0, near = 0;
    double sum = 0, mx = 0;
    for (const auto& v : a.vertices) {
        float best = h * h;
        const long cx = cell(v.x), cy = cell(v.y), cz = cell(v.z);
        for (long dx = -1; dx <= 1; ++dx)
            for (long dy = -1; dy <= 1; ++dy)
                for (long dz = -1; dz <= 1; ++dz) {
                    const auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
                    if (it == grid.end()) continue;
                    for (std::uint32_t j : it->second) {
                        const auto& w = b.vertices[j];
                        best = std::min(best, (v.x - w.x) * (v.x - w.x) + (v.y - w.y) * (v.y - w.y) + (v.z - w.z) * (v.z - w.z));
                    }
                }
        if (best >= h * h) { ++far; continue; }
        const double d = std::sqrt(static_cast<double>(best));
        sum += d;
        mx = std::max(mx, d);
        ++near;
    }
    if (mean) *mean = near ? sum / static_cast<double>(near) : 0;
    if (max) *max = mx;
    return far;
}

double Chamfer(const tp::Mesh& a, const tp::Mesh& b, std::size_t n) {
    auto sample = [n](const tp::Mesh& m) {
        std::vector<tp::MeshVertex> s;
        const std::size_t step = std::max<std::size_t>(1, m.vertices.size() / n);
        for (std::size_t i = 0; i < m.vertices.size(); i += step) s.push_back(m.vertices[i]);
        return s;
    };
    const auto sa = sample(a), sb = sample(b);
    auto one_way = [](const std::vector<tp::MeshVertex>& p, const std::vector<tp::MeshVertex>& q) {
        double sum = 0;
        for (const auto& x : p) {
            float best = 1e30f;
            for (const auto& y : q) {
                const float dx = x.x - y.x, dy = x.y - y.y, dz = x.z - y.z;
                best = std::min(best, dx * dx + dy * dy + dz * dz);
            }
            sum += std::sqrt(best);
        }
        return sum / std::max<std::size_t>(1, p.size());
    };
    return 0.5 * (one_way(sa, sb) + one_way(sb, sa));
}

void Generate() {
    std::cout << "generate\n";
    std::vector<std::uint8_t> rgba;
    int w = 0, h = 0;
    if (!InputImage(&rgba, &w, &h)) { Expect(false, "pre_input_rgba_f32.npy missing"); return; }
    std::string error;
    auto t0 = std::chrono::steady_clock::now();
    auto pipe = hy::Pipeline::Load(weights, &error);
    if (!pipe) { Expect(false, "load " + error); return; }
    std::cout << "  load " << Seconds(t0) << " s\n";
    hy::GenerateOptions o;
    o.steps = 50;
    o.guidance = hy::Config::default_guidance;
    o.seed = 42;
    o.resolution = 512;
    o.max_faces = 1000000;  // run_hunyuan.py --faces 1000000
    hy::GenerateResult r;
    t0 = std::chrono::steady_clock::now();
    // Whole-job progress (per mille, config.hpp ProgressWeights) against the elapsed time.
    std::string last_phase;
    std::vector<std::pair<double, int>> trace;
    const auto progress = [&](const std::string& phase, int done, int total) {
        const double s = Seconds(t0);
        const int pm = total > 0 ? static_cast<int>(1000LL * done / total) : 0;
        trace.emplace_back(s, pm);
        if (phase != last_phase) std::cout << "    " << phase << " at " << s << " s, progress " << pm / 10.0 << " %\n" << std::flush;
        last_phase = phase;
    };
    Expect(pipe->Generate(rgba.data(), w, h, o, progress, nullptr, &r, &error), "generate " + error);
    const double total = Seconds(t0);
    std::cout << "  encode " << r.seconds_encode << " s, denoise " << r.seconds_denoise << " s, decode " << r.seconds_decode
              << " s, mesh " << r.seconds_mesh << " s, total " << total << " s\n";
    const auto& st = pipe->last_stats();
    std::cout << "  grid points " << st.grid_points << " (levels";
    for (std::size_t i = 0; i < st.grid_levels.size() && i < st.grid_points_per_level.size(); ++i)
        std::cout << ' ' << st.grid_levels[i] << ':' << st.grid_points_per_level[i];
    std::cout << "), floaters removed " << st.floaters_removed << " (" << st.floater_faces_removed << " faces)\n";
    {
        bool monotonic = true;
        double worst = 0;
        int best = 0;
        for (const auto& [s, pm] : trace) {
            monotonic = monotonic && pm >= best;
            best = std::max(best, pm);
            worst = std::max(worst, std::fabs(best / 10.0 - 100.0 * s / total));
        }
        std::cout << "  progress at 10..90 % of the time:";
        for (int q = 1; q <= 9; ++q) {
            int at = 0;
            for (const auto& [s, pm] : trace)
                if (s <= total * q / 10.0) at = std::max(at, pm);
            std::cout << ' ' << at / 10;
        }
        std::cout << " %\n  largest gap progress/time " << worst << " points\n";
        Expect(monotonic, "progress never goes back");
        Expect(worst < 20, "progress follows the time (gap < 20 points)");
    }
    std::cout << "  faces " << r.faces << " (before decimation " << r.faces_before_decimation << "), vertices " << r.vertices
              << ", volume " << r.volume << ", closed " << r.closed << ", bbox [" << r.bbox_min[0] << ' ' << r.bbox_min[1] << ' '
              << r.bbox_min[2] << "] .. [" << r.bbox_max[0] << ' ' << r.bbox_max[1] << ' ' << r.bbox_max[2] << "]\n";
    Expect(r.faces > 10000 && r.volume > 0, "non-empty mesh with outward faces");
    Expect(r.closed, "closed mesh");
    if (!out_dir.empty()) {
        std::ofstream(out_dir / "gufo-hunyuan3d-s42.glb", std::ios::binary)
            .write(reinterpret_cast<const char*>(r.glb.data()), static_cast<std::streamsize>(r.glb.size()));
        std::ofstream(out_dir / "gufo-hunyuan3d-s42-preview.png", std::ios::binary)
            .write(reinterpret_cast<const char*>(r.preview_png.data()), static_cast<std::streamsize>(r.preview_png.size()));
        const auto& lat = pipe->last_latents();
        tp::npy::write_f32(out_dir / "gufo_latents_s42.npy", lat.data(), {4096, 64}, &error);
    }
    const auto py = Load("py_latents_s42");
    if (!py.empty()) Compare("final latents vs PyTorch GPU run (seed 42)", pipe->last_latents(), py, 0.25);
    const char* ref = std::getenv("HUNYUAN3D_REF_GLB");
    if (ref) {
        std::ifstream in(ref, std::ios::binary);
        const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        tp::Mesh rm, gm;
        if (!tp::read_glb(bytes, &rm, &error) || !tp::read_glb(r.glb, &gm, &error)) { Expect(false, "read GLB " + error); return; }
        float lo[3], hi[3];
        tp::bounding_box(rm, lo, hi);
        std::cout << "  reference: faces " << rm.faces.size() << ", bbox [" << lo[0] << ' ' << lo[1] << ' ' << lo[2] << "] .. ["
                  << hi[0] << ' ' << hi[1] << ' ' << hi[2] << "]\n";
        float worst = 0;
        for (int a = 0; a < 3; ++a) worst = std::max({worst, std::fabs(lo[a] - r.bbox_min[a]), std::fabs(hi[a] - r.bbox_max[a])});
        const double ch = Chamfer(gm, rm, 20000);
        std::cout << "  bbox max deviation " << std::to_string(worst) << ", Chamfer (vertex samples) " << std::to_string(ch) << '\n';
        Expect(worst < 0.05f, "bbox within 0.05 of the reference");
        Expect(ch < 0.01, "Chamfer < 0.01 (bbox ~2 units)");
    }
    // The decode cascade must not change the form: compare with a GLB of the same image and
    // seed from the dense-256 build (HUNYUAN3D_PREV_GLB, e.g. the 2.2.22 run of 03.12.).
    const char* prev = std::getenv("HUNYUAN3D_PREV_GLB");
    if (prev) {
        std::ifstream in(prev, std::ios::binary);
        const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        tp::Mesh pm, gm;
        if (!tp::read_glb(bytes, &pm, &error) || !tp::read_glb(r.glb, &gm, &error)) { Expect(false, "read GLB " + error); return; }
        float lo[3], hi[3];
        tp::bounding_box(pm, lo, hi);
        float worst = 0;
        for (int a = 0; a < 3; ++a) worst = std::max({worst, std::fabs(lo[a] - r.bbox_min[a]), std::fabs(hi[a] - r.bbox_max[a])});
        // All vertices, both ways (the subsampled Chamfer above is ~0.004-0.005 even for the
        // same mesh with the vertex list shifted by one, so it cannot show "same form"; run of
        // 04.12.: subsampled 0.0039, all vertices mean 9e-8, max 4e-4 at 12 vertices).
        double mean = 0, mx = 0;
        const std::size_t far = NearestStats(gm, pm, &mean, &mx) + NearestStats(pm, gm, nullptr, nullptr);
        std::cout << "  previous build: faces " << pm.faces.size() << " (now " << gm.faces.size() << "), volume "
                  << std::to_string(tp::signed_volume(pm)) << " (now " << std::to_string(r.volume) << "), bbox max deviation "
                  << std::to_string(worst) << ", all vertices: mean " << Sci(mean) << ", max " << Sci(mx) << ", " << far
                  << " vertices >= 0.002 away (both ways)\n";
        Expect(worst < 0.01f, "bbox within 0.01 of the previous build");
        Expect(mean < 1e-5 && far == 0, "same form as the previous build (mean < 1e-5, no vertex >= 0.002 away)");
    }
}

void TripoSG() {
    std::cout << "triposg\n";
    const char* wf = std::getenv("TRIPOSG_WEIGHTS");
    if (!wf) { std::cout << "  skipped: TRIPOSG_WEIGHTS not set\n"; return; }
    std::vector<std::uint8_t> rgba;
    int w = 0, h = 0;
    if (!InputImage(&rgba, &w, &h)) { Expect(false, "pre_input_rgba_f32.npy missing"); return; }
    std::string error;
    auto pipe = tp::Pipeline::Load(wf, &error);
    if (!pipe) { Expect(false, "load " + error); return; }
    tp::GenerateOptions o;
    o.steps = 20;
    o.resolution = 256;
    tp::GenerateResult r;
    const auto t0 = std::chrono::steady_clock::now();
    Expect(pipe->Generate(rgba.data(), w, h, o, nullptr, nullptr, &r, &error), "generate " + error);
    std::cout << "  " << Seconds(t0) << " s, faces " << r.faces << ", closed " << r.closed << ", volume " << r.volume << '\n';
    Expect(r.faces > 5000 && r.closed && r.volume > 0, "TripoSG still gives a closed mesh");
    if (!out_dir.empty())
        std::ofstream(out_dir / "triposg-regression.glb", std::ios::binary)
            .write(reinterpret_cast<const char*>(r.glb.data()), static_cast<std::streamsize>(r.glb.size()));
}

}  // namespace

int main(int argc, char** argv) {
    const char* d = std::getenv("HUNYUAN3D_DUMP_DIR");
    const char* wf = std::getenv("HUNYUAN3D_WEIGHTS");
    const char* o = std::getenv("HUNYUAN3D_OUT_DIR");
    if (!d || !wf) {
        std::cout << "skipped: HUNYUAN3D_DUMP_DIR / HUNYUAN3D_WEIGHTS not set\n";
        return 0;
    }
    dumps = d;
    weights = wf;
    if (o) { out_dir = o; fs::create_directories(out_dir); }
    std::set<std::string> stages;
    for (int i = 1; i < argc; ++i) stages.insert(argv[i]);
    if (stages.empty()) stages = {"dino", "dit", "vae", "enc", "generate"};
    if (stages.count("dino")) Dino();
    if (stages.count("dit")) Dit();
    if (stages.count("vae")) Vae("vae", "vae_z", "vae_latents");
    if (stages.count("enc")) Vae("enc", "enc_z", "enc_latents");
    if (stages.count("generate")) Generate();
    if (stages.count("triposg")) TripoSG();
    std::cout << (failures ? "FAILED " : "passed ") << failures << '\n';
    return failures ? 1 : 0;
}
