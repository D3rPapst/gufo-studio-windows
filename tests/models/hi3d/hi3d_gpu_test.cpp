// Hi3D GPU path vs. the PyTorch probe dumps (run in a GPU pause, see
// tools/hi3d/gpu-pause-check.ps1). Environment: HI3D_DUMP_DIR, HI3D_WEIGHTS_DIR,
// HI3D_IMAGE_RGBA (raw int32 w, int32 h, RGBA8), HI3D_MESH_GLB (coarse mesh), HI3D_OUT_DIR
// (refine result). Stages (arguments, default all):
//   encoder  EncoderHip vs encoder_tokens
//   encoder_cpu  the CPU reference of the same (host only)
//   dit      DitHip (transformer_512): noise seed 42 -> blocks.0 input / modulation /
//            blocks.0 output vs p1_block0_in / p1_block0_out
//   call0    whole first DiT call (positive and zero condition) vs p1_call0.safetensors
//            (written by tools/hi3d/dump_call0.py in the same pause)
//   decoder  DecoderHip: p1_latents -> p1_decoder, p2_latents -> p2_decoder (first 2 M rows)
//   refine   the whole runner: HI3D_MESH_GLB + image -> 1024 GLB in HI3D_OUT_DIR
//            (file name HI3D_OUT_NAME, default hi3d-native-P1-1024-s42)
//   profile  one DiT call per pass (transformer_512 on the p1 voxels, transformer_1024 on
//            the p2 voxels), image and zero condition: first call (GEMM tuning), steady
//            call, and a profiled call with the time per op category; GEMM choices
//   attention  dense GEMM attention (F32 / F16) vs the tiled kernel on random data at the
//            DiT / encoder shapes, with timings (needs no dumps)
// AI-assisted (Claude Code), 2026-11-29.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/models/hi3d/decoder.hpp"
#include "src/models/hi3d/dit.hpp"
#include "src/models/hi3d/encoder.hpp"
#include "src/models/hi3d/hip_ops.hpp"
#include "src/models/hi3d/runner.hpp"
#include "src/models/hi3d/scheduler.hpp"
#include "tests/models/hi3d/st_dump.hpp"

namespace h = gufo::hi3d;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool c, const std::string& what) {
    std::cout << (c ? "  ok    " : "  FAIL  ") << what << '\n' << std::flush;
    if (!c) ++failures;
}
double RelL2(const std::vector<float>& a, const std::vector<float>& r, double* max_abs = nullptr) {
    double num = 0, den = 0, mx = 0;
    for (std::size_t i = 0; i < a.size() && i < r.size(); ++i) {
        const double d = static_cast<double>(a[i]) - r[i];
        num += d * d;
        den += static_cast<double>(r[i]) * r[i];
        mx = std::max(mx, std::fabs(d));
    }
    if (max_abs) *max_abs = mx;
    return std::sqrt(num / std::max(den, 1e-30));
}
std::string Rel(const std::vector<float>& a, const std::vector<float>& r) {
    double mx = 0;
    const double e = RelL2(a, r, &mx);
    return "rel L2 " + std::to_string(e) + ", max abs " + std::to_string(mx);
}
double Seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
std::vector<h::Coord> Coords(const std::vector<std::int64_t>& c, int stride) {
    std::vector<h::Coord> out(c.size() / static_cast<std::size_t>(stride));
    const int o = stride - 3;
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = h::Coord{static_cast<int>(c[i * stride + o]), static_cast<int>(c[i * stride + o + 1]),
                          static_cast<int>(c[i * stride + o + 2])};
    return out;
}
std::int64_t Key(const h::Coord& c) { return (static_cast<std::int64_t>(c.x) * 4096 + c.y) * 4096 + c.z; }
bool Open(hi3d_test::StFile* f, const fs::path& p) {
    std::string e;
    if (f->Open(p, &e)) return true;
    Expect(false, e);
    return false;
}
std::vector<std::uint8_t> ReadAll(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
bool ReadRgba(std::vector<std::uint8_t>* rgba, int* w, int* hgt) {
    const char* img = std::getenv("HI3D_IMAGE_RGBA");
    if (!img) return false;
    const auto raw = ReadAll(img);
    if (raw.size() < 8) return false;
    std::int32_t wh[2];
    std::memcpy(wh, raw.data(), 8);
    *w = wh[0];
    *hgt = wh[1];
    rgba->assign(raw.begin() + 8, raw.end());
    return rgba->size() == static_cast<std::size_t>(*w) * *hgt * 4;
}

struct Ctx {
    fs::path dump, weights;
    std::unique_ptr<h::DitHip> dit;
    std::vector<float> cond;
    bool Dit() {
        if (dit) return true;
        std::string e;
        const auto t0 = std::chrono::steady_clock::now();
        dit = h::DitHip::Create(weights / "transformer_512" / "model.safetensors", &e);
        if (!dit) {
            Expect(false, "DitHip: " + e);
            return false;
        }
        hi3d_test::StFile enc;
        if (!Open(&enc, dump / "encoder_tokens.safetensors")) return false;
        cond = enc.Floats("cond");
        if (!dit->SetCondition(cond.data(), h::DitConfig::cond_tokens, &e)) {
            Expect(false, "SetCondition: " + e);
            return false;
        }
        std::cout << "  transformer_512 on the GPU: " << (dit->device_bytes() >> 20) << " MiB in " << Seconds(t0) << " s\n";
        return true;
    }
};

void StageEncoder(Ctx& c) {
    std::cout << "[encoder]\n";
    std::vector<std::uint8_t> rgba;
    int w = 0, hh = 0;
    if (!ReadRgba(&rgba, &w, &hh)) {
        std::cout << "  skipped (HI3D_IMAGE_RGBA)\n";
        return;
    }
    std::string e;
    auto t0 = std::chrono::steady_clock::now();
    auto enc = h::EncoderHip::Create(c.weights / "encoder", &e);
    if (!enc) {
        Expect(false, "EncoderHip: " + e);
        return;
    }
    std::cout << "  loaded in " << Seconds(t0) << " s\n";
    std::vector<float> cond;
    int tokens = 0;
    t0 = std::chrono::steady_clock::now();
    if (!enc->Encode(rgba.data(), w, hh, &cond, &tokens, &e)) {
        Expect(false, e);
        return;
    }
    std::cout << "  encoded " << tokens << " tokens in " << Seconds(t0) << " s\n";
    hi3d_test::StFile ref;
    if (!Open(&ref, c.dump / "encoder_tokens.safetensors")) return;
    const auto r = ref.Floats("cond");
    Expect(cond.size() == r.size() && RelL2(cond, r) < 1e-3, "condition " + Rel(cond, r));
}

// CPU reference of the conditioning (needs ~1.5 GB host commit; run in the pause).
void StageEncoderCpu(Ctx& c) {
    std::cout << "[encoder_cpu]\n";
    std::vector<std::uint8_t> rgba;
    int w = 0, hh = 0;
    if (!ReadRgba(&rgba, &w, &hh)) {
        std::cout << "  skipped (HI3D_IMAGE_RGBA)\n";
        return;
    }
    int side = 0;
    const auto square = h::prepare_image(rgba.data(), w, hh, &side);
    std::string e;
    std::vector<float> dt, ct, pooled;
    const auto t0 = std::chrono::steady_clock::now();
    {
        h::VitWeights v;
        const auto px = h::dino_pixels(square, side);
        if (!h::load_dinov2(c.weights / "encoder" / "dinov2-large", &v, &e) ||
            !h::vit_forward_cpu(v, px.data(), h::EncoderConfig::dino_size, &dt, nullptr, &e)) {
            Expect(false, e);
            return;
        }
    }
    {
        h::VitWeights v;
        const auto px = h::clip_pixels(square, side);
        if (!h::load_clip_vision(c.weights / "encoder" / "clip-vit-large-patch14", &v, &e) ||
            !h::vit_forward_cpu(v, px.data(), h::EncoderConfig::clip_size, &ct, &pooled, &e)) {
            Expect(false, e);
            return;
        }
    }
    const int tokens = static_cast<int>(dt.size() / h::EncoderConfig::width);
    const auto cond = h::build_condition(dt, tokens, pooled);
    hi3d_test::StFile ref;
    if (!Open(&ref, c.dump / "encoder_tokens.safetensors")) return;
    const auto r = ref.Floats("cond");
    std::cout << "  " << Seconds(t0) << " s\n";
    Expect(cond.size() == r.size() && RelL2(cond, r) < 1e-3, "CPU condition " + Rel(cond, r));
}

void StageDit(Ctx& c) {
    std::cout << "[dit]\n";
    if (!c.Dit()) return;
    hi3d_test::StFile in, out, lat;
    if (!Open(&in, c.dump / "p1_block0_in.safetensors") || !Open(&out, c.dump / "p1_block0_out.safetensors") ||
        !Open(&lat, c.dump / "p1_latents.safetensors"))
        return;
    const auto coords = Coords(lat.Ints("coords"), 4);
    const auto noise = h::torch_randn(coords.size() * 32, 42);
    const h::Schedule s = h::make_schedule(25, coords.size());
    h::DitTrace tr;
    h::DitForwardOptions o;
    o.layer_limit = 1;
    o.stop_after_blocks = true;
    std::string e;
    const auto t0 = std::chrono::steady_clock::now();
    if (!c.dit->Forward(noise.data(), coords, 1000.f * s.timesteps[0], false, nullptr, &tr, &e, o)) {
        Expect(false, e);
        return;
    }
    std::cout << "  input path + block 0: " << Seconds(t0) << " s\n";
    Expect(tr.coarse_coords == Coords(in.Ints("coords"), 4), "coarse coordinates and order");
    Expect(RelL2(tr.mod, in.Floats("mod")) < 2e-3, "modulation " + Rel(tr.mod, in.Floats("mod")));
    Expect(RelL2(tr.block0_in, in.Floats("feats")) < 2e-2, "blocks.0 input " + Rel(tr.block0_in, in.Floats("feats")));
    Expect(RelL2(tr.block0_out, out.Floats("feats")) < 2e-2, "blocks.0 output " + Rel(tr.block0_out, out.Floats("feats")));
}

void StageCall0(Ctx& c) {
    std::cout << "[call0]\n";
    const fs::path f = c.dump / "p1_call0.safetensors";
    if (!fs::exists(f)) {
        std::cout << "  skipped (no " << f.string() << "; run tools/hi3d/dump_call0.py)\n";
        return;
    }
    if (!c.Dit()) return;
    hi3d_test::StFile d;
    if (!Open(&d, f)) return;
    const auto coords = Coords(d.Ints("coords"), 4);
    const auto x = d.Floats("x");
    const float t = d.Floats("t")[0];
    const auto noise = h::torch_randn(coords.size() * 32, 42);
    Expect(RelL2(noise, x) < 1e-5, "our torch.randn equals the probe's noise " + Rel(noise, x));
    for (int neg = 0; neg < 2; ++neg) {
        std::vector<float> v;
        std::string e;
        const auto t0 = std::chrono::steady_clock::now();
        if (!c.dit->Forward(x.data(), coords, t, neg != 0, &v, nullptr, &e)) {
            Expect(false, e);
            return;
        }
        const auto ref = d.Floats(neg ? "v_neg" : "v_pos");
        Expect(RelL2(v, ref) < 3e-2, std::string(neg ? "zero condition" : "image condition") + " velocity " + Rel(v, ref) +
                                         " (" + std::to_string(Seconds(t0)) + " s)");
    }
}

void DecoderCase(h::DecoderHip& dec, const fs::path& lat_file, const fs::path& dec_file, int res) {
    hi3d_test::StFile lat, ref;
    if (!Open(&lat, lat_file) || !Open(&ref, dec_file)) return;
    const auto coords = Coords(lat.Ints("coords"), 4);
    const auto z = lat.Floats("feats");
    h::DecodedPoints p;
    h::DecoderTrace tr;
    std::string e;
    const auto t0 = std::chrono::steady_clock::now();
    if (!dec.Decode(coords, z.data(), res, &p, &e, &tr)) {
        Expect(false, e);
        return;
    }
    std::cout << "  " << lat_file.filename().string() << ": " << Seconds(t0) << " s, levels";
    for (auto n : tr.points_per_level) std::cout << ' ' << n;
    std::cout << '\n';
    const auto rc = Coords(ref.Ints("grid_coord"), 3);
    const std::int64_t total = ref.Ints("total_rows")[0];
    const auto rf = ref.Floats("feat");
    std::unordered_map<std::int64_t, std::size_t> idx;
    for (std::size_t i = 0; i < rc.size(); ++i) idx[Key(rc[i])] = i;
    std::vector<float> a, r;
    std::size_t common = 0;
    for (std::size_t i = 0; i < p.coords.size(); ++i) {
        auto it = idx.find(Key(p.coords[i]));
        if (it == idx.end()) continue;
        ++common;
        for (int k = 0; k < 32; ++k) {
            a.push_back(p.feat[i * 32 + static_cast<std::size_t>(k)]);
            r.push_back(rf[it->second * 32 + static_cast<std::size_t>(k)]);
        }
    }
    std::cout << "  points ours " << p.coords.size() << ", reference " << total << " (dumped " << rc.size() << "), common "
              << common << '\n';
    const bool full = static_cast<std::int64_t>(rc.size()) == total;
    const double jac = static_cast<double>(common) / static_cast<double>(p.coords.size() + rc.size() - common);
    if (full) Expect(jac > 0.995, "point set Jaccard " + std::to_string(jac));
    Expect(RelL2(a, r) < 3e-2, "attributes on common points " + Rel(a, r));
}

void StageDecoder(Ctx& c) {
    std::cout << "[decoder]\n";
    std::string e;
    auto dec = h::DecoderHip::Create(c.weights / "vae" / "model.safetensors", &e);
    if (!dec) {
        Expect(false, "DecoderHip: " + e);
        return;
    }
    DecoderCase(*dec, c.dump / "p1_latents.safetensors", c.dump / "p1_decoder.safetensors", 64);
    DecoderCase(*dec, c.dump / "p2_latents.safetensors", c.dump / "p2_decoder.safetensors", 128);
}

void StageRefine(Ctx& c) {
    std::cout << "[refine]\n";
    const char* mesh = std::getenv("HI3D_MESH_GLB");
    const char* out = std::getenv("HI3D_OUT_DIR");
    gufo::triposg::ObjektRequest r;
    if (!mesh || !out || !ReadRgba(&r.rgba, &r.width, &r.height)) {
        std::cout << "  skipped (HI3D_MESH_GLB, HI3D_OUT_DIR, HI3D_IMAGE_RGBA)\n";
        return;
    }
    c.dit.reset();   // the runner loads its own models
    std::string e;
    auto runner = h::CreateObjektRunner(c.weights, &e);
    if (!runner) {
        Expect(false, "runner: " + e);
        return;
    }
    r.mesh_glb = ReadAll(mesh);
    r.resolution = 1024;
    r.steps = 25;
    r.seed = 42;
    r.max_faces = 0;
    gufo::triposg::ObjektResult res;
    const auto t0 = std::chrono::steady_clock::now();
    std::string last;
    // Whole-job progress (per mille, see progress.hpp) against the elapsed time.
    std::vector<std::pair<double, int>> trace;
    const bool ok = runner->Run(
        r,
        [&](const std::string& phase, int done, int total) {
            const double s = Seconds(t0);
            const int pm = total > 0 ? static_cast<int>(1000LL * done / total) : 0;
            trace.emplace_back(s, pm);
            if (phase != last) {
                std::cout << "  phase " << phase << " at " << s << " s, progress " << pm / 10.0 << " %\n" << std::flush;
                last = phase;
            }
        },
        nullptr, &res, &e);
    Expect(ok, "refine P1 -> 1024: " + e);
    if (!ok) return;
    {
        const double end = Seconds(t0);
        bool monotonic = true;
        double worst = 0;
        int best = 0;
        for (const auto& [s, pm] : trace) {
            monotonic = monotonic && pm >= best;
            best = std::max(best, pm);
            worst = std::max(worst, std::fabs(best / 10.0 - 100.0 * s / end));
        }
        std::cout << "  progress at 10..90 % of the time:";
        for (int q = 1; q <= 9; ++q) {
            int at = 0;
            for (const auto& [s, pm] : trace)
                if (s <= end * q / 10.0) at = std::max(at, pm);
            std::cout << ' ' << at / 10;
        }
        std::cout << " %\n  largest gap progress/time " << worst << " points\n";
        Expect(monotonic, "progress never goes back");
        Expect(worst < 12, "progress follows the time (gap < 12 points)");
    }
    std::cout << "  total " << Seconds(t0) << " s: encode " << res.seconds_encode << ", denoise " << res.seconds_denoise
              << ", decode " << res.seconds_decode << ", mesh " << res.seconds_mesh << "; " << res.faces << " faces ("
              << res.faces_before_decimation << " before), closed " << (res.closed ? "yes" : "no") << '\n';
    fs::create_directories(out);
    const char* name_env = std::getenv("HI3D_OUT_NAME");
    const std::string name = name_env && *name_env ? name_env : "hi3d-native-P1-1024-s42";
    std::ofstream(fs::path(out) / (name + ".glb"), std::ios::binary)
        .write(reinterpret_cast<const char*>(res.glb.data()), static_cast<std::streamsize>(res.glb.size()));
    if (!res.preview_png.empty())
        std::ofstream(fs::path(out) / (name + ".png"), std::ios::binary)
            .write(reinterpret_cast<const char*>(res.preview_png.data()), static_cast<std::streamsize>(res.preview_png.size()));
    Expect(res.faces > 100000, "result has faces");
}

void StageProfile(Ctx& c) {
    namespace g = gufo::hi3d::gpu;
    std::cout << "[profile]\n";
    const char* mode = std::getenv("HI3D_GEMM");
    std::cout << "  HI3D_GEMM=" << (mode ? mode : "(tune)") << "\n";
    hi3d_test::StFile enc, l1, l2;
    if (!Open(&enc, c.dump / "encoder_tokens.safetensors") || !Open(&l1, c.dump / "p1_latents.safetensors") ||
        !Open(&l2, c.dump / "p2_latents.safetensors"))
        return;
    const auto cond = enc.Floats("cond");
    c.dit.reset();
    g::trim_cache();
    struct Pass {
        const char* name;
        const char* model;
        std::vector<h::Coord> coords;
    };
    const Pass passes[2] = {{"pass 1", "transformer_512", Coords(l1.Ints("coords"), 4)},
                            {"pass 2", "transformer_1024", Coords(l2.Ints("coords"), 4)}};
    for (const Pass& p : passes) {
        std::string e;
        auto t0 = std::chrono::steady_clock::now();
        auto dit = h::DitHip::Create(c.weights / p.model / "model.safetensors", &e);
        if (!dit || !dit->SetCondition(cond.data(), h::DitConfig::cond_tokens, &e)) {
            Expect(false, std::string(p.model) + ": " + e);
            return;
        }
        std::cout << "  " << p.name << ": " << p.model << " loaded in " << Seconds(t0) << " s, " << p.coords.size()
                  << " voxels\n";
        const auto x = h::torch_randn(p.coords.size() * 32, 42);
        const float t = 1000.f * h::make_schedule(25, p.coords.size()).timesteps[0];
        for (int neg = 0; neg < 2; ++neg) {
            std::vector<float> v;
            const char* what = neg ? "zero condition" : "image condition";
            t0 = std::chrono::steady_clock::now();
            if (!dit->Forward(x.data(), p.coords, t, neg != 0, &v, nullptr, &e)) {
                Expect(false, e);
                return;
            }
            const double first = Seconds(t0);
            t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 2; ++r) dit->Forward(x.data(), p.coords, t, neg != 0, &v, nullptr, &e);
            const double steady = Seconds(t0) / 2;
            g::profile_enable(true);
            t0 = std::chrono::steady_clock::now();
            dit->Forward(x.data(), p.coords, t, neg != 0, &v, nullptr, &e);
            const double profiled = Seconds(t0);
            g::profile_enable(false);
            std::cout << "  " << p.name << ", " << what << ": first call " << first << " s (with GEMM tuning), steady "
                      << steady << " s, profiled " << profiled << " s\n";
            for (const auto& l : g::profile_take())
                std::printf("      %-48s %8.3f s %5.1f %%  %lld calls\n", l.name.c_str(), l.seconds,
                            100.0 * l.seconds / std::max(profiled, 1e-9), l.count);
            std::fflush(stdout);
        }
        dit.reset();
        g::trim_cache();
    }
    for (const auto& l : g::gemm_tuning_report()) std::cout << "  " << l << "\n";
}

// Dense attention (GEMM - softmax - GEMM) against the tiled kernel that matched the
// probe dumps; a CPU reference for the smallest case.
void StageAttention() {
    namespace g = gufo::hi3d::gpu;
    std::cout << "[attention]\n";
    std::string e;
    auto ctx = g::Context::Create(&e);
    if (!ctx) {
        Expect(false, "context: " + e);
        return;
    }
    struct Case {
        const char* name;
        int tq, tk, heads, d;
    };
    const Case cases[] = {{"DiT self, pass 1 (718 tokens)", 718, 718, 22, 96},
                          {"DiT cross, pass 2 (4220 x 2917)", 4220, 2917, 22, 96},
                          {"DiT self, pass 2 (4220 tokens, chunked)", 4220, 4220, 22, 96},
                          {"encoder DINOv2 (2917 tokens)", 2917, 2917, 16, 64},
                          {"odd sizes (37 x 45, 3 heads)", 37, 45, 3, 96}};
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.5f);
    for (const Case& k : cases) {
        const int hd = k.heads * k.d;
        std::vector<float> q(static_cast<std::size_t>(k.tq) * hd), kv(static_cast<std::size_t>(k.tk) * 2 * hd);
        for (float& x : q) x = nd(rng);
        for (float& x : kv) x = nd(rng);
        g::F32 dq, dkv, o_ref(q.size()), o32(q.size()), o16(q.size());
        dq.upload(q);
        dkv.upload(kv);
        g::AttentionArgs a;
        a.q = dq.data();
        a.q_stride = hd;
        a.k = dkv.data();
        a.v = dkv.data() + hd;
        a.kv_stride = 2 * hd;
        a.out_stride = hd;
        a.tq = k.tq;
        a.tk = k.tk;
        a.heads = k.heads;
        a.d = k.d;
        a.scale = 1.f / std::sqrt(static_cast<float>(k.d));
        auto timed = [&](auto&& fn) {
            fn();   // warm-up (rocBLAS kernels, scratch)
            g::synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 3; ++r) fn();
            g::synchronize();
            return Seconds(t0) * 1000.0 / 3.0;
        };
        a.out = o_ref.data();
        const double ms_ref = timed([&] { g::attention(a); });
        a.out = o32.data();
        a.half = false;
        const double ms32 = timed([&] { g::attention(*ctx, a); });
        a.out = o16.data();
        a.half = true;
        a.fused = false;
        const double ms16 = timed([&] { g::attention(*ctx, a); });
        g::F32 ofu(q.size());
        a.out = ofu.data();
        a.fused = true;
        const double msfu = k.d == 96 ? timed([&] { g::attention(*ctx, a); }) : 0.0;
        const auto r = o_ref.download(), f32 = o32.download(), f16 = o16.download(), fu = ofu.download();
        std::cout << "  " << k.name << ": tiled " << ms_ref << " ms, GEMM F32 " << ms32 << " ms, GEMM F16 " << ms16
                  << " ms, fused WMMA F16 " << msfu << " ms\n";
        Expect(RelL2(f32, r) < 1e-4, std::string("  F32 vs tiled ") + Rel(f32, r));
        Expect(RelL2(f16, r) < 5e-3, std::string("  F16 vs tiled ") + Rel(f16, r));
        if (k.d == 96) Expect(RelL2(fu, r) < 5e-3, std::string("  fused vs tiled ") + Rel(fu, r));
        if (k.tq <= 1000) {
            std::vector<float> cpu(q.size()), sc(static_cast<std::size_t>(k.tk));
            for (int h = 0; h < k.heads; ++h)
                for (int i = 0; i < k.tq; ++i) {
                    const float* qi = q.data() + static_cast<std::size_t>(i) * hd + h * k.d;
                    double mx = -1e300;
                    for (int j = 0; j < k.tk; ++j) {
                        const float* kj = kv.data() + static_cast<std::size_t>(j) * 2 * hd + h * k.d;
                        double s = 0;
                        for (int c = 0; c < k.d; ++c) s += static_cast<double>(qi[c]) * kj[c];
                        sc[static_cast<std::size_t>(j)] = static_cast<float>(s * a.scale);
                        mx = std::max(mx, static_cast<double>(sc[static_cast<std::size_t>(j)]));
                    }
                    double sum = 0;
                    std::vector<double> acc(static_cast<std::size_t>(k.d), 0.0);
                    for (int j = 0; j < k.tk; ++j) {
                        const double p = std::exp(sc[static_cast<std::size_t>(j)] - mx);
                        sum += p;
                        const float* vj = kv.data() + static_cast<std::size_t>(j) * 2 * hd + hd + h * k.d;
                        for (int c = 0; c < k.d; ++c) acc[static_cast<std::size_t>(c)] += p * vj[c];
                    }
                    for (int c = 0; c < k.d; ++c)
                        cpu[static_cast<std::size_t>(i) * hd + h * k.d + c] = static_cast<float>(acc[static_cast<std::size_t>(c)] / sum);
                }
            Expect(RelL2(r, cpu) < 1e-4, std::string("  tiled vs CPU ") + Rel(r, cpu));
            Expect(RelL2(f32, cpu) < 1e-4, std::string("  F32 vs CPU ") + Rel(f32, cpu));
        }
    }
    ctx.reset();
    std::cout << "  cached " << (g::cached_bytes() >> 20) << " MiB before trim\n";
    g::trim_cache();
    Expect(g::cached_bytes() == 0, "cache trimmed");
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    if (argc == 2 && std::string(argv[1]) == "attention") {   // needs no dumps / weights
        StageAttention();
        std::cout << (failures == 0 ? "hi3d_gpu_test: all passed\n" : "hi3d_gpu_test: FAILURES\n");
        return failures == 0 ? 0 : 1;
    }
    const char* dump = std::getenv("HI3D_DUMP_DIR");
    const char* weights = std::getenv("HI3D_WEIGHTS_DIR");
    if (!dump || !weights) {
        std::cout << "hi3d_gpu_test: skipped (set HI3D_DUMP_DIR and HI3D_WEIGHTS_DIR)\n";
        return 0;
    }
    Ctx c;
    c.dump = dump;
    c.weights = weights;
    std::set<std::string> stages;
    for (int i = 1; i < argc; ++i) stages.insert(argv[i]);
    auto want = [&](const char* s) { return stages.empty() || stages.count(s) != 0; };
    if (want("encoder")) StageEncoder(c);
    if (want("encoder_cpu")) StageEncoderCpu(c);
    if (want("dit")) StageDit(c);
    if (want("call0")) StageCall0(c);
    if (want("decoder")) {
        c.dit.reset();
        StageDecoder(c);
    }
    if (want("refine")) StageRefine(c);
    if (stages.count("attention")) StageAttention();
    if (stages.count("profile")) StageProfile(c);
    std::cout << (failures == 0 ? "hi3d_gpu_test: all passed\n" : "hi3d_gpu_test: FAILURES\n");
    return failures == 0 ? 0 : 1;
}
