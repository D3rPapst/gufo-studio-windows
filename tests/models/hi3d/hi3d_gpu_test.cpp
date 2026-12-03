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
// AI-assisted (Claude Code), 2026-11-29.
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/models/hi3d/decoder.hpp"
#include "src/models/hi3d/dit.hpp"
#include "src/models/hi3d/encoder.hpp"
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
    const bool ok = runner->Run(
        r,
        [&last](const std::string& phase, int done, int total) {
            if (phase != last) {
                std::cout << "  phase " << phase << " (" << total << ")\n" << std::flush;
                last = phase;
            }
            (void)done;
        },
        nullptr, &res, &e);
    Expect(ok, "refine P1 -> 1024: " + e);
    if (!ok) return;
    std::cout << "  total " << Seconds(t0) << " s: encode " << res.seconds_encode << ", denoise " << res.seconds_denoise
              << ", decode " << res.seconds_decode << ", mesh " << res.seconds_mesh << "; " << res.faces << " faces ("
              << res.faces_before_decimation << " before), closed " << (res.closed ? "yes" : "no") << '\n';
    fs::create_directories(out);
    std::ofstream(fs::path(out) / "hi3d-native-P1-1024-s42.glb", std::ios::binary)
        .write(reinterpret_cast<const char*>(res.glb.data()), static_cast<std::streamsize>(res.glb.size()));
    if (!res.preview_png.empty())
        std::ofstream(fs::path(out) / "hi3d-native-P1-1024-s42.png", std::ios::binary)
            .write(reinterpret_cast<const char*>(res.preview_png.data()), static_cast<std::streamsize>(res.preview_png.size()));
    Expect(res.faces > 100000, "result has faces");
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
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
    std::cout << (failures == 0 ? "hi3d_gpu_test: all passed\n" : "hi3d_gpu_test: FAILURES\n");
    return failures == 0 ? 0 : 1;
}
