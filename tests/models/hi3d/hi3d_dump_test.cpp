// Hi3D CPU reference vs. the PyTorch-ROCm probe dumps (Lars P1 -> 1024, seed 42,
// dump-P1-1024): HI3D_DUMP_DIR = the dump folder, HI3D_WEIGHTS_DIR = the hi3d-official/
// Hi3Dv1.0 snapshot. Stages (arguments, default all):
//   mod      t_embedder + adaLN at the first model time vs p1_block0_in.mod
//   input    torch.randn noise (seed 42) -> input_layer + IO blocks + downsampling vs
//            p1_block0_in (coarse coords and features)
//   block0   blocks.0 on the dumped input, modulation and encoder tokens vs p1_block0_out
//   decoder  p1_latents -> PTv3 decoder vs p1_decoder (points, sign logits, attributes)
//   encoder  HI3D_IMAGE_RGBA (raw: int32 width, int32 height, RGBA8 rows; made from the
//            probe's input PNG) -> prepare + DINOv2 756 + CLIP-L -> encoder_tokens
//   mesh     p1_decoder -> FlexiCubes -> fill holes -> voxelize 128^3 vs the coordinates of
//            pass 2 (p2_latents)
// The probe ran the DiT in FP16 and the decoder's Linear / attention layers in FP16 under
// autocast; this path is FP32, so the comparison reports relative errors.
// Skips (exit 0) when the folders are not set. AI-assisted (Claude Code), 2026-11-29.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/models/hi3d/decoder.hpp"
#include "src/models/hi3d/dit.hpp"
#include "src/models/hi3d/encoder.hpp"
#include "src/models/hi3d/mesh_extract.hpp"
#include "src/models/hi3d/scheduler.hpp"
#include "src/models/hi3d/voxelize.hpp"
#include "src/models/trellis2/mesh_post.hpp"
#include "tests/models/hi3d/st_dump.hpp"

namespace h = gufo::hi3d;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool c, const std::string& what) {
    std::cout << (c ? "  ok    " : "  FAIL  ") << what << '\n';
    if (!c) ++failures;
}

struct Err {
    double rel_l2 = 0, max_abs = 0, ref_rms = 0;
};
Err Compare(const std::vector<float>& a, const std::vector<float>& ref) {
    Err e;
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - ref[i];
        num += d * d;
        den += static_cast<double>(ref[i]) * ref[i];
        e.max_abs = std::max(e.max_abs, std::fabs(d));
    }
    e.rel_l2 = std::sqrt(num / std::max(den, 1e-30));
    e.ref_rms = std::sqrt(den / std::max<std::size_t>(1, a.size()));
    return e;
}
std::string Fmt(const Err& e) {
    return "rel L2 " + std::to_string(e.rel_l2) + ", max abs " + std::to_string(e.max_abs) + " (ref rms " +
           std::to_string(e.ref_rms) + ")";
}

std::vector<h::Coord> Coords4(const std::vector<std::int64_t>& c) {   // [n, 4] batch | xyz
    std::vector<h::Coord> out(c.size() / 4);
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = h::Coord{static_cast<int>(c[i * 4 + 1]), static_cast<int>(c[i * 4 + 2]), static_cast<int>(c[i * 4 + 3])};
    return out;
}
std::vector<h::Coord> Coords3(const std::vector<std::int64_t>& c) {
    std::vector<h::Coord> out(c.size() / 3);
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = h::Coord{static_cast<int>(c[i * 3]), static_cast<int>(c[i * 3 + 1]), static_cast<int>(c[i * 3 + 2])};
    return out;
}
std::int64_t Key(const h::Coord& c) { return (static_cast<std::int64_t>(c.x) * 4096 + c.y) * 4096 + c.z; }

double Seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool Open(hi3d_test::StFile* f, const fs::path& p) {
    std::string error;
    if (!f->Open(p, &error)) {
        std::cerr << error << '\n';
        ++failures;
        return false;
    }
    return true;
}

struct Ctx {
    fs::path dump, weights;
    bool dit_loaded = false;
    h::DitWeights dit;
    bool LoadDit() {
        if (dit_loaded) return true;
        const auto t0 = std::chrono::steady_clock::now();
        std::string error;
        if (!h::DitWeights::FromFile(weights / "transformer_512" / "model.safetensors", &dit, &error)) {
            std::cerr << error << '\n';
            ++failures;
            return false;
        }
        dit_loaded = true;
        std::cout << "  transformer_512 stem loaded in " << Seconds(t0) << " s\n";
        return true;
    }
};

void StageMod(Ctx& c) {
    std::cout << "[mod]\n";
    hi3d_test::StFile in, lat;
    if (!Open(&in, c.dump / "p1_block0_in.safetensors") || !Open(&lat, c.dump / "p1_latents.safetensors") || !c.LoadDit())
        return;
    const std::size_t n = static_cast<std::size_t>(lat.Info("coords").shape[0]);
    const h::Schedule s = h::make_schedule(h::SamplerConfig::steps, n);
    const float t = 1000.f * s.timesteps[0];
    const auto mod = h::dit_modulation(c.dit, h::dit_time_embedding(c.dit, t));
    const Err e = Compare(mod, in.Floats("mod"));
    std::cout << "  voxels " << n << ", warp " << s.warp << ", model time " << t << '\n';
    Expect(e.rel_l2 < 2e-3, "modulation " + Fmt(e));
}

void StageInput(Ctx& c) {
    std::cout << "[input]\n";
    hi3d_test::StFile in, lat;
    if (!Open(&in, c.dump / "p1_block0_in.safetensors") || !Open(&lat, c.dump / "p1_latents.safetensors") || !c.LoadDit())
        return;
    const std::vector<h::Coord> coords = Coords4(lat.Ints("coords"));
    const std::size_t n = coords.size();
    const h::Schedule s = h::make_schedule(h::SamplerConfig::steps, n);
    const std::vector<float> noise = h::torch_randn(n * 32, 42);
    std::vector<float> cond(static_cast<std::size_t>(h::DitConfig::cond_tokens) * h::DitConfig::cond_dim, 0.f);
    h::DitTrace trace;
    h::DitForwardOptions opt;
    opt.layer_limit = 0;
    opt.stop_after_blocks = true;
    std::string error;
    const auto t0 = std::chrono::steady_clock::now();
    if (!h::dit_forward_cpu(c.dit, noise.data(), coords, cond.data(), h::DitConfig::cond_tokens, 1000.f * s.timesteps[0],
                            nullptr, &trace, &error, opt)) {
        Expect(false, "input path: " + error);
        return;
    }
    std::cout << "  input path " << Seconds(t0) << " s\n";
    const std::vector<h::Coord> ref_coords = Coords4(in.Ints("coords"));
    Expect(trace.coarse_coords == ref_coords,
           "coarse coordinates and order (" + std::to_string(trace.coarse_coords.size()) + " vs " +
               std::to_string(ref_coords.size()) + ")");
    if (trace.coarse_coords.size() == ref_coords.size()) {
        const Err e = Compare(trace.block0_in, in.Floats("feats"));
        Expect(e.rel_l2 < 2e-2, "blocks.0 input (noise -> IO path) " + Fmt(e));
    }
}

void StageBlock0(Ctx& c) {
    std::cout << "[block0]\n";
    hi3d_test::StFile in, out, enc;
    if (!Open(&in, c.dump / "p1_block0_in.safetensors") || !Open(&out, c.dump / "p1_block0_out.safetensors") ||
        !Open(&enc, c.dump / "encoder_tokens.safetensors") || !c.LoadDit())
        return;
    const std::vector<h::Coord> coords = Coords4(in.Ints("coords"));
    std::vector<float> hidden = in.Floats("feats");
    const std::vector<float> mod = in.Floats("mod");
    const std::vector<float> cond = enc.Floats("cond");
    h::DitBlockWeights b;
    std::string error;
    if (!c.dit.load_block(0, &b, &error)) {
        Expect(false, error);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!h::dit_block_cpu(c.dit.shape, b, hidden.data(), coords, mod.data(), cond.data(), h::DitConfig::cond_tokens,
                          &error)) {
        Expect(false, error);
        return;
    }
    std::cout << "  " << coords.size() << " tokens, block " << Seconds(t0) << " s\n";
    const std::vector<float> ref = out.Floats("feats");
    const std::vector<float> start = in.Floats("feats");
    std::vector<float> delta(ref.size()), ref_delta(ref.size());
    for (std::size_t i = 0; i < ref.size(); ++i) {
        delta[i] = hidden[i] - start[i];
        ref_delta[i] = ref[i] - start[i];
    }
    const Err e = Compare(hidden, ref), ed = Compare(delta, ref_delta);
    Expect(e.rel_l2 < 1e-2, "blocks.0 output " + Fmt(e));
    Expect(ed.rel_l2 < 3e-2, "blocks.0 update (out - in) " + Fmt(ed));
}

void StageDecoder(Ctx& c) {
    std::cout << "[decoder]\n";
    hi3d_test::StFile lat, dec;
    if (!Open(&lat, c.dump / "p1_latents.safetensors") || !Open(&dec, c.dump / "p1_decoder.safetensors")) return;
    h::DecoderWeights w;
    std::string error;
    auto t0 = std::chrono::steady_clock::now();
    if (!h::DecoderWeights::FromFile(c.weights / "vae" / "model.safetensors", &w, &error)) {
        Expect(false, error);
        return;
    }
    std::cout << "  vae loaded (" << w.parameter_count() << " parameters) in " << Seconds(t0) << " s\n";
    const std::vector<h::Coord> coords = Coords4(lat.Ints("coords"));
    const std::vector<float> latents = lat.Floats("feats");
    h::DecodedPoints out;
    h::DecoderTrace trace;
    t0 = std::chrono::steady_clock::now();
    if (!h::decode_cpu(w, coords, latents.data(), 64, &out, &error, &trace)) {
        Expect(false, error);
        return;
    }
    std::cout << "  decoded in " << Seconds(t0) << " s, points per level:";
    for (auto p : trace.points_per_level) std::cout << ' ' << p;
    std::cout << '\n';
    const std::vector<h::Coord> ref_coords = Coords3(dec.Ints("grid_coord"));
    const std::vector<float> ref_feat = dec.Floats("feat"), ref_sign = dec.Floats("sdf_sign");
    Expect(out.resolution == static_cast<int>(dec.Ints("resolution")[0]), "resolution " + std::to_string(out.resolution));
    std::unordered_map<std::int64_t, std::size_t> ref_index;
    for (std::size_t i = 0; i < ref_coords.size(); ++i) ref_index[Key(ref_coords[i])] = i;
    std::size_t common = 0, same_position = 0;
    std::vector<float> a_feat, r_feat, a_sign, r_sign;
    std::size_t sign_agree = 0, sign_total = 0;
    for (std::size_t i = 0; i < out.coords.size(); ++i) {
        auto it = ref_index.find(Key(out.coords[i]));
        if (it == ref_index.end()) continue;
        ++common;
        if (it->second == i) ++same_position;
        for (int k = 0; k < 32; ++k) {
            a_feat.push_back(out.feat[i * 32 + static_cast<std::size_t>(k)]);
            r_feat.push_back(ref_feat[it->second * 32 + static_cast<std::size_t>(k)]);
        }
        for (int k = 0; k < 8; ++k) {
            const float a = out.sign[i * 8 + static_cast<std::size_t>(k)], r = ref_sign[it->second * 8 + static_cast<std::size_t>(k)];
            a_sign.push_back(a);
            r_sign.push_back(r);
            sign_agree += (a >= 0.f) == (r >= 0.f);
            ++sign_total;
        }
    }
    const double jaccard = static_cast<double>(common) / static_cast<double>(out.coords.size() + ref_coords.size() - common);
    std::cout << "  points: ours " << out.coords.size() << ", reference " << ref_coords.size() << ", common " << common
              << " (same row " << same_position << "), Jaccard " << jaccard << '\n';
    Expect(jaccard > 0.995, "decoded point set (Jaccard " + std::to_string(jaccard) + ")");
    const Err ef = Compare(a_feat, r_feat), es = Compare(a_sign, r_sign);
    Expect(ef.rel_l2 < 2e-2, "attributes on common points " + Fmt(ef));
    Expect(es.rel_l2 < 2e-2, "sign logits on common points " + Fmt(es));
    Expect(static_cast<double>(sign_agree) / std::max<std::size_t>(1, sign_total) > 0.999,
           "corner signs agree " + std::to_string(sign_agree) + " / " + std::to_string(sign_total));
}

void StageEncoder(Ctx& c) {
    std::cout << "[encoder]\n";
    const char* img = std::getenv("HI3D_IMAGE_RGBA");
    if (!img) {
        std::cout << "  skipped (set HI3D_IMAGE_RGBA)\n";
        return;
    }
    std::ifstream f(img, std::ios::binary);
    std::int32_t wh[2] = {0, 0};
    f.read(reinterpret_cast<char*>(wh), 8);
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(wh[0]) * wh[1] * 4);
    f.read(reinterpret_cast<char*>(rgba.data()), static_cast<std::streamsize>(rgba.size()));
    if (!f || wh[0] <= 0) {
        Expect(false, std::string("cannot read ") + img);
        return;
    }
    hi3d_test::StFile enc;
    if (!Open(&enc, c.dump / "encoder_tokens.safetensors")) return;
    int side = 0;
    const auto square = h::prepare_image(rgba.data(), wh[0], wh[1], &side);
    std::cout << "  image " << wh[0] << "x" << wh[1] << " -> prepared square " << side << '\n';
    std::string error;
    std::vector<float> dt, ct, pooled;
    auto t0 = std::chrono::steady_clock::now();
    {
        // One tower at a time keeps the host peak near 1.3 GB.
        h::VitWeights dino;
        if (!h::load_dinov2(c.weights / "encoder" / "dinov2-large", &dino, &error)) {
            Expect(false, error);
            return;
        }
        const auto dp = h::dino_pixels(square, side);
        if (!h::vit_forward_cpu(dino, dp.data(), h::EncoderConfig::dino_size, &dt, nullptr, &error)) {
            Expect(false, error);
            return;
        }
    }
    std::cout << "  DINOv2 (load + forward) " << Seconds(t0) << " s\n";
    t0 = std::chrono::steady_clock::now();
    {
        h::VitWeights clip;
        if (!h::load_clip_vision(c.weights / "encoder" / "clip-vit-large-patch14", &clip, &error)) {
            Expect(false, error);
            return;
        }
        const auto cp = h::clip_pixels(square, side);
        if (!h::vit_forward_cpu(clip, cp.data(), h::EncoderConfig::clip_size, &ct, &pooled, &error)) {
            Expect(false, error);
            return;
        }
    }
    std::cout << "  CLIP (load + forward) " << Seconds(t0) << " s\n";
    const int tokens = static_cast<int>(dt.size() / h::EncoderConfig::width);
    const auto cond = h::build_condition(dt, tokens, pooled);
    const auto ref = enc.Floats("cond");
    Expect(cond.size() == ref.size(), "condition shape [" + std::to_string(tokens) + ", 2048]");
    if (cond.size() != ref.size()) return;
    std::vector<float> a1, r1, a2, r2;
    for (int t = 0; t < tokens; ++t)
        for (int k = 0; k < 2048; ++k) {
            const std::size_t i = static_cast<std::size_t>(t) * 2048 + k;
            (k < 1024 ? a1 : a2).push_back(cond[i]);
            (k < 1024 ? r1 : r2).push_back(ref[i]);
        }
    const Err e1 = Compare(a1, r1), e2 = Compare(a2, r2);
    Expect(e1.rel_l2 < 1e-3, "DINOv2 tokens " + Fmt(e1));
    Expect(e2.rel_l2 < 1e-3, "CLIP pooled " + Fmt(e2));
}

void StageMesh(Ctx& c) {
    std::cout << "[mesh]\n";
    hi3d_test::StFile dec, lat1, lat2;
    if (!Open(&dec, c.dump / "p1_decoder.safetensors") || !Open(&lat1, c.dump / "p1_latents.safetensors") ||
        !Open(&lat2, c.dump / "p2_latents.safetensors"))
        return;
    h::DecodedPoints p;
    p.resolution = static_cast<int>(dec.Ints("resolution")[0]);
    p.coords = Coords3(dec.Ints("grid_coord"));
    p.feat = dec.Floats("feat");
    p.sign = dec.Floats("sdf_sign");
    h::grid_matrix(Coords4(lat1.Ints("coords")), p.matrix);
    auto t0 = std::chrono::steady_clock::now();
    h::ExtractStats xs;
    h::Mesh mesh = h::point_to_mesh(p, &xs);
    std::cout << "  FlexiCubes: " << xs.cubes << " cubes, " << xs.cube_vertices << " corners -> " << mesh.vertices.size()
              << " vertices, " << mesh.faces.size() << " faces in " << Seconds(t0) << " s\n";
    t0 = std::chrono::steady_clock::now();
    const h::HoleStats hs = h::fill_mesh_holes(&mesh);
    const auto ms = gufo::trellis2::mesh_stats(mesh);
    std::cout << "  holes: " << hs.loops << " loops, " << hs.filled << " filled, +" << hs.added_faces << " faces, open edges "
              << ms.open_edges << " (" << Seconds(t0) << " s)\n";
    Expect(!mesh.faces.empty(), "mesh not empty");
    t0 = std::chrono::steady_clock::now();
    const h::AdaptiveVoxels v = h::adaptive_voxelize(mesh, 128, 90000);
    std::cout << "  voxelized at " << v.resolution << "^3: " << v.coords.size() << " voxels (" << Seconds(t0) << " s)\n";
    const std::vector<h::Coord> ref = Coords4(lat2.Ints("coords"));
    std::set<std::int64_t> a, r;
    for (const auto& q : v.coords) a.insert(Key(q));
    for (const auto& q : ref) r.insert(Key(q));
    std::size_t common = 0;
    for (auto k : a) common += r.count(k);
    const double jaccard = static_cast<double>(common) / static_cast<double>(a.size() + r.size() - common);
    std::cout << "  pass-2 voxels: ours " << a.size() << ", reference " << r.size() << ", common " << common << ", Jaccard "
              << jaccard << (v.coords == ref ? " (identical incl. order)" : "") << '\n';
    Expect(v.resolution == 128, "no shrinking at 128");
    Expect(jaccard > 0.99, "pass-2 voxel set (Jaccard " + std::to_string(jaccard) + ")");
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    const char* dump = std::getenv("HI3D_DUMP_DIR");
    const char* weights = std::getenv("HI3D_WEIGHTS_DIR");
    if (!dump || !weights || !fs::is_directory(dump) || !fs::is_directory(weights)) {
        std::cout << "hi3d_dump_test: skipped (set HI3D_DUMP_DIR and HI3D_WEIGHTS_DIR)\n";
        return 0;
    }
    Ctx c;
    c.dump = dump;
    c.weights = weights;
    std::set<std::string> stages;
    for (int i = 1; i < argc; ++i) stages.insert(argv[i]);
    auto want = [&](const char* s) { return stages.empty() || stages.count(s) != 0; };
    if (want("mod")) StageMod(c);
    if (want("input")) StageInput(c);
    if (want("block0")) StageBlock0(c);
    if (want("decoder")) StageDecoder(c);
    if (want("encoder")) StageEncoder(c);
    if (want("mesh")) StageMesh(c);
    std::cout << (failures == 0 ? "hi3d_dump_test: all passed\n" : "hi3d_dump_test: FAILURES\n");
    return failures == 0 ? 0 : 1;
}
