// CPU unit tests for src/models/hi3d without weights: GEMM and sparse conv against naive
// references, downsample mean (zero row included), z-order serialization, window
// attention against an explicit per-window reference, sampler schedule / guidance /
// torch.randn, RoPE frequency adjustment, a tiny random DiT (shape, determinism, the time
// and the condition matter), FlexiCubes + hole filling on a sphere, surface voxelization,
// whole-job progress plan (monotonic, the long passes get their share).
// AI-assisted (Claude Code), 2026-11-29.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "src/models/hi3d/decoder.hpp"
#include "src/models/hi3d/dit.hpp"
#include "src/models/hi3d/mesh_extract.hpp"
#include "src/models/hi3d/ops_cpu.hpp"
#include "src/models/hi3d/progress.hpp"
#include "src/models/hi3d/scheduler.hpp"
#include "src/models/hi3d/voxelize.hpp"
#include "src/models/trellis2/mesh_post.hpp"

namespace h = gufo::hi3d;

namespace {
int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}
float Wave(std::size_t i, float f) { return std::sin(f * static_cast<float>(i) + 0.3f); }
double MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, static_cast<double>(std::fabs(a[i] - b[i])));
    return d;
}

void TestGemmConv() {
    const int m = 70, k = 37, n = 29;
    std::vector<float> x(static_cast<std::size_t>(m) * k), w(static_cast<std::size_t>(n) * k), b(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = Wave(i, 0.37f);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = Wave(i, 0.11f);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = Wave(i, 0.7f);
    const std::vector<float> wt = h::transpose(w.data(), static_cast<std::size_t>(n), static_cast<std::size_t>(k));
    std::vector<float> y(static_cast<std::size_t>(m) * n), ref(y.size());
    h::gemm(x.data(), m, k, wt.data(), b.data(), n, y.data());
    for (int r = 0; r < m; ++r)
        for (int o = 0; o < n; ++o) {
            double acc = b[static_cast<std::size_t>(o)];
            for (int c = 0; c < k; ++c)
                acc += static_cast<double>(x[static_cast<std::size_t>(r) * k + c]) * w[static_cast<std::size_t>(o) * k + c];
            ref[static_cast<std::size_t>(r) * n + o] = static_cast<float>(acc);
        }
    Expect(MaxDiff(y, ref) < 1e-4, "gemm matches the naive product");
    std::vector<float> y1(static_cast<std::size_t>(n) * 3);
    h::gemm(x.data(), 3, k, wt.data(), b.data(), n, y1.data());
    Expect(MaxDiff(y1, std::vector<float>(ref.begin(), ref.begin() + 3 * n)) < 1e-4, "gemm few-rows path");

    // Sparse conv vs TRELLIS.2's dense reference (same tap order).
    std::vector<h::Coord> coords;
    for (int x0 = 0; x0 < 6; ++x0)
        for (int y0 = 0; y0 < 5; ++y0)
            for (int z0 = 0; z0 < 4; ++z0)
                if ((x0 * 7 + y0 * 3 + z0) % 3 != 0) coords.push_back({x0 + 1, y0, z0 + 2});
    const int N = static_cast<int>(coords.size()), ci = 5, co = 7;
    std::vector<float> in(static_cast<std::size_t>(N) * ci), cw(static_cast<std::size_t>(co) * 27 * ci), cb(co);
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = Wave(i, 0.21f);
    for (std::size_t i = 0; i < cw.size(); ++i) cw[i] = Wave(i, 0.05f);
    for (std::size_t i = 0; i < cb.size(); ++i) cb[i] = Wave(i, 1.1f);
    std::vector<float> out(static_cast<std::size_t>(N) * co), dense(out.size());
    const auto nbr = h::neighbour_table(coords);
    const auto cwt = h::transpose(cw.data(), static_cast<std::size_t>(co), static_cast<std::size_t>(27 * ci));
    h::sparse_conv3(in.data(), N, ci, nbr.data(), cwt.data(), cb.data(), co, out.data());
    gufo::trellis2::submanifold_conv3_dense_reference(coords, in.data(), ci, cw.data(), cb.data(), co, dense.data());
    Expect(MaxDiff(out, dense) < 1e-4, "sparse conv matches the dense reference");
}

void TestDownsample() {
    const std::vector<h::Coord> fine = {{3, 0, 1}, {2, 1, 0}, {0, 0, 0}, {5, 5, 5}, {1, 1, 1}};
    const h::Downsampled d = h::downsample_coords(fine);
    // coarse: (0,0,0) <- (0,0,0), (1,1,1); (1,0,0) <- (3,0,1), (2,1,0); (2,2,2) <- (5,5,5)
    Expect(d.coords.size() == 3 && d.coords[0] == h::Coord{0, 0, 0} && d.coords[1] == h::Coord{1, 0, 0} &&
               d.coords[2] == h::Coord{2, 2, 2},
           "downsample coords unique, lexicographic");
    Expect(d.inverse == std::vector<std::int32_t>({1, 1, 0, 2, 0}), "downsample inverse");
    const std::vector<float> f = {3, 6, 9, 12, 15};
    std::vector<float> c(3);
    h::downsample_feats(f.data(), 1, d, c.data());
    // include_self: mean over {0, children}.
    Expect(std::fabs(c[0] - (9 + 15) / 3.f) < 1e-6 && std::fabs(c[1] - (3 + 6) / 3.f) < 1e-6 &&
               std::fabs(c[2] - 12 / 2.f) < 1e-6,
           "downsample mean includes the zero row");
    std::vector<float> up(5);
    h::upsample_feats(c.data(), 1, d.inverse, up.data());
    Expect(up[0] == c[1] && up[2] == c[0] && up[3] == c[2], "upsample gathers the coarse row");
}

void TestSerialization() {
    Expect(h::morton_code(1, 0, 0) == 4 && h::morton_code(0, 1, 0) == 2 && h::morton_code(0, 0, 1) == 1 &&
               h::morton_code(2, 0, 0) == 32 && h::morton_code(3, 3, 3) == 63,
           "morton bit layout x:3i+2 y:3i+1 z:3i");
    const std::vector<h::Coord> c = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}};
    Expect(h::serialized_order(c, false) == std::vector<std::int32_t>({3, 2, 1, 0}), "z order");
    Expect(h::serialized_order(c, true) == std::vector<std::int32_t>({3, 2, 0, 1}), "z-trans order swaps x and y");
}

void TestWindowAttention() {
    const int n = 100, C = 8, heads = 2, patch = 48;
    std::vector<float> qkv(static_cast<std::size_t>(n) * 3 * C);
    for (std::size_t i = 0; i < qkv.size(); ++i) qkv[i] = Wave(i, 0.173f);
    std::vector<std::int32_t> order(n);
    for (int i = 0; i < n; ++i) order[static_cast<std::size_t>(i)] = (i * 37) % n;
    std::vector<float> out(static_cast<std::size_t>(n) * C);
    h::window_attention(qkv.data(), n, C, heads, patch, order, out.data());
    // Reference: windows [0,48), [48,96); the last 4 points attend over order positions [52, 100).
    std::vector<float> ref(out.size());
    auto run = [&](int k0, int k1, int q0) {
        const int nk = k1 - k0;
        std::vector<float> q(static_cast<std::size_t>(nk) * C), k(q.size()), v(q.size()), o(q.size());
        for (int j = 0; j < nk; ++j)
            for (int c = 0; c < C; ++c) {
                const std::size_t row = static_cast<std::size_t>(order[static_cast<std::size_t>(k0 + j)]) * 3 * C;
                q[static_cast<std::size_t>(j) * C + c] = qkv[row + c];
                k[static_cast<std::size_t>(j) * C + c] = qkv[row + C + c];
                v[static_cast<std::size_t>(j) * C + c] = qkv[row + 2 * C + c];
            }
        const int d = C / heads;
        for (int i = q0 - k0; i < nk; ++i)
            for (int hh = 0; hh < heads; ++hh) {
                std::vector<double> s(static_cast<std::size_t>(nk));
                double mx = -1e30, sum = 0;
                for (int j = 0; j < nk; ++j) {
                    double a = 0;
                    for (int c = 0; c < d; ++c)
                        a += q[static_cast<std::size_t>(i) * C + hh * d + c] * k[static_cast<std::size_t>(j) * C + hh * d + c];
                    s[static_cast<std::size_t>(j)] = a / std::sqrt(static_cast<double>(d));
                    mx = std::max(mx, s[static_cast<std::size_t>(j)]);
                }
                for (auto& e : s) {
                    e = std::exp(e - mx);
                    sum += e;
                }
                const std::size_t dst = static_cast<std::size_t>(order[static_cast<std::size_t>(k0 + i)]) * C;
                for (int c = 0; c < d; ++c) {
                    double a = 0;
                    for (int j = 0; j < nk; ++j) a += s[static_cast<std::size_t>(j)] / sum * v[static_cast<std::size_t>(j) * C + hh * d + c];
                    ref[dst + hh * d + c] = static_cast<float>(a);
                }
            }
    };
    run(0, 48, 0);
    run(48, 96, 48);
    run(52, 100, 96);
    Expect(MaxDiff(out, ref) < 1e-5, "window attention incl. the shifted last window");
    // n <= patch: one window.
    std::vector<float> out2(static_cast<std::size_t>(30) * C);
    std::vector<std::int32_t> o30(30);
    for (int i = 0; i < 30; ++i) o30[static_cast<std::size_t>(i)] = 29 - i;
    h::window_attention(qkv.data(), 30, C, heads, patch, o30, out2.data());
    bool finite = true;
    for (float e : out2) finite = finite && std::isfinite(e);
    Expect(finite, "single short window");
}

void TestScheduler() {
    Expect(h::token_warp(3230) == 1.f, "token warp clamps to 1 for few voxels");
    Expect(std::fabs(h::token_warp(16879) - (19.f * 16879 - 20000.f) / (3.f * 16879 + 60000.f)) < 1e-6, "token warp formula");
    Expect(h::token_warp(1000000) == 5.f, "token warp clamps to 5");
    const h::Schedule s = h::make_schedule(25, 3230);
    Expect(s.sigmas.size() == 26 && s.timesteps.size() == 25, "schedule sizes");
    Expect(std::fabs(s.sigmas[0] - 1.f) < 1e-7 && std::fabs(s.sigmas[25] - 0.002f) < 1e-7, "sigma 1 -> sigma_min");
    Expect(std::fabs(s.timesteps[0] - 1.04f) < 1e-6, "first model time inflated by gamma 0.04");
    bool desc = true;
    for (std::size_t i = 1; i < s.sigmas.size(); ++i) desc = desc && s.sigmas[i] < s.sigmas[i - 1];
    Expect(desc, "sigmas descending");
    Expect(h::guidance_scale(1.04f) == 4.f && std::fabs(h::guidance_scale(0.8f) - 6.4f) < 1e-5 &&
               h::guidance_scale(0.69f) == 1.f && !h::needs_negative(0.69f) && h::needs_negative(0.7f),
           "guidance 4 / 10 t^2 / off");
    Expect(h::model_calls(s) >= 50 && h::model_calls(s) <= 100, "model calls per pass");
    // torch.manual_seed(42); torch.randn(4, 4)
    const std::vector<float> r = h::torch_randn(16, 42);
    const float expect[16] = {1.9269f, 1.4873f, 0.9007f, -2.1055f, 0.6784f, -1.2345f, -0.0431f, -1.6047f,
                              -0.7521f, 1.6487f, -0.3925f, -1.4036f, -0.7279f, -0.5594f, -0.7688f, 0.7624f};
    double d = 0;
    for (int i = 0; i < 16; ++i) d = std::max(d, static_cast<double>(std::fabs(r[static_cast<std::size_t>(i)] - expect[i])));
    Expect(d < 1e-4, "torch.randn(4, 4) with seed 42 (max diff " + std::to_string(d) + ")");
    // Heun on dx/dt = x (velocity = x): x_end = x0 * prod of the update factors.
    h::VelocityFn f = [](const std::vector<float>& x, float, bool negative, std::vector<float>* v, std::string*) {
        *v = x;
        if (negative) for (auto& e : *v) e *= 0.5f;
        return true;
    };
    std::vector<float> x = {1.f, -2.f};
    std::string error;
    Expect(h::sample_heun(f, s, &x, &error), "sample_heun runs");
    Expect(std::isfinite(x[0]) && std::fabs(x[1] / x[0] + 2.f) < 1e-4, "sampler is linear per element");
}

void TestRope() {
    const auto f = h::rope_frequencies(16, 63);
    Expect(std::fabs(f[0] - 1.f) < 1e-7 && std::fabs(f[1] - 1.f / std::pow(10000.f, 1.f / 16.f)) < 1e-7, "plain RoPE freqs");
    const auto g = h::rope_frequencies(16, 95);
    // No wavelength 64 f / 2pi exceeds 24 here: j = 0 is interpolated, j = 15 (< 1) scaled
    // by train / infer = 64 / 79.
    const float wl0 = 64.f / static_cast<float>(2.0 * 3.14159265358979323846);
    const float r0 = (wl0 - 1.f) / 23.f;
    Expect(std::fabs(g[0] - (r0 + (1.f - r0) * 64.f / 79.f)) < 1e-6, "j = 0 interpolated");
    Expect(std::fabs(g[15] - f[15] * 64.f / 79.f) < 1e-9, "low frequencies scaled by train / infer");
    bool lower = true;
    for (int j = 0; j < 16; ++j) lower = lower && g[static_cast<std::size_t>(j)] < f[static_cast<std::size_t>(j)];
    Expect(lower, "all frequencies lowered for long grids");
}

void TestTinyDit() {
    h::DitShape s;
    s.width = 48; s.heads = 2; s.layers = 2; s.mlp = 64; s.cond_dim = 16; s.latent = 4; s.io = 12;
    const auto w = h::DitWeights::Random(s, 5, 0.05f);
    std::vector<h::Coord> coords;
    for (int x = 0; x < 6; ++x)
        for (int y = 0; y < 4; ++y)
            for (int z = 0; z < 3; ++z)
                if ((x + 2 * y + z) % 4 != 1) coords.push_back({x, y, z});
    const int n = static_cast<int>(coords.size()), M = 5;
    std::vector<float> x(static_cast<std::size_t>(n) * 4), cond(static_cast<std::size_t>(M) * 16), zero(cond.size(), 0.f);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = Wave(i, 0.41f);
    for (std::size_t i = 0; i < cond.size(); ++i) cond[i] = Wave(i, 0.13f);
    std::vector<float> v1, v2, v3, v4;
    std::string error;
    h::DitTrace trace;
    Expect(h::dit_forward_cpu(w, x.data(), coords, cond.data(), M, 1000.f, &v1, &trace, &error), "tiny DiT: " + error);
    Expect(v1.size() == x.size(), "velocity shape [n, latent]");
    bool finite = true;
    for (float e : v1) finite = finite && std::isfinite(e);
    Expect(finite, "finite velocity");
    Expect(trace.coarse_coords.size() < coords.size() && trace.block0_in.size() == trace.coarse_coords.size() * 48 &&
               trace.mod.size() == 6 * 48 && trace.block0_out.size() == trace.block0_in.size(),
           "trace: coarse tokens, block 0 in/out, modulation");
    h::dit_forward_cpu(w, x.data(), coords, cond.data(), M, 1000.f, &v2, nullptr, &error);
    Expect(v1 == v2, "deterministic");
    h::dit_forward_cpu(w, x.data(), coords, cond.data(), M, 300.f, &v3, nullptr, &error);
    Expect(MaxDiff(v1, v3) > 1e-6, "timestep matters");
    h::dit_forward_cpu(w, x.data(), coords, zero.data(), M, 1000.f, &v4, nullptr, &error);
    Expect(MaxDiff(v1, v4) > 1e-6, "condition matters");
}

// A sphere as decoded points: cubes within 2 voxels of the surface, sdf = tanh-space
// distance per corner, sign logits from the sign of the distance, no deformation.
void TestFlexiCubesSphere() {
    const int res = 24;
    const float R = 8.3f, c0 = 12.f;
    h::DecodedPoints p;
    p.resolution = res;
    for (int x = 0; x < res; ++x)
        for (int y = 0; y < res; ++y)
            for (int z = 0; z < res; ++z) {
                const float cx = x + 0.5f - c0, cy = y + 0.5f - c0, cz = z + 0.5f - c0;
                if (std::fabs(std::sqrt(cx * cx + cy * cy + cz * cz) - R) > 2.f) continue;
                p.coords.push_back({x, y, z});
                for (int k = 0; k < 8; ++k) {
                    const float vx = x + (k & 1) - c0, vy = y + ((k >> 1) & 1) - c0, vz = z + (k >> 2) - c0;
                    p.sign.push_back(std::sqrt(vx * vx + vy * vy + vz * vz) > R ? 4.f : -4.f);
                }
            }
    // feat: sdf of the 8 corners (0..7), deform (8..31) = 0.
    std::vector<float> feat(p.coords.size() * 32, 0.f);
    for (std::size_t i = 0; i < p.coords.size(); ++i) {
        const h::Coord& c = p.coords[i];
        for (int k = 0; k < 8; ++k) {
            const float vx = c.x + (k & 1) - c0, vy = c.y + ((k >> 1) & 1) - c0, vz = c.z + (k >> 2) - c0;
            feat[i * 32 + static_cast<std::size_t>(k)] = std::tanh(0.2f * (std::sqrt(vx * vx + vy * vy + vz * vz) - R));
        }
    }
    p.feat = feat;
    for (int i = 0; i < 16; ++i) p.matrix[i] = 0.f;
    p.matrix[0] = p.matrix[5] = p.matrix[10] = p.matrix[15] = 1.f;
    h::ExtractStats st;
    h::Mesh mesh = h::point_to_mesh(p, &st);
    Expect(!mesh.faces.empty(), "sphere: faces");
    const auto stats = gufo::trellis2::mesh_stats(mesh);
    Expect(stats.open_edges == 0, "sphere: closed (" + std::to_string(stats.open_edges) + " open edges)");
    double rmin = 1e9, rmax = 0;
    for (const auto& v : mesh.vertices) {
        const double r = std::sqrt((v.x - c0) * (v.x - c0) + (v.y - c0) * (v.y - c0) + (v.z - c0) * (v.z - c0));
        rmin = std::min(rmin, r);
        rmax = std::max(rmax, r);
    }
    Expect(rmin > R - 0.6 && rmax < R + 0.6, "sphere: vertices on the radius");
    // Winding: the original orients faces towards positive SDF (outwards) -> positive volume.
    Expect(stats.volume > 0, "sphere: outward winding (volume " + std::to_string(stats.volume) + ")");
    // Hole filling: cut a cap and fill it again.
    h::Mesh cut = mesh;
    std::vector<std::array<std::uint32_t, 3>> kept;
    for (const auto& f : cut.faces) {
        const auto& v = cut.vertices[f[0]];
        if (v.z - c0 > R * 0.8f) continue;
        kept.push_back(f);
    }
    cut.faces = kept;
    const auto open_before = gufo::trellis2::mesh_stats(cut).open_edges;
    const h::HoleStats hs = h::fill_mesh_holes(&cut);
    Expect(open_before > 0 && hs.filled == 1 && gufo::trellis2::mesh_stats(cut).open_edges == 0,
           "fill_mesh_holes closes the cut cap");
}

void TestVoxelize() {
    // Unit cube of 12 triangles, voxelized at 16: a closed shell of voxels, no interior.
    h::Mesh cube;
    for (int k = 0; k < 8; ++k)
        cube.vertices.push_back({static_cast<float>(k & 1), static_cast<float>((k >> 1) & 1), static_cast<float>(k >> 2)});
    const std::uint32_t f[12][3] = {{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4},
                                    {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}};
    for (const auto& t : f) cube.faces.push_back({t[0], t[1], t[2]});
    const auto v = h::voxelize_surface(cube, 16);
    // Cube spans 16 - 6 voxels (pad 3) from 3 to 13: surface voxels of a 10^3 block (+ boundary rows).
    std::set<std::tuple<int, int, int>> set;
    for (const auto& c : v) set.insert({c.x, c.y, c.z});
    Expect(set.size() == v.size(), "voxels unique");
    Expect(set.count({8, 8, 8}) == 0, "no interior voxel");
    Expect(set.count({3, 8, 8}) == 1 && set.count({12, 8, 8}) + set.count({13, 8, 8}) >= 1, "faces hit");
    bool sorted = true;
    for (std::size_t i = 1; i < v.size(); ++i) {
        const auto key = [](const h::Coord& c) {
            return (static_cast<std::uint64_t>(c.z) << 22) | (static_cast<std::uint64_t>(c.y) << 11) | static_cast<std::uint64_t>(c.x);
        };
        sorted = sorted && key(v[i - 1]) < key(v[i]);
    }
    Expect(sorted, "z-major key order");
    const auto a = h::adaptive_voxelize(cube, 64, 1500);
    Expect(a.coords.size() <= 1500 && a.resolution < 64 && a.attempts > 1, "adaptive shrink to the budget");
}

void TestProgressPlan() {
    using P = h::ProgressPlan;
    for (int passes = 1; passes <= 3; ++passes) {
        P plan(passes);
        int last = -1;
        bool monotonic = true;
        auto step = [&](P::Stage s, int pass) {
            for (double f : {0.0, 0.5, 1.0}) {
                const int pm = plan.PerMille(s, pass, f);
                monotonic = monotonic && pm >= last;
                last = pm;
            }
        };
        step(P::kEncode, 0);
        for (int p = 0; p < passes; ++p) {
            step(P::kDenoise, p);
            step(P::kDecode, p);
            step(P::kMesh, p);
        }
        step(P::kPost, 0);
        step(P::kExport, 0);
        Expect(monotonic && last == 1000, "progress plan monotonic up to 1000 (" + std::to_string(passes) + " passes)");
        Expect(plan.PerMille(P::kExport, 0, 0) < 1000, "export starts below 100 %");
    }
    // 1024: pass 1 (~35 of ~190 s) must not look like most of the job, pass 2 carries the bulk.
    P p2(2);
    p2.SetVoxels(0, 3230);
    Expect(p2.PerMille(P::kDenoise, 0, 1) < 300, "1024: pass 1 done below 30 % (" + std::to_string(p2.PerMille(P::kDenoise, 0, 1)) + ")");
    p2.SetVoxels(1, 16879);
    const int before = p2.PerMille(P::kDenoise, 1, 0), after = p2.PerMille(P::kDenoise, 1, 1);
    Expect(after - before > 400 && after < 950, "1024: pass 2 sampling > 40 points, ends below 95 %");
    // Replay of the GPU run 04.12. (H-ton -> 1024, seconds per stage); blocking steps move with
    // the timer (min(0.9, elapsed / estimate)), sampling with the model calls.
    {
        struct Step { P::Stage stage; int pass; double seconds; bool timer; };
        const Step run[] = {{P::kEncode, 0, 5.4, true},  {P::kLoad, 0, 27, true},  {P::kDenoise, 0, 26, false},
                            {P::kDecode, 0, 1.5, true},  {P::kMesh, 0, 1.2, true}, {P::kLoad, 1, 27, true},
                            {P::kDenoise, 1, 98.5, false}, {P::kDecode, 1, 6.3, true}, {P::kMesh, 1, 7.7, true},
                            {P::kPost, 0, 11.6, true}, {P::kExport, 0, 0.7, false}};
        P plan(2);
        double total = 0;
        for (const Step& s : run) total += s.seconds;
        double now = 0, gap = 0;
        int best = 0;
        for (const Step& s : run) {
            if (s.stage == P::kLoad) plan.SetVoxels(s.pass, s.pass == 0 ? 3230 : 16879);
            for (double e = 0; e <= s.seconds; e += 0.5) {
                const double f = s.timer ? std::min(0.9, e / plan.Seconds(s.stage, s.pass)) : e / s.seconds;
                best = std::max(best, plan.PerMille(s.stage, s.pass, f));
                gap = std::max(gap, std::fabs(best / 10.0 - 100.0 * (now + e) / total));
            }
            now += s.seconds;
        }
        Expect(gap < 8, "replayed 1024 run: progress within 8 points of the time (" + std::to_string(gap) + ")");
    }
    // A pass with 4x the typical voxels gets a larger share.
    P big(2);
    big.SetVoxels(0, 3300);
    big.SetVoxels(1, 68000);
    Expect(big.PerMille(P::kDenoise, 1, 0) < before, "more voxels in pass 2 -> it starts earlier in the job");
}

}  // namespace
int main() {
    TestGemmConv();
    TestDownsample();
    TestSerialization();
    TestWindowAttention();
    TestScheduler();
    TestRope();
    TestTinyDit();
    TestFlexiCubesSphere();
    TestVoxelize();
    TestProgressPlan();
    if (failures == 0) std::cout << "hi3d_cpu_test: all passed\n";
    return failures == 0 ? 0 : 1;
}
