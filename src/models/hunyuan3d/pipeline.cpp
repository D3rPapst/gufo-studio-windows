// Hunyuan3D-2.1 shape: image -> GLB pipeline (see pipeline.hpp). Compiled into the HIP library.
// AI-assisted (Claude Code), 2026-12-03.
#include "pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "src/models/hunyuan3d/config.hpp"
#include "src/models/hunyuan3d/mesh_clean.hpp"
#include "src/models/hunyuan3d/preprocess.hpp"
#include "src/models/hunyuan3d/sampler.hpp"
#include "src/models/triposg/dinov2.hpp"
#include "src/models/triposg/dit.hpp"
#include "src/models/triposg/glb_writer.hpp"
#include "src/models/triposg/marching_cubes.hpp"
#include "src/models/triposg/mesh_decimate.hpp"
#include "src/models/triposg/mesh_preview.hpp"
#include "src/models/triposg/sdf_grid.hpp"
#include "src/models/triposg/vae.hpp"

namespace gufo::hunyuan3d {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
bool cancelled(const std::atomic<bool>* cancel) { return cancel != nullptr && cancel->load(); }

}  // namespace

struct Pipeline::Impl {
    std::unique_ptr<triposg::Dinov2Hip> dino;
    std::unique_ptr<triposg::DitHip> dit;
    std::unique_ptr<triposg::VaeHip> vae;
    std::size_t weight_bytes = 0;
    std::vector<float> latents;
    PipelineStats stats;
};

Pipeline::Pipeline(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Pipeline::~Pipeline() = default;
std::size_t Pipeline::weight_bytes() const { return impl_->weight_bytes; }
const std::vector<float>& Pipeline::last_latents() const { return impl_->latents; }
const PipelineStats& Pipeline::last_stats() const { return impl_->stats; }

std::unique_ptr<Pipeline> Pipeline::Load(const std::filesystem::path& weights, std::string* error) {
    auto impl = std::make_unique<Impl>();
    {
        triposg::Dinov2Weights dw;
        if (!triposg::Dinov2Weights::Load(weights, &dw, error, Config::dino_grid)) return nullptr;
        impl->dino = triposg::Dinov2Hip::Create(dw, error);
        if (!impl->dino) return nullptr;
    }
    impl->weight_bytes += impl->dino->device_bytes();
    impl->dit = triposg::DitHip::Create(weights, error, dit_shape());
    if (!impl->dit) return nullptr;
    impl->vae = triposg::VaeHip::Create(weights, error, vae_shape());
    if (!impl->vae) return nullptr;
    // DiT + VAE upload lazily on first use; report the file size as the expected footprint.
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(weights, ec);
    if (!ec) impl->weight_bytes = std::max<std::size_t>(impl->weight_bytes, static_cast<std::size_t>(bytes));
    return std::unique_ptr<Pipeline>(new Pipeline(std::move(impl)));
}

bool Pipeline::Generate(const std::uint8_t* rgba, int width, int height, const GenerateOptions& o,
                        const GenerateProgress& progress, const std::atomic<bool>* cancel, GenerateResult* result,
                        std::string* error) {
    Impl& m = *impl_;
    m.stats = {};
    auto report = [&](const std::string& phase, int done, int total) {
        if (progress) progress(phase, done, total);
    };
    auto fail_cancel = [&]() {
        if (error) *error = "cancelled";
        return false;
    };
    // 1. Preprocess + DINOv2.
    auto t0 = Clock::now();
    report("encode", 0, 2);
    Preprocessed pre;
    if (!preprocess_rgba(rgba, width, height, &pre, error)) return false;
    report("encode", 1, 2);
    std::vector<float> cond;
    if (!m.dino->Encode(pre.pixels.data(), &cond, error)) return false;
    report("encode", 2, 2);
    result->seconds_encode = seconds_since(t0);
    if (cancelled(cancel)) return fail_cancel();

    // 2. Flow matching with CFG (zero image tokens as the negative). The reference keeps the
    // latents in float16 between steps; the rounding is reproduced on the host.
    t0 = Clock::now();
    const int steps = std::max(2, o.steps);
    const std::vector<float> sigmas = flow_sigmas(steps);
    const std::size_t count = static_cast<std::size_t>(Config::latent_tokens) * Config::latent_channels;
    std::vector<float> x = torch_randn(count, o.seed, /*half=*/true);
    const std::vector<float> zeros(cond.size(), 0.f);
    std::vector<float> v_cond, v_uncond;
    const bool cfg = o.guidance != 1.f;
    for (int i = 0; i < steps; ++i) {
        if (cancelled(cancel)) return fail_cancel();
        // The last step has dt = sigma_{N} - sigma_{N-1} = 1 - 1 = 0: the model call is skipped.
        if (sigmas[static_cast<std::size_t>(i) + 1] != sigmas[static_cast<std::size_t>(i)]) {
            const float t = flow_timestep(sigmas, i);
            if (!m.dit->Forward(x.data(), Config::latent_tokens, cond.data(), Config::cond_tokens, t, &v_cond, nullptr, error))
                return false;
            if (cfg) {
                if (!m.dit->Forward(x.data(), Config::latent_tokens, zeros.data(), Config::cond_tokens, t, &v_uncond, nullptr,
                                    error))
                    return false;
                for (std::size_t k = 0; k < count; ++k) {
                    const float u = round_half(v_uncond[k]), c = round_half(v_cond[k]);
                    v_cond[k] = round_half(u + o.guidance * (c - u));
                }
            }
            euler_step(x, v_cond, sigmas, i);
            for (auto& v : x) v = round_half(v);
        }
        report("denoise", i + 1, steps);
    }
    result->seconds_denoise = seconds_since(t0);
    m.latents = x;

    // 3. VAE decode on the hierarchical grid.
    t0 = Clock::now();
    std::vector<float> z(count);
    for (std::size_t k = 0; k < count; ++k) z[k] = x[k] / Config::scale_factor;
    if (!m.vae->Prepare(z.data(), Config::latent_tokens, error)) return false;
    triposg::SdfGridOptions go;
    const int res = o.resolution;
    go.levels = res >= 512 ? std::vector<int>{256, 512} : res >= 384 ? std::vector<int>{192, 384} : std::vector<int>{256};
    go.bounds = Config::bounds;
    // The decoder saturates at about +1 inside / -1 outside; everything not saturated (and every
    // sign change, dilated by one coarse voxel) is re-queried at the finer level.
    go.band = 0.98f;
    go.chunk = 32768;
    const std::size_t coarse = static_cast<std::size_t>(go.levels[0]) * go.levels[0] * go.levels[0];
    const std::size_t total = go.levels.size() > 1 ? coarse * 115 / 100 : coarse;
    std::size_t done_points = 0;
    go.progress = [](const std::string&) {};
    triposg::SdfGridResult grid;
    const triposg::SdfQuery query = [&](const float* p, int n, std::vector<float>* values, std::string* e) {
        if (cancelled(cancel)) {
            if (e) *e = "cancelled";
            return false;
        }
        if (!m.vae->Query(p, n, values, e, 32768)) return false;
        done_points += static_cast<std::size_t>(n);
        report("decode", static_cast<int>(std::min(done_points, total) / 1024), static_cast<int>(total / 1024));
        return true;
    };
    if (!triposg::extract_sdf_grid(query, go, &grid, error)) return false;
    m.stats.grid_points = done_points;
    result->seconds_decode = seconds_since(t0);

    // 4. Marching cubes, floaters, decimation, export.
    t0 = Clock::now();
    report("mesh", 0, 3);
    triposg::ScalarGrid sg;
    sg.half_values = grid.half.data();
    sg.nx = sg.ny = sg.nz = static_cast<std::size_t>(grid.n);
    for (int a = 0; a < 3; ++a) { sg.min[a] = -Config::bounds; sg.max[a] = Config::bounds; }
    triposg::MarchingCubesOptions mo;
    mo.inside_positive = true;
    triposg::Mesh mesh = triposg::marching_cubes(sg, mo);
    grid.half.clear();
    grid.half.shrink_to_fit();
    const FloaterStats fs = remove_floaters(&mesh, Config::floater_ratio);
    m.stats.floaters_removed = fs.removed_components;
    m.stats.floater_faces_removed = fs.removed_faces;
    result->faces_before_decimation = mesh.faces.size();
    report("mesh", 1, 3);
    if (cancelled(cancel)) return fail_cancel();
    if (o.max_faces > 0 && mesh.faces.size() > static_cast<std::size_t>(o.max_faces)) {
        triposg::DecimateOptions d;
        d.target_faces = static_cast<std::size_t>(o.max_faces);
        mesh = triposg::decimate(mesh, d);
    }
    report("mesh", 2, 3);
    result->vertices = mesh.vertices.size();
    result->faces = mesh.faces.size();
    result->closed = triposg::count_open_edges(mesh) == 0;
    result->volume = triposg::signed_volume(mesh);
    triposg::bounding_box(mesh, result->bbox_min, result->bbox_max);
    result->seconds_mesh = seconds_since(t0);
    report("export", 0, 1);
    triposg::GlbWriteOptions wo;
    wo.generator = "gufo hunyuan3d-2.1";
    wo.mesh_name = "hunyuan3d";
    result->glb = triposg::write_glb(mesh, wo);
    if (o.keep_mesh) {
        gufo::mesh::PrintMesh& pm = result->mesh;
        pm.positions.resize(mesh.vertices.size() * 3);
        for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
            pm.positions[v * 3] = mesh.vertices[v].x;
            pm.positions[v * 3 + 1] = mesh.vertices[v].y;
            pm.positions[v * 3 + 2] = mesh.vertices[v].z;
        }
        pm.indices.resize(mesh.faces.size() * 3);
        for (std::size_t f = 0; f < mesh.faces.size(); ++f)
            for (int k = 0; k < 3; ++k) pm.indices[f * 3 + k] = mesh.faces[f][static_cast<std::size_t>(k)];
    }
    if (o.preview) {
        triposg::PreviewOptions po;
        po.size = o.preview_size;
        int pw = 0, ph = 0;
        const auto rgb = triposg::render_preview(mesh, po, &pw, &ph);
        result->preview_png = triposg::encode_png_rgb(rgb.data(), pw, ph);
    }
    report("export", 1, 1);
    return true;
}

}  // namespace gufo::hunyuan3d
