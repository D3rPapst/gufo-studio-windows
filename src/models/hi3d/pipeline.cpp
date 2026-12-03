// Hi3D: refinement ladder (see pipeline.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include "src/models/hi3d/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "src/models/hi3d/config.hpp"
#include "src/models/hi3d/scheduler.hpp"
#include "src/models/hi3d/voxelize.hpp"
#include "src/models/trellis2/mesh_post.hpp"

namespace gufo::hi3d {
namespace {

double since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
bool cancelled(const RefineOptions& o) { return o.cancel && o.cancel->load(); }

}  // namespace

Mesh postprocess_mesh(const Mesh& in, std::size_t target_faces) {
    Mesh mesh = in;
    const std::size_t min_faces =
        static_cast<std::size_t>(std::ceil(PipelineConfig::component_face_ratio * static_cast<double>(mesh.faces.size())));
    trellis2::remove_small_components(&mesh, std::max<std::size_t>(1, min_faces));
    if (target_faces > 0 && mesh.faces.size() > target_faces) mesh = trellis2::decimate_mesh(mesh, target_faces);
    double c[3] = {0, 0, 0};
    for (const auto& v : mesh.vertices) {
        c[0] += v.x;
        c[1] += v.y;
        c[2] += v.z;
    }
    const double n = static_cast<double>(std::max<std::size_t>(1, mesh.vertices.size()));
    for (double& e : c) e /= n;
    double r = 0;
    for (const auto& v : mesh.vertices)
        r = std::max(r, std::sqrt((v.x - c[0]) * (v.x - c[0]) + (v.y - c[1]) * (v.y - c[1]) + (v.z - c[2]) * (v.z - c[2])));
    if (r <= 0) return mesh;
    for (auto& v : mesh.vertices)
        v = MeshVertex{static_cast<float>((v.x - c[0]) / r), static_cast<float>((v.y - c[1]) / r),
                       static_cast<float>((v.z - c[2]) / r)};
    return mesh;
}

void fit_into_box(Mesh* mesh, const Mesh& reference) {
    auto box = [](const Mesh& m, float lo[3], float hi[3]) {
        for (int d = 0; d < 3; ++d) {
            lo[d] = INFINITY;
            hi[d] = -INFINITY;
        }
        for (const auto& v : m.vertices) {
            const float p[3] = {v.x, v.y, v.z};
            for (int d = 0; d < 3; ++d) {
                lo[d] = std::min(lo[d], p[d]);
                hi[d] = std::max(hi[d], p[d]);
            }
        }
    };
    float a0[3], a1[3], b0[3], b1[3];
    box(*mesh, a0, a1);
    box(reference, b0, b1);
    float la = 0, lb = 0;
    for (int d = 0; d < 3; ++d) {
        la = std::max(la, a1[d] - a0[d]);
        lb = std::max(lb, b1[d] - b0[d]);
    }
    if (!(la > 0) || !(lb > 0)) return;
    const float s = lb / la;
    for (auto& v : mesh->vertices) {
        float p[3] = {v.x, v.y, v.z};
        for (int d = 0; d < 3; ++d) p[d] = (p[d] - 0.5f * (a0[d] + a1[d])) * s + 0.5f * (b0[d] + b1[d]);
        v = MeshVertex{p[0], p[1], p[2]};
    }
}

bool refine_mesh(RefineBackend& backend, const Mesh& coarse, const std::uint8_t* rgba, int width, int height,
                 const RefineOptions& o, RefineResult* result, std::string* error) {
    int target = -1;
    for (int i = 0; i < 3; ++i)
        if (PipelineConfig::output_res[i] == o.resolution) target = i;
    if (target < 0) {
        if (error) *error = "resolution must be 512, 1024 or 1536";
        return false;
    }
    if (coarse.faces.empty()) {
        if (error) *error = "the coarse mesh has no faces";
        return false;
    }
    ProgressPlan own_plan(target + 1);
    ProgressPlan& plan = o.plan ? *o.plan : own_plan;
    const std::string of = "/" + std::to_string(target + 1);
    auto report = [&](const std::string& phase, ProgressPlan::Stage stage, int pass, double fraction) {
        if (o.progress) o.progress(phase, plan.PerMille(stage, pass, fraction), 1000);
    };
    auto t0 = std::chrono::steady_clock::now();
    report("encode", ProgressPlan::kEncode, 0, 0);
    std::vector<float> cond;
    int tokens = 0;
    if (!backend.Encode(rgba, width, height, &cond, &tokens, error)) return false;
    result->seconds_encode = since(t0);

    TorchCpuGenerator generator(o.seed);
    Mesh mesh;
    AdaptiveVoxels vox = adaptive_voxelize(coarse, PipelineConfig::structure_res[0], PipelineConfig::voxel_budget[0]);
    for (int pass = 0; pass <= target; ++pass) {
        if (cancelled(o)) {
            if (error) *error = "cancelled";
            return false;
        }
        PassStats st;
        st.structure = PipelineConfig::structure_res[pass];
        st.grid = vox.resolution;
        st.voxels = vox.coords.size();
        if (vox.coords.empty()) {
            if (error) *error = "voxelization produced no voxels";
            return false;
        }
        plan.SetVoxels(pass, st.voxels);
        // Sampling.
        t0 = std::chrono::steady_clock::now();
        const Schedule sched = make_schedule(o.steps, vox.coords.size());
        st.model_calls = model_calls(sched);
        std::vector<float> x = generator.randn(vox.coords.size() * DitConfig::latent_channels);
        int calls = 0;
        const std::string phase = "denoise " + std::to_string(pass + 1) + of;
        report(phase, ProgressPlan::kDenoise, pass, 0);
        VelocityFn f = [&](const std::vector<float>& xs, float t, bool negative, std::vector<float>* v, std::string* err) {
            if (cancelled(o)) {
                if (err) *err = "cancelled";
                return false;
            }
            const bool ok = backend.Velocity(st.structure, cond, tokens, xs, vox.coords, t, negative, v, err);
            ++calls;
            report(phase, ProgressPlan::kDenoise, pass, static_cast<double>(calls) / std::max(1, st.model_calls));
            return ok;
        };
        if (!sample_heun(f, sched, &x, error)) return false;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const std::size_t c = i % DitConfig::latent_channels;
            x[i] = x[i] * kLatentStd[c] + kLatentMean[c];
        }
        st.seconds_sample = since(t0);
        // Decode + mesh.
        t0 = std::chrono::steady_clock::now();
        report("decode " + std::to_string(pass + 1) + of, ProgressPlan::kDecode, pass, 0);
        DecodedPoints points;
        if (!backend.Decode(vox.coords, x.data(), st.structure, &points, error)) return false;
        st.points = points.coords.size();
        st.seconds_decode = since(t0);
        if (pass < target && points.coords.size() > PipelineConfig::decode_ceiling) {
            if (error) *error = "decoded feature ceiling exceeded before another pass: " + std::to_string(points.coords.size());
            return false;
        }
        t0 = std::chrono::steady_clock::now();
        report("mesh " + std::to_string(pass + 1) + of, ProgressPlan::kMesh, pass, 0);
        mesh = point_to_mesh(points);
        points = DecodedPoints{};
        if (mesh.faces.empty()) {
            if (error) *error = "mesh extraction produced an empty isosurface";
            return false;
        }
        st.holes_filled = fill_mesh_holes(&mesh, PipelineConfig::fill_hole_max_loop).filled;
        st.faces = mesh.faces.size();
        if (pass < target)
            vox = adaptive_voxelize(mesh, PipelineConfig::structure_res[pass + 1], PipelineConfig::voxel_budget[pass + 1]);
        st.seconds_mesh = since(t0);
        result->passes.push_back(st);
    }
    t0 = std::chrono::steady_clock::now();
    report("postprocess", ProgressPlan::kPost, 0, 0);
    result->faces_before_decimation = mesh.faces.size();
    result->mesh = postprocess_mesh(mesh, static_cast<std::size_t>(PipelineConfig::target_faces[target]));
    fit_into_box(&result->mesh, coarse);
    result->seconds_post = since(t0);
    report("postprocess", ProgressPlan::kPost, 0, 1);
    return true;
}

}  // namespace gufo::hi3d
