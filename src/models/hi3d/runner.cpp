// Hi3D: ObjektRunner on the HIP path (see runner.hpp, pipeline.hpp). The encoders load for
// the encoding and are freed again; transformer_512 serves pass 1 and is freed before
// transformer_1024 loads (passes 2 and 3); the decoder stays resident.
// AI-assisted (Claude Code), 2026-11-29.
#include "src/models/hi3d/runner.hpp"

#include <algorithm>
#include <mutex>

#include "src/models/hi3d/dit.hpp"
#include "src/models/hi3d/encoder.hpp"
#include "src/models/hi3d/hip_ops.hpp"
#include "src/models/hi3d/pipeline.hpp"
#include "src/models/trellis2/glb_writer.hpp"
#include "src/models/trellis2/mesh_post.hpp"
#include "src/models/trellis2/mesh_preview.hpp"
#include "src/models/trellis2/png.hpp"

namespace gufo::hi3d {
namespace {

class HipBackend final : public RefineBackend {
public:
    explicit HipBackend(std::filesystem::path dir) : dir_(std::move(dir)) {}

    bool LoadDecoder(std::string* error) {
        decoder_ = DecoderHip::Create(dir_ / "vae" / "model.safetensors", error);
        return decoder_ != nullptr;
    }
    void BeginRequest() { cond_set_ = false; }

    bool Encode(const std::uint8_t* rgba, int width, int height, std::vector<float>* cond, int* tokens,
                std::string* error) override {
        auto enc = EncoderHip::Create(dir_ / "encoder", error);
        if (!enc) {
            gpu::trim_cache();
            return false;
        }
        const bool ok = enc->Encode(rgba, width, height, cond, tokens, error);
        enc.reset();
        gpu::trim_cache();   // the encoder's blocks back to the driver
        return ok;
    }
    bool Velocity(int structure, const std::vector<float>& cond, int tokens, const std::vector<float>& x,
                  const std::vector<Coord>& coords, float t, bool negative, std::vector<float>* v,
                  std::string* error) override {
        if (!PrepareStructure(structure, error)) return false;
        if (!cond_set_) {
            if (!dit_->SetCondition(cond.data(), tokens, error)) return false;
            cond_set_ = true;
        }
        return dit_->Forward(x.data(), coords, 1000.f * t, negative, v, nullptr, error);
    }
    // transformer_512 for the 64^3 pass, transformer_1024 after; the other one is freed first.
    bool PrepareStructure(int structure, std::string* error) override {
        const int which = structure == 64 ? 512 : 1024;
        if (which == loaded_) return true;
        dit_.reset();
        gpu::trim_cache();
        loaded_ = 0;
        const char* sub = which == 512 ? "transformer_512" : "transformer_1024";
        dit_ = DitHip::Create(dir_ / sub / "model.safetensors", error);
        if (!dit_) return false;
        loaded_ = which;
        cond_set_ = false;
        return true;
    }
    bool Decode(const std::vector<Coord>& coords, const float* latents, int resolution, DecodedPoints* out,
                std::string* error) override {
        return decoder_->Decode(coords, latents, resolution, out, error);
    }
    std::size_t bytes() const { return (dit_ ? dit_->device_bytes() : 0) + (decoder_ ? decoder_->device_bytes() : 0); }

private:
    std::filesystem::path dir_;
    std::unique_ptr<DitHip> dit_;
    std::unique_ptr<DecoderHip> decoder_;
    int loaded_ = 0;
    bool cond_set_ = false;
};

class Hi3dRunner final : public triposg::ObjektRunner {
public:
    explicit Hi3dRunner(std::unique_ptr<HipBackend> backend) : backend_(std::move(backend)) {}

    bool Run(const triposg::ObjektRequest& r, const triposg::ObjektProgress& progress, const std::atomic<bool>* cancel,
             triposg::ObjektResult* out, std::string* error) override {
        const std::lock_guard<std::mutex> lock(mutex_);
        struct TrimOnExit {
            ~TrimOnExit() { gpu::trim_cache(); }   // cached temporaries back after every job
        } trim_on_exit;
        Mesh coarse;
        if (r.mesh_glb.empty()) {
            if (error) *error = "Hi3D needs a coarse mesh (mesh or source_job)";
            return false;
        }
        std::string glb_error;
        if (!trellis2::read_glb(r.mesh_glb, &coarse, &glb_error)) {
            if (error) *error = "cannot read the coarse mesh: " + glb_error;
            return false;
        }
        if (r.rgba.empty()) {
            if (error) *error = "Hi3D needs an image of the object";
            return false;
        }
        ProgressPlan plan(r.resolution >= 1536 ? 3 : r.resolution >= 1024 ? 2 : 1);
        RefineOptions o;
        o.plan = &plan;
        o.resolution = r.resolution;
        o.steps = r.steps;
        o.seed = r.seed;
        o.cancel = cancel;
        o.progress = [&progress](const std::string& phase, int done, int total) {
            if (progress) progress(phase, done, total);
        };
        backend_->BeginRequest();
        RefineResult g;
        if (!refine_mesh(*backend_, coarse, r.rgba.data(), r.width, r.height, o, &g, error)) return false;
        if (progress) progress("export", plan.PerMille(ProgressPlan::kExport, 0, 0), 1000);
        Mesh& mesh = g.mesh;
        if (r.max_faces > 0 && mesh.faces.size() > static_cast<std::size_t>(r.max_faces))
            mesh = trellis2::decimate_mesh(mesh, static_cast<std::size_t>(r.max_faces));
        trellis2::GlbWriteOptions w;
        w.generator = "gufo hi3d";
        w.mesh_name = "hi3d";
        out->glb = trellis2::write_glb(mesh, w);
        if (r.preview) {
            trellis2::PreviewOptions po;
            int pw = 0, ph = 0;
            const auto rgb = trellis2::render_preview(mesh, po, &pw, &ph);
            out->preview_png = trellis2::encode_png_rgb(rgb.data(), pw, ph);
        }
        const auto st = trellis2::mesh_stats(mesh);
        for (int a = 0; a < 3; ++a) {
            out->bbox_min[a] = st.bbox_min[a];
            out->bbox_max[a] = st.bbox_max[a];
        }
        out->volume = st.volume;
        out->closed = st.closed;
        out->vertices = mesh.vertices.size();
        out->faces = mesh.faces.size();
        out->faces_before_decimation = g.faces_before_decimation;
        out->seconds_encode = g.seconds_encode;
        for (const PassStats& p : g.passes) {
            out->seconds_denoise += p.seconds_sample;
            out->seconds_decode += p.seconds_decode;
            out->seconds_mesh += p.seconds_mesh;
        }
        out->seconds_mesh += g.seconds_post;
        out->resolution = r.resolution;
        out->tokens = g.passes.empty() ? 0 : g.passes.back().voxels;
        if (r.print_ready) {
            gufo::mesh::PrintMesh& pm = out->print_source;
            pm.positions.reserve(mesh.vertices.size() * 3);
            for (const auto& v : mesh.vertices) {
                pm.positions.push_back(v.x);
                pm.positions.push_back(v.y);
                pm.positions.push_back(v.z);
            }
            for (const auto& f : mesh.faces) pm.indices.insert(pm.indices.end(), f.begin(), f.end());
        }
        return true;
    }
    std::size_t weight_bytes() const override { return backend_->bytes(); }
    int default_steps() const override { return SamplerSteps(); }
    std::string capability_note() const override { return "mesh-refine"; }
    std::string attribution() const override {
        return "Powered by Hi3D 1.0 (http://hi3d.ai/, Hi3D Open License 1.0). DINOv2 (Meta, Apache-2.0), CLIP (OpenAI, "
               "MIT), FlexiCubes (NVIDIA, Apache-2.0).";
    }
    std::vector<int> resolutions() const override { return {512, 1024, 1536}; }
    int default_resolution() const override { return 1024; }
    bool needs_mesh() const override { return true; }
    bool whole_job_progress() const override { return true; }

private:
    static int SamplerSteps() { return 25; }
    std::unique_ptr<HipBackend> backend_;
    std::mutex mutex_;
};

}  // namespace

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& dir, std::string* error) {
    std::error_code ec;
    for (const char* f : {"transformer_512/model.safetensors", "transformer_1024/model.safetensors", "vae/model.safetensors",
                          "encoder/dinov2-large/model.safetensors", "encoder/clip-vit-large-patch14/model.safetensors"})
        if (!std::filesystem::is_regular_file(dir / f, ec)) {
            if (error) *error = "Hi3D snapshot incomplete, missing " + (dir / f).string();
            return nullptr;
        }
    auto backend = std::make_unique<HipBackend>(dir);
    if (!backend->LoadDecoder(error)) return nullptr;
    return std::make_unique<Hi3dRunner>(std::move(backend));
}

}  // namespace gufo::hi3d
