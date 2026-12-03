// Hunyuan3D-2.1: ObjektRunner on top of Pipeline (HIP library).
// AI-assisted (Claude Code), 2026-12-03.
#include "src/models/hunyuan3d/runner.hpp"

#include "src/models/hunyuan3d/config.hpp"
#include "src/models/hunyuan3d/pipeline.hpp"

namespace gufo::hunyuan3d {
namespace {

class PipelineRunner final : public triposg::ObjektRunner {
public:
    explicit PipelineRunner(std::unique_ptr<Pipeline> pipeline) : pipeline_(std::move(pipeline)) {}
    bool Run(const triposg::ObjektRequest& r, const triposg::ObjektProgress& progress, const std::atomic<bool>* cancel,
             triposg::ObjektResult* out, std::string* error) override {
        GenerateOptions o;
        o.steps = r.steps;
        o.guidance = r.guidance;
        o.seed = r.seed;
        o.resolution = r.resolution;
        o.max_faces = r.max_faces;
        o.preview = r.preview;
        o.keep_mesh = r.print_ready;
        GenerateResult g;
        if (!pipeline_->Generate(r.rgba.data(), r.width, r.height, o, progress, cancel, &g, error)) return false;
        out->glb = std::move(g.glb);
        out->preview_png = std::move(g.preview_png);
        out->vertices = g.vertices;
        out->faces = g.faces;
        out->faces_before_decimation = g.faces_before_decimation;
        for (int a = 0; a < 3; ++a) { out->bbox_min[a] = g.bbox_min[a]; out->bbox_max[a] = g.bbox_max[a]; }
        out->volume = g.volume;
        out->closed = g.closed;
        out->seconds_encode = g.seconds_encode;
        out->seconds_denoise = g.seconds_denoise;
        out->seconds_decode = g.seconds_decode;
        out->seconds_mesh = g.seconds_mesh;
        out->resolution = r.resolution;
        out->print_source = std::move(g.mesh);
        return true;
    }
    std::size_t weight_bytes() const override { return pipeline_->weight_bytes(); }
    int default_steps() const override { return Config::default_steps; }
    float default_guidance() const override { return Config::default_guidance; }
    std::string capability_note() const override { return "shape"; }
    std::string attribution() const override { return kAttribution; }
    std::vector<int> resolutions() const override { return {256, 384, 512}; }
    int default_resolution() const override { return 512; }
    bool whole_job_progress() const override { return true; }   // config.hpp ProgressWeights

private:
    std::unique_ptr<Pipeline> pipeline_;
};

}  // namespace

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& weights, std::string* error) {
    auto pipeline = Pipeline::Load(weights, error);
    if (!pipeline) return nullptr;
    return std::make_unique<PipelineRunner>(std::move(pipeline));
}

}  // namespace gufo::hunyuan3d
