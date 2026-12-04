// Hi3D: whole-job progress for /v1/3d/generations. The refinement ladder runs 1-3 passes
// whose cost differs a lot, so the job percentage comes from estimated seconds per stage
// instead of a fixed range per phase name. Estimates: native GPU run 04.12.2026 (H-ton ->
// 1024, 213 s: encode 5.4, pass 1 load 27 + sampling 26, decode 1.5, mesh 1.2, pass 2 load
// 27 + sampling 98, decode 6.3, mesh 7.7, post-processing 11.6) and the PyTorch probe at
// 1536 (02.12.2026: pass 3 sampling ~2.7x pass 2, transformer_1024 stays loaded). When a
// pass starts, its real voxel count rescales the sampling / decode / mesh estimates of that
// pass and the later ones; the service keeps the highest value, so a rescale never moves it
// back. Long blocking steps (loading a transformer, decode, mesh, post-processing) are
// filled in by a timer in pipeline.cpp from Seconds() (at most 90 % of the stage).
// AI-assisted (Claude Code), 2026-12-03, estimates from the GPU run 2026-12-04.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace gufo::hi3d {

class ProgressPlan {
public:
    enum Stage { kEncode = 0, kLoad, kDenoise, kDecode, kMesh, kPost, kExport };

    // passes = 1 (512), 2 (1024) or 3 (1536).
    explicit ProgressPlan(int passes) : passes_(std::clamp(passes, 1, 3)) {
        static constexpr double load[3] = {27, 27, 0};          // transformer_512, _1024, (_1024 stays)
        static constexpr double denoise[3] = {26, 98, 265};
        static constexpr double decode[3] = {1.5, 6.3, 12};
        static constexpr double mesh[3] = {1.2, 7.7, 14};        // FlexiCubes, holes, voxelize
        static constexpr double post[3] = {2, 11.6, 25};         // components, decimation (per target)
        static constexpr double write[3] = {0.7, 0.7, 2};        // GLB, preview (runner)
        est_.push_back(5.4);                                     // encode (DINOv2 + CLIP, loaded per job)
        for (int p = 0; p < passes_; ++p) {
            est_.push_back(load[p]);
            est_.push_back(denoise[p]);
            est_.push_back(decode[p]);
            est_.push_back(mesh[p]);
        }
        est_.push_back(post[passes_ - 1]);
        est_.push_back(write[passes_ - 1]);
    }

    // Typical voxel count of a pass (H-ton / Lars runs); scales that pass and the later ones.
    void SetVoxels(int pass, std::size_t voxels) {
        static constexpr double typical[3] = {3230, 16900, 44000};
        if (pass < 0 || pass >= passes_ || voxels == 0) return;
        const double f = std::clamp(static_cast<double>(voxels) / typical[pass] / scale_, 0.25, 4.0);
        scale_ *= f;
        for (int p = pass; p < passes_; ++p)
            for (Stage s : {kDenoise, kDecode, kMesh}) est_[Index(s, p)] *= f;
    }

    // Per mille of the whole job when `stage` (of `pass` for load/denoise/decode/mesh) is
    // `fraction` done; reaches 1000 only when the export is done.
    int PerMille(Stage stage, int pass, double fraction) const {
        const std::size_t at = Index(stage, pass);
        double total = 0, done = 0;
        for (std::size_t i = 0; i < est_.size(); ++i) {
            total += est_[i];
            if (i < at) done += est_[i];
        }
        done += est_[at] * std::clamp(fraction, 0.0, 1.0);
        return static_cast<int>(1000.0 * done / total);
    }

    // Estimated seconds of one stage (for the timer that fills in blocking steps).
    double Seconds(Stage stage, int pass) const { return est_[Index(stage, pass)]; }

    int passes() const { return passes_; }

private:
    std::size_t Index(Stage stage, int pass) const {
        const int p = std::clamp(pass, 0, passes_ - 1);
        switch (stage) {
            case kEncode: return 0;
            case kLoad: return static_cast<std::size_t>(1 + 4 * p);
            case kDenoise: return static_cast<std::size_t>(2 + 4 * p);
            case kDecode: return static_cast<std::size_t>(3 + 4 * p);
            case kMesh: return static_cast<std::size_t>(4 + 4 * p);
            case kPost: return est_.size() - 2;
            case kExport: return est_.size() - 1;
        }
        return 0;
    }

    int passes_;
    double scale_ = 1.0;
    std::vector<double> est_;
};

}  // namespace gufo::hi3d
