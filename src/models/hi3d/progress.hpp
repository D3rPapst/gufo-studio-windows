// Hi3D: whole-job progress for /v1/3d/generations. The refinement ladder runs 1-3 passes
// whose cost differs a lot (1024: pass 1 ~35 s incl. loading transformer_512, pass 2
// ~120 s incl. loading transformer_1024; 1536: pass 3 ~2.5x pass 2), so the job percentage
// comes from estimated seconds per stage instead of a fixed range per phase name.
// Estimates: native GPU run 03.12.2026 (H-ton 1024: denoise 156 s, decode 7.5 s, mesh 16 s)
// and the PyTorch probe at 1536 (02.12.2026) for pass 3. When a pass starts, its real voxel
// count rescales the estimates of that pass and the later ones (sampling cost grows with
// the voxel count); the service keeps the highest value, so a rescale never moves it back.
// AI-assisted (Claude Code), 2026-12-03.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace gufo::hi3d {

class ProgressPlan {
public:
    enum Stage { kEncode = 0, kDenoise, kDecode, kMesh, kPost, kExport };

    // passes = 1 (512), 2 (1024) or 3 (1536).
    explicit ProgressPlan(int passes) : passes_(std::clamp(passes, 1, 3)) {
        static constexpr double denoise[3] = {35, 120, 300};   // incl. loading the transformer
        static constexpr double decode[3] = {1.5, 6, 12};
        static constexpr double mesh[3] = {2, 6, 10};          // FlexiCubes, holes, voxelize
        static constexpr double post[3] = {4, 8, 20};          // components, decimation (per target)
        static constexpr double write[3] = {1, 2, 4};          // GLB, preview (runner)
        est_.push_back(4);                                     // encode (DINOv2 + CLIP)
        for (int p = 0; p < passes_; ++p) {
            est_.push_back(denoise[p]);
            est_.push_back(decode[p]);
            est_.push_back(mesh[p]);
        }
        est_.push_back(post[passes_ - 1]);
        est_.push_back(write[passes_ - 1]);
    }

    // Typical voxel count of a pass (Lars / H-ton runs); scales that pass and the later ones.
    void SetVoxels(int pass, std::size_t voxels) {
        static constexpr double typical[3] = {3300, 17000, 44000};
        if (pass < 0 || pass >= passes_ || voxels == 0) return;
        const double f = std::clamp(static_cast<double>(voxels) / typical[pass] / scale_, 0.25, 4.0);
        scale_ *= f;
        for (int p = pass; p < passes_; ++p)
            for (int k = 0; k < 3; ++k) est_[Index(kDenoise, p) + static_cast<std::size_t>(k)] *= f;
    }

    // Per mille of the whole job when `stage` (of `pass` for denoise/decode/mesh) is
    // `fraction` done; stays below 1000 until the export is done.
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

    int passes() const { return passes_; }

private:
    std::size_t Index(Stage stage, int pass) const {
        const int p = std::clamp(pass, 0, passes_ - 1);
        switch (stage) {
            case kEncode: return 0;
            case kDenoise: return static_cast<std::size_t>(1 + 3 * p);
            case kDecode: return static_cast<std::size_t>(2 + 3 * p);
            case kMesh: return static_cast<std::size_t>(3 + 3 * p);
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
