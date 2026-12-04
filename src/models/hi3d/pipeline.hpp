// Hi3D: refinement ladder (pipelines/sparc3d_pipeline.py _run_refinement) on top of a
// backend (GPU: runner.cpp; tests may plug in the CPU reference):
//   condition = encode(image)
//   coords    = adaptive_voxelize(coarse mesh, 64^3, 80 000)
//   per pass  noise = torch.randn([n, 32]) from one CPU generator (seed), Heun sampling with
//             transformer_512 (pass 64^3) or transformer_1024, latents * std + mean, decode,
//             FlexiCubes + hole filling, and for the next pass adaptive_voxelize at 128^3 /
//             192^3 (budget 90 000 / 110 000); more than 12 M decoded points before another
//             pass is an error like in the original
//   final     drop parts below 0.5 % of the faces, decimate to 1 M (2 M at 1536) faces,
//             centre / unit radius as the original, then (gufo) scale uniformly into the
//             coarse mesh's bounding box so the result lands where the input was.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "src/models/hi3d/decoder.hpp"
#include "src/models/hi3d/mesh_extract.hpp"
#include "src/models/hi3d/progress.hpp"

namespace gufo::hi3d {

class RefineBackend {
public:
    virtual ~RefineBackend() = default;
    virtual bool Encode(const std::uint8_t* rgba, int width, int height, std::vector<float>* cond, int* tokens,
                        std::string* error) = 0;
    // Velocity of the transformer for `structure` (64 -> transformer_512, else _1024) with the
    // image condition (negative = false) or the zero condition; t = sigma (model time / 1000).
    virtual bool Velocity(int structure, const std::vector<float>& cond, int tokens, const std::vector<float>& x,
                          const std::vector<Coord>& coords, float t, bool negative, std::vector<float>* v,
                          std::string* error) = 0;
    virtual bool Decode(const std::vector<Coord>& coords, const float* latents, int resolution, DecodedPoints* out,
                        std::string* error) = 0;
    // Loads the transformer for `structure` before sampling (GPU: ~27 s per switch), so the
    // progress can show it as its own step; Velocity still loads lazily without it.
    virtual bool PrepareStructure(int structure, std::string* error) {
        (void)structure;
        (void)error;
        return true;
    }
};

struct RefineOptions {
    int resolution = 1024;   // 512 | 1024 | 1536
    int steps = 25;
    std::uint64_t seed = 42;
    // Called with a label ("encode", "denoise 2/3", "decode 2/3", "mesh 2/3", "postprocess")
    // and the share of the whole job in per mille (done of 1000, see progress.hpp).
    std::function<void(const std::string& phase, int done, int total)> progress;
    // Optional: the plan behind `progress` (the runner keeps it for its own export step);
    // without one refine_mesh uses its own.
    ProgressPlan* plan = nullptr;
    const std::atomic<bool>* cancel = nullptr;
};

struct PassStats {
    int structure = 0, grid = 0;   // requested / used structure grid
    std::size_t voxels = 0, points = 0, faces = 0, holes_filled = 0;
    int model_calls = 0;
    double seconds_sample = 0, seconds_decode = 0, seconds_mesh = 0;
};

struct RefineResult {
    Mesh mesh;                     // post-processed, in the coarse mesh's box
    std::vector<PassStats> passes;
    double seconds_encode = 0, seconds_post = 0;
    std::size_t faces_before_decimation = 0;
};

// Post-processing of the original (components, decimation, centre + unit radius).
Mesh postprocess_mesh(const Mesh& mesh, std::size_t target_faces);
// Uniform scale + translation so the bounding box of `mesh` gets the longest side and the
// centre of `reference`'s box.
void fit_into_box(Mesh* mesh, const Mesh& reference);

bool refine_mesh(RefineBackend& backend, const Mesh& coarse, const std::uint8_t* rgba, int width, int height,
                 const RefineOptions& options, RefineResult* result, std::string* error);

}  // namespace gufo::hi3d
