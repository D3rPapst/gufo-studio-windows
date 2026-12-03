// Hunyuan3D-2.1 shape: image -> GLB on the GPU (HIP build only):
// preprocess -> DINOv2-L 518 px -> flow-matching DiT with MoE (CFG, Euler, reference
// float16 rounding of t and of the latents) -> VAE decoder on a hierarchical grid in
// [-1.01, 1.01]^3 -> marching cubes (level 0, positive inside) -> floater removal ->
// decimation -> GLB + preview. The DiT, VAE and DINOv2 are the TripoSG classes with the
// Hunyuan3D shapes (config.hpp).
// AI-assisted (Claude Code), 2026-12-03.
#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/models/triposg/pipeline.hpp"

namespace gufo::hunyuan3d {

// Same option / result types as TripoSG; defaults differ (guidance 5, resolution 512).
using GenerateOptions = triposg::GenerateOptions;
using GenerateResult = triposg::GenerateResult;
using GenerateProgress = triposg::GenerateProgress;

struct PipelineStats {
    std::size_t floaters_removed = 0, floater_faces_removed = 0;
    std::size_t grid_points = 0;   // decoder queries of the last run
    std::vector<int> grid_levels;  // samples per axis per level (config.hpp grid_levels)
    std::vector<std::size_t> grid_points_per_level;
};

class Pipeline {
public:
    ~Pipeline();
    // `weights`: the converted hunyuan3d-2.1-shape.safetensors (tools/hunyuan3d/convert_to_gufo.py).
    static std::unique_ptr<Pipeline> Load(const std::filesystem::path& weights, std::string* error);
    bool Generate(const std::uint8_t* rgba, int width, int height, const GenerateOptions& options,
                  const GenerateProgress& progress, const std::atomic<bool>* cancel, GenerateResult* result,
                  std::string* error);
    // The denoised latents of the last Generate (scaled like the reference, [4096, 64]).
    const std::vector<float>& last_latents() const;
    const PipelineStats& last_stats() const;
    std::size_t weight_bytes() const;

private:
    struct Impl;
    explicit Pipeline(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::hunyuan3d
