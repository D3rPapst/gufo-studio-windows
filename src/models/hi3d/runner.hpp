// Hi3D: ObjektRunner entry point for `gufo serve objekt --hi3d DIR` (model id "hi3d":
// coarse mesh + image -> refined mesh). The native pipeline is in progress (CPU FP32
// reference: dit_cpu, decoder_cpu, mesh_extract, voxelize); until the HIP path exists the
// runner reports that it is not available, so a preset with --hi3d fails at start-up
// with a clear message instead of serving a half-finished model.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "src/models/triposg/runner.hpp"

namespace gufo::hi3d {

// `weights_dir` is the hi3d-official/Hi3Dv1.0 snapshot (transformer_512, transformer_1024,
// vae, encoder/dinov2-large, encoder/clip-vit-large-patch14).
std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& weights_dir, std::string* error);

}  // namespace gufo::hi3d
