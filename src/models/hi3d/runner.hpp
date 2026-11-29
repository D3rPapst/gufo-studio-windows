// Hi3D: ObjektRunner for `gufo serve objekt --hi3d DIR` (model "hi3d": coarse mesh + image
// -> refined mesh). Request: `mesh` (base64 GLB) or `source_job`, `image`, `resolution`
// 512 | 1024 (default) | 1536, `steps` (25), `seed`, `max_faces`, `preview`, print fields.
// The HIP library implements it (runner.cpp); builds without HIP link runner_stub.cpp.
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
