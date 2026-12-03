// Hunyuan3D-2.1 shape: ObjektRunner for `gufo serve objekt --hunyuan3d FILE` (model
// "hunyuan3d-2.1": image -> untextured mesh). Request fields as TripoSG: `image`, `steps`
// (50), `guidance` (5.0), `seed`, `resolution` 256 | 384 | 512 (default), `max_faces`,
// `preview`, print fields. The HIP library implements it (runner.cpp); builds without HIP
// link runner_stub.cpp.
// AI-assisted (Claude Code), 2026-12-03.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "src/models/triposg/runner.hpp"

namespace gufo::hunyuan3d {

inline constexpr const char* kModelId = "hunyuan3d-2.1";
// Notice text the Tencent Hunyuan 3D 2.1 Community License asks to pass on (section 3.d).
inline constexpr const char* kAttribution =
    "Tencent Hunyuan 3D 2.1 is licensed under the Tencent Hunyuan 3D 2.1 Community License Agreement, "
    "Copyright (c) 2025 Tencent. All Rights Reserved. The trademark rights of \"Tencent Hunyuan\" are owned by "
    "Tencent or its affiliate. Tencent is not affiliated with this service.";

// `weights`: hunyuan3d-2.1-shape.safetensors from tools/hunyuan3d/convert_to_gufo.py.
std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& weights, std::string* error);

}  // namespace gufo::hunyuan3d
