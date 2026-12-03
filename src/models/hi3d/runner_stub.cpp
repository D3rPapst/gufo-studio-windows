// Hi3D: ObjektRunner stub for builds without HIP (see runner.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include "src/models/hi3d/runner.hpp"

#include <system_error>

namespace gufo::hi3d {

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& dir, std::string* error) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(dir / "transformer_512" / "model.safetensors", ec) ||
        !std::filesystem::is_regular_file(dir / "vae" / "model.safetensors", ec)) {
        if (error) *error = "not a Hi3D v1.0 snapshot (transformer_512 / vae missing): " + dir.string();
        return nullptr;
    }
    if (error) *error = "Hi3D needs the HIP build (GPU): " + dir.string();
    return nullptr;
}

}  // namespace gufo::hi3d
