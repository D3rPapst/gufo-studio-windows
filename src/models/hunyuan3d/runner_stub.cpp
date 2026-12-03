// Hunyuan3D-2.1: ObjektRunner stub for builds without HIP (see runner.hpp).
// AI-assisted (Claude Code), 2026-12-03.
#include "src/models/hunyuan3d/runner.hpp"

#include <system_error>

namespace gufo::hunyuan3d {

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& weights, std::string* error) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(weights, ec)) {
        if (error) *error = "Hunyuan3D-2.1 weights not found: " + weights.string();
        return nullptr;
    }
    if (error) *error = "Hunyuan3D-2.1 needs the HIP build (GPU): " + weights.string();
    return nullptr;
}

}  // namespace gufo::hunyuan3d
