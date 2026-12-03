// Hunyuan3D-2.1: floater removal (see mesh_clean.hpp).
// AI-assisted (Claude Code), 2026-12-03.
#include "mesh_clean.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "src/models/triposg/mesh_decimate.hpp"

namespace gufo::hunyuan3d {

FloaterStats remove_floaters(triposg::Mesh* mesh, float ratio) {
    FloaterStats st;
    const std::size_t nv = mesh->vertices.size();
    if (mesh->faces.empty()) return st;
    std::vector<std::uint32_t> parent(nv);
    std::iota(parent.begin(), parent.end(), 0u);
    auto find = [&](std::uint32_t a) {
        while (parent[a] != a) a = parent[a] = parent[parent[a]];
        return a;
    };
    for (const auto& f : mesh->faces)
        for (int k = 1; k < 3; ++k) {
            const std::uint32_t a = find(f[0]), b = find(f[static_cast<std::size_t>(k)]);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
    std::vector<std::size_t> faces_of(nv, 0);
    for (const auto& f : mesh->faces) ++faces_of[find(f[0])];
    std::size_t largest = 0;
    for (std::size_t v = 0; v < nv; ++v)
        if (faces_of[v] > 0) {
            ++st.components;
            largest = std::max(largest, faces_of[v]);
        }
    const double limit = static_cast<double>(ratio) * static_cast<double>(largest);
    std::vector<std::array<std::uint32_t, 3>> kept;
    kept.reserve(mesh->faces.size());
    std::vector<char> counted(nv, 0);
    for (const auto& f : mesh->faces) {
        const std::uint32_t r = find(f[0]);
        if (static_cast<double>(faces_of[r]) < limit) {
            ++st.removed_faces;
            if (!counted[r]) { counted[r] = 1; ++st.removed_components; }
        } else {
            kept.push_back(f);
        }
    }
    mesh->faces = std::move(kept);
    *mesh = triposg::compact(*mesh);
    return st;
}

}  // namespace gufo::hunyuan3d
