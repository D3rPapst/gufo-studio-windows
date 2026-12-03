// Hi3D: decoded points -> triangle mesh, CPU (the original runs this in PyTorch):
//   point_to_mesh   sparcubes/extract.py: cubes in lexicographic order, per-corner features
//                   averaged onto the shared cube vertices (sigmoid sign, sdf, deform x 0.5),
//                   vertex = grid corner + deform through the latent grid matrix, sdf sign
//                   from the sign head (>= 0.5 -> +|sdf|), then FlexiCubes
//   flexicubes      ops/flexicubes (NVIDIA, Apache-2.0, sparse ambiguity resolution of the
//                   Hi3D package): dual vertices = mean of the linear edge crossings of each
//                   dmc_table group, quads around surface edges shared by 4 cubes, fixed
//                   diagonal (quad_split_2); same vertex and face order as the original
//   fill_mesh_holes sparcubes/fill_hole.py: boundary loops (3..10000 vertices) closed by
//                   ear clipping (sharpest corner first)
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/models/hi3d/decoder.hpp"
#include "src/models/trellis2/mesh.hpp"

namespace gufo::hi3d {

using trellis2::Mesh;
using trellis2::MeshVertex;

// Sparse FlexiCubes extraction. vertices [V, 3], scalar [V] (surface = 0 level, < 0 inside),
// cubes [C][8] vertex indices (corner k = (k & 1, (k >> 1) & 1, k >> 2)), cube_coords [C]
// grid coordinates (lexicographically sorted), res the grid size.
Mesh flexicubes(const std::vector<float>& vertices, const std::vector<float>& scalar,
                const std::vector<std::array<std::int32_t, 8>>& cubes, const std::vector<Coord>& cube_coords, int res);

struct ExtractStats {
    std::size_t cubes = 0, cube_vertices = 0, surface_faces = 0;
};
Mesh point_to_mesh(const DecodedPoints& points, ExtractStats* stats = nullptr);

struct HoleStats {
    std::size_t loops = 0, filled = 0, added_faces = 0;
};
HoleStats fill_mesh_holes(Mesh* mesh, std::size_t max_loop = 10000);

}  // namespace gufo::hi3d
