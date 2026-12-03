// Hunyuan3D-2.1: the reference post-processing before decimation. FloaterRemover
// (pymeshlab compute_selection_by_small_disconnected_components_per_face, nbfaceratio
// 0.005): drops connected pieces with fewer faces than ratio x the largest piece, then
// removes unreferenced vertices and degenerate faces (DegenerateFaceRemover's PLY round
// trip has the same effect on a welded marching-cubes mesh).
// AI-assisted (Claude Code), 2026-12-03.
#pragma once

#include <cstddef>

#include "src/models/triposg/marching_cubes.hpp"

namespace gufo::hunyuan3d {

struct FloaterStats {
    std::size_t components = 0, removed_components = 0, removed_faces = 0;
};

// Pieces are vertex-connected faces. Returns the statistics; *mesh is compacted.
FloaterStats remove_floaters(triposg::Mesh* mesh, float ratio = 0.005f);

}  // namespace gufo::hunyuan3d
