// Hi3D: surface voxelization of the coarse / previous-pass mesh (ops/voxelize.py
// MeshVoxelizer + adaptive_vox, ops/triton/voxelize.py coarse_voxelize), CPU FP32.
// The mesh is centred on its eps-expanded bounding box at (res/2)^3 and scaled so the
// longest side spans res - 2 pad - 2 eps voxels; a voxel is active when a triangle
// overlaps its cube (AABB + 9 edge axes + plane test, centre at c + 0.5). The result is
// sorted by the key (z << 22) | (y << 11) | x like the original (z-major), which fixes the
// row order of the initial noise. adaptive: shrink the grid by 0.95 until <= budget.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <cstddef>
#include <vector>

#include "src/models/hi3d/ops_cpu.hpp"
#include "src/models/trellis2/mesh.hpp"

namespace gufo::hi3d {

std::vector<Coord> voxelize_surface(const trellis2::Mesh& mesh, int resolution);

struct AdaptiveVoxels {
    std::vector<Coord> coords;
    int resolution = 0;      // grid actually used (< requested when shrunk)
    int attempts = 0;
};
AdaptiveVoxels adaptive_voxelize(const trellis2::Mesh& mesh, int resolution, std::size_t budget);

}  // namespace gufo::hi3d
