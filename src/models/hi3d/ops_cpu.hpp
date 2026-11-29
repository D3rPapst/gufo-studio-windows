// Hi3D: FP32 CPU building blocks shared by the DiT and the PTv3 decoder reference.
// Matrices are stored TRANSPOSED ([in, out], "KxN"), so every inner loop is a
// vectorisable axpy over the output columns (no float reductions); the loaders
// transpose once. The sparse voxel engine (Coord, VoxelHashMap, [N, 27] neighbour
// table, tap order (dx+1)*9 + (dy+1)*3 + (dz+1)) is TRELLIS.2's (trellis2/sparse_conv.hpp);
// the spconv weight [Co, 3, 3, 3, Ci] of the official checkpoints has exactly that tap
// order, so a conv weight is [Co, 27*Ci] as stored and [27*Ci, Co] after transposing.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/models/trellis2/sparse_conv.hpp"

namespace gufo::hi3d {

using trellis2::Coord;

// [rows, cols] -> [cols, rows].
std::vector<float> transpose(const float* m, std::size_t rows, std::size_t cols);

// y[M, N] = x[M, K] * wt[K, N] + b (b may be null); `accumulate` adds to y instead.
void gemm(const float* x, int m, int k, const float* wt, const float* b, int n, float* y, bool accumulate = false);

// Submanifold 3^3 conv on a neighbour table [N, 27] (-1 = empty):
// out[i] = b + sum_t in[nbr[i][t]] * wt[t*Ci .. (t+1)*Ci, :]. No im2col buffer.
void sparse_conv3(const float* in, int n, int ci, const std::int32_t* neighbours, const float* wt, const float* b,
                  int co, float* out);

// Row LayerNorm in place or out of place (weight/bias may be null).
void layer_norm(const float* x, int rows, int cols, const float* w, const float* b, float eps, float* y);
// PointGroupNorm of the decoder (one batch element): per group of C/G channels over all
// points, mean = sum / (count + eps), var = sumsq / (count + eps) - mean^2 (as the
// original), y = (x - mean) * rsqrt(var + eps) * w + b.
void group_norm_points(const float* x, std::size_t n, int c, int groups, const float* w, const float* b, float eps,
                       float* y);

void silu(float* x, std::size_t count);
void gelu_tanh(float* x, std::size_t count);
void gelu_erf(float* x, std::size_t count);

// Multi-head attention, softmax(q k^T * scale) v, per query row. q rows have stride
// q_stride (heads * d at head offsets), k / v rows kv_stride. out rows out_stride.
void attention(const float* q, int tq, int q_stride, const float* k, const float* v, int tk, int kv_stride, int heads,
               int d, float scale, float* out, int out_stride);

// SparseDownsample(2): coords / 2, unique in lexicographic (x, y, z) order (torch.unique of
// the packed code), features averaged (see kDownsampleMeanIncludesZero). `inverse[i]` =
// coarse row of fine voxel i (for SparseUpsample).
struct Downsampled {
    std::vector<Coord> coords;
    std::vector<std::int32_t> inverse;
};
Downsampled downsample_coords(const std::vector<Coord>& fine);
void downsample_feats(const float* fine, int channels, const Downsampled& d, float* coarse);
// SparseUpsample: fine[i] = coarse[inverse[i]].
void upsample_feats(const float* coarse, int channels, const std::vector<std::int32_t>& inverse, float* fine);

// Neighbour table for a coordinate list (TRELLIS.2 hashmap, coordinates < 1536).
std::vector<std::int32_t> neighbour_table(const std::vector<Coord>& coords);

// Z-order (Morton) code of PTv3 serialization: bit i of x at 3i+2, y at 3i+1, z at 3i.
// "z-trans" swaps x and y first.
std::uint64_t morton_code(int x, int y, int z);

}  // namespace gufo::hi3d
