#pragma once

// Block-sparse BF16 self-attention for the MiniMax H3 DiT (stage A,
// experimental, off by default); algorithm and attribution in
// sparse_plan.hpp. Written with AI assistance (Claude Code).

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/minimax_h3/sparse_plan.hpp"

namespace gufo::minimax_h3::dit_ops {

struct SparseAttentionLaunch {
  // query, key: [heads][rows][128] in source row order. packed_values:
  // [heads][128][roundUp(rows, 32)], column p holding the value of source
  // row order[p] (LaunchPackValuesOrdered or the QKV projection's ordered
  // packing).
  const std::uint16_t* query{nullptr};
  const std::uint16_t* key{nullptr};
  const std::uint16_t* packed_values{nullptr};
  // packed_output: [heads*128/16][row][16] (attention output projection);
  // otherwise [row][heads][128]. Rows are in source order.
  std::uint16_t* output{nullptr};
  bool packed_output{true};
  // order[p] = source row at permuted position p; null: identity.
  const std::uint32_t* order{nullptr};
  std::uint32_t rows{0};
  std::uint32_t heads{0};
  std::uint32_t video_begin{0};
  float density{0.1F};
  bool summaries{true};
  // Device scratch of at least MakeSparseScratchLayout(...).bytes, disjoint
  // from every input and the output.
  void* scratch{nullptr};
  std::size_t scratch_bytes{0};
};

// Enqueues routing, summaries and the attention. Returns false (nothing
// enqueued) when the geometry has no sparse tile or the scratch is short.
bool LaunchSparseAttention(const SparseAttentionLaunch& launch,
                           hipStream_t stream);

// Packs row-major values [heads][rows][128] into the transposed attention
// layout, column p taking source row order[p] (null: identity); the padding
// columns are zero.
void LaunchPackValuesOrdered(const std::uint16_t* values,
                             std::uint16_t* packed_values,
                             const std::uint32_t* order, std::uint32_t rows,
                             std::uint32_t heads, hipStream_t stream);

}  // namespace gufo::minimax_h3::dit_ops
