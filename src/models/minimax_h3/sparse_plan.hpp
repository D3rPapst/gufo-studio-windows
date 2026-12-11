// Block-sparse self-attention for the MiniMax H3 DiT (stage A; on by default
// for long video sequences since 2.2.27, request option
// "gufo.sparse_attention", server switch --h3-sparse): host-side plan,
// schedule, permutation and reference math.
//
// The algorithm is a port of Spark-H3 (Spark-Attn for MiniMax-H3), Apache
// License 2.0, see THIRD_PARTY_NOTICES.md: only the generated video rows are
// routed sparsely. Their queries attend densely to every context row (text,
// conditions, audio), to the top-k video key blocks of 64 keys chosen by
// mean-Q . mean-K routing, and to one weighted summary key per video block
// that was not chosen (Spark-Reweight: an anchor-softmax-weighted K/V pair
// whose log-mass bias restores the block's attention mass). Video tokens are
// put in a 3-D Hilbert order (Spark's `hilbert_distances_3d`) before blocking
// so that a block holds neighbouring tokens. Spark's landmark reblocking is
// not part of stage A.
//
// Shared by the HIP kernels (sparse_attention.hip), the DiT/denoiser
// integration, the memory estimate and the tests; pure host arithmetic.
//
// Written with AI assistance (Claude Code).

#ifndef GUFO_MODELS_MINIMAX_H3_SPARSE_PLAN_HPP_
#define GUFO_MODELS_MINIMAX_H3_SPARSE_PLAN_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace gufo::minimax_h3 {

/// Keys per routed video block (Spark's BLOCK_SIZE).
inline constexpr std::uint32_t kSparseKeyBlock = 64;
/// Queries per attention workgroup; routing is per head and query tile.
inline constexpr std::uint32_t kSparseQueryTile = 128;
/// Keys per inner attention iteration.
inline constexpr std::uint32_t kSparseKeyTile = 32;
/// Head dimension of the H3 DiT.
inline constexpr std::uint32_t kSparseHeadDimension = 128;
/// Sequences below this many rows stay dense (Spark's min_tokens).
inline constexpr std::size_t kSparseMinRows = 8192;
/// Largest number of routed key blocks (LDS score table of the router).
inline constexpr std::uint32_t kSparseMaxBlocks = 2048;
/// Partial sums of the per-head anchor (mean of all video queries).
inline constexpr std::uint32_t kSparseAnchorChunks = 32;

/// Settings of one job. Whether it is enabled comes from the job (request
/// option "gufo.sparse_attention", default on, and the server switch
/// `--h3-sparse on|off`, default on); the environment fine-tunes and
/// overrides: GUFO_H3_SPARSE (0|1; set, it replaces the job's choice),
/// GUFO_H3_SPARSE_DENSITY (default 0.1), GUFO_H3_SPARSE_WARMUP (evaluations,
/// or a fraction of them when below 1; default 0.2),
/// GUFO_H3_SPARSE_DENSE_LAYERS (default 1) and GUFO_H3_SPARSE_SUMMARIES
/// (0|1, default 1; 0 drops Spark-Reweight). Sequences below kSparseMinRows
/// stay dense either way.
struct SparseAttentionConfig {
  bool enabled{false};
  float density{0.1F};
  double warmup{0.2};
  std::size_t dense_layers{1};
  bool summaries{true};
};

/// Parses the setting texts (null: default; invalid values: default).
/// `requested` is the job's choice; a valid `enabled` text replaces it.
[[nodiscard]] SparseAttentionConfig ParseSparseAttentionConfig(
    const char* enabled, const char* density, const char* warmup,
    const char* dense_layers, const char* summaries, bool requested = false);
/// The settings of this process for a job that `requested` sparse attention
/// or not (the environment is read once).
[[nodiscard]] const SparseAttentionConfig& SparseAttentionConfigFromEnvironment(
    bool requested);

/// A switch text: 1/on/true/yes or 0/off/false/no; nullopt otherwise.
[[nodiscard]] std::optional<bool> ParseSparseAttentionSwitch(
    std::string_view text);
/// The job's choice before the environment: the server switch (--h3-sparse)
/// and the request option (gufo.sparse_attention; unset = on). A server
/// switched off keeps every job dense.
[[nodiscard]] constexpr bool SparseAttentionRequested(
    bool server, std::optional<bool> request) noexcept {
  return server && request.value_or(true);
}

/// Dense warm-up evaluations: `warmup` when >= 1 (rounded down), else
/// ceil(warmup x evaluations); at most `evaluations`.
[[nodiscard]] int SparseWarmupEvaluations(const SparseAttentionConfig& config,
                                          int evaluations);
/// Whether block `block_index` of evaluation `step` runs sparse attention.
[[nodiscard]] bool SparseBlockActive(const SparseAttentionConfig& config,
                                     int step, int evaluations,
                                     std::size_t block_index,
                                     std::size_t rows);

/// The block structure of one sparse attention call. Positions are in the
/// permuted order (context rows unchanged, video rows in Hilbert order).
struct SparseGeometry {
  std::uint32_t rows{0};
  std::uint32_t heads{0};
  // First generated video row; video rows run to the end of the sequence.
  std::uint32_t video_begin{0};
  // First routed key position: video_begin rounded up to 32. Positions
  // before it are attended densely.
  std::uint32_t key_begin{0};
  // Complete 64-key video blocks from key_begin; positions after the last
  // one (fewer than 64) are attended densely.
  std::uint32_t blocks{0};
  // blocks rounded up to 32 (summary arrays, mask words).
  std::uint32_t padded_blocks{0};
  std::uint32_t words{0};
  // First query tile (of 128) that lies wholly in [key_begin, rows) and
  // the number of such tiles; all other tiles stay dense.
  std::uint32_t first_tile{0};
  std::uint32_t tiles{0};
  // Selected blocks per (head, tile): max(1, round(density x blocks)).
  std::uint32_t topk{0};

  [[nodiscard]] bool valid() const noexcept {
    return tiles != 0 && blocks != 0 && blocks <= kSparseMaxBlocks;
  }
  [[nodiscard]] std::uint32_t tail_begin() const noexcept {
    return key_begin + blocks * kSparseKeyBlock;
  }
};

[[nodiscard]] SparseGeometry MakeSparseGeometry(std::size_t rows,
                                                std::size_t heads,
                                                std::size_t video_begin,
                                                float density);

/// Byte offsets of the sparse scratch (256-byte aligned regions).
struct SparseScratchLayout {
  std::size_t query_means{0};     // float [heads][tiles][128]
  std::size_t key_means{0};       // float [heads][blocks][128]
  std::size_t anchor_partial{0};  // float [heads][32][128]
  std::size_t mask{0};            // uint32 [heads][tiles][words]
  std::size_t summary_key{0};     // bf16 [heads][padded_blocks][128]
  std::size_t summary_value{0};   // bf16 [heads][128][padded_blocks]
  std::size_t summary_bias{0};    // float [heads][padded_blocks], log2 units
  std::size_t bytes{0};
};

[[nodiscard]] SparseScratchLayout MakeSparseScratchLayout(
    const SparseGeometry& geometry);

/// Upper bound of the scratch bytes for any video_begin at `rows`.
[[nodiscard]] std::size_t SparseScratchBytesBound(std::size_t rows,
                                                  std::size_t heads);

/// Device bytes the denoiser adds when sparse attention is enabled: the
/// row order and its inverse (uint32 per row). The scratch lives in dead
/// DiT workspace regions.
[[nodiscard]] std::uint64_t SparseAttentionDeviceBytes(std::size_t rows);

/// Skilling's 3-D Hilbert index of (x0, x1, x2) on a 2^bits cube (port of
/// Spark-H3 `hilbert_distances_3d`).
[[nodiscard]] std::uint64_t HilbertDistance3D(std::uint32_t x0,
                                              std::uint32_t x1,
                                              std::uint32_t x2, int bits);
/// Raster token ids of a (frames, height, width) grid in Hilbert order
/// (stable sort by distance; axes t, h, w as Spark's `hilbert_order_3d`).
[[nodiscard]] std::vector<std::uint32_t> HilbertOrder3D(int frames, int height,
                                                        int width);
/// order[p] = source row of permuted position p: identity before
/// video_begin, the video grid in Hilbert order after it. Empty when the
/// grid does not match rows - video_begin.
[[nodiscard]] std::vector<std::uint32_t> SparseRowOrder(std::size_t rows,
                                                        std::size_t video_begin,
                                                        int frames, int height,
                                                        int width);
/// position[row] = p with order[p] = row.
[[nodiscard]] std::vector<std::uint32_t> InvertRowOrder(
    std::span<const std::uint32_t> order);

// ---------------------------------------------------------------------------
// Host versions of the kernels' arithmetic (tests and the GPU check). One
// head; query/key/value are [rows][128] BF16 bits in source row order;
// order may be empty (identity).

/// Route one head: mask words [tiles][words] (bit b of word w: block
/// 32w + b selected). Scores mean-Q . mean-K in FP32, NaN as -inf, ties to
/// the lower block index.
[[nodiscard]] std::vector<std::uint32_t> SparseRouteHead(
    const SparseGeometry& geometry, std::span<const std::uint32_t> order,
    std::span<const std::uint16_t> query, std::span<const std::uint16_t> key);

/// Selected blocks of one score row: the `topk` largest (NaN as -inf, ties
/// to the lower index) as mask words.
[[nodiscard]] std::vector<std::uint32_t> SparseTopKMask(
    std::span<const float> scores, std::uint32_t topk);

struct SparseSummaries {
  // BF16-rounded values as float: key [padded_blocks][128], value
  // [padded_blocks][128]; bias = log-mass in natural-log units.
  std::vector<float> key;
  std::vector<float> value;
  std::vector<float> bias;
  std::vector<float> anchor;  // BF16-rounded mean of the video queries
};

/// Spark-Reweight summaries as the kernel computes them (FP32).
[[nodiscard]] SparseSummaries SparseSummariesHead(
    const SparseGeometry& geometry, std::span<const std::uint32_t> order,
    std::span<const std::uint16_t> query, std::span<const std::uint16_t> key,
    std::span<const std::uint16_t> value);

/// FP64 reference of one output row at permuted position p: dense over all
/// keys when p is not in a sparse tile, else context + selected blocks +
/// tail exactly, plus one summary key per non-selected block.
void SparseAttentionReferenceRow(const SparseGeometry& geometry,
                                 std::span<const std::uint32_t> order,
                                 std::span<const std::uint16_t> query,
                                 std::span<const std::uint16_t> key,
                                 std::span<const std::uint16_t> value,
                                 std::span<const std::uint32_t> mask,
                                 const SparseSummaries* summaries,
                                 std::uint32_t position, double* output);

/// Host emulation of the kernel for one query tile: FP32 base-2 online
/// softmax over 32-key tiles in the kernel's order, BF16 probabilities in
/// the value product, BF16 output. output: [128][128] BF16 bits for the
/// tile's positions (rows past the end are left untouched).
void SparseAttentionEmulateTile(const SparseGeometry& geometry,
                                std::span<const std::uint32_t> order,
                                std::span<const std::uint16_t> query,
                                std::span<const std::uint16_t> key,
                                std::span<const std::uint16_t> value,
                                std::span<const std::uint32_t> mask,
                                const SparseSummaries* summaries,
                                std::uint32_t tile, std::uint16_t* output);

[[nodiscard]] float SparseBf16ToFloat(std::uint16_t value) noexcept;
[[nodiscard]] std::uint16_t SparseFloatToBf16(float value) noexcept;

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_SPARSE_PLAN_HPP_
