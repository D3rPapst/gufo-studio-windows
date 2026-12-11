// Up-front memory estimate of a MiniMax H3 video job's DiT phase, and the
// choice of how many base DiT blocks stay resident on the device. Pure
// arithmetic on the host: it mirrors dit.hip (MakeSharedWorkspaceLayout,
// DitBlockSession::Create, PackNativeProjections) and denoiser.hip
// (BuildBlocks, LoadHeads, AllocateIo, LoadControl), so generation.cpp can
// refuse a job, or stream blocks, before anything is allocated.
//
// Written with AI assistance (Claude Code).

#ifndef GUFO_MODELS_MINIMAX_H3_VIDEO_MEMORY_HPP_
#define GUFO_MODELS_MINIMAX_H3_VIDEO_MEMORY_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::minimax_h3 {

/// Device bytes of one base DiT block's weights as DitBlockSession loads
/// them (norms, fused QKV, output projection, fc1, fc2; BF16). Used when
/// the inventory cannot be asked.
inline constexpr std::uint64_t kH3DitBlockWeightBytes = 770'725'376;
/// The largest projection of a block (fc1, [2 x 14336] x 5376 BF16): the
/// extra device copy PackNativeProjections holds while it repacks.
inline constexpr std::uint64_t kH3DitLargestProjectionBytes = 308'281'344;
/// Pinned staging of one DitBlockSession loader (32 MiB + two sectors).
inline constexpr std::uint64_t kH3DitStagingBytes = (32ULL << 20U) + 8192U;
/// Parallel block loaders of BuildBlocks (GUFO_H3_LOAD_WORKERS default).
inline constexpr std::size_t kH3DitLoadWorkers = 4;
/// HIP runtime, rocBLAS / hipBLASLt handles and workspaces, the heads and
/// small buffers: what the DiT phase holds besides weights, modulations and
/// row buffers (about 0.9 GiB measured for H3-Image on gfx1151, rounded up).
// Calibrated 2026-12-10 on gfx1151 (1344x768, 124 frames, 30 of 50 blocks
// resident): the commit charge grew 0.6 GiB more than the estimate with
// 1 GiB here; 2 GiB keeps the estimate on the safe side.
inline constexpr std::uint64_t kH3DitRuntimeBytes = 2ULL << 30U;
/// Default room kept free in the Windows commit charge besides the
/// estimate (GUFO_H3_MEMORY_RESERVE_MIB overrides).
// 16 GiB (2026-12-10 on the 64 GB Strix Halo): with 4 GiB an all-resident
// 124-frame job loaded until 3.4 GB of commit was left; with 8 GiB a
// 192-frame job (42 of 50 blocks resident) went down to 6.2 GB free and the
// machine stopped answering. 30 resident blocks kept 17 GB free at the same
// speed: block streaming costs almost no time, room for Windows does.
inline constexpr std::uint64_t kH3DefaultMemoryReserveBytes = 16384ULL << 20U;
/// Block slots streamed blocks take turns in (GUFO_H3_DIT_SLOTS: 1 or 2).
/// Two let the next block load while the previous one runs.
inline constexpr std::size_t kH3DefaultStreamSlots = 2;

/// The sizes the DiT phase of one video job depends on.
struct H3VideoMemoryShape {
  std::size_t text_rows{0};
  // Image guide and reference picture rows (video condition segment).
  std::size_t condition_rows{0};
  // Audio guide and reference sound rows (audio condition segment).
  std::size_t audio_condition_rows{0};
  int latent_height{0};
  int latent_width{0};
  int video_latent_frames{0};
  int audio_latent_frames{0};
  // AdaLN time rows (TimeRowSchedule::time_rows; at most 2 per step plus
  // the condition rows).
  std::size_t time_rows{0};
  // Blocks the denoiser runs (active_blocks).
  std::size_t blocks{kDitBlocks};
  // Step reuse keeps the previous velocities (reuse_interval > 1).
  bool reuse_velocity{false};
  // An audio noise mask keeps its source rows on the device.
  bool audio_keep{false};
  std::uint64_t block_weight_bytes{kH3DitBlockWeightBytes};
  std::uint64_t largest_projection_bytes{kH3DitLargestProjectionBytes};
  // Fun-ControlNet patch: its blocks (all resident), their weight bytes
  // each, and the control row width.
  std::size_t control_blocks{0};
  std::uint64_t control_block_bytes{0};
  std::size_t control_columns{0};
  // Block-sparse attention wanted for the job (gufo.sparse_attention,
  // --h3-sparse, GUFO_H3_SPARSE; counted from kSparseMinRows rows on): the
  // row order and its inverse on the device; routing and summaries use dead
  // workspace regions.
  bool sparse_attention{false};

  [[nodiscard]] std::size_t video_target_rows() const noexcept;
  [[nodiscard]] std::size_t audio_target_rows() const noexcept;
  [[nodiscard]] std::size_t rows() const noexcept;
  [[nodiscard]] std::size_t video_elements() const noexcept;
  [[nodiscard]] std::size_t audio_elements() const noexcept;
};

/// The same job at `frames` pixel frames (aligned to 17k + 5); the other
/// rows stay. nullopt when the frame count is outside 5..345.
[[nodiscard]] std::optional<H3VideoMemoryShape> H3VideoMemoryShapeAtFrames(
    const H3VideoMemoryShape& shape, int frames);

/// Bytes of the DiT blocks' shared workspace at `rows` (the regions of
/// MakeSharedWorkspaceLayout with their 256-byte alignment, the rotary
/// tables and, from 32,768 rows, the SiLU lookup).
[[nodiscard]] std::uint64_t H3DitWorkspaceBytes(std::size_t rows) noexcept;

/// AdaLN modulation bytes of one block (time_rows x 3 modalities x 6 slots
/// x hidden, BF16).
[[nodiscard]] std::uint64_t H3DitModulationBytes(
    std::size_t time_rows) noexcept;

struct H3VideoMemoryEstimate {
  std::size_t resident_blocks{0};
  std::size_t stream_slots{0};
  // Resident blocks and block slots with their modulations (and the slots'
  // pinned staging).
  std::uint64_t block_bytes{0};
  std::uint64_t workspace_bytes{0};
  // AllocateIo and the heads.
  std::uint64_t io_bytes{0};
  std::uint64_t control_bytes{0};
  std::uint64_t runtime_bytes{0};
  // Short-lived extras while the blocks load (loader staging and repack
  // copies, the AdaLN weight, the first block's GEMM check buffer) and while
  // a streamed block reloads (one repack copy).
  std::uint64_t load_transient_bytes{0};
  std::uint64_t stream_transient_bytes{0};
  std::uint64_t load_peak_bytes{0};
  std::uint64_t denoise_peak_bytes{0};
  // max(load_peak_bytes, denoise_peak_bytes).
  std::uint64_t peak_bytes{0};
};

/// The DiT phase with `resident_blocks` of shape.blocks resident and the
/// others streamed through `stream_slots` slots (ignored when all are
/// resident; at most the streamed count).
[[nodiscard]] H3VideoMemoryEstimate EstimateH3VideoMemory(
    const H3VideoMemoryShape& shape, std::size_t resident_blocks,
    std::size_t stream_slots = kH3DefaultStreamSlots);

/// Memory the job may use: the device's free bytes and, on Windows, the free
/// commit charge (every device allocation of the APU is charged to it) less
/// a reserve.
struct H3MemoryBudget {
  std::optional<std::uint64_t> device_free;
  std::optional<std::uint64_t> commit_free;
  std::uint64_t reserve_bytes{kH3DefaultMemoryReserveBytes};

  /// min(device_free, commit_free - reserve); nullopt when neither is known.
  [[nodiscard]] std::optional<std::uint64_t> available() const noexcept;
};

/// Budget from measured values and GUFO_H3_MEMORY_RESERVE_MIB's text
/// (null or invalid: the default reserve).
[[nodiscard]] H3MemoryBudget H3MemoryBudgetFromSettings(
    std::optional<std::uint64_t> device_free,
    std::optional<std::uint64_t> commit_free, const char* reserve_mib);
/// Budget of this process now (DeviceMemoryInfo, QueryHostMemory, env).
[[nodiscard]] H3MemoryBudget CurrentH3MemoryBudget();

/// GUFO_H3_DIT_RESIDENT: a block count (clamped to 0..50) forces that many
/// resident blocks; null, empty or "auto" leaves the choice to the budget.
[[nodiscard]] std::optional<std::size_t> H3ResidentBlocksFromSetting(
    const char* value);
/// GUFO_H3_DIT_SLOTS: 1 or 2 (default 2).
[[nodiscard]] std::size_t H3StreamSlotsFromSetting(const char* value);

struct H3ResidencyChoice {
  bool fits{false};
  std::size_t resident_blocks{0};
  std::size_t stream_slots{0};
  H3VideoMemoryEstimate estimate;
};

/// How many blocks stay resident. Unknown `available`: all of them (or the
/// forced count), reported as fitting. Otherwise all when they fit, else
/// (unless `allow_streaming` is false) the largest resident count whose
/// estimate fits with the others streamed. A forced count is kept and only
/// checked. `fits` false: not even that fits; the estimate is then the
/// cheapest one tried.
[[nodiscard]] H3ResidencyChoice ChooseH3Residency(
    const H3VideoMemoryShape& shape, std::optional<std::uint64_t> available,
    std::optional<std::size_t> forced_resident, bool allow_streaming,
    std::size_t stream_slots = kH3DefaultStreamSlots);

/// Largest aligned frame count (17k + 5) not above `up_to_frames` whose job
/// fits `available` under the same residency rules; 0 when none does.
[[nodiscard]] int H3MaximumFittingFrames(
    const H3VideoMemoryShape& shape, int up_to_frames,
    std::uint64_t available, std::optional<std::size_t> forced_resident,
    bool allow_streaming, std::size_t stream_slots = kH3DefaultStreamSlots);

/// Prefix of the error a job fails with when it does not fit; the video job
/// service maps it to the error code "insufficient_memory".
inline constexpr const char* kH3InsufficientMemoryPrefix =
    "insufficient_memory: ";

/// "insufficient_memory: MiniMax H3 needs about X GiB ... only Y GiB free
/// ... at most F frames fit at WxH".
[[nodiscard]] std::string H3InsufficientMemoryMessage(
    const H3ResidencyChoice& choice, const H3MemoryBudget& budget, int width,
    int height, int frames, int maximum_frames);

/// Weight bytes of base block `block` (the tensors DitBlockSession loads)
/// and of its largest projection; the defaults when a tensor is missing.
[[nodiscard]] std::uint64_t H3DitBlockWeightBytes(
    const ModelInventory& inventory, std::size_t block = 0);
[[nodiscard]] std::uint64_t H3DitLargestProjectionBytes(
    const ModelInventory& inventory, std::size_t block = 0);
/// Weight bytes of one Fun-ControlNet control block (0 without one).
[[nodiscard]] std::uint64_t H3ControlBlockWeightBytes(
    const ModelInventory& patch);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_VIDEO_MEMORY_HPP_
