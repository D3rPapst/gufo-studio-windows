// Up-front memory estimate of a MiniMax H3 video job's DiT phase.
//
// Written with AI assistance (Claude Code).

#include "src/models/minimax_h3/video_memory.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

#include <gufo/ext/platform/os_info.hpp>
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/sparse_plan.hpp"

namespace gufo::minimax_h3 {
namespace {

constexpr std::uint64_t kBf16 = sizeof(std::uint16_t);
constexpr std::uint64_t kF32 = sizeof(float);
constexpr std::uint64_t kHidden = kDitHiddenSize;
// denoiser.hip: three modalities of six AdaLN slots per time row, and the
// timestep embedding width the AdaLN projections read.
constexpr std::uint64_t kModalities = 3;
constexpr std::uint64_t kTimeOutputWidth = 2688;
constexpr std::uint64_t kBlockModulationWidth =
    kModalities * kDitModulationSlots * kHidden;
constexpr std::uint64_t kFinalModulationSlots = 2;
// dit.hip: rows from which the native projection path runs.
constexpr std::size_t kNativeProjectionRows = 32'768;

constexpr std::uint64_t kMaximum = std::numeric_limits<std::uint64_t>::max();

std::uint64_t AlignUp(std::uint64_t value, std::uint64_t alignment) {
  return (value + alignment - 1U) / alignment * alignment;
}

bool ParseCount(const char* value, std::uint64_t* parsed) {
  if (value == nullptr || *value == '\0') {
    return false;
  }
  char* end = nullptr;
  errno = 0;
  const unsigned long long number = std::strtoull(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' || value[0] == '-') {
    return false;
  }
  *parsed = number;
  return true;
}

std::string Gib(std::uint64_t bytes) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.1f",
                static_cast<double>(bytes) / static_cast<double>(1ULL << 30U));
  return text;
}

constexpr const char* kBlockTensors[] = {
    "norm1.weight",          "norm2.weight",          "attn.qkv_proj.weight",
    "attn.q_norm.weight",    "attn.k_norm.weight",    "attn.out_proj.weight",
    "mlp.fc1.weight",        "mlp.fc2.weight"};
constexpr const char* kControlBlockTensors[] = {
    "norm1.weight",        "norm2.weight",        "attn.to_q.weight",
    "attn.to_k.weight",    "attn.to_v.weight",    "attn.norm_q.weight",
    "attn.norm_k.weight",  "attn.to_out.0.weight", "ff.net.0.proj.weight",
    "ff.net.2.weight"};

}  // namespace

std::size_t H3VideoMemoryShape::video_target_rows() const noexcept {
  return static_cast<std::size_t>(std::max(video_latent_frames, 0)) *
         static_cast<std::size_t>(std::max(latent_height, 0) / 2) *
         static_cast<std::size_t>(std::max(latent_width, 0) / 2);
}

std::size_t H3VideoMemoryShape::audio_target_rows() const noexcept {
  return kH3AudioTracks *
         static_cast<std::size_t>(std::max(audio_latent_frames, 0));
}

std::size_t H3VideoMemoryShape::rows() const noexcept {
  return text_rows + condition_rows + audio_condition_rows +
         audio_target_rows() + video_target_rows();
}

std::size_t H3VideoMemoryShape::video_elements() const noexcept {
  return kH3VideoLatentChannels *
         static_cast<std::size_t>(std::max(video_latent_frames, 0)) *
         static_cast<std::size_t>(std::max(latent_height, 0)) *
         static_cast<std::size_t>(std::max(latent_width, 0));
}

std::size_t H3VideoMemoryShape::audio_elements() const noexcept {
  return kH3AudioLatentChannels * kH3AudioTracks *
         static_cast<std::size_t>(std::max(audio_latent_frames, 0));
}

std::optional<H3VideoMemoryShape> H3VideoMemoryShapeAtFrames(
    const H3VideoMemoryShape& shape, int frames) {
  if (frames < 5 || frames > kH3MaximumFrames) {
    return std::nullopt;
  }
  const int aligned = AlignFrameCount(frames);
  if (aligned > kH3MaximumFrames) {
    return std::nullopt;
  }
  // ResolveGenerationGeometry's temporal shape.
  H3VideoMemoryShape result = shape;
  result.video_latent_frames = VideoLatentFrameCount(aligned);
  result.audio_latent_frames = static_cast<int>(
      std::llround(static_cast<double>(aligned) *
                   kH3AudioLatentFramesPerSecond / kH3FramesPerSecond));
  return result;
}

std::uint64_t H3DitWorkspaceBytes(std::size_t rows) noexcept {
  // MakeSharedWorkspaceLayout: each region starts on 256 bytes.
  const std::uint64_t r = rows;
  const std::uint64_t attention = r * kDitAttentionWidth;
  const std::uint64_t activated = r * kDitFeedForwardSize;
  const std::uint64_t regions[] = {
      r * sizeof(std::uint32_t),
      (rows >= kNativeProjectionRows
           ? attention + r * kHidden
           : std::max<std::uint64_t>(attention * 3U, activated * 2U)) *
          kBf16,
      activated * kBf16,
      attention * kBf16,
      attention * kBf16,
      r * kF32,
  };
  std::uint64_t total = 0;
  for (const std::uint64_t bytes : regions) {
    total = AlignUp(total, 256) + bytes;
  }
  // DitBlockWorkspace::Create: rotary cos / sin and the SiLU lookup.
  total += 2U * r * kDitRopeHalf * kBf16;
  if (rows >= kNativeProjectionRows) {
    total += (1ULL << 16U) * kF32;
  }
  return total;
}

std::uint64_t H3DitModulationBytes(std::size_t time_rows) noexcept {
  return static_cast<std::uint64_t>(time_rows) * kBlockModulationWidth * kBf16;
}

H3VideoMemoryEstimate EstimateH3VideoMemory(const H3VideoMemoryShape& shape,
                                            std::size_t resident_blocks,
                                            std::size_t stream_slots) {
  H3VideoMemoryEstimate estimate;
  const std::size_t blocks = std::clamp<std::size_t>(shape.blocks, 1, kDitBlocks);
  const std::size_t resident = std::min(resident_blocks, blocks);
  const std::size_t streamed = blocks - resident;
  const std::size_t slots =
      streamed == 0 ? 0 : std::clamp<std::size_t>(stream_slots, 1, streamed);
  estimate.resident_blocks = resident;
  estimate.stream_slots = slots;

  const std::size_t rows = shape.rows();
  const std::uint64_t r = rows;
  const bool native = rows >= kNativeProjectionRows;
  const std::uint64_t modulation = H3DitModulationBytes(shape.time_rows);
  const std::uint64_t per_block = shape.block_weight_bytes + modulation;
  estimate.block_bytes =
      (resident + slots) * per_block + slots * kH3DitStagingBytes;
  estimate.workspace_bytes = H3DitWorkspaceBytes(rows);

  // AllocateIo.
  const std::uint64_t video = shape.video_elements();
  const std::uint64_t audio = shape.audio_elements();
  // The F32 projection scratch holds one pass of kH3ProjectionChunkRows.
  const std::uint64_t projection_rows =
      std::min(std::max({shape.video_target_rows(), shape.audio_target_rows(),
                         shape.condition_rows, shape.audio_condition_rows}),
               kH3ProjectionChunkRows);
  std::uint64_t io = 2U * (video + audio) * kF32 +  // samples, velocities
                     projection_rows * kHidden * kF32 +  // F32 scratch
                     r * kHidden * kBf16 +              // hidden state
                     r * sizeof(std::uint32_t) +        // block row map
                     shape.condition_rows * kH3VideoPatchWidth * kF32 +
                     shape.audio_condition_rows * kH3AudioLatentChannels * kF32;
  if (shape.reuse_velocity) {
    io += (video + audio) * kF32;
  }
  if (shape.audio_keep) {
    io += audio * kF32;
  }
  if (shape.sparse_attention && rows >= kSparseMinRows) {
    io += SparseAttentionDeviceBytes(rows);
  }
  // LoadHeads: patch projections, final norm and heads, final modulation.
  io += (kHidden * kH3VideoPatchWidth + kHidden) * kF32 +
        (kHidden * kH3AudioLatentChannels + kHidden) * kF32 + kHidden * kBf16 +
        (kH3VideoPatchWidth * kHidden + kH3VideoPatchWidth) * kF32 +
        (kH3AudioLatentChannels * kHidden + kH3AudioLatentChannels) * kF32 +
        static_cast<std::uint64_t>(shape.time_rows) * kFinalModulationSlots *
            kHidden * kBf16;
  estimate.io_bytes = io;

  // LoadControl: input projection, before / after projections, the control
  // rows, three trunk-sized buffers and the control blocks.
  if (shape.control_blocks != 0) {
    const std::uint64_t square = kHidden * kHidden * kBf16 + kHidden * kBf16;
    estimate.control_bytes =
        (kHidden * shape.control_columns + kHidden) * kF32 +
        (1U + shape.control_blocks) * square +
        shape.video_target_rows() * shape.control_columns * kF32 +
        3U * r * kHidden * kBf16 +
        shape.control_blocks * (shape.control_block_bytes + modulation);
  }
  estimate.runtime_bytes = kH3DitRuntimeBytes;

  // While the resident blocks load: per loader its pinned staging and, on
  // the native path, one repacked projection; the AdaLN weight of the block
  // whose modulation is being computed; the first block's GEMM check buffer
  // below 32,768 rows.
  const std::size_t loaders =
      std::max<std::size_t>(1, std::min(kH3DitLoadWorkers, resident));
  estimate.load_transient_bytes =
      loaders * (kH3DitStagingBytes +
                 (native ? shape.largest_projection_bytes : 0U)) +
      kBlockModulationWidth * kTimeOutputWidth * kBf16 +
      kBlockModulationWidth * kBf16 +
      static_cast<std::uint64_t>(shape.time_rows) * kBlockModulationWidth *
          kBf16;
  if (!native) {
    estimate.load_transient_bytes += r * kDitFeedForwardSize * 2U * kBf16;
  }
  // A streamed block repacks its projections after every reload.
  estimate.stream_transient_bytes =
      slots != 0 && native ? shape.largest_projection_bytes : 0U;

  const std::uint64_t common = estimate.block_bytes + estimate.workspace_bytes +
                               estimate.control_bytes + estimate.runtime_bytes;
  estimate.load_peak_bytes = common + estimate.load_transient_bytes;
  estimate.denoise_peak_bytes =
      common + estimate.io_bytes + estimate.stream_transient_bytes;
  estimate.peak_bytes =
      std::max(estimate.load_peak_bytes, estimate.denoise_peak_bytes);
  return estimate;
}

std::optional<std::uint64_t> H3MemoryBudget::available() const noexcept {
  std::optional<std::uint64_t> result = device_free;
  if (commit_free.has_value()) {
    const std::uint64_t commit =
        *commit_free > reserve_bytes ? *commit_free - reserve_bytes : 0U;
    result = result.has_value() ? std::min(*result, commit) : commit;
  }
  return result;
}

H3MemoryBudget H3MemoryBudgetFromSettings(
    std::optional<std::uint64_t> device_free,
    std::optional<std::uint64_t> commit_free, const char* reserve_mib) {
  H3MemoryBudget budget;
  budget.device_free = device_free;
  budget.commit_free = commit_free;
  std::uint64_t value = 0;
  if (ParseCount(reserve_mib, &value) && value <= (kMaximum >> 20U)) {
    budget.reserve_bytes = value << 20U;
  }
  return budget;
}

H3MemoryBudget CurrentH3MemoryBudget() {
  std::optional<std::uint64_t> device;
  std::uint64_t free_bytes = 0;
  std::uint64_t total_bytes = 0;
  if (DeviceMemoryInfo(&free_bytes, &total_bytes) && total_bytes != 0) {
    device = free_bytes;
  }
  std::optional<std::uint64_t> commit;
  if (const auto memory = platform::QueryHostMemory()) {
    commit = memory->commit_available_bytes;
  }
  return H3MemoryBudgetFromSettings(
      device, commit, std::getenv("GUFO_H3_MEMORY_RESERVE_MIB"));
}

std::optional<std::size_t> H3ResidentBlocksFromSetting(const char* value) {
  std::uint64_t count = 0;
  if (value == nullptr || std::string_view(value) == "auto" ||
      !ParseCount(value, &count)) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(
      std::min<std::uint64_t>(count, kDitBlocks));
}

std::size_t H3StreamSlotsFromSetting(const char* value) {
  std::uint64_t count = 0;
  if (!ParseCount(value, &count) || count < 1 || count > 2) {
    return kH3DefaultStreamSlots;
  }
  return static_cast<std::size_t>(count);
}

H3ResidencyChoice ChooseH3Residency(const H3VideoMemoryShape& shape,
                                    std::optional<std::uint64_t> available,
                                    std::optional<std::size_t> forced_resident,
                                    bool allow_streaming,
                                    std::size_t stream_slots) {
  const std::size_t blocks = std::clamp<std::size_t>(shape.blocks, 1, kDitBlocks);
  const auto choose = [&](std::size_t resident) {
    H3ResidencyChoice choice;
    choice.estimate = EstimateH3VideoMemory(shape, resident, stream_slots);
    choice.resident_blocks = choice.estimate.resident_blocks;
    choice.stream_slots = choice.estimate.stream_slots;
    choice.fits = !available.has_value() ||
                  choice.estimate.peak_bytes <= *available;
    return choice;
  };
  if (forced_resident.has_value()) {
    return choose(std::min(*forced_resident, blocks));
  }
  H3ResidencyChoice choice = choose(blocks);
  if (choice.fits || !allow_streaming) {
    return choice;
  }
  // The estimate grows with the resident count: the first fit from the top
  // is the largest.
  for (std::size_t resident = blocks; resident-- > 0;) {
    choice = choose(resident);
    if (choice.fits) {
      return choice;
    }
  }
  return choice;
}

int H3MaximumFittingFrames(const H3VideoMemoryShape& shape, int up_to_frames,
                           std::uint64_t available,
                           std::optional<std::size_t> forced_resident,
                           bool allow_streaming, std::size_t stream_slots) {
  const int limit = std::min(up_to_frames, kH3MaximumFrames);
  // Aligned counts 17k + 5 from the top.
  for (int frames = limit < 5 ? -1 : 5 + (limit - 5) / 17 * 17; frames >= 5;
       frames -= 17) {
    const auto candidate = H3VideoMemoryShapeAtFrames(shape, frames);
    if (candidate.has_value() &&
        ChooseH3Residency(*candidate, available, forced_resident,
                          allow_streaming, stream_slots)
            .fits) {
      return frames;
    }
  }
  return 0;
}

std::string H3InsufficientMemoryMessage(const H3ResidencyChoice& choice,
                                        const H3MemoryBudget& budget,
                                        int width, int height, int frames,
                                        int maximum_frames) {

  std::string message = kH3InsufficientMemoryPrefix;
  message += "MiniMax H3 needs about " + Gib(choice.estimate.peak_bytes) +
             " GiB for " + std::to_string(width) + "x" +
             std::to_string(height) + " at " + std::to_string(frames) +
             " frames (DiT phase, " +
             std::to_string(choice.estimate.resident_blocks) +
             " blocks resident" +
             (choice.estimate.stream_slots != 0
                  ? ", the others streamed through " +
                        std::to_string(choice.estimate.stream_slots) +
                        " slot(s)"
                  : std::string()) +
             "), but only " + Gib(budget.available().value_or(0)) +
             " GiB is free (";
  bool first = true;
  if (budget.device_free.has_value()) {
    message += "device " + Gib(*budget.device_free) + " GiB";
    first = false;
  }
  if (budget.commit_free.has_value()) {
    message += std::string(first ? "" : ", ") + "system commit " +
               Gib(*budget.commit_free) + " GiB less a " +
               Gib(budget.reserve_bytes) + " GiB reserve";
  }
  message += "); ";
  message += maximum_frames > 0
                 ? "at most " + std::to_string(maximum_frames) +
                       " frames fit at " + std::to_string(width) + "x" +
                       std::to_string(height)
                 : "no frame count fits at " + std::to_string(width) + "x" +
                       std::to_string(height);
  return message;
}

std::uint64_t H3DitBlockWeightBytes(const ModelInventory& inventory,
                                    std::size_t block) {
  const std::string prefix = "blocks." + std::to_string(block) + ".";
  std::uint64_t bytes = 0;
  for (const char* name : kBlockTensors) {
    const TensorDescriptor* descriptor = inventory.FindTensor(prefix + name);
    if (descriptor == nullptr) {
      return kH3DitBlockWeightBytes;
    }
    bytes += descriptor->payload_bytes;
  }
  return bytes;
}

std::uint64_t H3DitLargestProjectionBytes(const ModelInventory& inventory,
                                          std::size_t block) {
  const std::string prefix = "blocks." + std::to_string(block) + ".";
  std::uint64_t bytes = 0;
  for (const char* name : {"attn.qkv_proj.weight", "attn.out_proj.weight",
                           "mlp.fc1.weight", "mlp.fc2.weight"}) {
    const TensorDescriptor* descriptor = inventory.FindTensor(prefix + name);
    if (descriptor == nullptr) {
      return kH3DitLargestProjectionBytes;
    }
    bytes = std::max(bytes, descriptor->payload_bytes);
  }
  return bytes;
}

std::uint64_t H3ControlBlockWeightBytes(const ModelInventory& patch) {
  std::uint64_t bytes = 0;
  for (const char* name : kControlBlockTensors) {
    if (const TensorDescriptor* descriptor =
            patch.FindTensor(std::string("control_blocks.0.") + name)) {
      bytes += descriptor->payload_bytes;
    }
  }
  return bytes;
}

}  // namespace gufo::minimax_h3
