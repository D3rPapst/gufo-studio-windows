// MiniMax H3 video DiT memory estimate on the host (video_memory.hpp): the
// packed rows against BuildReferenceLayout, the workspace arithmetic, the
// residency choice under a budget, the largest fitting frame count, the
// budget and setting parsers and the refusal message.
//
// Written with AI assistance (Claude Code).

#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/sparse_plan.hpp"
#include "src/models/minimax_h3/video_memory.hpp"

namespace {

namespace h3 = gufo::minimax_h3;

int failures = 0;

#define CHECK(condition)                                          \
  do {                                                            \
    if (!(condition)) {                                           \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                            \
      ++failures;                                                 \
    }                                                             \
  } while (false)

constexpr std::uint64_t kGiB = 1ULL << 30U;

// The film job: 1344 x 768, a first-frame guide, 8 steps, ~1,250 text rows.
h3::H3VideoMemoryShape FilmShape(int frames) {
  const auto geometry = h3::ResolveGenerationGeometry(1344, 768, frames);
  h3::H3VideoMemoryShape shape;
  shape.text_rows = 1250;
  shape.condition_rows = 1008;
  shape.latent_height = geometry->latent_height;
  shape.latent_width = geometry->latent_width;
  shape.video_latent_frames = geometry->temporal.video_latent_frames;
  shape.audio_latent_frames = geometry->temporal.audio_latent_frames;
  shape.time_rows = 18;
  return shape;
}

void TestRows() {
  for (const int frames : {124, 192, 345}) {
    const auto geometry = h3::ResolveGenerationGeometry(1344, 768, frames);
    CHECK(geometry.has_value());
    const std::vector<h3::ImageGuidePlacement> guides = {{.frame = 0}};
    const auto layout =
        h3::BuildReferenceLayout(1250, *geometry, guides, {}, {});
    CHECK(layout.has_value());
    const h3::H3VideoMemoryShape shape = FilmShape(frames);
    CHECK(shape.rows() == layout->rows());
    CHECK(shape.video_target_rows() == layout->video_target_rows);
    CHECK(shape.audio_target_rows() == layout->audio_target_rows);
  }
  CHECK(FilmShape(192).video_target_rows() == 57'456);
  CHECK(FilmShape(192).audio_target_rows() == 640);
  CHECK(FilmShape(192).rows() == 60'354);
  CHECK(FilmShape(124).rows() == 39'968);
  // The same job at other lengths: aligned up to 17k + 5.
  const auto shorter = h3::H3VideoMemoryShapeAtFrames(FilmShape(192), 124);
  CHECK(shorter.has_value() && shorter->rows() == 39'968);
  const auto aligned = h3::H3VideoMemoryShapeAtFrames(FilmShape(192), 120);
  CHECK(aligned.has_value() && aligned->video_latent_frames == 37);
  CHECK(!h3::H3VideoMemoryShapeAtFrames(FilmShape(192), 4).has_value());
  CHECK(!h3::H3VideoMemoryShapeAtFrames(FilmShape(192), 346).has_value());
}

void TestWorkspace() {
  // Native path: 25,088 + 28,672 + 2 x 14,336 + 4 + 4 bytes per row, the
  // rotary tables (192 per row), alignment and the 256 KiB SiLU lookup.
  const std::size_t rows = 60'354;
  const std::uint64_t base = 82'632ULL * rows + 262'144ULL;
  CHECK(h3::H3DitWorkspaceBytes(rows) >= base);
  CHECK(h3::H3DitWorkspaceBytes(rows) <= base + 6U * 256U);
  // Below 32,768 rows QKV/FC1 holds max(3 x 7168, 2 x 14336) BF16 columns.
  const std::size_t small = 10'000;
  const std::uint64_t small_base = (4ULL + 57'344ULL + 28'672ULL +
                                    2ULL * 14'336ULL + 4ULL + 192ULL) *
                                   small;
  CHECK(h3::H3DitWorkspaceBytes(small) >= small_base);
  CHECK(h3::H3DitWorkspaceBytes(small) <= small_base + 6U * 256U);
  CHECK(h3::H3DitModulationBytes(18) == 18ULL * 3U * 6U * 5376U * 2U);
}

void TestEstimate() {
  const h3::H3VideoMemoryShape shape = FilmShape(192);
  const h3::H3VideoMemoryEstimate all = h3::EstimateH3VideoMemory(shape, 50);
  CHECK(all.resident_blocks == 50 && all.stream_slots == 0);
  CHECK(all.stream_transient_bytes == 0);
  // 50 blocks of 770.7 MB weights plus their modulations.
  CHECK(all.block_bytes ==
        50ULL * (h3::kH3DitBlockWeightBytes + h3::H3DitModulationBytes(18)));
  // Between 43 and 47 GiB in all at 192 frames.
  CHECK(all.peak_bytes > 43ULL * kGiB && all.peak_bytes < 47ULL * kGiB);
  CHECK(all.peak_bytes >= all.load_peak_bytes);
  CHECK(all.peak_bytes >= all.denoise_peak_bytes);
  // I/O: the BF16 hidden state (619 MiB) and an F32 projection scratch of
  // 8,192 rows (168 MiB) instead of all 57,456 video rows (1,178 MiB).
  CHECK(all.io_bytes > 787ULL << 20U && all.io_bytes < 900ULL << 20U);
  const h3::H3VideoMemoryEstimate shorter =
      h3::EstimateH3VideoMemory(FilmShape(124), 50);
  CHECK(shorter.peak_bytes < all.peak_bytes);
  // Streaming: resident + two slots, plus the slots' staging and a repack.
  const h3::H3VideoMemoryEstimate streamed =
      h3::EstimateH3VideoMemory(shape, 40, 2);
  CHECK(streamed.resident_blocks == 40 && streamed.stream_slots == 2);
  CHECK(streamed.block_bytes ==
        42ULL * (h3::kH3DitBlockWeightBytes + h3::H3DitModulationBytes(18)) +
            2ULL * h3::kH3DitStagingBytes);
  CHECK(streamed.stream_transient_bytes == h3::kH3DitLargestProjectionBytes);
  // Eight blocks fewer on the device (about 5.7 GiB).
  CHECK(streamed.peak_bytes + 5ULL * kGiB < all.peak_bytes);
  // One streamed block takes one slot.
  CHECK(h3::EstimateH3VideoMemory(shape, 49, 2).stream_slots == 1);
  // With two slots, larger resident counts never cost less (49 resident
  // need only one slot).
  std::uint64_t previous = 0;
  for (std::size_t resident = 0; resident < 49; ++resident) {
    const std::uint64_t bytes =
        h3::EstimateH3VideoMemory(shape, resident).peak_bytes;
    CHECK(bytes >= previous);
    previous = bytes;
  }
  // Fun-ControlNet blocks add to every configuration.
  h3::H3VideoMemoryShape control = shape;
  control.control_blocks = 10;
  control.control_block_bytes = 770'000'000ULL;
  control.control_columns = 132;
  CHECK(h3::EstimateH3VideoMemory(control, 50).peak_bytes >
        all.peak_bytes + 7ULL * kGiB);
  // Block-sparse attention (on by default since 2.2.27) adds its row order
  // to long jobs only; the estimate follows the job's choice.
  h3::H3VideoMemoryShape sparse = shape;
  sparse.sparse_attention = true;
  CHECK(shape.rows() >= h3::kSparseMinRows);
  // The row order lives in the I/O buffers (8 bytes per row).
  const h3::H3VideoMemoryEstimate with_sparse =
      h3::EstimateH3VideoMemory(sparse, 50);
  CHECK(with_sparse.io_bytes ==
        all.io_bytes + h3::SparseAttentionDeviceBytes(shape.rows()));
  CHECK(with_sparse.peak_bytes >= all.peak_bytes);
  h3::H3VideoMemoryShape small;
  const auto small_geometry = h3::ResolveGenerationGeometry(256, 256, 25);
  small.text_rows = 200;
  small.latent_height = small_geometry->latent_height;
  small.latent_width = small_geometry->latent_width;
  small.video_latent_frames = small_geometry->temporal.video_latent_frames;
  small.audio_latent_frames = small_geometry->temporal.audio_latent_frames;
  small.time_rows = 18;
  CHECK(small.rows() < h3::kSparseMinRows);
  h3::H3VideoMemoryShape small_sparse = small;
  small_sparse.sparse_attention = true;
  CHECK(h3::EstimateH3VideoMemory(small_sparse, 50).io_bytes ==
        h3::EstimateH3VideoMemory(small, 50).io_bytes);
}

void TestResidency() {
  const h3::H3VideoMemoryShape shape = FilmShape(192);
  const std::uint64_t all = h3::EstimateH3VideoMemory(shape, 50).peak_bytes;
  // Unknown budget: everything resident, as before.
  auto choice = h3::ChooseH3Residency(shape, std::nullopt, std::nullopt, true);
  CHECK(choice.fits && choice.resident_blocks == 50 &&
        choice.stream_slots == 0);
  // Enough memory: all resident.
  choice = h3::ChooseH3Residency(shape, all, std::nullopt, true);
  CHECK(choice.fits && choice.resident_blocks == 50);
  // A little short: the largest resident count that fits.
  const std::uint64_t budget = all - 3ULL * kGiB;
  choice = h3::ChooseH3Residency(shape, budget, std::nullopt, true);
  CHECK(choice.fits && choice.resident_blocks < 50);
  CHECK(choice.stream_slots == 2);
  CHECK(choice.estimate.peak_bytes <= budget);
  CHECK(h3::EstimateH3VideoMemory(shape, choice.resident_blocks + 1)
            .peak_bytes > budget);
  // Without streaming the same budget refuses.
  choice = h3::ChooseH3Residency(shape, budget, std::nullopt, false);
  CHECK(!choice.fits && choice.resident_blocks == 50);
  // Not even everything streamed fits.
  choice = h3::ChooseH3Residency(shape, 4ULL * kGiB, std::nullopt, true);
  CHECK(!choice.fits && choice.resident_blocks == 0);
  // A forced count is kept and only checked.
  choice = h3::ChooseH3Residency(shape, all, std::size_t{30}, true);
  CHECK(choice.fits && choice.resident_blocks == 30 &&
        choice.stream_slots == 2);
  choice = h3::ChooseH3Residency(shape, 4ULL * kGiB, std::size_t{30}, true);
  CHECK(!choice.fits && choice.resident_blocks == 30);
  choice = h3::ChooseH3Residency(shape, std::nullopt, std::size_t{99}, true);
  CHECK(choice.resident_blocks == 50 && choice.stream_slots == 0);
  // Gate-ranked presets run fewer blocks.
  h3::H3VideoMemoryShape fast = shape;
  fast.blocks = 40;
  choice = h3::ChooseH3Residency(fast, std::nullopt, std::nullopt, true);
  CHECK(choice.resident_blocks == 40);
}

void TestMaximumFrames() {
  const h3::H3VideoMemoryShape shape = FilmShape(192);
  const std::uint64_t at_124 =
      h3::EstimateH3VideoMemory(FilmShape(124), 50).peak_bytes;
  // All resident, budget of the 124-frame job: 124 is the largest.
  CHECK(h3::H3MaximumFittingFrames(shape, 192, at_124, std::nullopt, false) ==
        124);
  CHECK(h3::H3MaximumFittingFrames(shape, 192, at_124 - 1, std::nullopt,
                                   false) == 107);
  // Never above the requested length.
  CHECK(h3::H3MaximumFittingFrames(shape, 100, 1000ULL * kGiB, std::nullopt,
                                   false) == 90);
  CHECK(h3::H3MaximumFittingFrames(shape, 345, 1000ULL * kGiB, std::nullopt,
                                   false) == 345);
  // Streaming lets longer jobs fit the same budget.
  CHECK(h3::H3MaximumFittingFrames(shape, 345, at_124, std::nullopt, true) >
        124);
  // Nothing fits.
  CHECK(h3::H3MaximumFittingFrames(shape, 192, kGiB, std::nullopt, true) ==
        0);
}

void TestBudgetAndSettings() {
  auto budget = h3::H3MemoryBudgetFromSettings(std::nullopt, std::nullopt,
                                               nullptr);
  CHECK(!budget.available().has_value());
  CHECK(budget.reserve_bytes == h3::kH3DefaultMemoryReserveBytes);
  budget = h3::H3MemoryBudgetFromSettings(40ULL * kGiB, std::nullopt, "1024");
  CHECK(budget.available() == 40ULL * kGiB);
  budget = h3::H3MemoryBudgetFromSettings(40ULL * kGiB, 30ULL * kGiB, nullptr);
  CHECK(budget.available() == 14ULL * kGiB);
  budget = h3::H3MemoryBudgetFromSettings(20ULL * kGiB, 30ULL * kGiB, "2048");
  CHECK(budget.reserve_bytes == 2ULL * kGiB);
  CHECK(budget.available() == 20ULL * kGiB);
  budget = h3::H3MemoryBudgetFromSettings(std::nullopt, 3ULL * kGiB, "x");
  CHECK(budget.reserve_bytes == h3::kH3DefaultMemoryReserveBytes);
  CHECK(budget.available() == 0U);
  budget = h3::H3MemoryBudgetFromSettings(std::nullopt, 8ULL * kGiB, "0");
  CHECK(budget.available() == 8ULL * kGiB);

  CHECK(!h3::H3ResidentBlocksFromSetting(nullptr).has_value());
  CHECK(!h3::H3ResidentBlocksFromSetting("").has_value());
  CHECK(!h3::H3ResidentBlocksFromSetting("auto").has_value());
  CHECK(!h3::H3ResidentBlocksFromSetting("-3").has_value());
  CHECK(h3::H3ResidentBlocksFromSetting("0") == std::size_t{0});
  CHECK(h3::H3ResidentBlocksFromSetting("40") == std::size_t{40});
  CHECK(h3::H3ResidentBlocksFromSetting("99") == std::size_t{50});
  CHECK(h3::H3StreamSlotsFromSetting(nullptr) == 2U);
  CHECK(h3::H3StreamSlotsFromSetting("1") == 1U);
  CHECK(h3::H3StreamSlotsFromSetting("2") == 2U);
  CHECK(h3::H3StreamSlotsFromSetting("3") == 2U);
  CHECK(h3::H3StreamSlotsFromSetting("0") == 2U);
}

void TestMessage() {
  const h3::H3VideoMemoryShape shape = FilmShape(192);
  const auto budget = h3::H3MemoryBudgetFromSettings(
      45ULL * kGiB, 44ULL * kGiB, nullptr);
  const auto choice =
      h3::ChooseH3Residency(shape, budget.available(), std::nullopt, false);
  CHECK(!choice.fits);
  const std::string message =
      h3::H3InsufficientMemoryMessage(choice, budget, 1344, 768, 192, 124);
  CHECK(message.starts_with(h3::kH3InsufficientMemoryPrefix));
  CHECK(message.find("192 frames") != std::string::npos);
  CHECK(message.find("only 28.0 GiB is free") != std::string::npos);
  CHECK(message.find("system commit 44.0 GiB less a 16.0 GiB reserve") !=
        std::string::npos);
  CHECK(message.find("at most 124 frames fit at 1344x768") !=
        std::string::npos);
  const std::string none =
      h3::H3InsufficientMemoryMessage(choice, budget, 1344, 768, 192, 0);
  CHECK(none.find("no frame count fits") != std::string::npos);
}

}  // namespace

int main() {
  TestRows();
  TestWorkspace();
  TestEstimate();
  TestResidency();
  TestMaximumFrames();
  TestBudgetAndSettings();
  TestMessage();
  // The film job's figures, for the record.
  for (const int frames : {124, 192}) {
    const h3::H3VideoMemoryShape shape = FilmShape(frames);
    const auto all = h3::EstimateH3VideoMemory(shape, 50);
    const auto half = h3::EstimateH3VideoMemory(shape, 40);
    std::cout << frames << " frames, " << shape.rows()
              << " rows: all resident " << all.peak_bytes / (1ULL << 20U)
              << " MiB (load " << all.load_peak_bytes / (1ULL << 20U)
              << ", denoise " << all.denoise_peak_bytes / (1ULL << 20U)
              << "), 40 resident " << half.peak_bytes / (1ULL << 20U)
              << " MiB\n";
  }
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "minimax_h3_memory_test passed\n";
  return 0;
}
