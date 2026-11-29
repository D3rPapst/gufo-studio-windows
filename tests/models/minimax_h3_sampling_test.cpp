#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/sha256.hpp"

namespace {

using gufo::minimax_h3::BuildEulerPlan;
using gufo::minimax_h3::BuildInitialNoise;
using gufo::minimax_h3::BuildModulationRowMap;
using gufo::minimax_h3::BuildReuseSelection;
using gufo::minimax_h3::BuildServingSchedule;
using gufo::minimax_h3::BuildTextOnlyLayout;
using gufo::minimax_h3::BuildTimeRowSchedule;
using gufo::minimax_h3::GenerationGeometry;
using gufo::minimax_h3::ModulationRowMapSha256;
using gufo::minimax_h3::PackedLayoutSha256;
using gufo::minimax_h3::ResolveGenerationGeometry;
using gufo::minimax_h3::Sha256;
using gufo::minimax_h3::SigmaSchedule;

int failures = 0;

#define CHECK(condition)                                          \
  do {                                                            \
    if (!(condition)) {                                           \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                            \
      ++failures;                                                 \
    }                                                             \
  } while (false)

std::string ScheduleSha256(const SigmaSchedule& schedule) {
  std::vector<unsigned char> bytes;
  bytes.reserve((schedule.video.size() + schedule.audio.size()) * 4);
  const auto append = [&bytes](std::span<const float> values) {
    for (const float value : values) {
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
      for (unsigned int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<unsigned char>((bits >> shift) & 0xFFU));
      }
    }
  };
  append(schedule.video);
  append(schedule.audio);
  return Sha256(bytes);
}

std::string NoiseSha256(const std::vector<float>& video,
                        const std::vector<float>& audio) {
  std::vector<unsigned char> bytes;
  bytes.reserve((video.size() + audio.size()) * 4);
  const auto append = [&bytes](const std::vector<float>& values) {
    for (const float value : values) {
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
      for (unsigned int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<unsigned char>((bits >> shift) & 0xFFU));
      }
    }
  };
  append(video);
  append(audio);
  return Sha256(bytes);
}

GenerationGeometry Geometry(int width, int height, int frames) {
  std::string error;
  auto geometry = ResolveGenerationGeometry(width, height, frames, &error);
  if (!geometry.has_value()) {
    std::cerr << "unexpected geometry failure: " << error << '\n';
    ++failures;
    return {};
  }
  return *geometry;
}

void TestGeometry() {
  struct Case {
    int requested;
    int frames;
    int video;
    int audio;
  };
  constexpr Case cases[] = {
      {22, 22, 7, 37},
      {39, 39, 12, 65},
      {56, 56, 17, 93},
      {345, 345, 102, 575},
  };
  for (const Case& expected : cases) {
    const GenerationGeometry geometry = Geometry(256, 256, expected.requested);
    CHECK(geometry.temporal.frames == expected.frames);
    CHECK(geometry.temporal.video_latent_frames == expected.video);
    CHECK(geometry.temporal.audio_latent_frames == expected.audio);
    CHECK(geometry.latent_width == 16);
    CHECK(geometry.latent_height == 16);
  }
  CHECK(Geometry(256, 256, 6).temporal.frames == 22);

  std::string error;
  CHECK(!ResolveGenerationGeometry(255, 256, 22, &error).has_value());
  CHECK(!ResolveGenerationGeometry(1344, 800, 22, &error).has_value());
  CHECK(!ResolveGenerationGeometry(256, 256, 4, &error).has_value());
  CHECK(!ResolveGenerationGeometry(256, 256, 346, &error).has_value());
  CHECK(!ResolveGenerationGeometry(256, 256, std::numeric_limits<int>::max(),
                                   &error)
             .has_value());
}

void TestSchedules() {
  struct Case {
    int evaluations;
    const char* sha256;
  };
  constexpr Case cases[] = {
      {4, "dee27052a1aa4aa508a7b81bbe39e6bb4b880dd2d61dd3953380c5d0da3eb686"},
      {7, "51488c2e9779388e9b62aa3e0981bd5d654c38ac1ce5358be5e317fb63213ffc"},
      {19, "0f71f36f5f3066f0c1aece22ffb9dd2150cc85c3b52d3f15e6a0cec2bd593e9b"},
      {49, "ddb451d3edad496ef895ce468774632a570434e23be3d7b05a3b326c9090099c"},
  };
  for (const Case& expected : cases) {
    std::string error;
    auto schedule = BuildServingSchedule(expected.evaluations, &error);
    CHECK(schedule.has_value());
    if (!schedule.has_value()) {
      continue;
    }
    const std::string got = ScheduleSha256(*schedule);
    if (got != expected.sha256) {
      std::cerr << "schedule " << expected.evaluations << " SHA-256: " << got
                << '\n';
    }
    CHECK(got == expected.sha256);
    CHECK(schedule->video.front() == 1.0F);
    CHECK(schedule->audio.front() == 1.0F);
    CHECK(schedule->video.back() == 0.0F);
    CHECK(schedule->audio.back() == 0.0F);
    for (int step = 0; step < expected.evaluations; ++step) {
      CHECK(schedule->video[static_cast<std::size_t>(step)] >
            schedule->video[static_cast<std::size_t>(step + 1)]);
      CHECK(schedule->audio[static_cast<std::size_t>(step)] >
            schedule->audio[static_cast<std::size_t>(step + 1)]);
    }
    auto rows = BuildTimeRowSchedule(*schedule, &error);
    CHECK(rows.has_value());
    if (rows.has_value()) {
      CHECK(rows->time_rows ==
            static_cast<std::uint32_t>(2 * expected.evaluations - 1));
      CHECK(rows->video_rows.front() == 0);
      CHECK(rows->audio_rows.front() == 0);
    }
  }
  std::string error;
  CHECK(!BuildServingSchedule(1, &error).has_value());
  CHECK(!BuildServingSchedule(1001, &error).has_value());
  // MiniMaxH3SigmaShift: another audio shift changes only the audio sigmas
  // (shift * b / (1 + (shift - 1) * b) on the same linspace).
  const auto trained = BuildServingSchedule(8, &error);
  const auto shifted = BuildServingSchedule(8, &error, 12.0F, 6.0F);
  CHECK(trained.has_value() && shifted.has_value());
  if (trained.has_value() && shifted.has_value()) {
    CHECK(trained->video == shifted->video);
    CHECK(shifted->audio[4] > trained->audio[4]);
    CHECK(std::fabs(shifted->audio[4] - 6.0F * 0.5F / (1.0F + 5.0F * 0.5F)) <
          1e-6F);
    CHECK(shifted->audio.front() == 1.0F && shifted->audio.back() == 0.0F);
    CHECK(BuildTimeRowSchedule(*shifted, &error).has_value());
  }
  CHECK(!BuildServingSchedule(8, &error, 0.0F, 3.0F).has_value());
  CHECK(!BuildServingSchedule(8, &error, 12.0F, 101.0F).has_value());
}

void TestPiFlowSchedules() {
  using gufo::minimax_h3::BuildPiFlowSchedule;
  using gufo::minimax_h3::PiFlowMaxRawT;
  // LakonLab FlowEulerODEScheduler(shift, max_raw_t, final_step_size_scale
  // = 0.6) in float32 (numpy linspace + torch shift), as computed with
  // numpy 2.4 for pi-H3 (bericht-phase1.md section 2; h3-ncnn-vulkan
  // pi_sigma_schedule gives the same grid).
  struct Expected {
    int evaluations;
    std::vector<float> video;
    std::vector<float> audio;
  };
  const std::array<Expected, 2> expected = {{
      {2,
       {0.9937666654586792F, 0.8653398752212524F, 0.0F},
       {0.9755244255065918F, 0.6163475513458252F, 0.0F}},
      {4,
       {0.9965397715568542F, 0.964451253414154F, 0.8992973566055298F,
        0.695652186870575F, 0.0F},
       {0.9863013029098511F, 0.8715083003044128F, 0.6906474828720093F,
        0.3636363744735718F, 0.0F}},
  }};
  CHECK(PiFlowMaxRawT(2) == 0.93F);
  CHECK(PiFlowMaxRawT(4) == 0.96F);
  for (const Expected& item : expected) {
    std::string error;
    const auto schedule = BuildPiFlowSchedule(
        item.evaluations, PiFlowMaxRawT(item.evaluations), &error);
    CHECK(schedule.has_value());
    if (!schedule.has_value()) {
      continue;
    }
    CHECK(schedule->evaluations() == item.evaluations);
    CHECK(schedule->video.size() == item.video.size());
    CHECK(schedule->audio.size() == item.audio.size());
    for (std::size_t index = 0;
         index < item.video.size() && index < schedule->video.size();
         ++index) {
      CHECK(std::fabs(schedule->video[index] - item.video[index]) <= 1e-6F);
      CHECK(std::fabs(schedule->audio[index] - item.audio[index]) <= 1e-6F);
    }
    // Starts below 1, separate grids, and the planners accept it.
    CHECK(schedule->video.front() < 1.0F && schedule->audio.front() < 1.0F);
    CHECK(schedule->video[1] != schedule->audio[1]);
    const auto rows = BuildTimeRowSchedule(*schedule, &error);
    CHECK(rows.has_value() &&
          rows->time_rows ==
              2U * static_cast<std::uint32_t>(item.evaluations));
    const auto plan = BuildEulerPlan(*schedule, 1, &error);
    CHECK(plan.has_value() &&
          std::ranges::all_of(*plan, [](const auto& step) {
            return step.evaluate;
          }));
  }
  // The rounded report values (bericht-phase1.md, 4 digits).
  std::string error;
  const auto four = BuildPiFlowSchedule(4, 0.96F, &error);
  CHECK(four.has_value() && std::fabs(four->video[3] - 0.6957F) < 5e-5F &&
        std::fabs(four->audio[3] - 0.3636F) < 5e-5F);
  CHECK(!BuildPiFlowSchedule(1, 0.96F, &error).has_value());
  CHECK(!BuildPiFlowSchedule(17, 0.96F, &error).has_value());
  CHECK(!BuildPiFlowSchedule(4, 0.0F, &error).has_value());
  CHECK(!BuildPiFlowSchedule(4, 1.5F, &error).has_value());
}

void TestAudioKeepRows() {
  using gufo::minimax_h3::AudioKeepRows;
  std::string error;
  bool partial = true;
  // SolidMask 0: every row of both tracks keeps the source.
  const std::vector<float> keep_all = {0.0F, 0.0F};
  auto rows = AudioKeepRows(keep_all, 10, 10, &partial, &error);
  CHECK(rows.has_value() && !partial);
  if (rows.has_value()) {
    CHECK(rows->size() == 20);
    CHECK(std::ranges::all_of(*rows, [](std::uint8_t k) { return k == 1; }));
  }
  // A shorter source: the padding behind it generates (LTXVConcatAVLatent).
  rows = AudioKeepRows(keep_all, 6, 10, &partial, &error);
  CHECK(rows.has_value() && (*rows)[5] == 1 && (*rows)[6] == 0 &&
        (*rows)[15] == 1 && (*rows)[16] == 0);
  // First half kept, second half generated, stretched over the source.
  const std::vector<float> half = {0.0F, 0.0F, 1.0F, 1.0F,
                                   0.0F, 0.0F, 1.0F, 1.0F};
  rows = AudioKeepRows(half, 8, 8, &partial, &error);
  CHECK(rows.has_value());
  if (rows.has_value()) {
    CHECK((*rows)[0] == 1 && (*rows)[3] == 1 && (*rows)[4] == 0 &&
          (*rows)[7] == 0 && (*rows)[8] == 1 && (*rows)[15] == 0);
  }
  // Interpolated edges are partial; 0.5 generates.
  const std::vector<float> soft = {0.25F, 0.5F};
  rows = AudioKeepRows(soft, 4, 4, &partial, &error);
  CHECK(rows.has_value() && partial && (*rows)[0] == 1 && (*rows)[4] == 0);
  const std::vector<float> odd = {0.0F, 0.0F, 0.0F};
  CHECK(!AudioKeepRows(odd, 4, 4, &partial, &error).has_value());
  const std::vector<float> high = {0.0F, 2.0F};
  CHECK(!AudioKeepRows(high, 4, 4, &partial, &error).has_value());
}

void TestLayouts() {
  struct Case {
    int pixels;
    std::size_t rows;
    const char* layout_sha256;
    const char* row_map_sha256;
  };
  constexpr Case cases[] = {
      {256, 528,
       "080663c29e42fd3859e0a81f2b9e26bf504c6bac9cce5c74d380dd382c0cced5",
       "9e017a1625d24cc7fdc5f43ccd92f820788ec20d6a0b17ac99b133a04926c6ff"},
      {320, 780, nullptr, nullptr},
      {384, 1088, nullptr, nullptr},
      {512, 1872,
       "c78f49c365e1bbab95388f2f9f9e7a7e3281a46f820534e4c821492d027365cb",
       "155afa2335594655653cbff6722cdc6853cac7185576cfd43d5bb8ceee3288f4"},
  };
  for (const Case& expected : cases) {
    std::string error;
    const GenerationGeometry geometry =
        Geometry(expected.pixels, expected.pixels, 22);
    auto layout = BuildTextOnlyLayout(6, geometry, &error);
    CHECK(layout.has_value());
    if (!layout.has_value()) {
      continue;
    }
    CHECK(layout->rows() == expected.rows);
    CHECK(layout->segments.size() == 3);
    CHECK(layout->text_rows == 6);
    CHECK(layout->audio_target_rows == 74);
    CHECK(layout->segments[0].begin == 0);
    CHECK(layout->segments[0].end == 6);
    CHECK(layout->segments[1].begin == 6);
    CHECK(layout->segments[1].end == 80);
    CHECK(layout->segments[2].begin == 80);
    CHECK(layout->segments[2].end == expected.rows);

    const std::size_t video_begin = layout->segments[2].begin;
    const std::size_t frame_columns =
        static_cast<std::size_t>(geometry.latent_width / 2);
    const double expected_step =
        64.0 / std::sqrt(static_cast<double>(geometry.latent_height) *
                         geometry.latent_width);
    const double height_ratio =
        geometry.latent_height /
        std::sqrt(static_cast<double>(geometry.latent_height) *
                  geometry.latent_width);
    const double width_ratio =
        geometry.latent_width /
        std::sqrt(static_cast<double>(geometry.latent_height) *
                  geometry.latent_width);
    CHECK(std::abs(layout->positions[video_begin].height -
                   (1.0 - height_ratio) * 16.0) < 1.0e-12);
    CHECK(std::abs(layout->positions[video_begin].width -
                   (1.0 - width_ratio) * 16.0) < 1.0e-12);
    CHECK(std::abs(layout->positions[video_begin + 1].width -
                   layout->positions[video_begin].width - expected_step) <
          1.0e-12);
    CHECK(std::abs(layout->positions[video_begin + frame_columns].height -
                   layout->positions[video_begin].height - expected_step) <
          1.0e-12);
    if (expected.pixels == 256) {
      CHECK(layout->positions[video_begin + 1].width == 4.0);
      CHECK(layout->positions[video_begin + frame_columns].height == 4.0);
    } else if (expected.pixels == 512) {
      CHECK(layout->positions[video_begin + 1].width == 2.0);
      CHECK(layout->positions[video_begin + frame_columns].height == 2.0);
    }

    if (expected.layout_sha256 != nullptr) {
      const std::string layout_hash = PackedLayoutSha256(*layout);
      if (layout_hash != expected.layout_sha256) {
        std::cerr << "layout " << expected.pixels << " SHA-256: " << layout_hash
                  << '\n';
      }
      CHECK(layout_hash == expected.layout_sha256);
    }

    auto schedule = BuildServingSchedule(20, &error);
    CHECK(schedule.has_value());
    if (!schedule.has_value()) {
      continue;
    }
    auto time_rows = BuildTimeRowSchedule(*schedule, &error);
    CHECK(time_rows.has_value());
    if (!time_rows.has_value()) {
      continue;
    }
    auto row_map = BuildModulationRowMap(*time_rows, 7, *layout, {}, &error);
    CHECK(row_map.has_value());
    if (!row_map.has_value()) {
      continue;
    }
    if (expected.row_map_sha256 != nullptr) {
      const std::string row_map_hash = ModulationRowMapSha256(*row_map);
      if (row_map_hash != expected.row_map_sha256) {
        std::cerr << "row map " << expected.pixels
                  << " SHA-256: " << row_map_hash << '\n';
      }
      CHECK(row_map_hash == expected.row_map_sha256);
    }
    CHECK((*row_map)[0] == time_rows->video_rows[7] * 3 + 1);
    CHECK((*row_map)[6] == time_rows->audio_rows[7] * 3 + 2);
    CHECK((*row_map)[80] == time_rows->video_rows[7] * 3);
    CHECK(!BuildModulationRowMap(*time_rows, -1, *layout, {}, &error)
               .has_value());
    CHECK(!BuildModulationRowMap(*time_rows, 20, *layout, {}, &error)
               .has_value());
  }

  {
    // FL2VA: [text | first | last | audio | video]. The last anchor sits at
    // text + sum(all rotary spans) - 5/3, as in the reference.
    std::string error;
    const GenerationGeometry geometry = Geometry(256, 256, 124);
    const std::array anchors = {gufo::minimax_h3::KeyframeAnchor::kFirst,
                                gufo::minimax_h3::KeyframeAnchor::kLast};
    auto layout =
        gufo::minimax_h3::BuildKeyframeLayout(6, geometry, anchors, &error);
    CHECK(layout.has_value());
    if (layout.has_value()) {
      CHECK(layout->segments.size() == 4);
      CHECK(layout->condition_rows == 128);
      CHECK(layout->segments[1].kind ==
            gufo::minimax_h3::SegmentKind::kVideoCondition);
      CHECK(layout->positions[6].temporal == 6.0);
      CHECK(std::abs(layout->positions[6 + 64].temporal - 211.0) < 1.0e-9);
      CHECK(layout->positions[6 + 64].height == layout->positions[6].height);
      CHECK(layout->segments[2].begin == 6 + 128);
      // Audio and video clocks still start after the text rows only.
      CHECK(layout->positions[6 + 128].temporal == 6.0);
      auto schedule = BuildServingSchedule(8, &error);
      CHECK(schedule.has_value());
      auto time_rows = BuildTimeRowSchedule(*schedule, &error);
      CHECK(time_rows.has_value());
      CHECK(!BuildModulationRowMap(*time_rows, 0, *layout, {}, &error)
                 .has_value());
      gufo::minimax_h3::AppendConditionTimeRow(&*time_rows);
      CHECK(time_rows->condition_row + 1 == time_rows->time_rows);
      auto row_map = BuildModulationRowMap(*time_rows, 3, *layout, {}, &error);
      CHECK(row_map.has_value());
      if (row_map.has_value()) {
        CHECK((*row_map)[6] == time_rows->condition_row * 3);
        CHECK((*row_map)[6 + 127] == time_rows->condition_row * 3);
        CHECK((*row_map)[6 + 128] == time_rows->audio_rows[3] * 3 + 2);
        CHECK(row_map->back() == time_rows->video_rows[3] * 3);
      }
    }
    const std::array three = {gufo::minimax_h3::KeyframeAnchor::kFirst,
                              gufo::minimax_h3::KeyframeAnchor::kLast,
                              gufo::minimax_h3::KeyframeAnchor::kLast};
    CHECK(!gufo::minimax_h3::BuildKeyframeLayout(6, geometry, three, &error)
               .has_value());
  }

  {
    // MiniMaxH3AddGuide: [text | image guides | audio guides | audio |
    // video]; guides sit on text + 5/3 * frame, audio guides advance one
    // rotary unit per latent frame on both stereo tracks.
    std::string error;
    const GenerationGeometry geometry = Geometry(832, 512, 124);
    const std::array frames = {0, 60, 123};
    const std::array audio = {
        gufo::minimax_h3::AudioGuidePlacement{.frame = 0, .latent_frames = 40}};
    CHECK(gufo::minimax_h3::MaximumAudioGuideFrames(geometry, 0) == 207);
    CHECK(gufo::minimax_h3::MaximumAudioGuideFrames(geometry, 60) == 107);
    CHECK(gufo::minimax_h3::MaximumAudioGuideFrames(geometry, 124) == 0);
    auto layout =
        gufo::minimax_h3::BuildGuideLayout(6, geometry, frames, audio, &error);
    CHECK(layout.has_value());
    if (layout.has_value()) {
      const std::size_t frame_rows = 26 * 16;
      CHECK(layout->segments.size() == 5);
      CHECK(layout->condition_rows == 3 * frame_rows);
      CHECK(layout->audio_condition_rows == 80);
      CHECK(layout->segments[2].kind ==
            gufo::minimax_h3::SegmentKind::kAudioCondition);
      CHECK(layout->positions[6].temporal == 6.0);
      CHECK(std::abs(layout->positions[6 + frame_rows].temporal - 106.0) <
            1.0e-9);
      CHECK(std::abs(layout->positions[6 + 2 * frame_rows].temporal - 211.0) <
            1.0e-9);
      const std::size_t audio_guide = 6 + 3 * frame_rows;
      CHECK(layout->positions[audio_guide].temporal == 6.0);
      CHECK(layout->positions[audio_guide + 39].temporal == 45.0);
      CHECK(layout->positions[audio_guide + 40].temporal == 6.0);
      CHECK(layout->positions[audio_guide].width ==
            layout->positions[audio_guide + 80].width);
      CHECK(layout->positions[audio_guide + 40].width ==
            layout->positions[audio_guide + 80 + 207].width);
      CHECK(layout->segments[3].begin == audio_guide + 80);
      auto schedule = BuildServingSchedule(8, &error);
      auto time_rows = BuildTimeRowSchedule(*schedule, &error);
      CHECK(time_rows.has_value());
      gufo::minimax_h3::AppendConditionTimeRow(&*time_rows);
      CHECK(!BuildModulationRowMap(*time_rows, 0, *layout, {}, &error)
                 .has_value());
      gufo::minimax_h3::AppendAudioConditionTimeRow(&*time_rows);
      auto row_map = BuildModulationRowMap(*time_rows, 2, *layout, {}, &error);
      CHECK(row_map.has_value());
      if (row_map.has_value()) {
        CHECK((*row_map)[audio_guide - 1] == time_rows->condition_row * 3);
        CHECK((*row_map)[audio_guide] ==
              time_rows->audio_condition_row * 3 + 2);
        CHECK((*row_map)[audio_guide + 80] == time_rows->audio_rows[2] * 3 + 2);
      }
    }
    const std::array late = {gufo::minimax_h3::AudioGuidePlacement{
        .frame = 60, .latent_frames = 108}};
    CHECK(!gufo::minimax_h3::BuildGuideLayout(6, geometry, {}, late, &error)
               .has_value());
    const std::array outside = {124};
    CHECK(!gufo::minimax_h3::BuildGuideLayout(6, geometry, outside, {}, &error)
               .has_value());
  }

  {
    // MiniMaxH3AddGuide with a frame batch: the first 17k + 5 frames become
    // a guide clip of 5k + 2 latent frames on the target's own temporal grid
    // from text + 5/3 * frame (the reference's _video_grid(vt, frame,
    // cond_t)). Values from tools/models/minimax_h3/guide_clip_reference.py.
    using gufo::minimax_h3::GuideClipLatentFrames;
    using gufo::minimax_h3::GuideClipPixelFrames;
    using gufo::minimax_h3::ImageGuidePlacement;
    CHECK(GuideClipPixelFrames(1) == 1);
    CHECK(GuideClipPixelFrames(4) == 1);
    CHECK(GuideClipPixelFrames(5) == 5);
    CHECK(GuideClipPixelFrames(21) == 5);
    CHECK(GuideClipPixelFrames(22) == 22);
    CHECK(GuideClipPixelFrames(48) == 39);
    CHECK(GuideClipLatentFrames(1) == 1);
    CHECK(GuideClipLatentFrames(5) == 2);
    CHECK(GuideClipLatentFrames(22) == 7);
    CHECK(GuideClipLatentFrames(39) == 12);

    std::string error;
    const GenerationGeometry geometry = Geometry(896, 512, 124);
    const std::size_t frame_rows = 28 * 16;
    const std::array guides = {
        ImageGuidePlacement{
            .frame = 0, .latent_frames = 7, .pixel_frames = 22},
        ImageGuidePlacement{
            .frame = 60, .latent_frames = 1, .pixel_frames = 1}};
    auto layout = gufo::minimax_h3::BuildImageGuideLayout(6, geometry, guides,
                                                          {}, &error);
    CHECK(layout.has_value());
    if (layout.has_value()) {
      CHECK(layout->condition_rows == 8 * frame_rows);
      CHECK(layout->segments.size() == 4);
      CHECK(layout->segments[1].kind ==
            gufo::minimax_h3::SegmentKind::kVideoCondition);
      CHECK(layout->segments[1].end - layout->segments[1].begin ==
            8 * frame_rows);
      // A clip at frame 0 shares the rotary times of the target's first
      // seven latent frames: 6, 6 + 5/3, 6 + 25/3, ..., 6 + 30.
      const std::size_t video = layout->segments[3].begin;
      const std::array<double, 7> times = {
          6.0,  6.0 + 5.0 / 3.0,  6.0 + 25.0 / 3.0, 6.0 + 45.0 / 3.0,
          6.0 + 65.0 / 3.0, 6.0 + 85.0 / 3.0, 36.0};
      for (std::size_t t = 0; t < times.size(); ++t) {
        const std::size_t row = 6 + t * frame_rows;
        CHECK(std::abs(layout->positions[row].temporal - times[t]) < 1.0e-9);
        CHECK(std::abs(layout->positions[row].temporal -
                       layout->positions[video + t * frame_rows].temporal) <
              1.0e-9);
        CHECK(layout->positions[row + frame_rows - 1].width ==
              layout->positions[video + frame_rows - 1].width);
      }
      // The single image after it sits on 6 + 5/3 * 60 = 106.
      CHECK(std::abs(layout->positions[6 + 7 * frame_rows].temporal - 106.0) <
            1.0e-9);
      auto schedule = BuildServingSchedule(8, &error);
      auto time_rows = BuildTimeRowSchedule(*schedule, &error);
      CHECK(time_rows.has_value());
      gufo::minimax_h3::AppendConditionTimeRow(&*time_rows);
      auto row_map = BuildModulationRowMap(*time_rows, 1, *layout, {}, &error);
      CHECK(row_map.has_value());
      if (row_map.has_value()) {
        CHECK((*row_map)[6] == time_rows->condition_row * 3);
        CHECK((*row_map)[6 + 8 * frame_rows - 1] ==
              time_rows->condition_row * 3);
      }
    }
    // A clip at a later frame starts on text + 5/3 * frame.
    const std::array later = {ImageGuidePlacement{
        .frame = 17, .latent_frames = 7, .pixel_frames = 22}};
    layout = gufo::minimax_h3::BuildImageGuideLayout(6, geometry, later, {},
                                                     &error);
    CHECK(layout.has_value());
    if (layout.has_value()) {
      CHECK(std::abs(layout->positions[6].temporal - (6.0 + 85.0 / 3.0)) <
            1.0e-9);
      CHECK(std::abs(layout->positions[6 + frame_rows].temporal -
                     (6.0 + 90.0 / 3.0)) < 1.0e-9);
    }
    // The clip must end inside the video, and its lengths must match.
    const std::array late = {ImageGuidePlacement{
        .frame = 110, .latent_frames = 7, .pixel_frames = 22}};
    CHECK(!gufo::minimax_h3::BuildImageGuideLayout(6, geometry, late, {},
                                                   &error)
               .has_value());
    const std::array odd = {ImageGuidePlacement{
        .frame = 0, .latent_frames = 3, .pixel_frames = 10}};
    CHECK(!gufo::minimax_h3::BuildImageGuideLayout(6, geometry, odd, {},
                                                   &error)
               .has_value());
    const std::array mismatched = {ImageGuidePlacement{
        .frame = 0, .latent_frames = 6, .pixel_frames = 22}};
    CHECK(!gufo::minimax_h3::BuildImageGuideLayout(6, geometry, mismatched,
                                                   {}, &error)
               .has_value());
    // The frame-list overload is the one-latent-frame special case.
    const std::array frames = {0, 60};
    const std::array singles = {
        ImageGuidePlacement{
            .frame = 0, .latent_frames = 1, .pixel_frames = 1},
        ImageGuidePlacement{
            .frame = 60, .latent_frames = 1, .pixel_frames = 1}};
    auto from_frames =
        gufo::minimax_h3::BuildGuideLayout(6, geometry, frames, {}, &error);
    auto from_placements = gufo::minimax_h3::BuildImageGuideLayout(
        6, geometry, singles, {}, &error);
    CHECK(from_frames.has_value() && from_placements.has_value());
    if (from_frames.has_value() && from_placements.has_value()) {
      CHECK(PackedLayoutSha256(*from_frames) ==
            PackedLayoutSha256(*from_placements));
    }
  }

  std::string error;
  auto tiny_layout = BuildTextOnlyLayout(12, Geometry(32, 32, 5), &error);
  CHECK(tiny_layout.has_value());
  if (tiny_layout.has_value()) {
    double temporal_sum = 0.0;
    double temporal_weighted = 0.0;
    for (std::size_t index = 0; index < tiny_layout->positions.size();
         ++index) {
      temporal_sum += tiny_layout->positions[index].temporal;
      temporal_weighted += static_cast<double>(index + 1) *
                           tiny_layout->positions[index].temporal;
    }
    CHECK(std::abs(temporal_sum - 339.6666666666667) < 1.0e-10);
    CHECK(std::abs(temporal_weighted - 6498.0) < 1.0e-10);
  }

  auto rectangular = BuildTextOnlyLayout(6, Geometry(1344, 768, 22), &error);
  CHECK(rectangular.has_value());
  if (rectangular.has_value()) {
    const std::size_t begin = rectangular->segments[2].begin;
    const std::size_t columns =
        static_cast<std::size_t>(rectangular->latent_width / 2);
    const double sqrt_area =
        std::sqrt(static_cast<double>(rectangular->latent_height) *
                  rectangular->latent_width);
    const double step = 64.0 / sqrt_area;
    CHECK(std::abs(rectangular->positions[begin + 1].width -
                   rectangular->positions[begin].width - step) < 1.0e-12);
    CHECK(std::abs(rectangular->positions[begin + columns].height -
                   rectangular->positions[begin].height - step) < 1.0e-12);
    CHECK(rectangular->positions[begin].height > 0.0);
    CHECK(rectangular->positions[begin].width < 0.0);
  }

  GenerationGeometry invalid = Geometry(256, 256, 22);
  invalid.latent_width = 15;
  CHECK(!BuildTextOnlyLayout(6, invalid, &error).has_value());
  CHECK(!BuildTextOnlyLayout(0, Geometry(256, 256, 22), &error).has_value());
  invalid = Geometry(256, 256, 22);
  invalid.latent_width = std::numeric_limits<int>::max() - 1;
  CHECK(!BuildTextOnlyLayout(6, invalid, &error).has_value());
}

void TestPacking() {
  constexpr int channels = 3;
  constexpr int time = 2;
  constexpr int height = 4;
  constexpr int width = 6;
  constexpr std::size_t elements = channels * time * height * width;
  std::vector<float> latent(elements);
  for (std::size_t index = 0; index < latent.size(); ++index) {
    latent[index] = static_cast<float>(index);
  }
  std::vector<float> rows(elements);
  std::vector<float> round_trip(elements);
  std::string error;
  CHECK(gufo::minimax_h3::PatchifyVideo(latent, channels, time, height, width,
                                        rows, &error));
  constexpr float first[] = {0, 1, 6, 7, 48, 49, 54, 55, 96, 97, 102, 103};
  CHECK(std::memcmp(rows.data(), first, sizeof(first)) == 0);
  CHECK(gufo::minimax_h3::UnpatchifyVideo(rows, channels, time, height, width,
                                          round_trip, &error));
  CHECK(std::memcmp(latent.data(), round_trip.data(),
                    latent.size() * sizeof(float)) == 0);
  CHECK(!gufo::minimax_h3::PatchifyVideo(
      latent, channels, time, height, width,
      std::span<float>(rows.data(), rows.size() - 1), &error));
  CHECK(!gufo::minimax_h3::PatchifyVideo({}, std::numeric_limits<int>::max(),
                                         std::numeric_limits<int>::max(), 4, 4,
                                         {}, &error));

  constexpr int audio_channels = 4;
  constexpr int audio_time = 3;
  constexpr std::size_t audio_elements = audio_channels * 2 * audio_time;
  std::vector<float> audio(audio_elements);
  for (std::size_t index = 0; index < audio.size(); ++index) {
    audio[index] = static_cast<float>(index);
  }
  std::vector<float> packed(audio_elements);
  std::vector<float> unpacked(audio_elements);
  CHECK(gufo::minimax_h3::PackAudio(audio, audio_channels, audio_time, packed,
                                    &error));
  constexpr float expected[] = {0, 6, 12, 18, 1, 7,  13, 19, 2, 8,  14, 20,
                                3, 9, 15, 21, 4, 10, 16, 22, 5, 11, 17, 23};
  CHECK(std::memcmp(packed.data(), expected, sizeof(expected)) == 0);
  CHECK(gufo::minimax_h3::UnpackAudio(packed, audio_channels, audio_time,
                                      unpacked, &error));
  CHECK(std::memcmp(audio.data(), unpacked.data(),
                    audio.size() * sizeof(float)) == 0);
}

void TestNoise() {
  constexpr std::uint32_t expected_u32[] = {
      0x8daf78a1U, 0x78625b1aU, 0x843daf20U, 0x3314b8ddU,
      0xf33e7a58U, 0x7a10c688U, 0x77a0a5e8U, 0xdba4433bU,
  };
  gufo::minimax_h3::NormalRng rng(42);
  for (const std::uint32_t expected : expected_u32) {
    CHECK(rng.NextU32() == expected);
  }

  const GenerationGeometry geometry = Geometry(256, 256, 22);
  const std::size_t video_elements =
      24ULL * geometry.temporal.video_latent_frames * geometry.latent_height *
      geometry.latent_width;
  constexpr int audio_channels = 32;
  const int audio_time = geometry.temporal.audio_latent_frames;
  const std::size_t audio_elements =
      static_cast<std::size_t>(audio_channels * 2 * audio_time);
  std::string error;
  auto first =
      BuildInitialNoise(42, video_elements, audio_channels, audio_time, &error);
  auto second =
      BuildInitialNoise(42, video_elements, audio_channels, audio_time, &error);
  CHECK(first.has_value());
  CHECK(second.has_value());
  if (!first.has_value() || !second.has_value()) {
    return;
  }
  CHECK(first->video == second->video);
  CHECK(first->audio == second->audio);
  std::vector<float> packed_audio(audio_elements);
  CHECK(gufo::minimax_h3::PackAudio(first->audio, audio_channels, audio_time,
                                    packed_audio, &error));
  CHECK(std::memcmp(first->video.data(), packed_audio.data(),
                    audio_elements * sizeof(float)) != 0);
  gufo::minimax_h3::NormalRng sequential(42);
  std::vector<float> expected_video(video_elements);
  std::vector<float> expected_audio_rows(audio_elements);
  sequential.Fill(expected_video);
  sequential.Fill(expected_audio_rows);
  CHECK(first->video == expected_video);
  CHECK(packed_audio == expected_audio_rows);
  const std::string hash = NoiseSha256(first->video, first->audio);
  constexpr std::string_view expected_hash =
      "6318dbfea74c61415d470c12c019cda9df6a8491f86b075e403d1c2fc2403b4d";
  if (hash != expected_hash) {
    std::cerr << "noise 256x256x22 seed42 SHA-256: " << hash << '\n';
  }
  CHECK(hash == expected_hash);
  CHECK(!BuildInitialNoise(42, 0, audio_channels, audio_time, &error)
             .has_value());
  CHECK(!BuildInitialNoise(42, video_elements, 0, audio_time, &error)
             .has_value());
}

void TestReuseAndEulerPlan() {
  std::string error;
  auto aggressive = BuildReuseSelection(20, 3, &error);
  CHECK(aggressive.has_value());
  if (aggressive.has_value()) {
    constexpr int expected[] = {0, 3, 6, 9, 12, 15, 18, 19};
    std::size_t cursor = 0;
    for (int step = 0; step < 20; ++step) {
      const bool selected =
          cursor < std::size(expected) && step == expected[cursor];
      CHECK((*aggressive)[static_cast<std::size_t>(step)] ==
            static_cast<std::uint8_t>(selected));
      if (selected) {
        ++cursor;
      }
    }
  }
  CHECK(!BuildReuseSelection(20, 0, &error).has_value());
  CHECK(!BuildReuseSelection(20, 33, &error).has_value());

  auto schedule = BuildServingSchedule(20, &error);
  CHECK(schedule.has_value());
  if (!schedule.has_value()) {
    return;
  }
  SigmaSchedule malformed = *schedule;
  malformed.video[2] = malformed.video[1];
  CHECK(!BuildTimeRowSchedule(malformed, &error).has_value());
  auto plan = BuildEulerPlan(*schedule, 3, &error);
  CHECK(plan.has_value());
  if (!plan.has_value()) {
    return;
  }
  CHECK(plan->size() == 20);
  CHECK((*plan)[0].evaluate);
  CHECK(!(*plan)[1].evaluate);
  CHECK((*plan)[3].evaluate);
  CHECK((*plan)[19].evaluate);
  CHECK((*plan)[1].last_evaluated == 0);
  CHECK((*plan)[1].previous_evaluated == -1);
  CHECK((*plan)[4].last_evaluated == 3);
  CHECK((*plan)[4].previous_evaluated == 0);
  for (std::size_t index = 0; index < plan->size(); ++index) {
    const auto& step = (*plan)[index];
    const float video_timestep = 1.0F - schedule->video[index];
    const float video_sigma_from_timestep = 1.0F - video_timestep;
    const float video_ratio =
        schedule->video[index + 1] / schedule->video[index];
    const float audio_timestep = 1.0F - schedule->audio[index];
    const float audio_sigma_from_timestep = 1.0F - audio_timestep;
    const float audio_ratio =
        schedule->audio[index + 1] / schedule->audio[index];
    CHECK(std::bit_cast<std::uint32_t>(step.video_sigma_from_timestep) ==
          std::bit_cast<std::uint32_t>(video_sigma_from_timestep));
    CHECK(std::bit_cast<std::uint32_t>(step.audio_sigma_from_timestep) ==
          std::bit_cast<std::uint32_t>(audio_sigma_from_timestep));
    CHECK(std::bit_cast<std::uint32_t>(step.video_ratio) ==
          std::bit_cast<std::uint32_t>(video_ratio));
    CHECK(std::bit_cast<std::uint32_t>(step.audio_ratio) ==
          std::bit_cast<std::uint32_t>(audio_ratio));
    CHECK(step.video_sigma_from_timestep > 0.0F);
    CHECK(step.audio_sigma_from_timestep > 0.0F);
    CHECK(step.video_ratio >= 0.0F && step.video_ratio < 1.0F);
    CHECK(step.audio_ratio >= 0.0F && step.audio_ratio < 1.0F);
    CHECK(step.video_extrapolation >= -2.0F);
    CHECK(step.video_extrapolation <= 2.0F);
    CHECK(step.audio_extrapolation >= -2.0F);
    CHECK(step.audio_extrapolation <= 2.0F);
  }
  for (const int evaluations : {4, 19, 49}) {
    auto preset_schedule = BuildServingSchedule(evaluations, &error);
    CHECK(preset_schedule.has_value());
    if (!preset_schedule.has_value()) {
      continue;
    }
    auto preset_plan = BuildEulerPlan(*preset_schedule, 1, &error);
    CHECK(preset_plan.has_value());
    if (!preset_plan.has_value()) {
      continue;
    }
    for (std::size_t index = 0; index < preset_plan->size(); ++index) {
      const auto& item = (*preset_plan)[index];
      const float video_timestep = 1.0F - preset_schedule->video[index];
      const float audio_timestep = 1.0F - preset_schedule->audio[index];
      CHECK(std::bit_cast<std::uint32_t>(item.video_sigma_from_timestep) ==
            std::bit_cast<std::uint32_t>(1.0F - video_timestep));
      CHECK(std::bit_cast<std::uint32_t>(item.audio_sigma_from_timestep) ==
            std::bit_cast<std::uint32_t>(1.0F - audio_timestep));
      CHECK(std::bit_cast<std::uint32_t>(item.video_ratio) ==
            std::bit_cast<std::uint32_t>(preset_schedule->video[index + 1] /
                                         preset_schedule->video[index]));
      CHECK(std::bit_cast<std::uint32_t>(item.audio_ratio) ==
            std::bit_cast<std::uint32_t>(preset_schedule->audio[index + 1] /
                                         preset_schedule->audio[index]));
    }
  }

#if !defined(ENGINE_ENABLE_HIP)
  CHECK(!gufo::minimax_h3::HipEulerUpdate(nullptr, 0, 0, nullptr, nullptr, 0,
                                          0.25F, 0.5F, 0.0F, nullptr, &error));
  CHECK(error.find("ENGINE_ENABLE_HIP") != std::string::npos);
#endif
}


// Ref2VA: positions of ComfyUI's PackedLayout with refs (image 4x6, video of
// 2 latent frames 4x4 with 3 audio frames, audio of 5 frames) before a
// 256x256, 22-frame target, per segment kind in order.
// Generated from ComfyUI comfy/ldm/minimax/model.py PackedLayout (258f880).
constexpr std::array<std::array<double, 3>, 14> kRef_ref_img = {{
    {6.0, 2.9360547051563817, -3.5959179422654266},
    {6.0, 2.9360547051563817, 9.468027352578192},
    {6.0, 2.9360547051563817, 22.53197264742181},
    {6.0, 16.0, -3.5959179422654266},
    {6.0, 16.0, 9.468027352578192},
    {6.0, 16.0, 22.53197264742181},
    {7.0, 0.0, 0.0},
    {7.0, 0.0, 16.0},
    {7.0, 16.0, 0.0},
    {7.0, 16.0, 16.0},
    {8.666666666666666, 0.0, 0.0},
    {8.666666666666666, 0.0, 16.0},
    {8.666666666666666, 16.0, 0.0},
    {8.666666666666666, 16.0, 16.0},
}};
constexpr std::array<std::array<double, 3>, 16> kRef_ref_audio = {{
    {7.0, 0.0, 0.0},
    {8.0, 0.0, 0.0},
    {9.0, 0.0, 0.0},
    {7.0, 0.0, 16.0},
    {8.0, 0.0, 16.0},
    {9.0, 0.0, 16.0},
    {15.333333333333334, 0.0, 0.0},
    {16.333333333333336, 0.0, 0.0},
    {17.333333333333336, 0.0, 0.0},
    {18.333333333333336, 0.0, 0.0},
    {19.333333333333336, 0.0, 0.0},
    {15.333333333333334, 0.0, 28.0},
    {16.333333333333336, 0.0, 28.0},
    {17.333333333333336, 0.0, 28.0},
    {18.333333333333336, 0.0, 28.0},
    {19.333333333333336, 0.0, 28.0},
}};
constexpr std::array<std::array<double, 3>, 74> kRef_audio = {{
    {20.333333333333336, 0.0, 0.0},
    {21.333333333333336, 0.0, 0.0},
    {22.333333333333336, 0.0, 0.0},
    {23.333333333333336, 0.0, 0.0},
    {24.333333333333336, 0.0, 0.0},
    {25.333333333333336, 0.0, 0.0},
    {26.333333333333336, 0.0, 0.0},
    {27.333333333333336, 0.0, 0.0},
    {28.333333333333336, 0.0, 0.0},
    {29.333333333333336, 0.0, 0.0},
    {30.333333333333336, 0.0, 0.0},
    {31.333333333333336, 0.0, 0.0},
    {32.333333333333336, 0.0, 0.0},
    {33.333333333333336, 0.0, 0.0},
    {34.333333333333336, 0.0, 0.0},
    {35.333333333333336, 0.0, 0.0},
    {36.333333333333336, 0.0, 0.0},
    {37.333333333333336, 0.0, 0.0},
    {38.333333333333336, 0.0, 0.0},
    {39.333333333333336, 0.0, 0.0},
    {40.333333333333336, 0.0, 0.0},
    {41.333333333333336, 0.0, 0.0},
    {42.333333333333336, 0.0, 0.0},
    {43.333333333333336, 0.0, 0.0},
    {44.333333333333336, 0.0, 0.0},
    {45.333333333333336, 0.0, 0.0},
    {46.333333333333336, 0.0, 0.0},
    {47.333333333333336, 0.0, 0.0},
    {48.333333333333336, 0.0, 0.0},
    {49.333333333333336, 0.0, 0.0},
    {50.333333333333336, 0.0, 0.0},
    {51.333333333333336, 0.0, 0.0},
    {52.333333333333336, 0.0, 0.0},
    {53.333333333333336, 0.0, 0.0},
    {54.333333333333336, 0.0, 0.0},
    {55.333333333333336, 0.0, 0.0},
    {56.333333333333336, 0.0, 0.0},
    {20.333333333333336, 0.0, 28.0},
    {21.333333333333336, 0.0, 28.0},
    {22.333333333333336, 0.0, 28.0},
    {23.333333333333336, 0.0, 28.0},
    {24.333333333333336, 0.0, 28.0},
    {25.333333333333336, 0.0, 28.0},
    {26.333333333333336, 0.0, 28.0},
    {27.333333333333336, 0.0, 28.0},
    {28.333333333333336, 0.0, 28.0},
    {29.333333333333336, 0.0, 28.0},
    {30.333333333333336, 0.0, 28.0},
    {31.333333333333336, 0.0, 28.0},
    {32.333333333333336, 0.0, 28.0},
    {33.333333333333336, 0.0, 28.0},
    {34.333333333333336, 0.0, 28.0},
    {35.333333333333336, 0.0, 28.0},
    {36.333333333333336, 0.0, 28.0},
    {37.333333333333336, 0.0, 28.0},
    {38.333333333333336, 0.0, 28.0},
    {39.333333333333336, 0.0, 28.0},
    {40.333333333333336, 0.0, 28.0},
    {41.333333333333336, 0.0, 28.0},
    {42.333333333333336, 0.0, 28.0},
    {43.333333333333336, 0.0, 28.0},
    {44.333333333333336, 0.0, 28.0},
    {45.333333333333336, 0.0, 28.0},
    {46.333333333333336, 0.0, 28.0},
    {47.333333333333336, 0.0, 28.0},
    {48.333333333333336, 0.0, 28.0},
    {49.333333333333336, 0.0, 28.0},
    {50.333333333333336, 0.0, 28.0},
    {51.333333333333336, 0.0, 28.0},
    {52.333333333333336, 0.0, 28.0},
    {53.333333333333336, 0.0, 28.0},
    {54.333333333333336, 0.0, 28.0},
    {55.333333333333336, 0.0, 28.0},
    {56.333333333333336, 0.0, 28.0},
}};
constexpr std::array<std::array<double, 3>, 448> kRef_video = {{
    {20.333333333333336, 0.0, 0.0},
    {20.333333333333336, 0.0, 4.0},
    {20.333333333333336, 0.0, 8.0},
    {20.333333333333336, 0.0, 12.0},
    {20.333333333333336, 0.0, 16.0},
    {20.333333333333336, 0.0, 20.0},
    {20.333333333333336, 0.0, 24.0},
    {20.333333333333336, 0.0, 28.0},
    {20.333333333333336, 4.0, 0.0},
    {20.333333333333336, 4.0, 4.0},
    {20.333333333333336, 4.0, 8.0},
    {20.333333333333336, 4.0, 12.0},
    {20.333333333333336, 4.0, 16.0},
    {20.333333333333336, 4.0, 20.0},
    {20.333333333333336, 4.0, 24.0},
    {20.333333333333336, 4.0, 28.0},
    {20.333333333333336, 8.0, 0.0},
    {20.333333333333336, 8.0, 4.0},
    {20.333333333333336, 8.0, 8.0},
    {20.333333333333336, 8.0, 12.0},
    {20.333333333333336, 8.0, 16.0},
    {20.333333333333336, 8.0, 20.0},
    {20.333333333333336, 8.0, 24.0},
    {20.333333333333336, 8.0, 28.0},
    {20.333333333333336, 12.0, 0.0},
    {20.333333333333336, 12.0, 4.0},
    {20.333333333333336, 12.0, 8.0},
    {20.333333333333336, 12.0, 12.0},
    {20.333333333333336, 12.0, 16.0},
    {20.333333333333336, 12.0, 20.0},
    {20.333333333333336, 12.0, 24.0},
    {20.333333333333336, 12.0, 28.0},
    {20.333333333333336, 16.0, 0.0},
    {20.333333333333336, 16.0, 4.0},
    {20.333333333333336, 16.0, 8.0},
    {20.333333333333336, 16.0, 12.0},
    {20.333333333333336, 16.0, 16.0},
    {20.333333333333336, 16.0, 20.0},
    {20.333333333333336, 16.0, 24.0},
    {20.333333333333336, 16.0, 28.0},
    {20.333333333333336, 20.0, 0.0},
    {20.333333333333336, 20.0, 4.0},
    {20.333333333333336, 20.0, 8.0},
    {20.333333333333336, 20.0, 12.0},
    {20.333333333333336, 20.0, 16.0},
    {20.333333333333336, 20.0, 20.0},
    {20.333333333333336, 20.0, 24.0},
    {20.333333333333336, 20.0, 28.0},
    {20.333333333333336, 24.0, 0.0},
    {20.333333333333336, 24.0, 4.0},
    {20.333333333333336, 24.0, 8.0},
    {20.333333333333336, 24.0, 12.0},
    {20.333333333333336, 24.0, 16.0},
    {20.333333333333336, 24.0, 20.0},
    {20.333333333333336, 24.0, 24.0},
    {20.333333333333336, 24.0, 28.0},
    {20.333333333333336, 28.0, 0.0},
    {20.333333333333336, 28.0, 4.0},
    {20.333333333333336, 28.0, 8.0},
    {20.333333333333336, 28.0, 12.0},
    {20.333333333333336, 28.0, 16.0},
    {20.333333333333336, 28.0, 20.0},
    {20.333333333333336, 28.0, 24.0},
    {20.333333333333336, 28.0, 28.0},
    {22.000000000000004, 0.0, 0.0},
    {22.000000000000004, 0.0, 4.0},
    {22.000000000000004, 0.0, 8.0},
    {22.000000000000004, 0.0, 12.0},
    {22.000000000000004, 0.0, 16.0},
    {22.000000000000004, 0.0, 20.0},
    {22.000000000000004, 0.0, 24.0},
    {22.000000000000004, 0.0, 28.0},
    {22.000000000000004, 4.0, 0.0},
    {22.000000000000004, 4.0, 4.0},
    {22.000000000000004, 4.0, 8.0},
    {22.000000000000004, 4.0, 12.0},
    {22.000000000000004, 4.0, 16.0},
    {22.000000000000004, 4.0, 20.0},
    {22.000000000000004, 4.0, 24.0},
    {22.000000000000004, 4.0, 28.0},
    {22.000000000000004, 8.0, 0.0},
    {22.000000000000004, 8.0, 4.0},
    {22.000000000000004, 8.0, 8.0},
    {22.000000000000004, 8.0, 12.0},
    {22.000000000000004, 8.0, 16.0},
    {22.000000000000004, 8.0, 20.0},
    {22.000000000000004, 8.0, 24.0},
    {22.000000000000004, 8.0, 28.0},
    {22.000000000000004, 12.0, 0.0},
    {22.000000000000004, 12.0, 4.0},
    {22.000000000000004, 12.0, 8.0},
    {22.000000000000004, 12.0, 12.0},
    {22.000000000000004, 12.0, 16.0},
    {22.000000000000004, 12.0, 20.0},
    {22.000000000000004, 12.0, 24.0},
    {22.000000000000004, 12.0, 28.0},
    {22.000000000000004, 16.0, 0.0},
    {22.000000000000004, 16.0, 4.0},
    {22.000000000000004, 16.0, 8.0},
    {22.000000000000004, 16.0, 12.0},
    {22.000000000000004, 16.0, 16.0},
    {22.000000000000004, 16.0, 20.0},
    {22.000000000000004, 16.0, 24.0},
    {22.000000000000004, 16.0, 28.0},
    {22.000000000000004, 20.0, 0.0},
    {22.000000000000004, 20.0, 4.0},
    {22.000000000000004, 20.0, 8.0},
    {22.000000000000004, 20.0, 12.0},
    {22.000000000000004, 20.0, 16.0},
    {22.000000000000004, 20.0, 20.0},
    {22.000000000000004, 20.0, 24.0},
    {22.000000000000004, 20.0, 28.0},
    {22.000000000000004, 24.0, 0.0},
    {22.000000000000004, 24.0, 4.0},
    {22.000000000000004, 24.0, 8.0},
    {22.000000000000004, 24.0, 12.0},
    {22.000000000000004, 24.0, 16.0},
    {22.000000000000004, 24.0, 20.0},
    {22.000000000000004, 24.0, 24.0},
    {22.000000000000004, 24.0, 28.0},
    {22.000000000000004, 28.0, 0.0},
    {22.000000000000004, 28.0, 4.0},
    {22.000000000000004, 28.0, 8.0},
    {22.000000000000004, 28.0, 12.0},
    {22.000000000000004, 28.0, 16.0},
    {22.000000000000004, 28.0, 20.0},
    {22.000000000000004, 28.0, 24.0},
    {22.000000000000004, 28.0, 28.0},
    {28.66666666666667, 0.0, 0.0},
    {28.66666666666667, 0.0, 4.0},
    {28.66666666666667, 0.0, 8.0},
    {28.66666666666667, 0.0, 12.0},
    {28.66666666666667, 0.0, 16.0},
    {28.66666666666667, 0.0, 20.0},
    {28.66666666666667, 0.0, 24.0},
    {28.66666666666667, 0.0, 28.0},
    {28.66666666666667, 4.0, 0.0},
    {28.66666666666667, 4.0, 4.0},
    {28.66666666666667, 4.0, 8.0},
    {28.66666666666667, 4.0, 12.0},
    {28.66666666666667, 4.0, 16.0},
    {28.66666666666667, 4.0, 20.0},
    {28.66666666666667, 4.0, 24.0},
    {28.66666666666667, 4.0, 28.0},
    {28.66666666666667, 8.0, 0.0},
    {28.66666666666667, 8.0, 4.0},
    {28.66666666666667, 8.0, 8.0},
    {28.66666666666667, 8.0, 12.0},
    {28.66666666666667, 8.0, 16.0},
    {28.66666666666667, 8.0, 20.0},
    {28.66666666666667, 8.0, 24.0},
    {28.66666666666667, 8.0, 28.0},
    {28.66666666666667, 12.0, 0.0},
    {28.66666666666667, 12.0, 4.0},
    {28.66666666666667, 12.0, 8.0},
    {28.66666666666667, 12.0, 12.0},
    {28.66666666666667, 12.0, 16.0},
    {28.66666666666667, 12.0, 20.0},
    {28.66666666666667, 12.0, 24.0},
    {28.66666666666667, 12.0, 28.0},
    {28.66666666666667, 16.0, 0.0},
    {28.66666666666667, 16.0, 4.0},
    {28.66666666666667, 16.0, 8.0},
    {28.66666666666667, 16.0, 12.0},
    {28.66666666666667, 16.0, 16.0},
    {28.66666666666667, 16.0, 20.0},
    {28.66666666666667, 16.0, 24.0},
    {28.66666666666667, 16.0, 28.0},
    {28.66666666666667, 20.0, 0.0},
    {28.66666666666667, 20.0, 4.0},
    {28.66666666666667, 20.0, 8.0},
    {28.66666666666667, 20.0, 12.0},
    {28.66666666666667, 20.0, 16.0},
    {28.66666666666667, 20.0, 20.0},
    {28.66666666666667, 20.0, 24.0},
    {28.66666666666667, 20.0, 28.0},
    {28.66666666666667, 24.0, 0.0},
    {28.66666666666667, 24.0, 4.0},
    {28.66666666666667, 24.0, 8.0},
    {28.66666666666667, 24.0, 12.0},
    {28.66666666666667, 24.0, 16.0},
    {28.66666666666667, 24.0, 20.0},
    {28.66666666666667, 24.0, 24.0},
    {28.66666666666667, 24.0, 28.0},
    {28.66666666666667, 28.0, 0.0},
    {28.66666666666667, 28.0, 4.0},
    {28.66666666666667, 28.0, 8.0},
    {28.66666666666667, 28.0, 12.0},
    {28.66666666666667, 28.0, 16.0},
    {28.66666666666667, 28.0, 20.0},
    {28.66666666666667, 28.0, 24.0},
    {28.66666666666667, 28.0, 28.0},
    {35.333333333333336, 0.0, 0.0},
    {35.333333333333336, 0.0, 4.0},
    {35.333333333333336, 0.0, 8.0},
    {35.333333333333336, 0.0, 12.0},
    {35.333333333333336, 0.0, 16.0},
    {35.333333333333336, 0.0, 20.0},
    {35.333333333333336, 0.0, 24.0},
    {35.333333333333336, 0.0, 28.0},
    {35.333333333333336, 4.0, 0.0},
    {35.333333333333336, 4.0, 4.0},
    {35.333333333333336, 4.0, 8.0},
    {35.333333333333336, 4.0, 12.0},
    {35.333333333333336, 4.0, 16.0},
    {35.333333333333336, 4.0, 20.0},
    {35.333333333333336, 4.0, 24.0},
    {35.333333333333336, 4.0, 28.0},
    {35.333333333333336, 8.0, 0.0},
    {35.333333333333336, 8.0, 4.0},
    {35.333333333333336, 8.0, 8.0},
    {35.333333333333336, 8.0, 12.0},
    {35.333333333333336, 8.0, 16.0},
    {35.333333333333336, 8.0, 20.0},
    {35.333333333333336, 8.0, 24.0},
    {35.333333333333336, 8.0, 28.0},
    {35.333333333333336, 12.0, 0.0},
    {35.333333333333336, 12.0, 4.0},
    {35.333333333333336, 12.0, 8.0},
    {35.333333333333336, 12.0, 12.0},
    {35.333333333333336, 12.0, 16.0},
    {35.333333333333336, 12.0, 20.0},
    {35.333333333333336, 12.0, 24.0},
    {35.333333333333336, 12.0, 28.0},
    {35.333333333333336, 16.0, 0.0},
    {35.333333333333336, 16.0, 4.0},
    {35.333333333333336, 16.0, 8.0},
    {35.333333333333336, 16.0, 12.0},
    {35.333333333333336, 16.0, 16.0},
    {35.333333333333336, 16.0, 20.0},
    {35.333333333333336, 16.0, 24.0},
    {35.333333333333336, 16.0, 28.0},
    {35.333333333333336, 20.0, 0.0},
    {35.333333333333336, 20.0, 4.0},
    {35.333333333333336, 20.0, 8.0},
    {35.333333333333336, 20.0, 12.0},
    {35.333333333333336, 20.0, 16.0},
    {35.333333333333336, 20.0, 20.0},
    {35.333333333333336, 20.0, 24.0},
    {35.333333333333336, 20.0, 28.0},
    {35.333333333333336, 24.0, 0.0},
    {35.333333333333336, 24.0, 4.0},
    {35.333333333333336, 24.0, 8.0},
    {35.333333333333336, 24.0, 12.0},
    {35.333333333333336, 24.0, 16.0},
    {35.333333333333336, 24.0, 20.0},
    {35.333333333333336, 24.0, 24.0},
    {35.333333333333336, 24.0, 28.0},
    {35.333333333333336, 28.0, 0.0},
    {35.333333333333336, 28.0, 4.0},
    {35.333333333333336, 28.0, 8.0},
    {35.333333333333336, 28.0, 12.0},
    {35.333333333333336, 28.0, 16.0},
    {35.333333333333336, 28.0, 20.0},
    {35.333333333333336, 28.0, 24.0},
    {35.333333333333336, 28.0, 28.0},
    {42.0, 0.0, 0.0},
    {42.0, 0.0, 4.0},
    {42.0, 0.0, 8.0},
    {42.0, 0.0, 12.0},
    {42.0, 0.0, 16.0},
    {42.0, 0.0, 20.0},
    {42.0, 0.0, 24.0},
    {42.0, 0.0, 28.0},
    {42.0, 4.0, 0.0},
    {42.0, 4.0, 4.0},
    {42.0, 4.0, 8.0},
    {42.0, 4.0, 12.0},
    {42.0, 4.0, 16.0},
    {42.0, 4.0, 20.0},
    {42.0, 4.0, 24.0},
    {42.0, 4.0, 28.0},
    {42.0, 8.0, 0.0},
    {42.0, 8.0, 4.0},
    {42.0, 8.0, 8.0},
    {42.0, 8.0, 12.0},
    {42.0, 8.0, 16.0},
    {42.0, 8.0, 20.0},
    {42.0, 8.0, 24.0},
    {42.0, 8.0, 28.0},
    {42.0, 12.0, 0.0},
    {42.0, 12.0, 4.0},
    {42.0, 12.0, 8.0},
    {42.0, 12.0, 12.0},
    {42.0, 12.0, 16.0},
    {42.0, 12.0, 20.0},
    {42.0, 12.0, 24.0},
    {42.0, 12.0, 28.0},
    {42.0, 16.0, 0.0},
    {42.0, 16.0, 4.0},
    {42.0, 16.0, 8.0},
    {42.0, 16.0, 12.0},
    {42.0, 16.0, 16.0},
    {42.0, 16.0, 20.0},
    {42.0, 16.0, 24.0},
    {42.0, 16.0, 28.0},
    {42.0, 20.0, 0.0},
    {42.0, 20.0, 4.0},
    {42.0, 20.0, 8.0},
    {42.0, 20.0, 12.0},
    {42.0, 20.0, 16.0},
    {42.0, 20.0, 20.0},
    {42.0, 20.0, 24.0},
    {42.0, 20.0, 28.0},
    {42.0, 24.0, 0.0},
    {42.0, 24.0, 4.0},
    {42.0, 24.0, 8.0},
    {42.0, 24.0, 12.0},
    {42.0, 24.0, 16.0},
    {42.0, 24.0, 20.0},
    {42.0, 24.0, 24.0},
    {42.0, 24.0, 28.0},
    {42.0, 28.0, 0.0},
    {42.0, 28.0, 4.0},
    {42.0, 28.0, 8.0},
    {42.0, 28.0, 12.0},
    {42.0, 28.0, 16.0},
    {42.0, 28.0, 20.0},
    {42.0, 28.0, 24.0},
    {42.0, 28.0, 28.0},
    {48.66666666666667, 0.0, 0.0},
    {48.66666666666667, 0.0, 4.0},
    {48.66666666666667, 0.0, 8.0},
    {48.66666666666667, 0.0, 12.0},
    {48.66666666666667, 0.0, 16.0},
    {48.66666666666667, 0.0, 20.0},
    {48.66666666666667, 0.0, 24.0},
    {48.66666666666667, 0.0, 28.0},
    {48.66666666666667, 4.0, 0.0},
    {48.66666666666667, 4.0, 4.0},
    {48.66666666666667, 4.0, 8.0},
    {48.66666666666667, 4.0, 12.0},
    {48.66666666666667, 4.0, 16.0},
    {48.66666666666667, 4.0, 20.0},
    {48.66666666666667, 4.0, 24.0},
    {48.66666666666667, 4.0, 28.0},
    {48.66666666666667, 8.0, 0.0},
    {48.66666666666667, 8.0, 4.0},
    {48.66666666666667, 8.0, 8.0},
    {48.66666666666667, 8.0, 12.0},
    {48.66666666666667, 8.0, 16.0},
    {48.66666666666667, 8.0, 20.0},
    {48.66666666666667, 8.0, 24.0},
    {48.66666666666667, 8.0, 28.0},
    {48.66666666666667, 12.0, 0.0},
    {48.66666666666667, 12.0, 4.0},
    {48.66666666666667, 12.0, 8.0},
    {48.66666666666667, 12.0, 12.0},
    {48.66666666666667, 12.0, 16.0},
    {48.66666666666667, 12.0, 20.0},
    {48.66666666666667, 12.0, 24.0},
    {48.66666666666667, 12.0, 28.0},
    {48.66666666666667, 16.0, 0.0},
    {48.66666666666667, 16.0, 4.0},
    {48.66666666666667, 16.0, 8.0},
    {48.66666666666667, 16.0, 12.0},
    {48.66666666666667, 16.0, 16.0},
    {48.66666666666667, 16.0, 20.0},
    {48.66666666666667, 16.0, 24.0},
    {48.66666666666667, 16.0, 28.0},
    {48.66666666666667, 20.0, 0.0},
    {48.66666666666667, 20.0, 4.0},
    {48.66666666666667, 20.0, 8.0},
    {48.66666666666667, 20.0, 12.0},
    {48.66666666666667, 20.0, 16.0},
    {48.66666666666667, 20.0, 20.0},
    {48.66666666666667, 20.0, 24.0},
    {48.66666666666667, 20.0, 28.0},
    {48.66666666666667, 24.0, 0.0},
    {48.66666666666667, 24.0, 4.0},
    {48.66666666666667, 24.0, 8.0},
    {48.66666666666667, 24.0, 12.0},
    {48.66666666666667, 24.0, 16.0},
    {48.66666666666667, 24.0, 20.0},
    {48.66666666666667, 24.0, 24.0},
    {48.66666666666667, 24.0, 28.0},
    {48.66666666666667, 28.0, 0.0},
    {48.66666666666667, 28.0, 4.0},
    {48.66666666666667, 28.0, 8.0},
    {48.66666666666667, 28.0, 12.0},
    {48.66666666666667, 28.0, 16.0},
    {48.66666666666667, 28.0, 20.0},
    {48.66666666666667, 28.0, 24.0},
    {48.66666666666667, 28.0, 28.0},
    {50.33333333333334, 0.0, 0.0},
    {50.33333333333334, 0.0, 4.0},
    {50.33333333333334, 0.0, 8.0},
    {50.33333333333334, 0.0, 12.0},
    {50.33333333333334, 0.0, 16.0},
    {50.33333333333334, 0.0, 20.0},
    {50.33333333333334, 0.0, 24.0},
    {50.33333333333334, 0.0, 28.0},
    {50.33333333333334, 4.0, 0.0},
    {50.33333333333334, 4.0, 4.0},
    {50.33333333333334, 4.0, 8.0},
    {50.33333333333334, 4.0, 12.0},
    {50.33333333333334, 4.0, 16.0},
    {50.33333333333334, 4.0, 20.0},
    {50.33333333333334, 4.0, 24.0},
    {50.33333333333334, 4.0, 28.0},
    {50.33333333333334, 8.0, 0.0},
    {50.33333333333334, 8.0, 4.0},
    {50.33333333333334, 8.0, 8.0},
    {50.33333333333334, 8.0, 12.0},
    {50.33333333333334, 8.0, 16.0},
    {50.33333333333334, 8.0, 20.0},
    {50.33333333333334, 8.0, 24.0},
    {50.33333333333334, 8.0, 28.0},
    {50.33333333333334, 12.0, 0.0},
    {50.33333333333334, 12.0, 4.0},
    {50.33333333333334, 12.0, 8.0},
    {50.33333333333334, 12.0, 12.0},
    {50.33333333333334, 12.0, 16.0},
    {50.33333333333334, 12.0, 20.0},
    {50.33333333333334, 12.0, 24.0},
    {50.33333333333334, 12.0, 28.0},
    {50.33333333333334, 16.0, 0.0},
    {50.33333333333334, 16.0, 4.0},
    {50.33333333333334, 16.0, 8.0},
    {50.33333333333334, 16.0, 12.0},
    {50.33333333333334, 16.0, 16.0},
    {50.33333333333334, 16.0, 20.0},
    {50.33333333333334, 16.0, 24.0},
    {50.33333333333334, 16.0, 28.0},
    {50.33333333333334, 20.0, 0.0},
    {50.33333333333334, 20.0, 4.0},
    {50.33333333333334, 20.0, 8.0},
    {50.33333333333334, 20.0, 12.0},
    {50.33333333333334, 20.0, 16.0},
    {50.33333333333334, 20.0, 20.0},
    {50.33333333333334, 20.0, 24.0},
    {50.33333333333334, 20.0, 28.0},
    {50.33333333333334, 24.0, 0.0},
    {50.33333333333334, 24.0, 4.0},
    {50.33333333333334, 24.0, 8.0},
    {50.33333333333334, 24.0, 12.0},
    {50.33333333333334, 24.0, 16.0},
    {50.33333333333334, 24.0, 20.0},
    {50.33333333333334, 24.0, 24.0},
    {50.33333333333334, 24.0, 28.0},
    {50.33333333333334, 28.0, 0.0},
    {50.33333333333334, 28.0, 4.0},
    {50.33333333333334, 28.0, 8.0},
    {50.33333333333334, 28.0, 12.0},
    {50.33333333333334, 28.0, 16.0},
    {50.33333333333334, 28.0, 20.0},
    {50.33333333333334, 28.0, 24.0},
    {50.33333333333334, 28.0, 28.0},
}};

void TestReferenceLayout() {
  using gufo::minimax_h3::ReferenceKind;
  using gufo::minimax_h3::ReferencePlacement;
  using gufo::minimax_h3::SegmentKind;
  std::string error;
  const GenerationGeometry geometry = Geometry(256, 256, 22);
  const std::array references = {
      ReferencePlacement{.kind = ReferenceKind::kImage,
                         .latent_frames = 1,
                         .latent_height = 4,
                         .latent_width = 6},
      ReferencePlacement{.kind = ReferenceKind::kVideo,
                         .latent_frames = 2,
                         .latent_height = 4,
                         .latent_width = 4,
                         .audio_latent_frames = 3},
      ReferencePlacement{.kind = ReferenceKind::kAudio,
                         .audio_latent_frames = 5}};
  const auto layout = gufo::minimax_h3::BuildReferenceLayout(
      6, geometry, {}, {}, references, &error);
  CHECK(layout.has_value());
  if (!layout.has_value()) {
    return;
  }
  const auto compare = [&](SegmentKind kind, const auto& expected) {
    for (const auto& segment : layout->segments) {
      if (segment.kind != kind) {
        continue;
      }
      CHECK(segment.end - segment.begin == expected.size());
      if (segment.end - segment.begin != expected.size()) {
        return;
      }
      for (std::size_t row = 0; row < expected.size(); ++row) {
        const auto& got = layout->positions[segment.begin + row];
        CHECK(std::fabs(got.temporal - expected[row][0]) < 1e-9 &&
              std::fabs(got.height - expected[row][1]) < 1e-9 &&
              std::fabs(got.width - expected[row][2]) < 1e-9);
      }
      return;
    }
    CHECK(false);
  };
  compare(SegmentKind::kVideoCondition, kRef_ref_img);
  compare(SegmentKind::kAudioCondition, kRef_ref_audio);
  compare(SegmentKind::kAudioTarget, kRef_audio);
  compare(SegmentKind::kVideoTarget, kRef_video);
  CHECK(gufo::minimax_h3::ReferenceTimeSpan(references[1]) ==
        std::max(3.0, 5.0 / 3.0 * 5.0));
}

}  // namespace

int main() {
  TestGeometry();
  TestSchedules();
  TestPiFlowSchedules();
  TestAudioKeepRows();
  TestLayouts();
  TestReferenceLayout();
  TestPacking();
  TestNoise();
  TestReuseAndEulerPlan();
  if (failures != 0) {
    std::cerr << failures << " MiniMax H3 sampling checks failed\n";
    return 1;
  }
  std::cout << "MiniMax H3 geometry/layout/schedule/RNG checks passed\n";
  return 0;
}
