// Host geometry, packing, schedule, and RNG behavior adapted from antirez/h3.c
// h3_host.c and h3_dit.c at 8974cc055ea9c02fcd14cc27dfda3e1027c05153
// (MIT). The C++ ownership model and ROCm integration are independent code.

#include "src/models/minimax_h3/sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

#include "src/models/minimax_h3/sha256.hpp"

namespace gufo::minimax_h3 {
namespace {

constexpr std::array<int, 5> kFramesPerToken = {1, 4, 4, 4, 4};
constexpr double kFrameRescale = 5.0 / 3.0;
constexpr std::uint32_t kDitModalities = 3;

float ShiftSigma(float base, float shift) noexcept {
  // Diffusers evaluates these as distinct eager float32 tensor operations.
  // Volatile temporaries prevent the host compiler from contracting the
  // denominator multiply/add into an FMA.
  const volatile float numerator = shift * base;
  const volatile float shifted_offset = (shift - 1.0F) * base;
  const volatile float denominator = 1.0F + shifted_offset;
  const volatile float result = numerator / denominator;
  return result;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool CheckedMultiply(std::size_t left, std::size_t right, std::size_t* output) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    return false;
  }
  *output = left * right;
  return true;
}

bool VideoShape(int channels, int time, int height, int width,
                std::size_t* elements) {
  if (channels < 1 || time < 1 || height < 2 || width < 2 || height % 2 != 0 ||
      width % 2 != 0) {
    return false;
  }
  std::size_t count = 0;
  std::size_t partial = 0;
  if (!CheckedMultiply(static_cast<std::size_t>(channels),
                       static_cast<std::size_t>(time), &partial) ||
      !CheckedMultiply(partial, static_cast<std::size_t>(height), &partial) ||
      !CheckedMultiply(partial, static_cast<std::size_t>(width), &count)) {
    return false;
  }
  *elements = count;
  return true;
}

std::vector<Position3D> FrameGrid(int latent_height, int latent_width) {
  const std::size_t rows = static_cast<std::size_t>(latent_height / 2);
  const std::size_t columns = static_cast<std::size_t>(latent_width / 2);
  std::vector<Position3D> grid(rows * columns);
  const double area =
      std::sqrt(static_cast<double>(latent_height) * latent_width);
  const double ratio_height = latent_height / area;
  const double ratio_width = latent_width / area;
  const double step_height = ratio_height / static_cast<double>(rows);
  const double step_width = ratio_width / static_cast<double>(columns);
  const double base_height = (1.0 - ratio_height) / 2.0;
  const double base_width = (1.0 - ratio_width) / 2.0;
  std::size_t offset = 0;
  for (std::size_t row = 0; row < rows; ++row) {
    const double height =
        (static_cast<double>(row) * step_height + base_height) * 32.0;
    for (std::size_t column = 0; column < columns; ++column) {
      const double width =
          (static_cast<double>(column) * step_width + base_width) * 32.0;
      grid[offset++] = {0.0, height, width};
    }
  }
  return grid;
}

void AppendLittleEndian(std::vector<unsigned char>* output,
                        std::uint64_t value) {
  for (unsigned int shift = 0; shift < 64; shift += 8) {
    output->push_back(static_cast<unsigned char>((value >> shift) & 0xFFU));
  }
}

void AppendString(std::vector<unsigned char>* output, std::string_view value) {
  output->insert(output->end(), value.begin(), value.end());
}

}  // namespace

int AlignFrameCount(int requested_frames) noexcept {
  int value = std::max(requested_frames, 5);
  int remainder = (value - 5) % 17;
  if (remainder < 0) {
    remainder += 17;
  }
  if (remainder != 0) {
    value += 17 - remainder;
  }
  return value;
}

int VideoLatentFrameCount(int frame_count) noexcept {
  if (frame_count <= 5) {
    return 2;
  }
  return ((frame_count - 5) / 17) * 5 + 2;
}

int VideoEncoderLatentFrameCount(int frame_count) noexcept {
  return frame_count > 0 ? (frame_count + 3) / 4 : 0;
}

std::optional<GenerationGeometry> ResolveGenerationGeometry(
    int width, int height, int requested_frames, std::string* error) {
  if (width < kH3CanvasMultiple || height < kH3CanvasMultiple ||
      width % kH3CanvasMultiple != 0 || height % kH3CanvasMultiple != 0) {
    SetError(error,
             "MiniMax H3 width and height must be multiples of 32 and at "
             "least 32");
    return std::nullopt;
  }
  if (static_cast<std::int64_t>(width) * height > kH3MaximumPixels) {
    SetError(error,
             "MiniMax H3 canvas exceeds the released 768*1344 pixel limit");
    return std::nullopt;
  }
  if (requested_frames < 5 || requested_frames > kH3MaximumFrames) {
    SetError(error,
             "MiniMax H3 requested frame count must be in the released "
             "5..345 range");
    return std::nullopt;
  }
  const int frames = AlignFrameCount(requested_frames);
  if (frames > kH3MaximumFrames) {
    SetError(error,
             "MiniMax H3 aligned frame count exceeds the released 15-second "
             "limit (345 aligned frames)");
    return std::nullopt;
  }
  GenerationGeometry geometry;
  geometry.width = width;
  geometry.height = height;
  geometry.latent_width = width / kH3VaeSpatialRatio;
  geometry.latent_height = height / kH3VaeSpatialRatio;
  geometry.temporal.frames = frames;
  geometry.temporal.video_latent_frames = VideoLatentFrameCount(frames);
  geometry.temporal.audio_latent_frames = static_cast<int>(
      std::llround(static_cast<double>(frames) * kH3AudioLatentFramesPerSecond /
                   kH3FramesPerSecond));
  return geometry;
}

std::optional<SigmaSchedule> BuildServingSchedule(int evaluations,
                                                  std::string* error,
                                                  float video_shift,
                                                  float audio_shift) {
  if (evaluations < 2 || evaluations > kH3MaximumEvaluations) {
    SetError(error,
             "MiniMax H3 evaluation count must be in the range [2, 1000]");
    return std::nullopt;
  }
  for (const float shift : {video_shift, audio_shift}) {
    if (!(shift >= kH3MinimumSigmaShift && shift <= kH3MaximumSigmaShift)) {
      SetError(error, "MiniMax H3 sigma shift must be in the range [0.01, 100]");
      return std::nullopt;
    }
  }
  SigmaSchedule schedule;
  try {
    schedule.video.resize(static_cast<std::size_t>(evaluations) + 1);
    schedule.audio.resize(static_cast<std::size_t>(evaluations) + 1);
  } catch (const std::bad_alloc&) {
    SetError(error, "out of memory allocating MiniMax H3 sigma schedule");
    return std::nullopt;
  }
  // Match torch.linspace(1, 0, evaluations + 1, dtype=float32), including its
  // halfway split and fused multiply-add rounding. The split computes the
  // second half from the exact endpoint, avoiding accumulated endpoint error.
  const int points = evaluations + 1;
  const int halfway = points / 2;
  const float step = -1.0F / static_cast<float>(evaluations);
  for (int index = 0; index <= evaluations; ++index) {
    const float base =
        index < halfway
            ? std::fma(step, static_cast<float>(index), 1.0F)
            : std::fma(-step, static_cast<float>(evaluations - index), 0.0F);
    schedule.video[static_cast<std::size_t>(index)] =
        ShiftSigma(base, video_shift);
    schedule.audio[static_cast<std::size_t>(index)] =
        ShiftSigma(base, audio_shift);
  }
  schedule.video.back() = 0.0F;
  schedule.audio.back() = 0.0F;
  return schedule;
}

float PiFlowMaxRawT(int adapter_steps) noexcept {
  return adapter_steps == 2 ? kPiFlowMaxRawT2Step : kPiFlowMaxRawT4Step;
}

std::optional<SigmaSchedule> BuildPiFlowSchedule(int evaluations,
                                                 float max_raw_t,
                                                 std::string* error,
                                                 float video_shift,
                                                 float audio_shift,
                                                 float final_step_size_scale) {
  if (evaluations < 2 || evaluations > kPiFlowMaximumEvaluations) {
    SetError(error, "pi-H3 evaluation count must be in the range [2, 16]");
    return std::nullopt;
  }
  if (!(max_raw_t > 0.0F && max_raw_t <= 1.0F) ||
      !(final_step_size_scale > 0.0F && final_step_size_scale <= 1.0F)) {
    SetError(error,
             "pi-H3 max_raw_t and final step scale must be in (0, 1]");
    return std::nullopt;
  }
  for (const float shift : {video_shift, audio_shift}) {
    if (!(shift >= kH3MinimumSigmaShift && shift <= kH3MaximumSigmaShift)) {
      SetError(error, "MiniMax H3 sigma shift must be in the range [0.01, 100]");
      return std::nullopt;
    }
  }
  // numpy.linspace(start, stop, n, dtype=float32) evaluates in float64
  // (start + i * step, the last point exactly `stop`) and casts once.
  const double start = static_cast<double>(max_raw_t);
  const double scale = static_cast<double>(final_step_size_scale);
  const double stop = start * scale / (static_cast<double>(evaluations) - 1.0 + scale);
  const double step = (stop - start) / static_cast<double>(evaluations - 1);
  SigmaSchedule schedule;
  schedule.video.resize(static_cast<std::size_t>(evaluations) + 1);
  schedule.audio.resize(static_cast<std::size_t>(evaluations) + 1);
  for (int index = 0; index < evaluations; ++index) {
    const float raw = static_cast<float>(
        index + 1 == evaluations ? stop
                                 : start + static_cast<double>(index) * step);
    schedule.video[static_cast<std::size_t>(index)] =
        ShiftSigma(raw, video_shift);
    schedule.audio[static_cast<std::size_t>(index)] =
        ShiftSigma(raw, audio_shift);
  }
  schedule.video.back() = 0.0F;
  schedule.audio.back() = 0.0F;
  return schedule;
}

std::optional<std::vector<std::uint8_t>> AudioKeepRows(
    std::span<const float> mask, int source_frames, int frames,
    bool* partial, std::string* error) {
  if (partial != nullptr) {
    *partial = false;
  }
  if (mask.size() < 2 || mask.size() % 2 != 0 ||
      mask.size() > kH3MaximumAudioMaskValues || source_frames < 1 ||
      frames < 1) {
    SetError(error,
             "MiniMax H3 audio mask must be two rows of equal length");
    return std::nullopt;
  }
  const std::size_t width = mask.size() / 2;
  std::vector<std::uint8_t> keep(static_cast<std::size_t>(2 * frames), 0);
  for (int track = 0; track < 2; ++track) {
    const std::span<const float> row =
        mask.subspan(static_cast<std::size_t>(track) * width, width);
    for (int frame = 0; frame < frames && frame < source_frames; ++frame) {
      // torch.nn.functional.interpolate(..., mode="bilinear",
      // align_corners=False) along time.
      const double source = std::max(
          0.0, (frame + 0.5) * static_cast<double>(width) / source_frames -
                   0.5);
      const std::size_t x0 =
          std::min(static_cast<std::size_t>(source), width - 1);
      const std::size_t x1 = std::min(x0 + 1, width - 1);
      const double weight = source - static_cast<double>(x0);
      const double raw = (1.0 - weight) * row[x0] + weight * row[x1];
      if (!(raw >= 0.0 && raw <= 1.0)) {
        SetError(error, "MiniMax H3 audio mask values must be in [0, 1]");
        return std::nullopt;
      }
      const double value = std::ceil(raw * 256.0) / 256.0;
      if (partial != nullptr && value > 0.0 && value < 1.0) {
        *partial = true;
      }
      keep[static_cast<std::size_t>(track * frames + frame)] =
          value < 0.5 ? 1U : 0U;
    }
  }
  return keep;
}

std::optional<TimeRowSchedule> BuildTimeRowSchedule(
    const SigmaSchedule& schedule, std::string* error) {
  const int evaluations = schedule.evaluations();
  if (evaluations < 2 || schedule.audio.size() != schedule.video.size() ||
      evaluations > kH3MaximumEvaluations) {
    SetError(error, "invalid MiniMax H3 sigma schedule");
    return std::nullopt;
  }
  if (schedule.video.back() != 0.0F || schedule.audio.back() != 0.0F) {
    SetError(error, "MiniMax H3 sigma schedule must terminate at zero");
    return std::nullopt;
  }
  for (int step = 0; step < evaluations; ++step) {
    const std::size_t index = static_cast<std::size_t>(step);
    if (!std::isfinite(schedule.video[index]) ||
        !std::isfinite(schedule.audio[index]) ||
        schedule.video[index] <= schedule.video[index + 1] ||
        schedule.audio[index] <= schedule.audio[index + 1] ||
        schedule.video[index] > 1.0F || schedule.audio[index] > 1.0F ||
        schedule.video[index + 1] < 0.0F || schedule.audio[index + 1] < 0.0F) {
      SetError(error, "MiniMax H3 sigma schedule is not finite and decreasing");
      return std::nullopt;
    }
  }
  TimeRowSchedule rows;
  try {
    rows.video_rows.resize(static_cast<std::size_t>(evaluations));
    rows.audio_rows.resize(static_cast<std::size_t>(evaluations));
  } catch (const std::bad_alloc&) {
    SetError(error, "out of memory allocating MiniMax H3 timestep rows");
    return std::nullopt;
  }
  std::uint32_t count = 0;
  for (int step = 0; step < evaluations; ++step) {
    const float video = 1.0F - schedule.video[static_cast<std::size_t>(step)];
    const float audio = 1.0F - schedule.audio[static_cast<std::size_t>(step)];
    if (video == audio) {
      rows.video_rows[static_cast<std::size_t>(step)] = count;
      rows.audio_rows[static_cast<std::size_t>(step)] = count++;
    } else if (video < audio) {
      rows.video_rows[static_cast<std::size_t>(step)] = count++;
      rows.audio_rows[static_cast<std::size_t>(step)] = count++;
    } else {
      rows.audio_rows[static_cast<std::size_t>(step)] = count++;
      rows.video_rows[static_cast<std::size_t>(step)] = count++;
    }
  }
  rows.time_rows = count;
  return rows;
}

void AppendConditionTimeRow(TimeRowSchedule* rows) noexcept {
  if (rows != nullptr &&
      rows->condition_row == TimeRowSchedule::kNoConditionRow) {
    rows->condition_row = rows->time_rows++;
  }
}

void AppendAudioConditionTimeRow(TimeRowSchedule* rows) noexcept {
  if (rows != nullptr &&
      rows->audio_condition_row == TimeRowSchedule::kNoConditionRow) {
    rows->audio_condition_row = rows->time_rows++;
  }
}

std::string_view ToString(SegmentKind kind) noexcept {
  switch (kind) {
    case SegmentKind::kText:
      return "text";
    case SegmentKind::kAudioTarget:
      return "audio";
    case SegmentKind::kVideoTarget:
      return "video";
    case SegmentKind::kVideoCondition:
      return "keyframe";
    case SegmentKind::kAudioCondition:
      return "audio_guide";
  }
  return "unknown";
}

std::optional<PackedLayout> BuildTextOnlyLayout(
    std::size_t text_rows, const GenerationGeometry& geometry,
    std::string* error) {
  return BuildKeyframeLayout(text_rows, geometry, {}, error);
}

int KeyframeAnchorFrame(KeyframeAnchor anchor, int frames) noexcept {
  return anchor == KeyframeAnchor::kFirst ? 0 : std::max(frames - 1, 0);
}

int MaximumAudioGuideFrames(const GenerationGeometry& geometry,
                            int frame) noexcept {
  if (frame < 0 || frame >= geometry.temporal.frames) {
    return 0;
  }
  const double room =
      static_cast<double>(geometry.temporal.audio_latent_frames) -
      kFrameRescale * static_cast<double>(frame);
  return room < 1.0 ? 0 : static_cast<int>(std::floor(room));
}

std::optional<PackedLayout> BuildKeyframeLayout(
    std::size_t text_rows, const GenerationGeometry& geometry,
    std::span<const KeyframeAnchor> anchors, std::string* error) {
  if (anchors.size() > 2) {
    SetError(error, "MiniMax H3 accepts at most a first and a last keyframe");
    return std::nullopt;
  }
  std::vector<int> frames;
  for (const KeyframeAnchor anchor : anchors) {
    frames.push_back(KeyframeAnchorFrame(anchor, geometry.temporal.frames));
  }
  return BuildGuideLayout(text_rows, geometry, frames, {}, error);
}

int GuideClipPixelFrames(int available) noexcept {
  if (available < 5) {
    return 1;
  }
  return 5 + ((available - 5) / 17) * 17;
}

int GuideClipLatentFrames(int pixel_frames) noexcept {
  return pixel_frames <= 1 ? 1 : VideoLatentFrameCount(pixel_frames);
}

std::optional<PackedLayout> BuildGuideLayout(
    std::size_t text_rows, const GenerationGeometry& geometry,
    std::span<const int> keyframe_frames,
    std::span<const AudioGuidePlacement> audio_guides, std::string* error) {
  std::vector<ImageGuidePlacement> images;
  try {
    images.reserve(keyframe_frames.size());
  } catch (const std::bad_alloc&) {
    SetError(error, "out of memory allocating MiniMax H3 guide placements");
    return std::nullopt;
  }
  for (const int frame : keyframe_frames) {
    images.push_back({.frame = frame, .latent_frames = 1, .pixel_frames = 1});
  }
  return BuildImageGuideLayout(text_rows, geometry, images, audio_guides,
                               error);
}

std::optional<PackedLayout> BuildImageGuideLayout(
    std::size_t text_rows, const GenerationGeometry& geometry,
    std::span<const ImageGuidePlacement> image_guides,
    std::span<const AudioGuidePlacement> audio_guides, std::string* error) {
  return BuildReferenceLayout(text_rows, geometry, image_guides, audio_guides,
                              {}, error);
}

double ReferenceTimeSpan(const ReferencePlacement& reference) {
  switch (reference.kind) {
    case ReferenceKind::kImage:
      return 1.0;
    case ReferenceKind::kAudio:
      return static_cast<double>(reference.audio_latent_frames);
    case ReferenceKind::kVideo: {
      double span = 0.0;
      for (int index = 0; index < reference.latent_frames; ++index) {
        span += kFrameRescale *
                kFramesPerToken[static_cast<std::size_t>(index) %
                                kFramesPerToken.size()];
      }
      return std::max(static_cast<double>(reference.audio_latent_frames),
                      span);
    }
  }
  return 0.0;
}

std::optional<PackedLayout> BuildReferenceLayout(
    std::size_t text_rows, const GenerationGeometry& geometry,
    std::span<const ImageGuidePlacement> image_guides,
    std::span<const AudioGuidePlacement> audio_guides,
    std::span<const ReferencePlacement> references, std::string* error) {
  if (text_rows == 0 || text_rows > std::numeric_limits<std::uint32_t>::max() ||
      geometry.width < kH3CanvasMultiple ||
      geometry.height < kH3CanvasMultiple ||
      geometry.width % kH3CanvasMultiple != 0 ||
      geometry.height % kH3CanvasMultiple != 0 ||
      static_cast<std::int64_t>(geometry.width) * geometry.height >
          kH3MaximumPixels ||
      geometry.latent_width != geometry.width / kH3VaeSpatialRatio ||
      geometry.latent_height != geometry.height / kH3VaeSpatialRatio ||
      geometry.temporal.video_latent_frames < 1 ||
      geometry.temporal.audio_latent_frames < 0 ||
      geometry.temporal.frames < 5 ||
      geometry.temporal.frames > kH3MaximumFrames ||
      (geometry.temporal.frames - 5) % 17 != 0 ||
      geometry.temporal.video_latent_frames !=
          VideoLatentFrameCount(geometry.temporal.frames) ||
      geometry.temporal.audio_latent_frames !=
          static_cast<int>(std::llround(
              static_cast<double>(geometry.temporal.frames) *
              kH3AudioLatentFramesPerSecond / kH3FramesPerSecond)) ||
      geometry.latent_height < 2 || geometry.latent_width < 2 ||
      geometry.latent_height % 2 != 0 || geometry.latent_width % 2 != 0) {
    SetError(error, "invalid MiniMax H3 text-only layout geometry");
    return std::nullopt;
  }
  std::size_t frame_rows = 0;
  if (!CheckedMultiply(static_cast<std::size_t>(geometry.latent_height / 2),
                       static_cast<std::size_t>(geometry.latent_width / 2),
                       &frame_rows)) {
    SetError(error, "MiniMax H3 frame row count overflows");
    return std::nullopt;
  }
  std::size_t video_rows = 0;
  std::size_t audio_rows = 0;
  std::size_t condition_rows = 0;
  if (image_guides.size() > kH3MaximumKeyframes ||
      audio_guides.size() > kH3MaximumAudioGuides) {
    SetError(error,
             "MiniMax H3 accepts at most " +
                 std::to_string(kH3MaximumKeyframes) + " image guides and " +
                 std::to_string(kH3MaximumAudioGuides) + " audio guides");
    return std::nullopt;
  }
  std::size_t guide_latent_frames = 0;
  for (const ImageGuidePlacement& guide : image_guides) {
    if (guide.frame < 0 || guide.frame >= geometry.temporal.frames) {
      SetError(error, "MiniMax H3 image guide frame " +
                          std::to_string(guide.frame) +
                          " is outside the video's " +
                          std::to_string(geometry.temporal.frames) + " frames");
      return std::nullopt;
    }
    // A clip is 17k + 5 pixel frames encoded to 5k + 2 latent frames and
    // must end inside the video (the reference's "does not fit" check).
    if (guide.pixel_frames < 1 ||
        (guide.pixel_frames > 1 &&
         (guide.pixel_frames < 5 || (guide.pixel_frames - 5) % 17 != 0)) ||
        guide.latent_frames != GuideClipLatentFrames(guide.pixel_frames) ||
        guide.pixel_frames > geometry.temporal.frames - guide.frame) {
      SetError(error, "a " + std::to_string(guide.pixel_frames) +
                          " frame MiniMax H3 guide clip at frame " +
                          std::to_string(guide.frame) +
                          " does not fit in the video's " +
                          std::to_string(geometry.temporal.frames) + " frames");
      return std::nullopt;
    }
    guide_latent_frames += static_cast<std::size_t>(guide.latent_frames);
  }
  // Reference rows: images and videos at their own latent size, a video's
  // soundtrack and standalone audio as stereo rows.
  std::size_t reference_video_rows = 0;
  std::size_t reference_audio_rows = 0;
  for (const ReferencePlacement& reference : references) {
    if (reference.kind != ReferenceKind::kAudio &&
        (reference.latent_height < 2 || reference.latent_width < 2 ||
         reference.latent_height % 2 != 0 || reference.latent_width % 2 != 0 ||
         reference.latent_frames < 1 ||
         (reference.kind == ReferenceKind::kImage &&
          reference.latent_frames != 1))) {
      SetError(error, "invalid MiniMax H3 reference latent shape");
      return std::nullopt;
    }
    if (reference.audio_latent_frames < 0 ||
        (reference.kind == ReferenceKind::kAudio &&
         reference.audio_latent_frames < 1)) {
      SetError(error, "invalid MiniMax H3 reference audio length");
      return std::nullopt;
    }
    if (reference.kind != ReferenceKind::kAudio) {
      reference_video_rows +=
          static_cast<std::size_t>(reference.latent_height / 2) *
          static_cast<std::size_t>(reference.latent_width / 2) *
          static_cast<std::size_t>(reference.latent_frames);
    }
    reference_audio_rows +=
        2U * static_cast<std::size_t>(reference.audio_latent_frames);
  }
  std::size_t audio_condition_rows = reference_audio_rows;
  for (const AudioGuidePlacement& guide : audio_guides) {
    if (guide.latent_frames < 1 ||
        guide.latent_frames > MaximumAudioGuideFrames(geometry, guide.frame)) {
      SetError(error, "MiniMax H3 audio guide at frame " +
                          std::to_string(guide.frame) +
                          " does not fit in the video's audio track");
      return std::nullopt;
    }
    audio_condition_rows += 2U * static_cast<std::size_t>(guide.latent_frames);
  }
  if (!CheckedMultiply(frame_rows, guide_latent_frames, &condition_rows) ||
      condition_rows >
          std::numeric_limits<std::size_t>::max() - reference_video_rows ||
      condition_rows >
          std::numeric_limits<std::size_t>::max() - audio_condition_rows ||
      text_rows > std::numeric_limits<std::size_t>::max() - condition_rows -
                      audio_condition_rows) {
    SetError(error, "MiniMax H3 guide row count overflows");
    return std::nullopt;
  }
  const std::size_t guide_condition_rows = condition_rows;
  condition_rows += reference_video_rows;
  // The overflow checks below run on text plus conditioning rows.
  text_rows += condition_rows + audio_condition_rows;
  if (!CheckedMultiply(
          frame_rows,
          static_cast<std::size_t>(geometry.temporal.video_latent_frames),
          &video_rows) ||
      !CheckedMultiply(
          2, static_cast<std::size_t>(geometry.temporal.audio_latent_frames),
          &audio_rows) ||
      text_rows > std::numeric_limits<std::size_t>::max() - audio_rows ||
      text_rows + audio_rows >
          std::numeric_limits<std::size_t>::max() - video_rows ||
      text_rows + audio_rows + video_rows >
          std::numeric_limits<std::uint32_t>::max()) {
    SetError(error, "MiniMax H3 packed row count overflows");
    return std::nullopt;
  }
  text_rows -= condition_rows + audio_condition_rows;

  PackedLayout layout;
  layout.text_rows = text_rows;
  layout.condition_rows = condition_rows;
  layout.audio_condition_rows = audio_condition_rows;
  layout.audio_target_rows = audio_rows;
  layout.video_target_rows = video_rows;
  layout.video_latent_frames = geometry.temporal.video_latent_frames;
  layout.latent_height = geometry.latent_height;
  layout.latent_width = geometry.latent_width;
  layout.audio_latent_frames = geometry.temporal.audio_latent_frames;
  try {
    layout.positions.reserve(text_rows + condition_rows + audio_condition_rows +
                             audio_rows + video_rows);
    layout.segments.reserve(5);
    for (std::size_t row = 0; row < text_rows; ++row) {
      layout.positions.push_back({static_cast<double>(row), 0.0, 0.0});
    }
    layout.segments.push_back({0, text_rows, SegmentKind::kText});

    const std::vector<Position3D> frame =
        FrameGrid(geometry.latent_height, geometry.latent_width);
    // The target timeline starts after the references' spans.
    double origin = static_cast<double>(text_rows);
    for (const ReferencePlacement& reference : references) {
      origin += ReferenceTimeSpan(reference);
    }
    // Guides count from the target timeline origin: 5/3 rotary units per
    // pixel frame, one per audio latent frame (the reference's cond_t).
    const auto guide_time = [origin](int frame_index) {
      return origin + kFrameRescale * static_cast<double>(frame_index);
    };
    const auto video_rows_at = [&](const std::vector<Position3D>& grid,
                                   int latent_frames, double start) {
      double time = start;
      for (int index = 0; index < latent_frames; ++index) {
        for (const Position3D& position : grid) {
          layout.positions.push_back({time, position.height, position.width});
        }
        time += kFrameRescale * kFramesPerToken[static_cast<std::size_t>(index) %
                                                kFramesPerToken.size()];
      }
    };
    if (condition_rows != 0) {
      for (const ImageGuidePlacement& guide : image_guides) {
        // The reference's _video_grid(vt, frame, cond_t): latent frame k of
        // the guide starts 5/3 * sum(FRAME_PER_TOKEN[0..k)) after cond_t.
        double time = guide_time(guide.frame);
        for (int index = 0; index < guide.latent_frames; ++index) {
          for (const Position3D& position : frame) {
            layout.positions.push_back(
                {time, position.height, position.width});
          }
          time += kFrameRescale *
                  kFramesPerToken[static_cast<std::size_t>(index) %
                                  kFramesPerToken.size()];
        }
      }
      // Reference images and videos, from the text's end on.
      double cursor = static_cast<double>(text_rows);
      for (const ReferencePlacement& reference : references) {
        if (reference.kind != ReferenceKind::kAudio) {
          video_rows_at(FrameGrid(reference.latent_height,
                                  reference.latent_width),
                        reference.latent_frames, cursor);
        }
        cursor += ReferenceTimeSpan(reference);
      }
      if (layout.positions.size() != text_rows + condition_rows) {
        throw std::logic_error("condition rows differ");
      }
      layout.segments.push_back({text_rows, text_rows + condition_rows,
                                 SegmentKind::kVideoCondition});
    }
    (void)guide_condition_rows;
    const double low_width = frame.front().width;
    const double high_width =
        frame[static_cast<std::size_t>(geometry.latent_width / 2) - 1].width;
    if (audio_condition_rows != 0) {
      for (const AudioGuidePlacement& guide : audio_guides) {
        const double start = guide_time(guide.frame);
        for (const double width : {low_width, high_width}) {
          for (int index = 0; index < guide.latent_frames; ++index) {
            layout.positions.push_back({start + index, 0.0, width});
          }
        }
      }
      // Reference soundtracks (on their video's grid) and standalone audio.
      double cursor = static_cast<double>(text_rows);
      for (const ReferencePlacement& reference : references) {
        if (reference.audio_latent_frames > 0) {
          double low = low_width;
          double high = high_width;
          if (reference.kind == ReferenceKind::kVideo) {
            const std::vector<Position3D> grid =
                FrameGrid(reference.latent_height, reference.latent_width);
            low = grid.front().width;
            high = grid[static_cast<std::size_t>(reference.latent_width / 2) -
                        1].width;
          }
          for (const double width : {low, high}) {
            for (int index = 0; index < reference.audio_latent_frames;
                 ++index) {
              layout.positions.push_back({cursor + index, 0.0, width});
            }
          }
        }
        cursor += ReferenceTimeSpan(reference);
      }
      const std::size_t begin = text_rows + condition_rows;
      layout.segments.push_back(
          {begin, begin + audio_condition_rows, SegmentKind::kAudioCondition});
    }
    const double cursor = origin;
    for (int index = 0; index < geometry.temporal.audio_latent_frames;
         ++index) {
      layout.positions.push_back({cursor + index, 0.0, low_width});
    }
    for (int index = 0; index < geometry.temporal.audio_latent_frames;
         ++index) {
      layout.positions.push_back({cursor + index, 0.0, high_width});
    }
    const std::size_t audio_begin =
        text_rows + condition_rows + audio_condition_rows;
    layout.segments.push_back(
        {audio_begin, audio_begin + audio_rows, SegmentKind::kAudioTarget});

    double time = cursor;
    for (int index = 0; index < geometry.temporal.video_latent_frames;
         ++index) {
      for (const Position3D& position : frame) {
        layout.positions.push_back({time, position.height, position.width});
      }
      time += kFrameRescale * kFramesPerToken[static_cast<std::size_t>(index) %
                                              kFramesPerToken.size()];
    }
    layout.segments.push_back({audio_begin + audio_rows,
                               layout.positions.size(),
                               SegmentKind::kVideoTarget});
  } catch (const std::exception&) {
    SetError(error,
             "MiniMax H3 packed layout cannot be represented or allocated");
    return std::nullopt;
  }
  return layout;
}

std::optional<ImageCanvas> ResolveImageCanvas(int width, int height,
                                              std::int64_t minimum_area,
                                              std::string* error) {
  if (width < 1 || height < 1 || width > kH3ImageMaximumSide ||
      height > kH3ImageMaximumSide) {
    SetError(error, "MiniMax-H3-Image size must be 1.." +
                        std::to_string(kH3ImageMaximumSide) +
                        " pixels per side");
    return std::nullopt;
  }
  if (minimum_area < kH3ImageMinimumAreaFloor ||
      minimum_area > kH3ImageMinimumAreaCeiling) {
    SetError(error, "MiniMax-H3-Image min_generation_area must be within [" +
                        std::to_string(kH3ImageMinimumAreaFloor) + ", " +
                        std::to_string(kH3ImageMinimumAreaCeiling) + "]");
    return std::nullopt;
  }
  const double area = static_cast<double>(width) * height;
  const double scale =
      std::max(1.0, std::sqrt(static_cast<double>(minimum_area) / area));
  // Python's round() rounds half to even, as nearbyint does by default.
  const auto side = [scale](int value) {
    const double units = std::nearbyint(static_cast<double>(value) * scale /
                                        kH3CanvasMultiple);
    return std::max(kH3CanvasMultiple,
                    static_cast<int>(units) * kH3CanvasMultiple);
  };
  ImageCanvas canvas;
  canvas.output_width = width;
  canvas.output_height = height;
  canvas.width = side(width);
  canvas.height = side(height);
  if (canvas.width > kH3ImageMaximumSide ||
      canvas.height > kH3ImageMaximumSide ||
      static_cast<std::int64_t>(canvas.width) * canvas.height >
          kH3ImageMaximumPixels) {
    SetError(error, "MiniMax-H3-Image canvas " + std::to_string(canvas.width) +
                        "x" + std::to_string(canvas.height) +
                        " exceeds the supported area");
    return std::nullopt;
  }
  return canvas;
}

std::optional<GenerationGeometry> ImageGenerationGeometry(
    const ImageCanvas& canvas, std::string* error) {
  if (canvas.width < kH3CanvasMultiple || canvas.height < kH3CanvasMultiple ||
      canvas.width % kH3CanvasMultiple != 0 ||
      canvas.height % kH3CanvasMultiple != 0) {
    SetError(error, "MiniMax-H3-Image canvas must be a multiple of 32");
    return std::nullopt;
  }
  GenerationGeometry geometry;
  geometry.width = canvas.width;
  geometry.height = canvas.height;
  geometry.latent_width = canvas.width / kH3VaeSpatialRatio;
  geometry.latent_height = canvas.height / kH3VaeSpatialRatio;
  geometry.temporal.frames = 1;
  geometry.temporal.video_latent_frames = 1;
  geometry.temporal.audio_latent_frames = 0;
  return geometry;
}

std::optional<PackedLayout> BuildImageTextLayout(std::size_t text_rows,
                                                 int latent_height,
                                                 int latent_width,
                                                 std::string* error) {
  if (text_rows == 0 || latent_height < 2 || latent_width < 2 ||
      latent_height % 2 != 0 || latent_width % 2 != 0 ||
      static_cast<std::int64_t>(latent_height) * latent_width *
              kH3VaeSpatialRatio * kH3VaeSpatialRatio >
          kH3ImageMaximumPixels) {
    SetError(error, "invalid MiniMax-H3-Image layout geometry");
    return std::nullopt;
  }
  const std::size_t image_rows = static_cast<std::size_t>(latent_height / 2) *
                                 static_cast<std::size_t>(latent_width / 2);
  if (text_rows > std::numeric_limits<std::uint32_t>::max() - image_rows) {
    SetError(error, "MiniMax-H3-Image packed row count overflows");
    return std::nullopt;
  }
  PackedLayout layout;
  layout.text_rows = text_rows;
  layout.video_target_rows = image_rows;
  layout.video_latent_frames = 1;
  layout.latent_height = latent_height;
  layout.latent_width = latent_width;
  try {
    layout.positions.reserve(text_rows + image_rows);
    for (std::size_t row = 0; row < text_rows; ++row) {
      layout.positions.push_back({static_cast<double>(row), 0.0, 0.0});
    }
    const double time = static_cast<double>(text_rows);
    for (const Position3D& position : FrameGrid(latent_height, latent_width)) {
      layout.positions.push_back({time, position.height, position.width});
    }
    layout.segments = {
        {0, text_rows, SegmentKind::kText},
        {text_rows, text_rows, SegmentKind::kAudioTarget},
        {text_rows, text_rows + image_rows, SegmentKind::kVideoTarget},
    };
  } catch (const std::exception&) {
    SetError(error, "MiniMax-H3-Image layout cannot be allocated");
    return std::nullopt;
  }
  return layout;
}

std::optional<PackedLayout> BuildImageEditLayout(
    std::size_t text_rows, std::span<const ReferencePlacement> references,
    int latent_height, int latent_width, std::string* error) {
  if (references.empty()) {
    return BuildImageTextLayout(text_rows, latent_height, latent_width, error);
  }
  if (references.size() > kH3ImageMaximumReferences) {
    SetError(error, "MiniMax-H3-Image takes at most " +
                        std::to_string(kH3ImageMaximumReferences) +
                        " reference images");
    return std::nullopt;
  }
  auto layout =
      BuildImageTextLayout(text_rows, latent_height, latent_width, error);
  if (!layout) {
    return std::nullopt;
  }
  std::size_t condition_rows = 0;
  for (const ReferencePlacement& reference : references) {
    if (reference.kind != ReferenceKind::kImage ||
        reference.latent_frames != 1 || reference.audio_latent_frames != 0 ||
        reference.latent_height < 2 || reference.latent_width < 2 ||
        reference.latent_height % 2 != 0 || reference.latent_width % 2 != 0 ||
        static_cast<std::int64_t>(reference.latent_height) *
                reference.latent_width * kH3VaeSpatialRatio *
                kH3VaeSpatialRatio >
            kH3ImageMaximumPixels) {
      SetError(error, "invalid MiniMax-H3-Image reference geometry");
      return std::nullopt;
    }
    condition_rows += static_cast<std::size_t>(reference.latent_height / 2) *
                      static_cast<std::size_t>(reference.latent_width / 2);
  }
  const std::size_t image_rows = layout->video_target_rows;
  if (condition_rows >
      std::numeric_limits<std::uint32_t>::max() - text_rows - image_rows) {
    SetError(error, "MiniMax-H3-Image packed row count overflows");
    return std::nullopt;
  }
  try {
    std::vector<Position3D> positions;
    positions.reserve(text_rows + condition_rows + image_rows);
    positions.insert(positions.end(), layout->positions.begin(),
                     layout->positions.begin() +
                         static_cast<std::ptrdiff_t>(text_rows));
    // Every image is one frame on the rotary clock that starts where the
    // text ends: one integer slot per reference, then the generated image.
    double time = static_cast<double>(text_rows);
    for (const ReferencePlacement& reference : references) {
      for (const Position3D& position :
           FrameGrid(reference.latent_height, reference.latent_width)) {
        positions.push_back({time, position.height, position.width});
      }
      time += 1.0;
    }
    for (std::size_t row = text_rows; row < layout->positions.size(); ++row) {
      const Position3D& position = layout->positions[row];
      positions.push_back({time, position.height, position.width});
    }
    const std::size_t target = text_rows + condition_rows;
    layout->positions = std::move(positions);
    layout->condition_rows = condition_rows;
    layout->segments = {
        {0, text_rows, SegmentKind::kText},
        {text_rows, target, SegmentKind::kVideoCondition},
        {target, target, SegmentKind::kAudioTarget},
        {target, target + image_rows, SegmentKind::kVideoTarget},
    };
  } catch (const std::exception&) {
    SetError(error, "MiniMax-H3-Image layout cannot be allocated");
    return std::nullopt;
  }
  return layout;
}

std::optional<SigmaSchedule> BuildProvidedSchedule(
    std::span<const float> sigmas, std::string* error) {
  if (sigmas.size() < 3 || sigmas.size() > kH3MaximumEvaluations + 1U ||
      sigmas.front() != 1.0F || sigmas.back() != 0.0F) {
    SetError(error, "a provided MiniMax H3 sigma grid must run from 1 to 0");
    return std::nullopt;
  }
  for (std::size_t index = 0; index + 1 < sigmas.size(); ++index) {
    if (!std::isfinite(sigmas[index]) || sigmas[index] <= sigmas[index + 1]) {
      SetError(error, "a provided MiniMax H3 sigma grid must decrease");
      return std::nullopt;
    }
  }
  SigmaSchedule schedule;
  schedule.video.assign(sigmas.begin(), sigmas.end());
  schedule.audio = schedule.video;
  return schedule;
}

std::optional<std::vector<std::uint32_t>> BuildModulationRowMap(
    const TimeRowSchedule& time_rows, int step, const PackedLayout& layout,
    std::span<const std::uint8_t> text_tags, std::string* error) {
  if (step < 0 ||
      static_cast<std::size_t>(step) >= time_rows.video_rows.size() ||
      time_rows.video_rows.size() != time_rows.audio_rows.size() ||
      layout.positions.empty() ||
      layout.segments.size() !=
          3U + (layout.condition_rows == 0 ? 0U : 1U) +
              (layout.audio_condition_rows == 0 ? 0U : 1U) ||
      (!text_tags.empty() && text_tags.size() != layout.text_rows)) {
    SetError(error, "invalid MiniMax H3 modulation row-map arguments");
    return std::nullopt;
  }
  std::vector<std::uint32_t> rows;
  try {
    rows.resize(layout.rows());
  } catch (const std::bad_alloc&) {
    SetError(error, "out of memory allocating MiniMax H3 modulation row map");
    return std::nullopt;
  }
  std::size_t text_index = 0;
  for (const LayoutSegment& segment : layout.segments) {
    if (segment.begin > segment.end || segment.end > rows.size()) {
      SetError(error, "MiniMax H3 layout has invalid segment bounds");
      return std::nullopt;
    }
    std::uint32_t time_row = 0;
    std::uint32_t modality = 0;
    switch (segment.kind) {
      case SegmentKind::kText:
        time_row = time_rows.video_rows[static_cast<std::size_t>(step)];
        for (std::size_t row = segment.begin; row < segment.end; ++row) {
          const std::uint32_t tag =
              text_tags.empty() ? 1U : text_tags[text_index];
          if (tag >= kDitModalities) {
            SetError(error, "MiniMax H3 text tag is outside [0, 2]");
            return std::nullopt;
          }
          rows[row] = time_row * kDitModalities + tag;
          ++text_index;
        }
        continue;
      case SegmentKind::kAudioTarget:
        time_row = time_rows.audio_rows[static_cast<std::size_t>(step)];
        modality = 2;
        break;
      case SegmentKind::kVideoTarget:
        time_row = time_rows.video_rows[static_cast<std::size_t>(step)];
        modality = 0;
        break;
      case SegmentKind::kVideoCondition:
        if (time_rows.condition_row == TimeRowSchedule::kNoConditionRow) {
          SetError(error, "MiniMax H3 keyframe rows need a condition time row");
          return std::nullopt;
        }
        time_row = time_rows.condition_row;
        modality = 0;
        break;
      case SegmentKind::kAudioCondition:
        if (time_rows.audio_condition_row == TimeRowSchedule::kNoConditionRow) {
          SetError(error,
                   "MiniMax H3 audio guide rows need a condition time row");
          return std::nullopt;
        }
        time_row = time_rows.audio_condition_row;
        modality = 2;
        break;
    }
    const std::uint32_t modulation = time_row * kDitModalities + modality;
    std::fill(rows.begin() + static_cast<std::ptrdiff_t>(segment.begin),
              rows.begin() + static_cast<std::ptrdiff_t>(segment.end),
              modulation);
  }
  if (text_index != layout.text_rows) {
    SetError(error, "MiniMax H3 text segment length changed unexpectedly");
    return std::nullopt;
  }
  return rows;
}

std::string PackedLayoutSha256(const PackedLayout& layout) {
  std::vector<unsigned char> bytes;
  bytes.reserve(128 + layout.segments.size() * 24 +
                layout.positions.size() * 24);
  AppendString(&bytes, "gufo.minimax-h3-layout.v1");
  AppendLittleEndian(&bytes, layout.text_rows);
  AppendLittleEndian(&bytes, layout.audio_target_rows);
  AppendLittleEndian(&bytes, layout.video_target_rows);
  AppendLittleEndian(&bytes,
                     static_cast<std::uint64_t>(layout.video_latent_frames));
  AppendLittleEndian(&bytes, static_cast<std::uint64_t>(layout.latent_height));
  AppendLittleEndian(&bytes, static_cast<std::uint64_t>(layout.latent_width));
  AppendLittleEndian(&bytes,
                     static_cast<std::uint64_t>(layout.audio_latent_frames));
  AppendLittleEndian(&bytes, layout.segments.size());
  for (const LayoutSegment& segment : layout.segments) {
    AppendLittleEndian(&bytes, segment.begin);
    AppendLittleEndian(&bytes, segment.end);
    AppendLittleEndian(&bytes, static_cast<std::uint8_t>(segment.kind));
  }
  AppendLittleEndian(&bytes, layout.positions.size());
  for (const Position3D& position : layout.positions) {
    AppendLittleEndian(&bytes, std::bit_cast<std::uint64_t>(position.temporal));
    AppendLittleEndian(&bytes, std::bit_cast<std::uint64_t>(position.height));
    AppendLittleEndian(&bytes, std::bit_cast<std::uint64_t>(position.width));
  }
  return Sha256(bytes);
}

std::string ModulationRowMapSha256(std::span<const std::uint32_t> rows) {
  std::vector<unsigned char> bytes;
  bytes.reserve(32 + rows.size() * 4);
  AppendString(&bytes, "gufo.minimax-h3-row-map.v1");
  AppendLittleEndian(&bytes, rows.size());
  for (const std::uint32_t row : rows) {
    for (unsigned int shift = 0; shift < 32; shift += 8) {
      bytes.push_back(static_cast<unsigned char>((row >> shift) & 0xFFU));
    }
  }
  return Sha256(bytes);
}

bool PatchifyVideo(std::span<const float> latent, int channels, int time,
                   int height, int width, std::span<float> rows,
                   std::string* error) {
  std::size_t elements = 0;
  if (!VideoShape(channels, time, height, width, &elements) ||
      latent.size() != elements || rows.size() != elements) {
    SetError(error, "invalid MiniMax H3 video patchify geometry");
    return false;
  }
  std::size_t output = 0;
  for (int t = 0; t < time; ++t) {
    for (int h = 0; h < height; h += 2) {
      for (int w = 0; w < width; w += 2) {
        for (int channel = 0; channel < channels; ++channel) {
          for (int delta_h = 0; delta_h < 2; ++delta_h) {
            for (int delta_w = 0; delta_w < 2; ++delta_w) {
              const std::size_t input =
                  (((static_cast<std::size_t>(channel) * time + t) * height +
                    static_cast<std::size_t>(h + delta_h)) *
                       width +
                   static_cast<std::size_t>(w + delta_w));
              rows[output++] = latent[input];
            }
          }
        }
      }
    }
  }
  return output == rows.size();
}

bool UnpatchifyVideo(std::span<const float> rows, int channels, int time,
                     int height, int width, std::span<float> latent,
                     std::string* error) {
  std::size_t elements = 0;
  if (!VideoShape(channels, time, height, width, &elements) ||
      latent.size() != elements || rows.size() != elements) {
    SetError(error, "invalid MiniMax H3 video unpatchify geometry");
    return false;
  }
  std::size_t input = 0;
  for (int t = 0; t < time; ++t) {
    for (int h = 0; h < height; h += 2) {
      for (int w = 0; w < width; w += 2) {
        for (int channel = 0; channel < channels; ++channel) {
          for (int delta_h = 0; delta_h < 2; ++delta_h) {
            for (int delta_w = 0; delta_w < 2; ++delta_w) {
              const std::size_t output =
                  (((static_cast<std::size_t>(channel) * time + t) * height +
                    static_cast<std::size_t>(h + delta_h)) *
                       width +
                   static_cast<std::size_t>(w + delta_w));
              latent[output] = rows[input++];
            }
          }
        }
      }
    }
  }
  return input == rows.size();
}

bool PackAudio(std::span<const float> latent, int channels, int time,
               std::span<float> rows, std::string* error) {
  std::size_t elements = 0;
  std::size_t stereo_time = 0;
  if (channels < 1 || time < 1 ||
      !CheckedMultiply(2, static_cast<std::size_t>(time), &stereo_time) ||
      !CheckedMultiply(static_cast<std::size_t>(channels), stereo_time,
                       &elements) ||
      latent.size() != elements || rows.size() != elements) {
    SetError(error, "invalid MiniMax H3 audio pack geometry");
    return false;
  }
  std::size_t output = 0;
  for (int stream = 0; stream < 2; ++stream) {
    for (int t = 0; t < time; ++t) {
      for (int channel = 0; channel < channels; ++channel) {
        const std::size_t input =
            (static_cast<std::size_t>(channel) * 2 + stream) * time + t;
        rows[output++] = latent[input];
      }
    }
  }
  return output == rows.size();
}

bool UnpackAudio(std::span<const float> rows, int channels, int time,
                 std::span<float> latent, std::string* error) {
  std::size_t elements = 0;
  std::size_t stereo_time = 0;
  if (channels < 1 || time < 1 ||
      !CheckedMultiply(2, static_cast<std::size_t>(time), &stereo_time) ||
      !CheckedMultiply(static_cast<std::size_t>(channels), stereo_time,
                       &elements) ||
      latent.size() != elements || rows.size() != elements) {
    SetError(error, "invalid MiniMax H3 audio unpack geometry");
    return false;
  }
  std::size_t input = 0;
  for (int stream = 0; stream < 2; ++stream) {
    for (int t = 0; t < time; ++t) {
      for (int channel = 0; channel < channels; ++channel) {
        const std::size_t output =
            (static_cast<std::size_t>(channel) * 2 + stream) * time + t;
        latent[output] = rows[input++];
      }
    }
  }
  return input == rows.size();
}

NormalRng::NormalRng(std::uint64_t seed) noexcept
    : increment_((seed << 1U) | 1U) {
  (void)NextU32();
  state_ += seed ^ UINT64_C(0x9e3779b97f4a7c15);
  (void)NextU32();
}

std::uint32_t NormalRng::NextU32() noexcept {
  const std::uint64_t old_state = state_;
  state_ = old_state * UINT64_C(6364136223846793005) + increment_;
  const std::uint32_t shifted =
      static_cast<std::uint32_t>(((old_state >> 18U) ^ old_state) >> 27U);
  const std::uint32_t rotation = static_cast<std::uint32_t>(old_state >> 59U);
  return (shifted >> rotation) |
         (shifted << ((-static_cast<std::int32_t>(rotation)) & 31));
}

float NormalRng::NextNormal() noexcept {
  if (has_spare_) {
    has_spare_ = false;
    return spare_;
  }
  const double uniform1 = (static_cast<double>(NextU32()) + 1.0) / 4294967297.0;
  const double uniform2 = (static_cast<double>(NextU32()) + 0.5) / 4294967296.0;
  const double radius = std::sqrt(-2.0 * std::log(uniform1));
  const double angle = 2.0 * 3.14159265358979323846 * uniform2;
  spare_ = static_cast<float>(radius * std::sin(angle));
  has_spare_ = true;
  return static_cast<float>(radius * std::cos(angle));
}

void NormalRng::Fill(std::span<float> output) noexcept {
  for (float& value : output) {
    value = NextNormal();
  }
}

std::optional<InitialNoise> BuildInitialNoise(std::uint64_t seed,
                                              std::size_t video_elements,
                                              int audio_channels,
                                              int audio_time,
                                              std::string* error) {
  std::size_t stereo_time = 0;
  std::size_t audio_elements = 0;
  if (video_elements == 0 || audio_channels < 1 || audio_time < 1 ||
      !CheckedMultiply(2, static_cast<std::size_t>(audio_time), &stereo_time) ||
      !CheckedMultiply(static_cast<std::size_t>(audio_channels), stereo_time,
                       &audio_elements)) {
    SetError(error, "MiniMax H3 noise tensors must be non-empty");
    return std::nullopt;
  }
  InitialNoise noise;
  std::vector<float> audio_rows;
  try {
    noise.video.resize(video_elements);
    noise.audio.resize(audio_elements);
    audio_rows.resize(audio_elements);
  } catch (const std::exception&) {
    SetError(error, "out of memory allocating MiniMax H3 initial noise");
    return std::nullopt;
  }
  NormalRng rng(seed);
  rng.Fill(noise.video);
  rng.Fill(audio_rows);
  if (!UnpackAudio(audio_rows, audio_channels, audio_time, noise.audio,
                   error)) {
    return std::nullopt;
  }
  return noise;
}

float VelocityExtrapolationRatio(float current_sigma, float last_sigma,
                                 float previous_sigma,
                                 bool have_previous) noexcept {
  if (!have_previous) {
    return 0.0F;
  }
  const float denominator = last_sigma - previous_sigma;
  const float ratio =
      denominator != 0.0F ? (current_sigma - last_sigma) / denominator : 0.0F;
  return std::clamp(ratio, -2.0F, 2.0F);
}

std::optional<std::vector<std::uint8_t>> BuildReuseSelection(
    int steps, int reuse_interval, std::string* error) {
  if (steps < 1 || steps > kH3MaximumEvaluations || reuse_interval < 1 ||
      reuse_interval > 32) {
    SetError(error, "invalid MiniMax H3 denoiser reuse selection");
    return std::nullopt;
  }
  std::vector<std::uint8_t> selected;
  try {
    selected.resize(static_cast<std::size_t>(steps), 0);
  } catch (const std::bad_alloc&) {
    SetError(error, "out of memory allocating MiniMax H3 reuse selection");
    return std::nullopt;
  }
  for (int step = 0; step < steps; ++step) {
    if (reuse_interval == 1 || step == 0 || step == steps - 1 ||
        step % reuse_interval == 0) {
      selected[static_cast<std::size_t>(step)] = 1;
    }
  }
  return selected;
}

std::optional<std::vector<EulerStepPlan>> BuildEulerPlan(
    const SigmaSchedule& schedule, int reuse_interval, std::string* error) {
  const int steps = schedule.evaluations();
  if (steps < 2 || schedule.audio.size() != schedule.video.size()) {
    SetError(error, "invalid MiniMax H3 schedule for Euler planning");
    return std::nullopt;
  }
  std::optional<std::vector<std::uint8_t>> selected =
      BuildReuseSelection(steps, reuse_interval, error);
  if (!selected.has_value()) {
    return std::nullopt;
  }
  std::vector<EulerStepPlan> plan;
  try {
    plan.resize(static_cast<std::size_t>(steps));
  } catch (const std::bad_alloc&) {
    SetError(error, "out of memory allocating MiniMax H3 Euler plan");
    return std::nullopt;
  }
  int last_evaluated = -1;
  int previous_evaluated = -1;
  for (int step = 0; step < steps; ++step) {
    const std::size_t index = static_cast<std::size_t>(step);
    EulerStepPlan& item = plan[index];
    item.evaluate = (*selected)[index] != 0;
    if (item.evaluate) {
      previous_evaluated = last_evaluated;
      last_evaluated = step;
    }
    if (last_evaluated < 0) {
      SetError(error, "MiniMax H3 Euler plan does not evaluate step zero");
      return std::nullopt;
    }
    item.last_evaluated = last_evaluated;
    item.previous_evaluated = previous_evaluated;
    const float video_timestep = 1.0F - schedule.video[index];
    const float audio_timestep = 1.0F - schedule.audio[index];
    item.video_sigma_from_timestep = 1.0F - video_timestep;
    item.audio_sigma_from_timestep = 1.0F - audio_timestep;
    item.video_ratio = schedule.video[index + 1] / schedule.video[index];
    item.audio_ratio = schedule.audio[index + 1] / schedule.audio[index];
    if (!std::isfinite(item.video_sigma_from_timestep) ||
        item.video_sigma_from_timestep <= 0.0F ||
        !std::isfinite(item.audio_sigma_from_timestep) ||
        item.audio_sigma_from_timestep <= 0.0F ||
        !std::isfinite(item.video_ratio) || item.video_ratio < 0.0F ||
        item.video_ratio >= 1.0F || !std::isfinite(item.audio_ratio) ||
        item.audio_ratio < 0.0F || item.audio_ratio >= 1.0F) {
      SetError(error, "invalid MiniMax H3 Diffusers Euler coefficients");
      return std::nullopt;
    }
    if (!item.evaluate) {
      item.video_extrapolation = VelocityExtrapolationRatio(
          schedule.video[index],
          schedule.video[static_cast<std::size_t>(last_evaluated)],
          previous_evaluated >= 0
              ? schedule.video[static_cast<std::size_t>(previous_evaluated)]
              : 0.0F,
          previous_evaluated >= 0);
      item.audio_extrapolation = VelocityExtrapolationRatio(
          schedule.audio[index],
          schedule.audio[static_cast<std::size_t>(last_evaluated)],
          previous_evaluated >= 0
              ? schedule.audio[static_cast<std::size_t>(previous_evaluated)]
              : 0.0F,
          previous_evaluated >= 0);
    }
  }
  return plan;
}

#if !defined(ENGINE_ENABLE_HIP)
bool HipEulerUpdate(void* sample_f32, std::size_t sample_elements,
                    std::size_t sample_offset, const void* last_f32,
                    const void* previous_f32, std::size_t velocity_elements,
                    float sigma_from_timestep, float ratio, float extrapolation,
                    void* stream, std::string* error) {
  (void)sample_f32;
  (void)sample_elements;
  (void)sample_offset;
  (void)last_f32;
  (void)previous_f32;
  (void)velocity_elements;
  (void)sigma_from_timestep;
  (void)ratio;
  (void)extrapolation;
  (void)stream;
  SetError(error,
           "MiniMax H3 GPU-state Euler updates require ENGINE_ENABLE_HIP");
  return false;
}
#endif

}  // namespace gufo::minimax_h3
