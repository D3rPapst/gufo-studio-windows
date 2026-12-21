#include "src/models/minimax_h3/generation.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <system_error>
#include <utility>

#include <gufo/ext/platform/os_info.hpp>
#include "src/models/minimax_h3/latent_upscaler.hpp"
#include "src/models/minimax_h3/lora.hpp"
#include "src/models/minimax_h3/prompt_vision.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/sha256.hpp"
#include "src/models/minimax_h3/sparse_plan.hpp"
#include "src/models/minimax_h3/stage_cache.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"
#include "src/models/minimax_h3/video_memory.hpp"

namespace gufo::minimax_h3 {

std::optional<int> ResolveDurationFrames(std::string_view seconds,
                                         std::string* error) {
  double duration = 0.0;
  const auto [end, status] = std::from_chars(
      seconds.data(), seconds.data() + seconds.size(), duration);
  if (status == std::errc{} && end == seconds.data() + seconds.size() &&
      std::isfinite(duration)) {
    if (duration == 1.0)
      return 22;
    // Shorter shots too (ComfyUI renders any 17k + 5 frames, e.g. 107 for the
    // FilmStudio's 4-second shots); the sampler takes 5..345 frames.
    if (duration > 1.0 && duration <= 15.0) {
      const int frames = AlignFrameCount(
          static_cast<int>(std::ceil(duration * kH3FramesPerSecond)));
      if (frames <= kH3MaximumFrames)
        return frames;
    }
  }
  if (error != nullptr)
    *error =
        "MiniMax H3 seconds must be 1 (diagnostic) or above 1 up to 15 with "
        "24-fps VAE alignment fitting within 345 frames (14.375 seconds)";
  return std::nullopt;
}

namespace {

constexpr std::string_view kModelRevision =
    "42ed227ee7df40d41602854ae760620d6eb651fe";
constexpr std::string_view kReferenceRevision =
    "8974cc055ea9c02fcd14cc27dfda3e1027c05153";

std::uint64_t NextOutputNonce() {
  static std::atomic_uint64_t nonce{0};
  return nonce.fetch_add(1, std::memory_order_relaxed);
}

std::uint8_t QuantizeRgb(float source) {
  return QuantizeVideoRgb(source);
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

#if defined(ENGINE_ENABLE_HIP)
using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}
#endif

std::string EscapeJson(std::string_view value) {
  std::ostringstream output;
  for (const unsigned char byte : value) {
    switch (byte) {
      case '"':
        output << "\\\"";
        break;
      case '\\':
        output << "\\\\";
        break;
      case '\b':
        output << "\\b";
        break;
      case '\f':
        output << "\\f";
        break;
      case '\n':
        output << "\\n";
        break;
      case '\r':
        output << "\\r";
        break;
      case '\t':
        output << "\\t";
        break;
      default:
        if (byte < 0x20U) {
          output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<unsigned int>(byte) << std::dec;
        } else {
          output << static_cast<char>(byte);
        }
    }
  }
  return output.str();
}

bool WriteAtomic(const std::filesystem::path& path, std::string_view contents,
                 std::string* error) {
  if (path.empty()) {
    SetError(error, "MiniMax H3 output path is empty");
    return false;
  }
  std::error_code filesystem_error;
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path(), filesystem_error);
  }
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 output directory: " +
                        filesystem_error.message());
    return false;
  }
  const std::filesystem::path partial = path.string() + ".gufo-partial-" +
                                        std::to_string(platform::ProcessId()) +
                                        "-" + std::to_string(NextOutputNonce());
  {
    std::ofstream output(partial, std::ios::binary | std::ios::trunc);
    output.write(contents.data(),
                 static_cast<std::streamsize>(contents.size()));
    if (!output) {
      std::filesystem::remove(partial, filesystem_error);
      SetError(error, "cannot write MiniMax H3 output file");
      return false;
    }
  }
  std::filesystem::rename(partial, path, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove(partial, filesystem_error);
    SetError(error, "cannot publish MiniMax H3 output file: " +
                        filesystem_error.message());
    return false;
  }
  return true;
}

bool WriteFramesAtomic(const std::filesystem::path& directory,
                       const VideoFrames& frames,
                       const CancellationToken* cancellation,
                       std::string* error) {
  if (directory.empty() || frames.width < 1 || frames.height < 1 ||
      frames.frame_indices.empty()) {
    SetError(error, "invalid MiniMax H3 frame output");
    return false;
  }
  const std::size_t frame_elements =
      static_cast<std::size_t>(frames.width) * frames.height * 3U;
  if (frames.rgb.size() != frame_elements * frames.frame_indices.size()) {
    SetError(error, "MiniMax H3 frame output geometry differs");
    return false;
  }
  std::error_code filesystem_error;
  const bool exists = std::filesystem::exists(directory, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot inspect MiniMax H3 frame directory: " +
                        filesystem_error.message());
    return false;
  }
  if (exists) {
    SetError(error,
             "MiniMax H3 frame directory already exists; refusing to replace "
             "it");
    return false;
  }
  const std::filesystem::path parent = directory.parent_path().empty()
                                           ? std::filesystem::path(".")
                                           : directory.parent_path();
  std::filesystem::create_directories(parent, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 frame parent directory: " +
                        filesystem_error.message());
    return false;
  }
  const std::filesystem::path partial =
      parent / (directory.filename().string() + ".gufo-partial-" +
                std::to_string(platform::ProcessId()) + "-" +
                std::to_string(NextOutputNonce()));
  std::filesystem::remove_all(partial, filesystem_error);
  filesystem_error.clear();
  std::filesystem::create_directories(partial, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 partial frame directory: " +
                        filesystem_error.message());
    return false;
  }
  for (std::size_t frame = 0; frame < frames.frame_indices.size(); ++frame) {
    if (IsCancelled(cancellation)) {
      std::filesystem::remove_all(partial, filesystem_error);
      SetError(error, "MiniMax H3 frame publication cancelled");
      return false;
    }
    std::string ppm = "P6\n" + std::to_string(frames.width) + " " +
                      std::to_string(frames.height) + "\n255\n";
    ppm.resize(ppm.size() + frame_elements);
    unsigned char* pixels = reinterpret_cast<unsigned char*>(
        ppm.data() + ppm.size() - frame_elements);
    const float* source = frames.rgb.data() + frame * frame_elements;
    for (std::size_t index = 0; index < frame_elements; ++index) {
      pixels[index] = QuantizeRgb(source[index]);
    }
    std::ostringstream name;
    name << "frame-" << std::setw(4) << std::setfill('0')
         << frames.frame_indices[frame] << ".ppm";
    if (!WriteAtomic(partial / name.str(), ppm, error)) {
      std::filesystem::remove_all(partial, filesystem_error);
      return false;
    }
  }
  if (IsCancelled(cancellation)) {
    std::filesystem::remove_all(partial, filesystem_error);
    SetError(error, "MiniMax H3 frame publication cancelled");
    return false;
  }
  std::filesystem::rename(partial, directory, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove_all(partial, filesystem_error);
    SetError(error, "cannot publish MiniMax H3 frame directory: " +
                        filesystem_error.message());
    return false;
  }
  return true;
}

struct LatentManifestContext {
  const GenerationParameters* parameters{nullptr};
  std::uint64_t seed{0};
  std::string prompt_sha256;
  std::string conditioning_sha256;
};

bool WriteLatentsAtomic(const std::filesystem::path& directory,
                        const GenerationGeometry& geometry,
                        std::span<const float> video,
                        std::span<const float> audio,
                        const LatentManifestContext* context,
                        const CancellationToken* cancellation,
                        std::string* error) {
  const std::size_t expected_video =
      kH3VideoLatentChannels *
      static_cast<std::size_t>(geometry.temporal.video_latent_frames) *
      static_cast<std::size_t>(geometry.latent_height) *
      static_cast<std::size_t>(geometry.latent_width);
  const std::size_t expected_audio =
      kH3AudioLatentChannels * kH3AudioTracks *
      static_cast<std::size_t>(geometry.temporal.audio_latent_frames);
  if (directory.empty() || video.size() != expected_video ||
      audio.size() != expected_audio) {
    SetError(error, "invalid MiniMax H3 latent output");
    return false;
  }
  std::error_code filesystem_error;
  const bool exists = std::filesystem::exists(directory, filesystem_error);
  if (filesystem_error || exists) {
    SetError(error, filesystem_error
                        ? "cannot inspect MiniMax H3 latent directory: " +
                              filesystem_error.message()
                        : "MiniMax H3 latent directory already exists; "
                          "refusing to replace it");
    return false;
  }
  const std::filesystem::path parent = directory.parent_path().empty()
                                           ? std::filesystem::path(".")
                                           : directory.parent_path();
  std::filesystem::create_directories(parent, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 latent parent directory: " +
                        filesystem_error.message());
    return false;
  }
  const std::filesystem::path partial =
      parent / (directory.filename().string() + ".gufo-partial-" +
                std::to_string(platform::ProcessId()) + "-" +
                std::to_string(NextOutputNonce()));
  std::filesystem::remove_all(partial, filesystem_error);
  filesystem_error.clear();
  std::filesystem::create_directories(partial, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 partial latent directory: " +
                        filesystem_error.message());
    return false;
  }
  const auto bytes = [](std::span<const float> values) {
    return std::span<const unsigned char>(
        reinterpret_cast<const unsigned char*>(values.data()),
        values.size_bytes());
  };
  const auto write = [&](std::string_view name, std::span<const float> values) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 latent publication cancelled");
      return false;
    }
    const auto payload = bytes(values);
    return WriteAtomic(
        partial / name,
        std::string_view(reinterpret_cast<const char*>(payload.data()),
                         payload.size()),
        error);
  };
  if (!write("video_final.f32", video) || !write("audio_final.f32", audio)) {
    std::filesystem::remove_all(partial, filesystem_error);
    return false;
  }
  std::ostringstream manifest;
  manifest << "{\n"
           << "  \"schema\": \"gufo.minimax-h3-final-latents.v1\",\n"
           << "  \"video\": {\"dtype\": \"F32\", \"shape\": ["
           << kH3VideoLatentChannels << ", "
           << geometry.temporal.video_latent_frames << ", "
           << geometry.latent_height << ", " << geometry.latent_width
           << "], \"bytes\": " << video.size_bytes() << ", \"sha256\": \""
           << Sha256(bytes(video)) << "\"},\n"
           << "  \"audio\": {\"dtype\": \"F32\", \"shape\": ["
           << kH3AudioLatentChannels << ", " << kH3AudioTracks << ", "
           << geometry.temporal.audio_latent_frames
           << "], \"bytes\": " << audio.size_bytes() << ", \"sha256\": \""
           << Sha256(bytes(audio)) << "\"}";
  if (context != nullptr && context->parameters != nullptr) {
    const GenerationParameters& parameters = *context->parameters;
    manifest << ",\n"
             << "  \"model_revision\": \"" << kModelRevision << "\",\n"
             << "  \"reference_revision\": \"" << kReferenceRevision << "\",\n"
             << "  \"seed\": " << context->seed << ",\n"
             << "  \"noise_mode\": \"seeded\",\n"
             << "  \"prompt_sha256\": \"" << EscapeJson(context->prompt_sha256)
             << "\",\n"
             << "  \"conditioning_sha256\": \""
             << EscapeJson(context->conditioning_sha256) << "\",\n"
             << "  \"geometry\": {\"width\": " << geometry.width
             << ", \"height\": " << geometry.height
             << ", \"frames\": " << geometry.temporal.frames << "},\n"
             << "  \"steps\": " << parameters.evaluations << ",\n"
             << "  \"blocks\": " << parameters.active_blocks << ",\n"
             << "  \"reuse_interval\": " << parameters.reuse_interval << ",\n"
             << "  \"attention_kernel\": \""
             << (parameters.row_parallel_attention ? "row_parallel" : "scalar")
             << "\"";
  }
  manifest << "\n}\n";
  if (IsCancelled(cancellation) ||
      !WriteAtomic(partial / "manifest.json", manifest.str(), error)) {
    std::filesystem::remove_all(partial, filesystem_error);
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 latent publication cancelled");
    }
    return false;
  }
  std::filesystem::rename(partial, directory, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove_all(partial, filesystem_error);
    SetError(error, "cannot publish MiniMax H3 latent directory: " +
                        filesystem_error.message());
    return false;
  }
  return true;
}

#if defined(ENGINE_ENABLE_HIP)
std::vector<std::uint8_t> ToRgb24(const VideoFrames& frames) {
  std::vector<std::uint8_t> result(frames.rgb.size());
  std::transform(frames.rgb.begin(), frames.rgb.end(), result.begin(),
                 [](float source) { return QuantizeRgb(source); });
  return result;
}

struct ProgressBridge {
  GenerationProgress callback{nullptr};
  void* opaque{nullptr};
  std::string_view phase;
};

void ForwardDenoiserProgress(int completed, int total, void* opaque) {
  auto* bridge = static_cast<ProgressBridge*>(opaque);
  if (bridge != nullptr && bridge->callback != nullptr) {
    bridge->callback(bridge->phase, completed, total, bridge->opaque);
  }
}

void ForwardVideoProgress(int completed, int total, void* opaque) {
  ForwardDenoiserProgress(completed, total, opaque);
}

void ForwardAudioProgress(int completed, int total, void* opaque) {
  ForwardDenoiserProgress(completed, total, opaque);
}

void Report(GenerationProgress progress, void* opaque, std::string_view phase,
            int completed, int total) {
  if (progress != nullptr) {
    progress(phase, completed, total, opaque);
  }
}
#endif

}  // namespace

std::optional<std::pair<int, int>> ParseCanvasSize(std::string_view size) {
  const std::size_t x = size.find('x');
  if (x == std::string_view::npos) {
    return std::nullopt;
  }
  int width = 0;
  int height = 0;
  const auto parse = [](std::string_view text, int* value) {
    const auto result =
        std::from_chars(text.data(), text.data() + text.size(), *value);
    return !text.empty() && result.ec == std::errc{} &&
           result.ptr == text.data() + text.size();
  };
  if (!parse(size.substr(0, x), &width) ||
      !parse(size.substr(x + 1), &height) || width < 256 || height < 256 ||
      width > 1344 || height > 1344 || width % kH3CanvasMultiple != 0 ||
      height % kH3CanvasMultiple != 0 ||
      static_cast<std::int64_t>(width) * height > kH3MaximumPixels) {
    return std::nullopt;
  }
  return std::pair{width, height};
}

namespace {

std::optional<std::pair<int, int>> ParseExactPresetSize(std::string_view name) {
  constexpr std::string_view kPrefix = "exact-";
  if (!name.starts_with(kPrefix)) {
    return std::nullopt;
  }
  return ParseCanvasSize(name.substr(kPrefix.size()));
}

}  // namespace

std::optional<GenerationParameters> ResolveGenerationPreset(
    std::string_view name, std::string* error) {
  GenerationParameters parameters;
  if (name == "exact" || name == "exact-512") {
    parameters = {.preset = "exact-512",
                  .internal_width = 512,
                  .internal_height = 512,
                  .output_width = 512,
                  .output_height = 512,
                  .frames = 22,
                  .evaluations = 49,
                  .active_blocks = 50,
                  .reuse_interval = 1,
                  .selected_frames = {}};
  } else if (name == "exact-1344x768" || name == "fullres") {
    parameters = {.preset = "exact-1344x768",
                  .internal_width = 1344,
                  .internal_height = 768,
                  .output_width = 1344,
                  .output_height = 768,
                  .frames = 124,
                  .evaluations = 49,
                  .active_blocks = 50,
                  .reuse_interval = 1,
                  .selected_frames = {}};
  } else if (name == "fast" || name == "fast-384") {
    parameters = {.preset = "fast-384",
                  .internal_width = 384,
                  .internal_height = 384,
                  .output_width = 512,
                  .output_height = 512,
                  .frames = 22,
                  .evaluations = 19,
                  .active_blocks = 45,
                  .reuse_interval = 2,
                  .selected_frames = {}};
  } else if (name == "aggressive" || name == "aggressive-320") {
    parameters = {.preset = "aggressive-320",
                  .internal_width = 320,
                  .internal_height = 320,
                  .output_width = 512,
                  .output_height = 512,
                  .frames = 22,
                  .evaluations = 19,
                  .active_blocks = 40,
                  .reuse_interval = 3,
                  .selected_frames = {}};
  } else if (name == "dev" || name == "development-256") {
    parameters = {.preset = "development-256",
                  .internal_width = 256,
                  .internal_height = 256,
                  .output_width = 256,
                  .output_height = 256,
                  .frames = 22,
                  .evaluations = 4,
                  .active_blocks = 50,
                  .reuse_interval = 1,
                  .decode_audio = false,
                  .mux = false,
                  .selected_frames = {0, 11, 21}};
  } else if (const auto size = ParseExactPresetSize(name); size.has_value()) {
    // "exact-WxH": the released exact recipe at any canvas the model accepts
    // (multiples of 32, 256..1344 per side, at most 768*1344 pixels), e.g.
    // FilmStudio's 832x512 shots. Frames come from the request duration.
    parameters = {.preset = "exact-" + std::to_string(size->first) + "x" +
                            std::to_string(size->second),
                  .internal_width = size->first,
                  .internal_height = size->second,
                  .output_width = size->first,
                  .output_height = size->second,
                  .frames = 124,
                  .evaluations = 49,
                  .active_blocks = 50,
                  .reuse_interval = 1,
                  .selected_frames = {}};
  } else {
    SetError(error,
             "unknown MiniMax H3 preset; expected exact, exact-1344x768, "
             "exact-WxH, fast, aggressive, or dev");
    return std::nullopt;
  }
  return parameters;
}

bool ValidateGenerationParameters(const GenerationParameters& parameters,
                                  std::string* error) {
  if (parameters.preset.empty() || parameters.output_width < 2 ||
      parameters.output_height < 2 || (parameters.output_width & 1) != 0 ||
      (parameters.output_height & 1) != 0 || parameters.evaluations < 2 ||
      parameters.evaluations > kH3MaximumEvaluations ||
      parameters.active_blocks < 3 || parameters.active_blocks > 50 ||
      parameters.reuse_interval < 1 || parameters.reuse_interval > 32) {
    SetError(error, "invalid MiniMax H3 generation parameters");
    return false;
  }
  std::string geometry_error;
  const auto geometry = ResolveGenerationGeometry(
      parameters.internal_width, parameters.internal_height, parameters.frames,
      &geometry_error);
  if (!geometry.has_value() || geometry->temporal.frames != parameters.frames) {
    SetError(error, geometry_error.empty()
                        ? "MiniMax H3 generation requires a legal frame count"
                        : geometry_error);
    return false;
  }
  if (!ResolveVideoVaePlan(*geometry, &geometry_error).has_value()) {
    SetError(error, geometry_error.empty()
                        ? "MiniMax H3 generation requires decodable VisualVAE "
                          "geometry"
                        : geometry_error);
    return false;
  }
  int previous = -1;
  for (const int frame : parameters.selected_frames) {
    if (frame <= previous || frame < 0 || frame >= parameters.frames) {
      SetError(error,
               "MiniMax H3 selected frames must be increasing and in range");
      return false;
    }
    previous = frame;
  }
  if (parameters.mux &&
      (!parameters.decode_audio || !parameters.selected_frames.empty())) {
    SetError(error,
             "MiniMax H3 MP4 output requires audio and every video frame");
    return false;
  }
  return true;
}

std::string GenerationParametersJson(const GenerationParameters& parameters,
                                     std::uint64_t seed,
                                     std::string_view prompt_sha256) {
  std::ostringstream output;
  output << "{\n"
         << "  \"schema\": \"" << kH3GenerationSchema << "\",\n"
         << "  \"backend\": \"rocm-hip-gfx1151\",\n"
         << "  \"precision\": \"bf16-f32\",\n"
         << "  \"model_repository\": \"MiniMaxAI/MiniMax-H3\",\n"
         << "  \"model_revision\": \"" << kModelRevision << "\",\n"
         << "  \"reference_repository\": \"antirez/h3.c\",\n"
         << "  \"reference_revision\": \"" << kReferenceRevision << "\",\n"
         << "  \"preset\": \"" << EscapeJson(parameters.preset) << "\",\n"
         << "  \"prompt_sha256\": \"" << EscapeJson(prompt_sha256) << "\",\n"
         << "  \"seed\": " << seed << ",\n"
         << "  \"internal_width\": " << parameters.internal_width << ",\n"
         << "  \"internal_height\": " << parameters.internal_height << ",\n"
         << "  \"output_width\": " << parameters.output_width << ",\n"
         << "  \"output_height\": " << parameters.output_height << ",\n"
         << "  \"fps\": " << kH3FramesPerSecond << ",\n"
         << "  \"frames\": " << parameters.frames << ",\n"
         << "  \"evaluations\": " << parameters.evaluations << ",\n"
         << "  \"active_blocks\": " << parameters.active_blocks << ",\n"
         << "  \"reuse_interval\": " << parameters.reuse_interval << ",\n"
         << "  \"attention_kernel\": \""
         << (parameters.row_parallel_attention ? "row_parallel" : "scalar")
         << "\",\n"
         << "  \"token_reduction\": false,\n"
         << "  \"decode_audio\": "
         << (parameters.decode_audio ? "true" : "false") << ",\n"
         << "  \"mux\": " << (parameters.mux ? "true" : "false") << ",\n"
         << "  \"selected_frames\": [";
  for (std::size_t index = 0; index < parameters.selected_frames.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << parameters.selected_frames[index];
  }
  output << "]\n}\n";
  return output.str();
}

bool WriteDiagnosticFrames(const std::filesystem::path& directory,
                           const VideoFrames& frames,
                           const CancellationToken* cancellation,
                           std::string* error) {
  return WriteFramesAtomic(directory, frames, cancellation, error);
}

bool WriteDiagnosticLatents(const std::filesystem::path& directory,
                            const GenerationGeometry& geometry,
                            std::span<const float> video,
                            std::span<const float> audio,
                            const CancellationToken* cancellation,
                            std::string* error) {
  return WriteLatentsAtomic(directory, geometry, video, audio, nullptr,
                            cancellation, error);
}

#if defined(ENGINE_ENABLE_HIP)
namespace {

std::string PromptCacheKey(const ModelInventory& inventory,
                           std::span<const std::uint32_t> tokens,
                           std::span<const PromptVisionBlock> blocks,
                           std::span<const KeyframeImage> images,
                           const std::filesystem::path& projector,
                           bool isolated) {
  StageCacheKey key("gufo.minimax-h3.prompt.v1");
  key.AddText("backend", ComputeBackendIdentity());
  key.AddInteger("isolated", isolated ? 1U : 0U);
  key.AddInteger("width", kH3TextConditionWidth);
  key.AddValues("tokens", tokens);
  for (const PromptVisionBlock& block : blocks) {
    key.AddInteger("block_begin", block.begin);
    key.AddInteger("grid_height", block.grid_height);
    key.AddInteger("grid_width", block.grid_width);
  }
  for (const KeyframeImage& image : images) {
    key.AddInteger("image_width", static_cast<std::uint64_t>(image.width));
    key.AddInteger("image_height", static_cast<std::uint64_t>(image.height));
    key.AddValues("image_rgb", image.rgb);
    if (!image.second_rgb.empty()) {
      key.AddValues("image_second_rgb", image.second_rgb);
    }
  }
  if (!images.empty()) {
    key.AddFileIdentity("projector", projector);
  }
  key.AddInventoryPhase(inventory, Phase::kPromptEncoder);
  return key.Hex();
}

// Up-front check that the DiT phase of this job fits (video_memory.hpp),
// before the transformer loads: chooses how many base blocks stay resident
// and fails with kH3InsufficientMemoryPrefix when not even that fits.
bool CheckDitMemory(const GenerationRequest& request,
                    const ModelInventory& inventory,
                    const GenerationGeometry& geometry,
                    const PackedLayout& layout,
                    const ModelInventory* control_patch, const char* stage,
                    H3ResidencyChoice* choice, GenerationTelemetry* telemetry,
                    std::string* error) {
  H3VideoMemoryShape shape;
  shape.text_rows = layout.text_rows;
  shape.condition_rows = layout.condition_rows;
  shape.audio_condition_rows = layout.audio_condition_rows;
  shape.latent_height = geometry.latent_height;
  shape.latent_width = geometry.latent_width;
  shape.video_latent_frames = geometry.temporal.video_latent_frames;
  shape.audio_latent_frames = geometry.temporal.audio_latent_frames;
  // At most two time rows per step, plus the guide and audio guide rows.
  shape.time_rows =
      2U * static_cast<std::size_t>(request.parameters.evaluations) + 2U;
  shape.blocks = static_cast<std::size_t>(request.parameters.active_blocks);
  shape.reuse_velocity = request.parameters.reuse_interval > 1;
  shape.audio_keep = request.audio_mask_source.has_value();
  shape.sparse_attention =
      SparseAttentionConfigFromEnvironment(request.sparse_attention).enabled &&
      request.parameters.row_parallel_attention;
  shape.block_weight_bytes = H3DitBlockWeightBytes(inventory);
  shape.largest_projection_bytes = H3DitLargestProjectionBytes(inventory);
  if (control_patch != nullptr) {
    shape.control_blocks = CountControlBlocks(*control_patch);
    shape.control_block_bytes = H3ControlBlockWeightBytes(*control_patch);
    shape.control_columns = kH3ControlColumns;
  }
  const H3MemoryBudget budget = CurrentH3MemoryBudget();
  const std::optional<std::uint64_t> available = budget.available();
  // GUFO_H3_DIT_RESIDENT forces a resident count; otherwise all blocks stay
  // resident when they fit, else as many as fit with the others streamed.
  const std::optional<std::size_t> forced =
      H3ResidentBlocksFromSetting(std::getenv("GUFO_H3_DIT_RESIDENT"));
  const std::size_t slots =
      H3StreamSlotsFromSetting(std::getenv("GUFO_H3_DIT_SLOTS"));
  *choice = ChooseH3Residency(shape, available, forced, true, slots);
  if (telemetry != nullptr) {
    telemetry->memory_estimate_bytes = choice->estimate.peak_bytes;
    telemetry->memory_available_bytes = available.value_or(0);
  }
  const bool streamed = choice->resident_blocks < shape.blocks;
  if (streamed || !choice->fits || std::getenv("GUFO_H3_TRACE") != nullptr) {
    std::fprintf(stderr,
                 "h3 memory (%s): estimate %.2f GiB, available %s, DiT "
                 "blocks resident=%zu of %zu%s\n",
                 stage,
                 static_cast<double>(choice->estimate.peak_bytes) /
                     static_cast<double>(1ULL << 30U),
                 available.has_value()
                     ? (std::to_string(*available >> 20U) + " MiB").c_str()
                     : "unknown",
                 choice->resident_blocks, shape.blocks,
                 streamed ? " (others through block slots)" : "");
  }
  if (choice->fits) {
    return true;
  }
  const int maximum = H3MaximumFittingFrames(
      shape, geometry.temporal.frames, available.value_or(0), forced, true,
      slots);
  SetError(error, H3InsufficientMemoryMessage(
                      *choice, budget, geometry.width, geometry.height,
                      geometry.temporal.frames, maximum));
  return false;
}

}  // namespace
#endif

bool GenerateTextVideo(const GenerationRequest& request,
                       const CancellationToken* cancellation,
                       GenerationProgress progress, void* progress_opaque,
                       GenerationTelemetry* telemetry, std::string* error) {
  if (telemetry != nullptr) {
    *telemetry = {};
  }
#if !defined(ENGINE_ENABLE_HIP)
  (void)request;
  (void)cancellation;
  (void)progress;
  (void)progress_opaque;
  SetError(error,
           "MiniMax H3 generation requires a ROCm HIP-enabled build; no CPU "
           "inference fallback is provided");
  return false;
#else
  if (request.model_root.empty() || request.source_manifest.empty() ||
      request.prompt.empty() ||
      !ValidateGenerationParameters(request.parameters, error) ||
      (request.parameters.mux && request.output_path.empty()) ||
      (!request.parameters.mux && request.frames_directory.empty()) ||
      IsCancelled(cancellation)) {
    if (error != nullptr && error->empty()) {
      SetError(error, "invalid MiniMax H3 text generation request");
    }
    return false;
  }
  GenerationTelemetry local;
  const auto total_begin = Clock::now();
  Report(progress, progress_opaque, "inventory", 0, 1);
  auto begin = Clock::now();
  auto inventory = ModelInventory::Inspect(request.model_root,
                                           request.source_manifest, error);
  local.inventory_ms = Milliseconds(begin, Clock::now());
  if (!inventory.has_value()) {
    return false;
  }
  local.inventory = inventory->telemetry();
  Report(progress, progress_opaque, "inventory", 1, 1);

  const auto geometry = ResolveGenerationGeometry(
      request.parameters.internal_width, request.parameters.internal_height,
      request.parameters.frames, error);
  if (!geometry.has_value()) {
    return false;
  }

  // FL2VA keyframes and guide frames, fitted to the canvas, in frame order
  // (first, intermediate guides, last). Only the vision keyframes get a
  // "<Picture i>" block, numbered in that order.
  std::vector<int> keyframe_frames;
  // Owns the fitted pixels; KeyframeImage only views them.
  std::vector<std::vector<std::uint8_t>> canvases;
  std::vector<KeyframeImage> keyframe_images;
  std::vector<KeyframeImage> vision_images;
  // Guide clips (MiniMaxH3AddGuide with 17k + 5 frames); shorter batches
  // become single guide images (their first frame) owned here.
  struct GuideClipPlan {
    int frame{0};
    int pixel_frames{0};
    const GenerationVideoGuide* guide{nullptr};
  };
  std::vector<GuideClipPlan> guide_clips;
  std::vector<GenerationKeyframe> clip_images;
  {
    std::vector<std::pair<int, const GenerationKeyframe*>> ordered;
    clip_images.reserve(request.video_guides.size());
    for (const GenerationVideoGuide& guide : request.video_guides) {
      const std::size_t frame_bytes =
          static_cast<std::size_t>(std::max(guide.width, 0)) *
          static_cast<std::size_t>(std::max(guide.height, 0)) * 3U;
      if (guide.frames < 1 || frame_bytes == 0 ||
          guide.rgb.size() !=
              frame_bytes * static_cast<std::size_t>(guide.frames)) {
        SetError(error, "MiniMax H3 guide clip is not a valid RGB8 frame set");
        return false;
      }
      int frame = guide.frame;
      if (frame < 0) {
        frame += geometry->temporal.frames;
      }
      const int pixel_frames = GuideClipPixelFrames(guide.frames);
      if (frame < 0 || frame + pixel_frames > geometry->temporal.frames) {
        SetError(error, "a " + std::to_string(pixel_frames) +
                            " frame MiniMax H3 guide clip at frame " +
                            std::to_string(guide.frame) +
                            " does not fit in the video's " +
                            std::to_string(geometry->temporal.frames) +
                            " frames");
        return false;
      }
      if (pixel_frames == 1) {
        GenerationKeyframe image;
        image.width = guide.width;
        image.height = guide.height;
        image.rgb.assign(guide.rgb.begin(),
                         guide.rgb.begin() +
                             static_cast<std::ptrdiff_t>(frame_bytes));
        image.frame = frame;
        image.vision = false;
        clip_images.push_back(std::move(image));
        ordered.emplace_back(frame, &clip_images.back());
      } else {
        guide_clips.push_back(
            {.frame = frame, .pixel_frames = pixel_frames, .guide = &guide});
      }
    }
    for (const GenerationKeyframe& keyframe : request.keyframes) {
      int frame =
          keyframe.frame == kKeyframeAtAnchor
              ? KeyframeAnchorFrame(keyframe.anchor, geometry->temporal.frames)
              : keyframe.frame;
      if (frame < 0 && frame != kKeyframeAtAnchor) {
        frame += geometry->temporal.frames;
      }
      if (frame < 0 || frame >= geometry->temporal.frames) {
        SetError(error,
                 "MiniMax H3 guide frame " + std::to_string(keyframe.frame) +
                     " is outside the video's " +
                     std::to_string(geometry->temporal.frames) + " frames");
        return false;
      }
      ordered.emplace_back(frame, &keyframe);
    }
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const auto& left, const auto& right) {
                       return left.first < right.first;
                     });
    if (ordered.size() + guide_clips.size() > kH3MaximumKeyframes) {
      SetError(error, "MiniMax H3 accepts at most " +
                          std::to_string(kH3MaximumKeyframes) +
                          " keyframes, guide frames and guide clips");
      return false;
    }
    for (std::size_t index = 1; index < ordered.size(); ++index) {
      if (ordered[index].first == ordered[index - 1].first) {
        SetError(error, "MiniMax H3 got two images for frame " +
                            std::to_string(ordered[index].first));
        return false;
      }
    }
    for (std::size_t index = 0; index < guide_clips.size(); ++index) {
      for (std::size_t other = 0; other < index; ++other) {
        if (guide_clips[other].frame == guide_clips[index].frame) {
          SetError(error, "MiniMax H3 got two guide clips for frame " +
                              std::to_string(guide_clips[index].frame));
          return false;
        }
      }
      for (const auto& [frame, keyframe] : ordered) {
        (void)keyframe;
        if (frame == guide_clips[index].frame) {
          SetError(error,
                   "MiniMax H3 got an image and a guide clip for frame " +
                       std::to_string(frame));
          return false;
        }
      }
    }
    canvases.reserve(ordered.size());
    for (const auto& [frame, keyframe] : ordered) {
      canvases.push_back(FitKeyframeToCanvas(keyframe->rgb, keyframe->width,
                                             keyframe->height, geometry->width,
                                             geometry->height));
      if (canvases.back().empty()) {
        SetError(error, "MiniMax H3 keyframe is not a valid RGB8 image");
        return false;
      }
      keyframe_frames.push_back(frame);
      const KeyframeImage image{.width = geometry->width,
                                .height = geometry->height,
                                .rgb = canvases.back()};
      if (keyframe->vision) {
        vision_images.push_back(image);
      }
      keyframe_images.push_back(image);
    }
  }
  if (request.audio_guides.size() > kH3MaximumAudioGuides) {
    SetError(error, "MiniMax H3 accepts at most " +
                        std::to_string(kH3MaximumAudioGuides) +
                        " audio guides");
    return false;
  }

  // Ref2VA: the references replace keyframes and guides; their pictures
  // and video blocks are the vision blocks of the presentation.
  ReferencePlan reference_plan;
  const bool references = !request.references.empty();
  if (references) {
    if (!request.keyframes.empty() || !request.video_guides.empty() ||
        !request.audio_guides.empty() || request.control.has_value()) {
      SetError(error, "MiniMax H3 Ref2VA references cannot be combined with "
                      "keyframes, guides or a control");
      return false;
    }
    if (request.vision_projector.empty()) {
      SetError(error, "MiniMax H3 Ref2VA needs the vision projector "
                      "(--vision-projector)");
      return false;
    }
    if (!PlanReferences(request.references, *geometry,
                        request.reference_image_size_max, &reference_plan,
                        error)) {
      return false;
    }
    vision_images = reference_plan.vision_images;
  }
  std::vector<PresentationEntry> presentation;
  if (references) {
    presentation = reference_plan.presentation;
  }

  // The FL2VA presentation: per keyframe a "<Picture i>: " label and a
  // vision block (tagged as video for the DiT), then the prompt verbatim.
  // On Windows the vision tower and the text encoder run in a child process
  // (EncodePromptIsolated); the image block grids follow from the canvas.
  std::vector<PromptVisionBlock> vision_blocks;
  const bool use_vision =
      !vision_images.empty() && !request.vision_projector.empty();
  const bool isolate_prompt = PromptIsolationEnabled();
  ClearDeviceError();
  TraceStage("prompt phase start");
  if (use_vision && isolate_prompt) {
    for (const KeyframeImage& image : vision_images) {
      if (image.width % 32 != 0 || image.height % 32 != 0) {
        SetError(error,
                 "MiniMax H3 keyframe vision needs 32-pixel canvas sides");
        return false;
      }
      PromptVisionBlock block;
      block.grid_height = static_cast<std::uint32_t>(image.height / 32);
      block.grid_width = static_cast<std::uint32_t>(image.width / 32);
      vision_blocks.push_back(std::move(block));
    }
  } else if (use_vision) {
    Report(progress, progress_opaque, "vision", 0, 1);
    begin = Clock::now();
    if (!EncodeKeyframeVision(request.vision_projector, vision_images,
                              cancellation, &vision_blocks, error)) {
      return false;
    }
    local.vision_ms = Milliseconds(begin, Clock::now());
    TraceStage("vision encoded");
    Report(progress, progress_opaque, "vision", 1, 1);
  }
  begin = Clock::now();
  Tokenizer tokenizer;
  std::vector<std::uint32_t> tokens;
  std::vector<std::uint8_t> tags;
  if (!Tokenizer::Load(request.model_root / "FL2VA/tokenizer/tokenizer.json",
                       &tokenizer, error)) {
    return false;
  }
  if (!references) {
    for (std::size_t index = 0; index < vision_blocks.size(); ++index) {
      presentation.push_back(
          {"<Picture " + std::to_string(index + 1) + ">: ",
           static_cast<int>(index)});
    }
  } else if (!use_vision || vision_blocks.size() != vision_images.size()) {
    SetError(error, "MiniMax H3 Ref2VA vision blocks are missing");
    return false;
  }
  // Ref2VA: "<Picture i>: ", "<Audio j>: ", "<Video k>: " and the video's
  // "<T.T seconds>" labels, each tokenized on its own as in the reference.
  for (const PresentationEntry& entry : presentation) {
    std::vector<std::uint32_t> label;
    if (!tokenizer.Encode(entry.label, false, &label, error)) {
      return false;
    }
    tokens.insert(tokens.end(), label.begin(), label.end());
    tags.insert(tags.end(), label.size(), 1);
    if (entry.vision < 0) {
      continue;
    }
    const auto index = static_cast<std::size_t>(entry.vision);
    if (index >= vision_blocks.size()) {
      SetError(error, "MiniMax H3 presentation names a missing vision block");
      return false;
    }
    tokens.push_back(kVisionStartToken);
    vision_blocks[index].begin = tokens.size();
    const std::size_t rows =
        static_cast<std::size_t>(vision_blocks[index].grid_height) *
        vision_blocks[index].grid_width;
    tokens.insert(tokens.end(), rows, kImagePadToken);
    tokens.push_back(kVisionEndToken);
    tags.insert(tags.end(), rows + 2U, 0);
    local.vision_tokens += rows;
  }
  {
    std::vector<std::uint32_t> prompt;
    if (!tokenizer.EncodePrompt(request.prompt, &prompt, error) ||
        prompt.empty()) {
      return false;
    }
    tokens.insert(tokens.end(), prompt.begin(), prompt.end());
    tags.insert(tags.end(), prompt.size(), 1);
  }
  local.tokenizer_ms = Milliseconds(begin, Clock::now());
  local.prompt_tokens = tokens.size();

  // The text rows are known: check that the DiT phase can fit before the
  // prompt, guides and references are encoded. Audio guides count with the
  // longest they can be; the check before the transformer loads (below)
  // uses the encoded sizes. A layout that cannot be built here fails later
  // with its own error.
  {
    std::vector<ImageGuidePlacement> image_guides;
    for (const int frame : keyframe_frames) {
      image_guides.push_back({.frame = frame});
    }
    for (const GuideClipPlan& clip : guide_clips) {
      image_guides.push_back(
          {.frame = clip.frame,
           .latent_frames = GuideClipLatentFrames(clip.pixel_frames),
           .pixel_frames = clip.pixel_frames});
    }
    std::vector<AudioGuidePlacement> audio_guides;
    for (const GenerationAudioGuide& guide : request.audio_guides) {
      const int frame = guide.frame < 0
                            ? guide.frame + geometry->temporal.frames
                            : guide.frame;
      const int room = MaximumAudioGuideFrames(*geometry, frame);
      if (room >= 1) {
        audio_guides.push_back({.frame = frame, .latent_frames = room});
      }
    }
    std::vector<ReferencePlacement> placements;
    for (const ReferencePlan::Item& item : reference_plan.items) {
      placements.push_back(item.placement);
    }
    std::string layout_error;
    const auto planned =
        BuildReferenceLayout(tokens.size(), *geometry, image_guides,
                             audio_guides, placements, &layout_error);
    std::optional<ModelInventory> patch;
    if (request.control.has_value()) {
      std::string patch_error;
      patch = ModelInventory::InspectControlPatch(request.control->model,
                                                  &patch_error);
    }
    H3ResidencyChoice early;
    if (planned.has_value() &&
        !CheckDitMemory(request, *inventory, *geometry, *planned,
                        patch.has_value() ? &*patch : nullptr, "planned",
                        &early, &local, error)) {
      return false;
    }
  }

  Report(progress, progress_opaque, "prompt", 0, 1);
  begin = Clock::now();
  PromptEmbedding embedding;
  // Prompt cache (GUFO_H3_CACHE_DIR): the layer-50 rows depend only on the
  // token ids, the image blocks' grids and pixels, the encoder and vision
  // weights, the encoding path and the GPU backend. A hit replays the
  // bytes an earlier miss produced and skips the 62 GiB encoder pass.
  const std::optional<StageCacheOptions> stage_cache =
      StageCacheFromEnvironment();
  std::string prompt_cache_key;
  if (stage_cache.has_value()) {
    prompt_cache_key = PromptCacheKey(
        *inventory, tokens, vision_blocks,
        use_vision ? std::span<const KeyframeImage>(vision_images)
                   : std::span<const KeyframeImage>(),
        use_vision ? request.vision_projector : std::filesystem::path(),
        isolate_prompt);
    std::string cache_error;
    auto cached = LoadStageArrays(*stage_cache, "prompt", prompt_cache_key,
                                  &cache_error);
    if (!cache_error.empty()) {
      TraceStage(cache_error.c_str());
    }
    if (cached.has_value() && cached->size() == 1 &&
        cached->front().size() == tokens.size() * kH3TextConditionWidth) {
      embedding.tokens = tokens.size();
      embedding.width = kH3TextConditionWidth;
      embedding.values = std::move(cached->front());
      local.prompt_cache_hit = true;
      TraceStage("prompt cache hit");
    }
  }
  if (local.prompt_cache_hit) {
    // Replayed from the stage cache above.
  } else if (isolate_prompt) {
    const PromptIsolationInput isolated{
        .model_root = request.model_root,
        .manifest = request.source_manifest,
        .projector =
            use_vision ? request.vision_projector : std::filesystem::path(),
        .images = use_vision ? std::span<const KeyframeImage>(vision_images)
                             : std::span<const KeyframeImage>(),
        .tokens = tokens,
        .blocks = vision_blocks};
    if (!EncodePromptIsolated(isolated, cancellation, &embedding,
                              &local.prompt_encoder, &local.vision_ms, error)) {
      return false;
    }
  } else {
    PromptEncoderOptions prompt_options;
    prompt_options.vision_blocks = vision_blocks;
    if (!EncodePromptLayer50(*inventory, tokens, prompt_options, cancellation,
                             &embedding, &local.prompt_encoder, error)) {
      return false;
    }
  }
  if (stage_cache.has_value() && !local.prompt_cache_hit &&
      embedding.tokens == tokens.size() &&
      embedding.width == kH3TextConditionWidth &&
      AllFiniteBf16(embedding.values)) {
    std::string cache_error;
    const std::vector<std::vector<std::uint16_t>> arrays = {embedding.values};
    if (!StoreStageArrays(*stage_cache, "prompt", prompt_cache_key, arrays,
                          &cache_error)) {
      TraceStage(cache_error.c_str());
    }
  }
  vision_blocks.clear();
  TraceStage("prompt encoded");
  local.prompt_ms = Milliseconds(begin, Clock::now());
  Report(progress, progress_opaque, "prompt", 1, 1);
  const std::size_t video_elements =
      kH3VideoLatentChannels *
      static_cast<std::size_t>(geometry->temporal.video_latent_frames) *
      static_cast<std::size_t>(geometry->latent_height) *
      static_cast<std::size_t>(geometry->latent_width);
  auto noise =
      BuildInitialNoise(request.seed, video_elements, kH3AudioLatentChannels,
                        geometry->temporal.audio_latent_frames, error);
  if (!noise.has_value()) {
    return false;
  }
  std::vector<std::vector<float>> keyframe_latents;
  if (!keyframe_images.empty()) {
    Report(progress, progress_opaque, "keyframes", 0, 1);
    begin = Clock::now();
    std::vector<KeyframeMoments> moments;
    if (!EncodeKeyframeMoments(*inventory, keyframe_images, cancellation,
                               &moments, &local.keyframe_encoder, error)) {
      return false;
    }
    for (std::size_t index = 0; index < moments.size(); ++index) {
      std::vector<float> latent;
      // The posterior sample is seeded independently of the request, as in
      // the reference; the anchor noise follows the request seed.
      if (!BuildKeyframeConditioning(
              *inventory, moments[index], kH3KeyframeEncodeSeed,
              request.seed ^ (0x9E3779B97F4A7C15ULL * (index + 1U)), &latent,
              error)) {
        return false;
      }
      keyframe_latents.push_back(std::move(latent));
    }
    local.keyframes = keyframe_latents.size();
    local.keyframe_ms = Milliseconds(begin, Clock::now());
    TraceStage("keyframes encoded");
    Report(progress, progress_opaque, "keyframes", 1, 1);
  }
  // Guide clips: every frame centre-cropped to the canvas, the clip encoded
  // by the causal 3D encoder to 5k + 2 latent frames, appended after the
  // single-frame guides (packed order is free; rotary time places them).
  std::vector<int> keyframe_latent_frames(keyframe_latents.size(), 1);
  if (!guide_clips.empty()) {
    const int total = static_cast<int>(guide_clips.size());
    Report(progress, progress_opaque, "guide_clips", 0, total);
    begin = Clock::now();
    const std::size_t canvas_bytes =
        static_cast<std::size_t>(geometry->width) *
        static_cast<std::size_t>(geometry->height) * 3U;
    for (std::size_t index = 0; index < guide_clips.size(); ++index) {
      const GuideClipPlan& clip = guide_clips[index];
      const GenerationVideoGuide& guide = *clip.guide;
      const std::size_t source_bytes = static_cast<std::size_t>(guide.width) *
                                       static_cast<std::size_t>(guide.height) *
                                       3U;
      std::vector<std::uint8_t> canvas;
      canvas.reserve(canvas_bytes *
                     static_cast<std::size_t>(clip.pixel_frames));
      for (int frame = 0; frame < clip.pixel_frames; ++frame) {
        const std::vector<std::uint8_t> fitted = FitKeyframeToCanvas(
            std::span(guide.rgb).subspan(
                source_bytes * static_cast<std::size_t>(frame), source_bytes),
            guide.width, guide.height, geometry->width, geometry->height);
        if (fitted.size() != canvas_bytes) {
          SetError(error, "MiniMax H3 guide clip frame is not a valid image");
          return false;
        }
        canvas.insert(canvas.end(), fitted.begin(), fitted.end());
      }
      std::vector<KeyframeMoments> moments;
      VideoVaeEncoderTelemetry clip_telemetry;
      if (!EncodeGuideClipMoments(*inventory, geometry->width,
                                  geometry->height, canvas, clip.pixel_frames,
                                  cancellation, &moments, &clip_telemetry,
                                  error)) {
        return false;
      }
      std::vector<std::uint8_t>().swap(canvas);
      const std::size_t guide_index = keyframe_latents.size();
      std::vector<float> latent;
      if (!BuildGuideClipConditioning(
              *inventory, moments, kH3KeyframeEncodeSeed,
              request.seed ^ (0x9E3779B97F4A7C15ULL * (guide_index + 1U)),
              &latent, error)) {
        return false;
      }
      keyframe_latent_frames.push_back(static_cast<int>(moments.size()));
      keyframe_frames.push_back(clip.frame);
      keyframe_latents.push_back(std::move(latent));
      local.guide_clip_latent_frames += moments.size();
      local.keyframe_encoder.tiles += clip_telemetry.tiles;
      Report(progress, progress_opaque, "guide_clips",
             static_cast<int>(index) + 1, total);
    }
    local.guide_clips = guide_clips.size();
    local.guide_clip_ms = Milliseconds(begin, Clock::now());
    TraceStage("guide clips encoded");
  }
  // Audio guides: AudioVAE posterior mean, cropped to the audio track that
  // remains behind the guide's frame (MiniMaxH3AddGuide audio).
  std::vector<AudioGuideLatent> audio_guides;
  if (!request.audio_guides.empty()) {
    Report(progress, progress_opaque, "audio_guides", 0, 1);
    begin = Clock::now();
    AudioVaeEncoderTelemetry encoder_telemetry;
    auto encoder = AudioVaeEncoder::Create(*inventory, cancellation,
                                           &encoder_telemetry, error);
    if (encoder == nullptr) {
      return false;
    }
    for (const GenerationAudioGuide& guide : request.audio_guides) {
      int frame = guide.frame;
      if (frame < 0) {
        frame += geometry->temporal.frames;
      }
      const int room = MaximumAudioGuideFrames(*geometry, frame);
      if (room < 1) {
        SetError(error, "MiniMax H3 audio guide frame " +
                            std::to_string(guide.frame) +
                            " is past the end of the video's audio track");
        return false;
      }
      // The encoder's convolutions reach about 11 latent frames ahead and its
      // attention is causal, so 16 frames of margin keep the kept frames
      // exact while long clips are not encoded in full.
      AudioWaveform clip = guide.waveform;
      const std::size_t keep_samples =
          static_cast<std::size_t>(room + 16) * kH3AudioVaeHopLength;
      if (static_cast<std::size_t>(clip.samples) > keep_samples) {
        std::vector<float> cropped(keep_samples * 2U);
        for (int track = 0; track < 2; ++track) {
          std::copy_n(clip.pcm.begin() +
                          static_cast<std::ptrdiff_t>(track) * clip.samples,
                      keep_samples,
                      cropped.begin() +
                          static_cast<std::ptrdiff_t>(track * keep_samples));
        }
        clip.pcm = std::move(cropped);
        clip.samples = static_cast<int>(keep_samples);
      }
      AudioGuideLatent latent{.frame = frame};
      if (!encoder->Encode(clip, cancellation, &latent.latent,
                           &latent.latent_frames, &encoder_telemetry, error)) {
        return false;
      }
      if (latent.latent_frames > room) {
        // Keep the first `room` frames of every [channel][track] row.
        std::vector<float> kept(static_cast<std::size_t>(room) *
                                kH3AudioLatentChannels * kH3AudioTracks);
        for (std::size_t row = 0; row < kH3AudioLatentChannels * kH3AudioTracks;
             ++row) {
          std::copy_n(latent.latent.begin() + static_cast<std::ptrdiff_t>(row) *
                                                  latent.latent_frames,
                      room,
                      kept.begin() + static_cast<std::ptrdiff_t>(row) * room);
        }
        latent.latent = std::move(kept);
        latent.latent_frames = room;
      }
      local.audio_guide_frames +=
          static_cast<std::size_t>(latent.latent_frames);
      audio_guides.push_back(std::move(latent));
    }
    encoder.reset();
    local.audio_guides = audio_guides.size();
    local.audio_guide_ms = Milliseconds(begin, Clock::now());
    TraceStage("audio guides encoded");
    Report(progress, progress_opaque, "audio_guides", 1, 1);
  }
  // Audio noise mask: the source audio's latent (AudioVAE posterior mean,
  // like an audio guide) and the rows it keeps.
  std::vector<float> audio_mask_latent;
  std::vector<std::uint8_t> audio_keep;
  if (request.audio_mask_source.has_value()) {
    Report(progress, progress_opaque, "audio_mask", 0, 1);
    const int frames = geometry->temporal.audio_latent_frames;
    const AudioWaveform& source = *request.audio_mask_source;
    // The mask is stretched over the whole source clip, like ComfyUI.
    const int source_frames = static_cast<int>(
        (static_cast<std::size_t>(source.samples) + kH3AudioVaeHopLength - 1U) /
        kH3AudioVaeHopLength);
    bool partial = false;
    auto keep = AudioKeepRows(request.audio_mask, source_frames, frames,
                              &partial, error);
    if (!keep) {
      return false;
    }
    audio_keep = std::move(*keep);
    AudioVaeEncoderTelemetry encoder_telemetry;
    auto encoder = AudioVaeEncoder::Create(*inventory, cancellation,
                                           &encoder_telemetry, error);
    if (encoder == nullptr) {
      return false;
    }
    // As for the guides: encode only the frames the video keeps, with 16
    // frames of margin for the encoder's reach.
    AudioWaveform clip = source;
    const std::size_t keep_samples =
        static_cast<std::size_t>(frames + 16) * kH3AudioVaeHopLength;
    if (static_cast<std::size_t>(clip.samples) > keep_samples) {
      std::vector<float> cropped(keep_samples * 2U);
      for (int track = 0; track < 2; ++track) {
        std::copy_n(clip.pcm.begin() +
                        static_cast<std::ptrdiff_t>(track) * clip.samples,
                    keep_samples,
                    cropped.begin() +
                        static_cast<std::ptrdiff_t>(track * keep_samples));
      }
      clip.pcm = std::move(cropped);
      clip.samples = static_cast<int>(keep_samples);
    }
    std::vector<float> latent;
    int latent_frames = 0;
    if (!encoder->Encode(clip, cancellation, &latent, &latent_frames,
                         &encoder_telemetry, error)) {
      return false;
    }
    encoder.reset();
    // [32][2][frames]: the source trimmed, zero-padded behind its end
    // (those rows generate anyway).
    audio_mask_latent.assign(static_cast<std::size_t>(frames) *
                                 kH3AudioLatentChannels * kH3AudioTracks,
                             0.0F);
    const int copied = std::min(latent_frames, frames);
    for (std::size_t row = 0; row < kH3AudioLatentChannels * kH3AudioTracks;
         ++row) {
      std::copy_n(latent.begin() + static_cast<std::ptrdiff_t>(row) *
                                       latent_frames,
                  copied,
                  audio_mask_latent.begin() +
                      static_cast<std::ptrdiff_t>(row) * frames);
    }
    for (int track = 0; track < 2; ++track) {
      for (int frame = copied; frame < frames; ++frame) {
        audio_keep[static_cast<std::size_t>(track * frames + frame)] = 0U;
      }
    }
    TraceStage(partial ? "audio mask encoded (partial values rounded)"
                       : "audio mask encoded");
    Report(progress, progress_opaque, "audio_mask", 1, 1);
  }
  // Ref2VA: the reference blocks, and the Ref2VA transformer for them.
  std::vector<ReferenceLatent> reference_latents;
  std::optional<ModelInventory> reference_inventory;
  if (references) {
    begin = Clock::now();
    Report(progress, progress_opaque, "references", 0, 1);
    if (!EncodeReferences(*inventory, reference_plan, request.seed,
                          cancellation, &reference_latents,
                          &local.keyframe_encoder, error)) {
      return false;
    }
    reference_inventory = inventory->WithTransformerPartition("Ref2VA", error);
    if (!reference_inventory.has_value()) {
      return false;
    }
    local.guide_clip_ms += Milliseconds(begin, Clock::now());
    TraceStage("references encoded");
    Report(progress, progress_opaque, "references", 1, 1);
  }
  // Fun-ControlNet: the control rows from the control video, mask and
  // source video, encoded before the transformer loads.
  std::optional<ModelInventory> control_inventory;
  std::vector<float> control_rows;
  DenoiserControl denoiser_control;
  if (request.control.has_value()) {
    begin = Clock::now();
    Report(progress, progress_opaque, "control", 0, 1);
    control_inventory =
        ModelInventory::InspectControlPatch(request.control->model, error);
    if (!control_inventory.has_value()) {
      return false;
    }
    // Fun-ControlNet-Union 2.0 (10 control blocks) puts the masked holes at
    // the VAE's mid-gray (inpaint_masked_pixel_mode post_norm); v1 (5)
    // leaves them black.
    const bool post_norm = CountControlBlocks(*control_inventory) >= 10;
    VideoVaeEncoderTelemetry control_telemetry;
    if (!BuildControlRows(*inventory, *request.control, *geometry, post_norm,
                          cancellation, &control_rows, &control_telemetry,
                          error)) {
      return false;
    }
    local.keyframe_encoder.encode_ms += control_telemetry.encode_ms;
    local.keyframe_encoder.load_ms += control_telemetry.load_ms;
    local.keyframe_encoder.tiles += control_telemetry.tiles;
    denoiser_control = {
        .inventory = &*control_inventory,
        .rows = control_rows,
        .columns = kH3ControlColumns,
        .strength = request.control->strength,
        .sigma_start = ControlPercentToSigma(request.control->start_percent,
                                             request.video_sigma_shift),
        .sigma_end = ControlPercentToSigma(request.control->end_percent,
                                           request.video_sigma_shift)};
    local.control_ms = Milliseconds(begin, Clock::now());
    TraceStage("control encoded");
    Report(progress, progress_opaque, "control", 1, 1);
  }
  std::shared_ptr<const LoraAdapter> lora;
  if (!request.lora_path.empty()) {
    lora = LoraAdapter::Open(request.lora_path, request.lora_strength, error,
                             {.base_path = request.lora_base_path,
                              .max_raw_t = request.lora_max_raw_t,
                              .adapter_steps = request.lora_adapter_steps});
    if (lora == nullptr) {
      return false;
    }
    // An adapter whose modules match no transformer projection would
    // change nothing; partly matching ones are reported.
    std::string coverage_warning;
    if (!CheckLoraTargets(*lora, &coverage_warning, error)) {
      return false;
    }
    if (!coverage_warning.empty()) {
      std::fprintf(stderr, "warning: %s\n", coverage_warning.c_str());
    }
    const LoraCoverage coverage = CheckLoraCoverage(*lora);
    local.lora_merged_modules = coverage.merged;
    local.lora_unmatched_modules = coverage.unmatched.size();
    local.lora_modules = lora->modules();
    if (lora->pi_flow()) {
      local.lora_full_tensors = lora->tensors();
      local.lora_max_raw_t = lora->pi_flow_max_raw_t();
    }
  }
  if (tags.size() != embedding.tokens) {
    SetError(error, "MiniMax H3 prompt tags differ from the prompt rows");
    return false;
  }
  // The final memory check with the encoded guides and references, against
  // what is free now; it decides the resident block count.
  H3ResidencyChoice residency;
  {
    std::vector<ImageGuidePlacement> image_guides;
    for (std::size_t index = 0; index < keyframe_frames.size(); ++index) {
      const int latent_frames = keyframe_latent_frames[index];
      image_guides.push_back(
          {.frame = keyframe_frames[index],
           .latent_frames = latent_frames,
           .pixel_frames = latent_frames <= 1
                               ? 1
                               : ((latent_frames - 2) / 5) * 17 + 5});
    }
    std::vector<AudioGuidePlacement> audio_placements;
    for (const AudioGuideLatent& guide : audio_guides) {
      audio_placements.push_back(
          {.frame = guide.frame, .latent_frames = guide.latent_frames});
    }
    std::vector<ReferencePlacement> placements;
    for (const ReferenceLatent& reference : reference_latents) {
      placements.push_back(reference.placement);
    }
    const auto layout =
        BuildReferenceLayout(embedding.tokens, *geometry, image_guides,
                             audio_placements, placements, error);
    if (!layout.has_value() ||
        !CheckDitMemory(request, *inventory, *geometry, *layout,
                        control_inventory.has_value() ? &*control_inventory
                                                      : nullptr,
                        "transformer", &residency, &local, error)) {
      return false;
    }
  }
  auto denoiser = DenoiserSession::Create(
      reference_inventory.has_value() ? *reference_inventory : *inventory,
      {.geometry = *geometry,
       .evaluations = request.parameters.evaluations,
       .text_rows = embedding.tokens,
       .active_blocks = request.parameters.active_blocks,
       .reuse_interval = request.parameters.reuse_interval,
       .row_parallel_attention = request.parameters.row_parallel_attention,
       .sparse_attention = request.sparse_attention,
       .lora = lora.get(),
       .video_sigma_shift = request.video_sigma_shift,
       .audio_sigma_shift = request.audio_sigma_shift,
       .control = request.control.has_value() ? &denoiser_control : nullptr,
       .dit_resident_blocks = residency.resident_blocks,
       .dit_stream_slots = std::max<std::size_t>(residency.stream_slots, 1)},
      {.layer50 = embedding.values,
       .tags = tags,
       .keyframe_latents = keyframe_latents,
       .keyframe_frames = keyframe_frames,
       .keyframe_latent_frames = keyframe_latent_frames,
       .audio_guides = audio_guides,
       .audio_mask_latent = audio_mask_latent,
       .audio_keep = audio_keep,
       .references = reference_latents},
      cancellation, &local.denoiser, error);
  if (denoiser == nullptr) {
    return false;
  }
  ProgressBridge denoiser_progress{progress, progress_opaque, "denoiser"};
  denoiser->SetPreview(request.preview);
  begin = Clock::now();
  if (!denoiser->DenoiseWithProgress(
          noise->video, noise->audio, cancellation, ForwardDenoiserProgress,
          &denoiser_progress, &local.denoiser, error)) {
    return false;
  }
  local.denoiser_ms = Milliseconds(begin, Clock::now());
  denoiser.reset();
  TraceStage("denoiser released");
  if (!request.latents_directory.empty()) {
    Report(progress, progress_opaque, "latents", 0, 1);
    const std::span<const unsigned char> prompt_bytes(
        reinterpret_cast<const unsigned char*>(request.prompt.data()),
        request.prompt.size());
    const std::span<const unsigned char> conditioning_bytes(
        reinterpret_cast<const unsigned char*>(embedding.values.data()),
        embedding.values.size() * sizeof(std::uint16_t));
    const LatentManifestContext context{
        .parameters = &request.parameters,
        .seed = request.seed,
        .prompt_sha256 = Sha256(prompt_bytes),
        .conditioning_sha256 = Sha256(conditioning_bytes),
    };
    if (!WriteLatentsAtomic(request.latents_directory, *geometry, noise->video,
                            noise->audio, &context, cancellation, error)) {
      return false;
    }
    Report(progress, progress_opaque, "latents", 1, 1);
  }

  // gufo.latent_upscale: the DiT ran at the internal canvas; the latent
  // upscaler resizes the video latent to the output canvas, which the VAE
  // then decodes (no decode -> pixel upscale -> encode round trip).
  GenerationGeometry decode_geometry = *geometry;
  if (request.latent_upscale_tier != 0) {
    begin = Clock::now();
    Report(progress, progress_opaque, "latent_upscale", 0, 1);
    const auto output_geometry = ResolveGenerationGeometry(
        request.parameters.output_width, request.parameters.output_height,
        request.parameters.frames, error);
    if (!output_geometry.has_value()) {
      return false;
    }
    auto weights =
        LoadLatentUpscalerWeights(request.latent_upscaler_path, error);
    if (!weights.has_value()) {
      return false;
    }
    LatentUpscalerTelemetry upscale_telemetry;
    auto upscaler = LatentUpscalerSession::Create(*weights, &upscale_telemetry,
                                                  error);
    weights.reset();
    std::vector<float> upscaled;
    if (upscaler == nullptr ||
        !upscaler->Upscale(noise->video, geometry->temporal.video_latent_frames,
                           geometry->latent_height, geometry->latent_width,
                           output_geometry->latent_height,
                           output_geometry->latent_width,
                           request.latent_upscale_tier, &upscaled,
                           &upscale_telemetry, error)) {
      if (error != nullptr && error->empty()) {
        SetError(error, "MiniMax H3 latent upscale failed");
      }
      return false;
    }
    upscaler.reset();
    noise->video = std::move(upscaled);
    decode_geometry = *output_geometry;
    local.latent_upscale_ms = Milliseconds(begin, Clock::now());
    Report(progress, progress_opaque, "latent_upscale", 1, 1);
    TraceStage("latent upscaler released");
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 generation cancelled");
    return false;
  }

  begin = Clock::now();
  // Without diagnostic frames only the MP4's 8-bit frames are needed: the
  // decoder quantizes each frame as soon as it is blended (the same bytes
  // ToRgb24 makes) and never holds the whole video as F32.
  const bool rgb24_frames = request.frames_directory.empty();
  auto video_decoder = VideoVaeDecoder::Create(
      *inventory, {.geometry = decode_geometry, .rgb24 = rgb24_frames},
      cancellation, &local.video_vae, error);
  if (video_decoder == nullptr) {
    return false;
  }
  ProgressBridge video_progress{progress, progress_opaque, "video_vae"};
  VideoFrames frames;
  const bool video_ok =
      request.parameters.selected_frames.empty()
          ? video_decoder->Decode(noise->video, cancellation,
                                  ForwardVideoProgress, &video_progress,
                                  &frames, &local.video_vae, error)
          : video_decoder->DecodeSelected(
                noise->video, request.parameters.selected_frames, cancellation,
                ForwardVideoProgress, &video_progress, &frames,
                &local.video_vae, error);
  if (!video_ok) {
    return false;
  }
  local.video_vae_ms = Milliseconds(begin, Clock::now());
  local.first_preview_ms = Milliseconds(total_begin, Clock::now());
  video_decoder.reset();
  TraceStage("video decoder released");

  if (!request.frames_directory.empty() &&
      !WriteDiagnosticFrames(request.frames_directory, frames, cancellation,
                             error)) {
    return false;
  }

  if (request.parameters.decode_audio) {
    begin = Clock::now();
    auto audio_decoder = AudioVaeDecoder::Create(
        *inventory, geometry->temporal.audio_latent_frames, cancellation,
        &local.audio_vae, error);
    if (audio_decoder == nullptr) {
      return false;
    }
    ProgressBridge audio_progress{progress, progress_opaque, "audio_vae"};
    AudioWaveform waveform;
    if (!audio_decoder->Decode(noise->audio, cancellation, ForwardAudioProgress,
                               &audio_progress, &waveform, &local.audio_vae,
                               error)) {
      return false;
    }
    local.audio_vae_ms = Milliseconds(begin, Clock::now());
    audio_decoder.reset();
    if (request.parameters.mux) {
      begin = Clock::now();
      const std::vector<std::uint8_t> rgb24 =
          rgb24_frames ? std::move(frames.rgb24) : ToRgb24(frames);
      if (!WriteSynchronizedMp4(
              request.output_path, rgb24,
              static_cast<int>(frames.frame_indices.size()),
              {.input_width = frames.width,
               .input_height = frames.height,
               .output_width = request.parameters.output_width,
               .output_height = request.parameters.output_height,
               .fps = kH3FramesPerSecond},
              waveform.pcm, waveform.samples, waveform.channels,
              waveform.sample_rate, cancellation, &local.media, error)) {
        return false;
      }
      local.media_ms = Milliseconds(begin, Clock::now());
    }
  }
  local.total_ms = Milliseconds(total_begin, Clock::now());
  if (telemetry != nullptr) {
    *telemetry = std::move(local);
  }
  return true;
#endif
}

std::string GenerationTelemetryJson(const GenerationTelemetry& telemetry) {
  std::uint64_t prompt_weight_bytes = 0;
  double prompt_load_ms = 0.0;
  double prompt_prefetch_wait_ms = 0.0;
  double prompt_submit_ms = 0.0;
  double prompt_gpu_ms = 0.0;
  for (const PromptEncoderLayerTelemetry& layer :
       telemetry.prompt_encoder.layers) {
    prompt_weight_bytes += layer.weight_bytes;
    prompt_load_ms += layer.load_ms;
    prompt_prefetch_wait_ms += layer.prefetch_wait_ms;
    prompt_submit_ms += layer.submit_ms;
    prompt_gpu_ms += layer.gpu_ms;
  }
  std::ostringstream output;
  output << std::fixed << std::setprecision(3) << "{\n"
         << "  \"schema\": \"gufo.minimax-h3-generation-telemetry.v1\",\n"
         << "  \"prompt_tokens\": " << telemetry.prompt_tokens << ",\n"
         << "  \"inventory_ms\": " << telemetry.inventory_ms << ",\n"
         << "  \"inventory_json_bytes\": "
         << telemetry.inventory.json_bytes_read << ",\n"
         << "  \"inventory_header_bytes\": "
         << telemetry.inventory.safetensors_header_bytes_read << ",\n"
         << "  \"inventory_payload_bytes\": "
         << telemetry.inventory.payload_bytes_read << ",\n"
         << "  \"tokenizer_ms\": " << telemetry.tokenizer_ms << ",\n"
         << "  \"prompt_ms\": " << telemetry.prompt_ms << ",\n"
         << "  \"prompt_cache_hit\": "
         << (telemetry.prompt_cache_hit ? "true" : "false") << ",\n"
         << "  \"keyframes\": " << telemetry.keyframes << ",\n"
         << "  \"keyframe_ms\": " << telemetry.keyframe_ms << ",\n"
         << "  \"audio_guides\": " << telemetry.audio_guides << ",\n"
         << "  \"audio_guide_frames\": " << telemetry.audio_guide_frames
         << ",\n"
         << "  \"audio_guide_ms\": " << telemetry.audio_guide_ms << ",\n"
         << "  \"guide_clips\": " << telemetry.guide_clips << ",\n"
         << "  \"guide_clip_latent_frames\": "
         << telemetry.guide_clip_latent_frames << ",\n"
         << "  \"guide_clip_ms\": " << telemetry.guide_clip_ms << ",\n"
         << "  \"control_ms\": " << telemetry.control_ms << ",\n"
         << "  \"control_blocks\": " << telemetry.denoiser.control_blocks
         << ",\n"
         << "  \"control_weight_bytes\": "
         << telemetry.denoiser.control_weight_bytes << ",\n"
         << "  \"control_load_ms\": " << telemetry.denoiser.control_load_ms
         << ",\n"
         << "  \"control_resident_blocks\": "
         << telemetry.denoiser.control_resident_blocks << ",\n"
         << "  \"control_stream_loads\": "
         << telemetry.denoiser.control_stream_loads << ",\n"
         << "  \"control_stream_ms\": " << telemetry.denoiser.control_stream_ms
         << ",\n"
         << "  \"dit_resident_blocks\": " << telemetry.denoiser.dit_resident_blocks
         << ",\n"
         << "  \"dit_stream_slots\": " << telemetry.denoiser.dit_stream_slots
         << ",\n"
         << "  \"dit_stream_loads\": " << telemetry.denoiser.dit_stream_loads
         << ",\n"
         << "  \"dit_stream_ms\": " << telemetry.denoiser.dit_stream_ms << ",\n"
         << "  \"memory_estimate_bytes\": " << telemetry.memory_estimate_bytes
         << ",\n"
         << "  \"memory_available_bytes\": "
         << telemetry.memory_available_bytes << ",\n"
         << "  \"vision_ms\": " << telemetry.vision_ms << ",\n"
         << "  \"vision_tokens\": " << telemetry.vision_tokens << ",\n"
         << "  \"keyframe_encoder_load_ms\": "
         << telemetry.keyframe_encoder.load_ms << ",\n"
         << "  \"keyframe_encoder_tiles\": " << telemetry.keyframe_encoder.tiles
         << ",\n"
         << "  \"lora_modules\": " << telemetry.lora_modules << ",\n"
         << "  \"lora_merged_modules\": " << telemetry.lora_merged_modules
         << ",\n"
         << "  \"lora_unmatched_modules\": "
         << telemetry.lora_unmatched_modules << ",\n"
         << "  \"lora_full_tensors\": " << telemetry.lora_full_tensors << ",\n"
         << "  \"lora_max_raw_t\": " << telemetry.lora_max_raw_t << ",\n"
         << "  \"prompt_weight_bytes\": " << prompt_weight_bytes << ",\n"
         << "  \"prompt_load_ms\": " << prompt_load_ms << ",\n"
         << "  \"prompt_prefetch_wait_ms\": " << prompt_prefetch_wait_ms
         << ",\n"
         << "  \"prompt_submit_ms\": " << prompt_submit_ms << ",\n"
         << "  \"prompt_gpu_ms\": " << prompt_gpu_ms << ",\n"
         << "  \"prompt_peak_device_bytes\": "
         << telemetry.prompt_encoder.peak_device_bytes << ",\n"
         << "  \"prompt_peak_registered_host_bytes\": "
         << telemetry.prompt_encoder.peak_registered_host_bytes << ",\n"
         << "  \"prompt_live_registered_host_bytes_after\": "
         << telemetry.prompt_encoder.live_registered_host_bytes_after << ",\n"
         << "  \"prompt_layers\": [";
  for (std::size_t index = 0; index < telemetry.prompt_encoder.layers.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    const PromptEncoderLayerTelemetry& layer =
        telemetry.prompt_encoder.layers[index];
    output << "{\"layer\": " << layer.layer
           << ", \"weight_bytes\": " << layer.weight_bytes
           << ", \"load_ms\": " << layer.load_ms
           << ", \"prefetch_wait_ms\": " << layer.prefetch_wait_ms
           << ", \"submit_ms\": " << layer.submit_ms
           << ", \"gpu_ms\": " << layer.gpu_ms
           << ", \"dispatches\": " << layer.dispatches << "}";
  }
  output << "],\n"
         << "  \"denoiser_ms\": " << telemetry.denoiser_ms << ",\n"
         << "  \"denoiser_setup_ms\": " << telemetry.denoiser.setup_ms << ",\n"
         << "  \"denoiser_text_refiner_ms\": "
         << telemetry.denoiser.text_refiner_ms << ",\n"
         << "  \"denoiser_adaln_precompute_ms\": "
         << telemetry.denoiser.adaln_precompute_ms << ",\n"
         << "  \"denoiser_adaln_cache_hit\": "
         << (telemetry.denoiser.adaln_cache_hit ? "true" : "false") << ",\n"
         << "  \"denoiser_core_load_ms\": " << telemetry.denoiser.core_load_ms
         << ",\n"
         << "  \"denoiser_sampler_ms\": " << telemetry.denoiser.sampler_ms
         << ",\n"
         << "  \"denoiser_previews\": " << telemetry.denoiser.previews << ",\n"
         << "  \"denoiser_preview_ms\": " << telemetry.denoiser.preview_ms
         << ",\n"
         << "  \"denoiser_evaluations\": "
         << telemetry.denoiser.forward_ms.size() << ",\n"
         << "  \"denoiser_forward_ms\": [";
  for (std::size_t index = 0; index < telemetry.denoiser.forward_ms.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << telemetry.denoiser.forward_ms[index];
  }
  output << "],\n"
         << "  \"denoiser_core_weight_bytes\": "
         << telemetry.denoiser.core_weight_bytes << ",\n"
         << "  \"denoiser_persistent_bytes\": "
         << telemetry.denoiser.persistent_bytes << ",\n"
         << "  \"denoiser_scratch_bytes\": " << telemetry.denoiser.scratch_bytes
         << ",\n"
         << "  \"denoiser_cumulative_allocation_bytes\": "
         << telemetry.denoiser.cumulative_allocation_bytes << ",\n"
         << "  \"denoiser_core_gemm_plan_validations\": "
         << telemetry.denoiser.core_gemm_plan_validations << ",\n"
         << "  \"latent_upscale_ms\": " << telemetry.latent_upscale_ms
         << ",\n"
         << "  \"video_vae_ms\": " << telemetry.video_vae_ms << ",\n"
         << "  \"video_vae_load_ms\": " << telemetry.video_vae.load_ms << ",\n"
         << "  \"video_vae_decode_ms\": " << telemetry.video_vae.decode_ms
         << ",\n"
         << "  \"video_vae_tile_ms\": [";
  for (std::size_t index = 0; index < telemetry.video_vae.tile_ms.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << telemetry.video_vae.tile_ms[index];
  }
  output << "],\n"
         << "  \"first_preview_ms\": " << telemetry.first_preview_ms << ",\n"
         << "  \"audio_vae_ms\": " << telemetry.audio_vae_ms << ",\n"
         << "  \"audio_vae_load_ms\": " << telemetry.audio_vae.load_ms << ",\n"
         << "  \"audio_vae_decode_ms\": " << telemetry.audio_vae.decode_ms
         << ",\n"
         << "  \"audio_vae_stage_ms\": [";
  for (std::size_t index = 0; index < telemetry.audio_vae.stage_ms.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << telemetry.audio_vae.stage_ms[index];
  }
  output
      << "],\n"
      << "  \"media_ms\": " << telemetry.media_ms << ",\n"
      << "  \"media_maximum_audio_staging_bytes\": "
      << telemetry.media.maximum_audio_staging_bytes << ",\n"
      << "  \"media_child_status\": " << telemetry.media.child_status << ",\n"
      << "  \"media_cancelled\": "
      << (telemetry.media.cancelled ? "true" : "false") << ",\n"
      << "  \"total_ms\": " << telemetry.total_ms << ",\n"
      << "  \"peak_denoiser_bytes\": " << telemetry.denoiser.peak_live_bytes
      << ",\n"
      << "  \"peak_video_vae_bytes\": " << telemetry.video_vae.peak_live_bytes
      << ",\n"
      << "  \"peak_audio_vae_bytes\": " << telemetry.audio_vae.peak_live_bytes
      << ",\n"
      << "  \"prompt_dispatches\": "
      << telemetry.prompt_encoder.total_dispatches << ",\n"
      << "  \"denoiser_dispatches\": " << telemetry.denoiser.dispatches << ",\n"
      << "  \"denoiser_attention_kernel\": \""
      << (telemetry.denoiser.row_parallel_attention ? "row_parallel" : "scalar")
      << "\",\n"
      << "  \"sparse_requested\": "
      << (telemetry.denoiser.sparse_requested ? "true" : "false") << ",\n"
      << "  \"sparse_attention\": "
      << (telemetry.denoiser.sparse_attention ? "true" : "false") << ",\n"
      << "  \"sparse_density\": " << telemetry.denoiser.sparse_density
      << ",\n"
      << "  \"sparse_warmup_evaluations\": "
      << telemetry.denoiser.sparse_warmup_evaluations << ",\n"
      << "  \"sparse_dense_layers\": "
      << telemetry.denoiser.sparse_dense_layers << ",\n"
      << "  \"sparse_blocks\": " << telemetry.denoiser.sparse_blocks << ",\n"
      << "  \"sparse_fallback_blocks\": "
      << telemetry.denoiser.sparse_fallback_blocks << ",\n"
      << "  \"video_vae_dispatches\": " << telemetry.video_vae.dispatches
      << ",\n"
      << "  \"audio_vae_dispatches\": " << telemetry.audio_vae.dispatches
      << ",\n"
      << "  \"media_video_bytes\": " << telemetry.media.video_bytes << ",\n"
      << "  \"media_audio_bytes\": " << telemetry.media.audio_bytes << ",\n"
      << "  \"minor_page_faults\": "
      << telemetry.denoiser.minor_page_faults +
             telemetry.video_vae.minor_page_faults +
             telemetry.audio_vae.minor_page_faults
      << ",\n"
      << "  \"major_page_faults\": "
      << telemetry.denoiser.major_page_faults +
             telemetry.video_vae.major_page_faults +
             telemetry.audio_vae.major_page_faults
      << ",\n"
      << "  \"swap_bytes\": "
      << std::max({telemetry.denoiser.swap_bytes,
                   telemetry.video_vae.swap_bytes,
                   telemetry.audio_vae.swap_bytes})
      << "\n}\n";
  return output.str();
}

}  // namespace gufo::minimax_h3
