// Written with AI assistance (Claude Code).
// Ported from the 1.x fork (src/cli/serve/video_wan22.cpp, video_wan21.cpp,
// video_vace.cpp, video_talk.cpp). Behaviour unchanged; the fork's
// minimax_h3::GenerationRequest became wan22::JobRequest and the telemetry
// the 0.2 ext::VideoTelemetry (stage details in extra_json).
#include "src/models/wan22/runners.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <system_error>
#include <utility>
#include <vector>

#include <gufo/ext/json.hpp>
#include "src/models/wan22/pipeline.hpp"
#include "src/models/wan22/animate_context.hpp"
#include "src/models/wan22/longcat_avatar.hpp"
#include "src/models/wan22/pipeline21.hpp"
#include "src/models/wan22/pipeline_animate.hpp"
#include "src/models/wan22/pipeline_i2v22.hpp"
#include "src/models/wan22/pipeline_vace.hpp"
#include "src/models/wan22/talk21.hpp"
#include "src/models/wan22/video_io.hpp"

namespace gufo::models::wan22 {
namespace {

using Clock = std::chrono::steady_clock;

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

double Since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

bool ReadManifest(const JobRequest& job, const char* file,
                  json::Value* manifest, std::string* error) {
  std::ifstream input(job.model_root / file, std::ios::binary);
  std::stringstream text;
  text << input.rdbuf();
  try {
    *manifest = json::parse(text.str());
    return true;
  } catch (const std::exception& e) {
    SetError(error, std::string(file) + ": " + e.what());
    return false;
  }
}

// A part of a bundle: relative to the bundle directory, or absolute.
std::filesystem::path Part(const JobRequest& job, const json::Value& manifest,
                           const char* key) {
  const std::filesystem::path value = manifest.member_str(key);
  return value.empty() || value.is_absolute() ? value : job.model_root / value;
}

I2V21Callbacks Wan21Callbacks(const JobRequest& job,
                              const JobCallbacks& callbacks) {
  I2V21Callbacks out;
  out.progress = [&callbacks](const std::string& phase, int done, int total) {
    if (callbacks.progress)
      callbacks.progress(phase, done, total);
  };
  out.keep_going = [&callbacks] {
    return !callbacks.keep_going || callbacks.keep_going();
  };
  out.preview = job.preview;
  return out;
}

bool Cancelled(const JobCallbacks& callbacks, std::string* error) {
  if (callbacks.keep_going && !callbacks.keep_going()) {
    SetError(error, "cancelled");
    return true;
  }
  return false;
}

void Report(const JobCallbacks& callbacks, const char* phase, int done,
            int total) {
  if (callbacks.progress)
    callbacks.progress(phase, done, total);
}

// Binary PPM (P6, maxval 255) as written by the request parser for still
// masks.
bool ReadPpm(const std::filesystem::path& path, std::vector<std::uint8_t>* rgb,
             int* width, int* height, std::string* error) {
  std::ifstream input(path, std::ios::binary);
  std::string magic;
  int maxval = 0;
  input >> magic >> *width >> *height >> maxval;
  input.get();
  if (!input || magic != "P6" || maxval != 255 || *width < 1 ||
      *height < 1 || *width > 8192 || *height > 8192) {
    SetError(error, "invalid VACE mask image");
    return false;
  }
  rgb->resize(static_cast<std::size_t>(*width) * *height * 3);
  input.read(reinterpret_cast<char*>(rgb->data()),
             static_cast<std::streamsize>(rgb->size()));
  if (!input) {
    SetError(error, "short VACE mask image");
    return false;
  }
  return true;
}

std::vector<std::uint8_t> FitFirstFrame(const JobRequest& job) {
  return FitImage(job.first_frame.rgb, job.first_frame.width,
                  job.first_frame.height, job.width, job.height);
}

}  // namespace

bool ReadFittedVideo(const std::filesystem::path& path, int width, int height,
                     int max_frames, std::vector<std::uint8_t>* frames,
                     int* count, std::string* error) {
  video_io::VideoInfo info;
  if (!video_io::ProbeVideo(path, &info, error))
    return false;
  if (info.width < 16 || info.height < 16 || info.width > 4096 ||
      info.height > 4096) {
    SetError(error, "a video input has an unsupported size");
    return false;
  }
  video_io::FrameReader reader;
  if (!reader.Open(path, info.width, info.height, error))
    return false;
  const std::size_t frame = static_cast<std::size_t>(width) * height * 3;
  std::vector<std::uint8_t> source(static_cast<std::size_t>(info.width) *
                                   info.height * 3);
  frames->clear();
  *count = 0;
  for (int f = 0; f < max_frames; ++f) {
    bool end = false;
    if (!reader.Read(source.data(), &end, error)) {
      if (!end)
        return false;
      break;
    }
    const auto fitted =
        FitImage(source, info.width, info.height, width, height);
    if (fitted.size() != frame) {
      SetError(error, "cannot scale a video input");
      return false;
    }
    frames->insert(frames->end(), fitted.begin(), fitted.end());
    ++*count;
  }
  reader.Close();
  if (*count == 0) {
    SetError(error, "a video input has no frames");
    return false;
  }
  return true;
}

bool RunWan22Job(const JobRequest& job, const JobCallbacks& callbacks,
                 ext::VideoTelemetry* telemetry, std::string* error) {
  VideoRequest video_request;
  video_request.model_root = job.model_root;
  video_request.prompt = job.prompt;
  video_request.width = job.width;
  video_request.height = job.height;
  video_request.frames = job.frames;
  video_request.steps = job.steps;
  video_request.seed = job.seed;
  video_request.negative_prompt = job.negative_prompt;
  video_request.guidance = job.guidance;
  video_request.dmd_timesteps = job.dmd_timesteps;
  video_request.sampler = job.sampler;
  video_request.fast_decode = job.fast_decode;
  std::vector<std::uint8_t> first_frame;
  if (!job.first_frame.rgb.empty()) {
    // Scale to cover the video size, crop the centre.
    first_frame = FitFirstFrame(job);
    if (first_frame.empty()) {
      SetError(error, "invalid first frame");
      return false;
    }
    video_request.first_frame = first_frame;
  }
  VideoCallbacks pipeline;
  pipeline.progress = [&callbacks](std::string_view phase, int done,
                                   int total) {
    if (callbacks.progress)
      callbacks.progress(std::string(phase), done, total);
  };
  pipeline.preview = job.preview;
  pipeline.keep_going = [&callbacks] {
    return !callbacks.keep_going || callbacks.keep_going();
  };
  DecodedVideo video;
  VideoTelemetry stages;
  if (!GenerateVideo(video_request, pipeline, nullptr, &video, false, &stages,
                     error))
    return false;
  if (Cancelled(callbacks, error))
    return false;
  Report(callbacks, "media", 0, 1);
  const auto media_start = Clock::now();
  if (!WriteMp4(job.output_path, video, Fps(Family::kWan22), error))
    return false;
  Report(callbacks, "media", 1, 1);
  if (telemetry != nullptr) {
    telemetry->prompt_ms = stages.text_ms;
    telemetry->prompt_tokens = static_cast<std::size_t>(stages.prompt_tokens);
    telemetry->denoise_ms = stages.transformer_load_ms + stages.denoise_ms;
    telemetry->video_vae_ms = stages.vae_load_ms + stages.vae_ms;
    telemetry->media_ms = Since(media_start);
    telemetry->total_ms = stages.total_ms + telemetry->media_ms;
  }
  return true;
}

bool RunWan22FunCameraJob(const JobRequest& job, const JobCallbacks& callbacks,
                          ext::VideoTelemetry* telemetry, std::string* error) {
  json::Value manifest;
  if (!ReadManifest(job, "gufo-funcam.json", &manifest, error))
    return false;
  const std::filesystem::path base = Part(job, manifest, "base");
  const std::filesystem::path dit = Part(job, manifest, "dit");
  if (base.empty() || dit.empty()) {
    SetError(error, "gufo-funcam.json needs 'base' and 'dit'");
    return false;
  }
  CameraSpec spec;
  if (!job.camera_json.empty()) {
    try {
      if (!ParseCameraSpec(json::parse(job.camera_json), &spec, error))
        return false;
    } catch (const std::exception& e) {
      SetError(error, std::string("camera: ") + e.what());
      return false;
    }
  }
  std::vector<FunCameraFrame> cameras;
  if (!BuildFunCameraFrames(spec, job.frames, job.width, job.height, &cameras,
                            error))
    return false;
  const std::vector<std::uint8_t> first_frame = FitFirstFrame(job);
  if (first_frame.empty()) {
    SetError(error, "invalid first frame");
    return false;
  }
  VideoRequest video_request;
  video_request.model_root = base;
  video_request.fun_camera_file = dit;
  video_request.cameras = cameras;
  video_request.first_frame = first_frame;
  video_request.prompt = job.prompt;
  video_request.width = job.width;
  video_request.height = job.height;
  video_request.frames = job.frames;
  video_request.steps = job.steps;
  video_request.seed = job.seed;
  video_request.negative_prompt = job.negative_prompt;
  video_request.guidance = static_cast<float>(job.guidance);
  video_request.sampler = job.sampler;
  video_request.fast_decode = job.fast_decode;
  VideoCallbacks pipeline;
  pipeline.progress = [&callbacks](std::string_view phase, int done,
                                   int total) {
    if (callbacks.progress)
      callbacks.progress(std::string(phase), done, total);
  };
  pipeline.preview = job.preview;
  pipeline.keep_going = [&callbacks] {
    return !callbacks.keep_going || callbacks.keep_going();
  };
  DecodedVideo video;
  VideoTelemetry stages;
  if (!GenerateVideo(video_request, pipeline, nullptr, &video, false, &stages,
                     error))
    return false;
  if (Cancelled(callbacks, error))
    return false;
  Report(callbacks, "media", 0, 1);
  const auto media_start = Clock::now();
  if (!WriteMp4(job.output_path, video, Fps(Family::kWan22FunCamera),
                job.lossless, error))
    return false;
  Report(callbacks, "media", 1, 1);
  if (telemetry != nullptr) {
    telemetry->prompt_ms = stages.text_ms;
    telemetry->prompt_tokens = static_cast<std::size_t>(stages.prompt_tokens);
    telemetry->denoise_ms = stages.transformer_load_ms + stages.denoise_ms;
    telemetry->video_vae_ms = stages.vae_load_ms + stages.vae_ms;
    telemetry->media_ms = Since(media_start);
    telemetry->total_ms = stages.total_ms + telemetry->media_ms;
    json::Value extra = json::Value::object();
    extra["image_ms"] = stages.image_ms;
    extra["transformer_load_ms"] = stages.transformer_load_ms;
    extra["denoise_ms"] = stages.denoise_ms;
    extra["peak_device_bytes"] =
        static_cast<double>(stages.peak_device_bytes);
    telemetry->extra_json = extra.dump();
  }
  return true;
}

bool RunWan21Job(const JobRequest& request, const JobCallbacks& callbacks,
                 ext::VideoTelemetry* telemetry, std::string* error) {
  json::Value manifest;
  if (!ReadManifest(request, "gufo-camera.json", &manifest, error))
    return false;
  I2V21Request job;
  job.wan21_root = Part(request, manifest, "wan21");
  job.t5_root = Part(request, manifest, "t5");
  job.dit_file = Part(request, manifest, "dit");
  job.lora_file = Part(request, manifest, "lora");
  job.lora_strength =
      static_cast<float>(manifest.member_double("lora_strength", 1.0));
  job.shift = static_cast<float>(manifest.member_double("shift", 5.0));
  job.prompt = request.prompt;
  job.width = request.width;
  job.height = request.height;
  job.frames = request.frames;
  job.steps = request.steps;
  job.seed = request.seed;
  const std::vector<std::uint8_t> first_frame = FitFirstFrame(request);
  if (first_frame.empty()) {
    SetError(error, "invalid first frame");
    return false;
  }
  job.first_frame = first_frame;
  std::vector<std::uint8_t> guide;
  if (!request.guide_video_path.empty()) {
    // Uploaded guide: decoded by FFmpeg, each frame fitted to the video size
    // like the first frame (cover, centre crop).
    int count = 0;
    if (!ReadFittedVideo(request.guide_video_path, job.width, job.height,
                         job.frames, &guide, &count, error))
      return false;
    job.uni3c_file = Part(request, manifest, "uni3c");
    job.guide = guide;
    job.guide_frames = count;
  } else if (!request.camera_json.empty()) {
    json::Value camera;
    try {
      camera = json::parse(request.camera_json);
    } catch (const std::exception& e) {
      SetError(error, std::string("camera: ") + e.what());
      return false;
    }
    if (!ParseCameraSpec(camera, &job.camera, error))
      return false;
    job.uni3c_file = Part(request, manifest, "uni3c");
    job.moge_file = Part(request, manifest, "moge");
  }
  job.uni3c_strength =
      static_cast<float>(manifest.member_double("uni3c_strength", 1.0));
  const I2V21Callbacks pipeline = Wan21Callbacks(request, callbacks);
  DecodedVideo video;
  I2V21Telemetry stages;
  if (!GenerateI2V21(job, pipeline, nullptr, &video, &stages, error))
    return false;
  if (Cancelled(callbacks, error))
    return false;
  Report(callbacks, "media", 0, 1);
  const auto media_start = Clock::now();
  if (!WriteMp4(request.output_path, video, Fps(Family::kWan21Uni3C),
                request.lossless, error))
    return false;
  Report(callbacks, "media", 1, 1);
  if (telemetry != nullptr) {
    double denoise = 0;
    for (double ms : stages.step_ms)
      denoise += ms;
    json::Value extra = json::Value::object();
    extra["keyframe_ms"] = stages.clip_ms + stages.condition_ms +
                           stages.guide_ms + stages.depth_ms +
                           stages.render_ms;
    extra["preview_ms"] = stages.preview_ms;
    extra["previews"] = stages.previews;
    telemetry->prompt_ms = stages.text_ms;
    telemetry->denoise_ms = stages.dit_load_ms + stages.context_ms + denoise;
    telemetry->video_vae_ms = stages.decode_ms;
    telemetry->media_ms = Since(media_start);
    telemetry->total_ms = stages.total_ms + telemetry->media_ms;
    extra["total_ms"] = telemetry->total_ms;
    telemetry->extra_json = extra.dump();
  }
  return true;
}

bool RunWan21VaceJob(const JobRequest& request, const JobCallbacks& callbacks,
                     ext::VideoTelemetry* telemetry, std::string* error) {
  const bool fun22 = request.family == Family::kWan22FunVace;
  json::Value manifest;
  json::Value options = json::Value::object();
  if (!ReadManifest(request, fun22 ? "gufo-vace22.json" : "gufo-vace.json",
                    &manifest, error))
    return false;
  try {
    if (!request.vace_json.empty())
      options = json::parse(request.vace_json);
  } catch (const std::exception& e) {
    SetError(error, std::string("gufo.vace: ") + e.what());
    return false;
  }
  Vace21Request job;
  job.vae_root = Part(request, manifest, "vae");
  job.t5_root = Part(request, manifest, "t5");
  if (fun22) {
    // Two experts: the low-noise one in the single-model fields.
    job.dit_file = Part(request, manifest, "dit_low");
    job.vace_file = Part(request, manifest, "vace_low");
    job.lora_file = Part(request, manifest, "lora_low");
    job.lora_strength =
        static_cast<float>(manifest.member_double("lora_low_strength", 1.0));
    job.high_dit_file = Part(request, manifest, "dit_high");
    job.high_vace_file = Part(request, manifest, "vace_high");
    job.high_lora_file = Part(request, manifest, "lora_high");
    job.high_lora_strength =
        static_cast<float>(manifest.member_double("lora_high_strength", 1.0));
    job.boundary =
        options.member_double("boundary", manifest.member_double("boundary",
                                                                 0.875));
    job.switch_step =
        static_cast<int>(options.member_double("switch_step", -1.0));
    job.high_guidance =
        static_cast<float>(options.member_double("high_guidance", 0.0));
    // Both experts stay loaded over jobs unless the manifest says false
    // (and the device has room, see GenerateVace21).
    if (const json::Value* keep = manifest.find("experts_resident");
        keep != nullptr && keep->is_bool())
      job.experts_resident = keep->as_bool();
    if (job.dit_file.empty() || job.vace_file.empty() ||
        job.high_dit_file.empty() || job.high_vace_file.empty()) {
      SetError(error, "gufo-vace22.json needs dit_high, vace_high, dit_low "
                      "and vace_low");
      return false;
    }
  } else {
    job.dit_file = Part(request, manifest, "dit");
    job.vace_file = Part(request, manifest, "vace");
    job.lora_file = Part(request, manifest, "lora");
    job.lora_strength =
        static_cast<float>(manifest.member_double("lora_strength", 1.0));
  }
  // "lora" for both experts; Wan 2.2 Fun VACE also "lora_high" / "lora_low"
  // (the low-noise expert is in the single-model fields).
  if (!ExpertLoraEnabled(options, fun22 ? "lora_low" : "lora"))
    job.lora_file.clear();
  if (!ExpertLoraEnabled(options, "lora_high"))
    job.high_lora_file.clear();
  job.shift = static_cast<float>(
      options.member_double("shift", manifest.member_double("shift", 5.0)));
  job.sampler =
      options.member_str("sampler", manifest.member_str("sampler", "lcm"));
  job.strength = static_cast<float>(options.member_double("strength", 1.0));
  job.prompt = request.prompt;
  job.negative_prompt = request.negative_prompt;
  job.guidance = request.guidance;
  job.width = request.width;
  job.height = request.height;
  job.frames = request.frames;
  job.steps = request.steps;
  job.seed = request.seed;
  const int w = job.width, h = job.height;
  const std::size_t frame_pixels = static_cast<std::size_t>(w) * h;

  Report(callbacks, "inputs", 0, 1);
  std::vector<std::uint8_t> control;
  if (!request.guide_video_path.empty()) {
    if (!ReadFittedVideo(request.guide_video_path, w, h, job.frames, &control,
                         &job.control_frames, error))
      return false;
    job.control = control;
  }
  std::vector<float> mask;
  if (!request.mask_path.empty()) {
    const std::string channel = options.member_str("mask_channel", "red");
    const json::Value* invert_value = options.find("invert_mask");
    const bool invert = invert_value != nullptr && invert_value->is_bool() &&
                        invert_value->as_bool();
    const auto value = [&](const std::uint8_t* rgb) {
      float v;
      if (channel == "green")
        v = rgb[1];
      else if (channel == "blue")
        v = rgb[2];
      else if (channel == "luma")
        v = 0.299F * rgb[0] + 0.587F * rgb[1] + 0.114F * rgb[2];
      else
        v = rgb[0];
      v /= 255.0F;
      return invert ? 1.0F - v : v;
    };
    std::vector<std::uint8_t> rgb;
    int count = 0;
    if (request.mask_path.extension() == ".ppm") {
      int mw = 0, mh = 0;
      std::vector<std::uint8_t> still;
      if (!ReadPpm(request.mask_path, &still, &mw, &mh, error))
        return false;
      rgb = FitImage(still, mw, mh, w, h);
      if (rgb.size() != frame_pixels * 3) {
        SetError(error, "cannot scale the VACE mask image");
        return false;
      }
      // One still for every frame.
      mask.resize(frame_pixels * job.frames);
      for (std::size_t p = 0; p < frame_pixels; ++p)
        mask[p] = value(rgb.data() + 3 * p);
      for (int f = 1; f < job.frames; ++f)
        std::copy_n(mask.begin(), frame_pixels,
                    mask.begin() + f * frame_pixels);
      job.mask_frames = job.frames;
    } else {
      if (!ReadFittedVideo(request.mask_path, w, h, job.frames, &rgb, &count,
                           error))
        return false;
      mask.resize(frame_pixels * count);
      for (std::size_t p = 0; p < mask.size(); ++p)
        mask[p] = value(rgb.data() + 3 * p);
      job.mask_frames = count;
    }
    job.mask = mask;
  }
  std::vector<std::vector<std::uint8_t>> references;
  for (const auto& image : request.references) {
    references.push_back(FitImage(image.rgb, image.width, image.height, w, h));
    if (references.back().size() != frame_pixels * 3) {
      SetError(error, "invalid VACE reference image");
      return false;
    }
  }
  for (const auto& reference : references)
    job.references.emplace_back(reference);
  Report(callbacks, "inputs", 1, 1);

  const I2V21Callbacks pipeline = Wan21Callbacks(request, callbacks);
  DecodedVideo video;
  Vace21Telemetry stages;
  if (!GenerateVace21(job, pipeline, nullptr, &video, &stages, error))
    return false;
  if (Cancelled(callbacks, error))
    return false;
  Report(callbacks, "media", 0, 1);
  const auto media_start = Clock::now();
  if (!WriteMp4(request.output_path, video, Fps(request.family), error))
    return false;
  Report(callbacks, "media", 1, 1);
  if (telemetry != nullptr) {
    double denoise = 0;
    for (double ms : stages.step_ms)
      denoise += ms;
    json::Value extra = json::Value::object();
    extra["keyframe_ms"] = stages.condition_ms;
    if (fun22) {
      extra["switch_step"] = stages.switch_step;
      extra["dit_load_ms"] = stages.dit_load_ms;
      extra["experts_resident"] = stages.experts_resident;
      extra["experts_reused"] = stages.experts_reused;
    }
    extra["preview_ms"] = stages.preview_ms;
    extra["previews"] = stages.previews;
    telemetry->prompt_ms = stages.text_ms;
    telemetry->denoise_ms = stages.dit_load_ms + stages.context_ms + denoise;
    telemetry->video_vae_ms = stages.decode_ms;
    telemetry->media_ms = Since(media_start);
    telemetry->total_ms = stages.total_ms + telemetry->media_ms;
    extra["total_ms"] = telemetry->total_ms;
    telemetry->extra_json = extra.dump();
  }
  return true;
}

bool RunWan22I2VJob(const JobRequest& request, const JobCallbacks& callbacks,
                    ext::VideoTelemetry* telemetry, std::string* error) {
  json::Value manifest;
  json::Value options = json::Value::object();
  if (!ReadManifest(request, "gufo-i2v22.json", &manifest, error))
    return false;
  try {
    if (!request.i2v_json.empty())
      options = json::parse(request.i2v_json);
  } catch (const std::exception& e) {
    SetError(error, std::string("gufo.i2v: ") + e.what());
    return false;
  }
  I2V22Request job;
  job.vae_root = Part(request, manifest, "vae");
  job.t5_root = Part(request, manifest, "t5");
  job.high_dit_file = Part(request, manifest, "dit_high");
  job.high_lora_file = Part(request, manifest, "lora_high");
  job.high_lora_strength =
      static_cast<float>(manifest.member_double("lora_high_strength", 1.0));
  job.low_dit_file = Part(request, manifest, "dit_low");
  job.low_lora_file = Part(request, manifest, "lora_low");
  job.low_lora_strength =
      static_cast<float>(manifest.member_double("lora_low_strength", 1.0));
  // A registered LoRA ("gufo.lora") beside the step-distill LoRA.
  job.high_user_lora_file = request.user_lora.high;
  job.high_user_lora_strength = request.user_lora.high_strength;
  job.low_user_lora_file = request.user_lora.low;
  job.low_user_lora_strength = request.user_lora.low_strength;
  if (job.high_dit_file.empty() || job.low_dit_file.empty() ||
      job.vae_root.empty() || job.t5_root.empty()) {
    SetError(error, "gufo-i2v22.json needs vae, t5, dit_high and dit_low");
    return false;
  }
  // "lora" for both experts, "lora_high" / "lora_low" for one.
  if (!ExpertLoraEnabled(options, "lora_high"))
    job.high_lora_file.clear();
  if (!ExpertLoraEnabled(options, "lora_low"))
    job.low_lora_file.clear();
  job.boundary = options.member_double(
      "boundary", manifest.member_double("boundary", kI2V22Boundary));
  job.switch_step = static_cast<int>(options.member_double("switch_step", -1.0));
  job.high_guidance =
      static_cast<float>(options.member_double("high_guidance", 0.0));
  job.shift = static_cast<float>(options.member_double(
      "shift", manifest.member_double("shift", kI2V22Shift)));
  job.sampler =
      options.member_str("sampler", manifest.member_str("sampler", "euler"));
  if (const json::Value* keep = manifest.find("experts_resident");
      keep != nullptr && keep->is_bool())
    job.experts_resident = keep->as_bool();
  job.prompt = request.prompt;
  job.negative_prompt = request.negative_prompt;
  job.guidance = static_cast<float>(request.guidance);
  job.width = request.width;
  job.height = request.height;
  job.frames = request.frames;
  job.steps = request.steps;
  job.seed = request.seed;
  const std::vector<std::uint8_t> first_frame = FitFirstFrame(request);
  if (first_frame.empty()) {
    SetError(error, "invalid first frame");
    return false;
  }
  job.first_frame = first_frame;
  const I2V21Callbacks pipeline = Wan21Callbacks(request, callbacks);
  DecodedVideo video;
  I2V22Telemetry stages;
  if (!GenerateI2V22(job, pipeline, nullptr, &video, &stages, error))
    return false;
  if (Cancelled(callbacks, error))
    return false;
  Report(callbacks, "media", 0, 1);
  const auto media_start = Clock::now();
  if (!WriteMp4(request.output_path, video, Fps(Family::kWan22I2V),
                request.lossless, error))
    return false;
  Report(callbacks, "media", 1, 1);
  if (telemetry != nullptr) {
    double denoise = 0;
    for (double ms : stages.step_ms)
      denoise += ms;
    json::Value extra = json::Value::object();
    extra["keyframe_ms"] = stages.condition_ms;
    extra["switch_step"] = stages.switch_step;
    extra["dit_load_ms"] = stages.dit_load_ms;
    extra["experts_resident"] = stages.experts_resident;
    extra["experts_reused"] = stages.experts_reused;
    if (!request.user_lora.name.empty())
      extra["lora"] = request.user_lora.name;
    extra["preview_ms"] = stages.preview_ms;
    extra["previews"] = stages.previews;
    telemetry->prompt_ms = stages.text_ms;
    telemetry->denoise_ms = stages.dit_load_ms + stages.context_ms + denoise;
    telemetry->video_vae_ms = stages.decode_ms;
    telemetry->media_ms = Since(media_start);
    telemetry->total_ms = stages.total_ms + telemetry->media_ms;
    extra["total_ms"] = telemetry->total_ms;
    telemetry->extra_json = extra.dump();
  }
  return true;
}

bool RunWan21TalkJob(const JobRequest& request, const JobCallbacks& callbacks,
                     ext::VideoTelemetry* telemetry, std::string* error) {
  json::Value manifest;
  json::Value options = json::Value::object();
  if (!ReadManifest(request, "gufo-talk.json", &manifest, error))
    return false;
  try {
    if (!request.talk_json.empty())
      options = json::parse(request.talk_json);
  } catch (const std::exception& e) {
    SetError(error, std::string("gufo.talk: ") + e.what());
    return false;
  }
  const int speakers = static_cast<int>(request.speakers.size());
  if (speakers < 1 || speakers > 2 ||
      (speakers == 2 && request.speaker_masks.size() != 2)) {
    SetError(error, "InfiniteTalk needs one or two speakers (two with masks)");
    return false;
  }
  Talk21Request job;
  job.wan21_root = Part(request, manifest, "wan21");
  job.t5_root = Part(request, manifest, "t5");
  job.dit_file = Part(request, manifest, "dit");
  job.lora_file = Part(request, manifest, "lora");
  job.lora_strength =
      static_cast<float>(manifest.member_double("lora_strength", 1.0));
  job.talk_file = speakers == 2 && !Part(request, manifest, "talk_multi").empty()
                      ? Part(request, manifest, "talk_multi")
                      : Part(request, manifest, "talk");
  job.wav2vec2_file = Part(request, manifest, "wav2vec2");
  job.shift = static_cast<float>(manifest.member_double("shift", 5.0));
  job.window = static_cast<int>(manifest.member_double("window", 81));
  job.motion_frames = static_cast<int>(options.member_double(
      "motion_frames", manifest.member_double("motion_frames", 9)));
  job.audio_scale =
      static_cast<float>(options.member_double("audio_scale", 1.0));
  job.audio_mode = options.member_str("audio_mode", "add");
  job.prompt = request.prompt;
  job.width = request.width;
  job.height = request.height;
  job.frames = request.frames;
  job.steps = request.steps;
  job.seed = request.seed;
  const std::vector<std::uint8_t> first_frame = FitFirstFrame(request);
  if (first_frame.empty()) {
    SetError(error, "invalid first frame");
    return false;
  }
  job.first_frame = first_frame;
  // Video to video: the input video ("gufo.talk.video") fitted to the video
  // size like the start image, frame for frame (no frame-rate conversion);
  // up to one window past the output, which the last window may reach into.
  job.denoise = static_cast<float>(options.member_double("denoise", 1.0));
  std::vector<std::uint8_t> input_video;
  if (job.denoise < 1.0F) {
    if (request.guide_video_path.empty()) {
      SetError(error, "'gufo.talk.denoise' below 1 needs 'gufo.talk.video'");
      return false;
    }
    if (!ReadFittedVideo(request.guide_video_path, job.width, job.height,
                         (job.frames > 0 ? job.frames : 1500) + job.window,
                         &input_video, &job.input_video_frames, error))
      return false;
    job.input_video = input_video;
  }
  for (int s = 0; s < speakers; ++s) {
    TalkSpeaker speaker;
    speaker.audio = TalkMono16k(request.speakers[s]);
    if (speakers == 2) {
      // The mask is fitted like the start image (cover, centre crop) so it
      // lines up with the picture; bright pixels are the speaker.
      const auto& image = request.speaker_masks[s];
      const auto fitted = FitImage(image.rgb, image.width, image.height,
                                   job.width, job.height);
      if (fitted.empty()) {
        SetError(error, "invalid speaker mask " + std::to_string(s + 1));
        return false;
      }
      speaker.mask_width = job.width;
      speaker.mask_height = job.height;
      speaker.mask.resize(static_cast<std::size_t>(job.width) * job.height);
      for (std::size_t i = 0; i < speaker.mask.size(); ++i) {
        const int sum = fitted[3 * i] + fitted[3 * i + 1] + fitted[3 * i + 2];
        speaker.mask[i] = sum >= 3 * 128 ? 255 : 0;
      }
    }
    job.speakers.push_back(std::move(speaker));
  }
  // The soundtrack as the video uses it: in turn ("add", speaker 2 from the
  // frame where speaker 1's features end) or mixed ("para"), 32 kHz stereo.
  const std::filesystem::path soundtrack =
      request.output_path.string() + ".gufo-partial-talk.wav";
  {
    constexpr int kRate = kSpeechSampleRate;
    std::vector<std::vector<float>> tracks;
    std::vector<std::size_t> offsets;
    std::size_t length = 0;
    double start_frames = 0;
    for (int s = 0; s < speakers; ++s) {
      const auto& wave = request.speakers[s];
      if (wave.sample_rate != kRate || wave.channels != 2) {
        SetError(error, "speaker audio must be decoded to 32 kHz stereo");
        return false;
      }
      const std::size_t offset =
          job.audio_mode == "add"
              ? static_cast<std::size_t>(
                    std::lround(start_frames / 25.0 * kRate))
              : 0;
      offsets.push_back(offset);
      tracks.push_back(wave.pcm);
      length =
          std::max(length, offset + static_cast<std::size_t>(wave.samples));
      start_frames += TalkFramesForAudio(wave);
    }
    std::vector<float> mix(2 * length, 0.0F);
    for (int s = 0; s < speakers; ++s) {
      const std::size_t n = tracks[s].size() / 2;
      for (int c = 0; c < 2; ++c)
        for (std::size_t i = 0; i < n; ++i)
          mix[c * length + offsets[s] + i] += tracks[s][c * n + i];
    }
    if (!WriteWav(soundtrack, 2, kRate, mix, error))
      return false;
  }
  const I2V21Callbacks pipeline = Wan21Callbacks(request, callbacks);
  DecodedVideo video;
  Talk21Telemetry stages;
  std::error_code ignored;
  if (!GenerateTalk21(job, pipeline, &video, &stages, error)) {
    std::filesystem::remove(soundtrack, ignored);
    return false;
  }
  if (Cancelled(callbacks, error)) {
    std::filesystem::remove(soundtrack, ignored);
    return false;
  }
  Report(callbacks, "media", 0, 1);
  const auto media_start = Clock::now();
  const bool written = WriteMp4WithAudio(
      request.output_path, video, Fps(Family::kWan21Talk), soundtrack, error);
  std::filesystem::remove(soundtrack, ignored);
  if (!written)
    return false;
  Report(callbacks, "media", 1, 1);
  if (telemetry != nullptr) {
    double denoise = 0;
    for (double ms : stages.step_ms)
      denoise += ms;
    json::Value extra = json::Value::object();
    extra["keyframe_ms"] = stages.clip_ms + stages.condition_ms;
    extra["audio_guide_ms"] = stages.audio_ms;
    extra["audio_guides"] = speakers;
    extra["audio_guide_frames"] = stages.audio_frames;
    extra["preview_ms"] = stages.preview_ms;
    extra["previews"] = stages.previews;
    telemetry->prompt_ms = stages.text_ms;
    telemetry->denoise_ms =
        stages.dit_load_ms + stages.context_ms + stages.motion_ms + denoise;
    telemetry->video_vae_ms = stages.decode_ms;
    telemetry->media_ms = Since(media_start);
    telemetry->total_ms = stages.total_ms + telemetry->media_ms;
    extra["total_ms"] = telemetry->total_ms;
    telemetry->extra_json = extra.dump();
  }
  return true;
}

bool RunLongCatAvatarJob(const JobRequest& request,
                         const JobCallbacks& callbacks,
                         ext::VideoTelemetry* telemetry, std::string* error) {
  json::Value manifest;
  if (!ReadManifest(request, "gufo-longcat.json", &manifest, error))
    return false;
  if (request.speakers.size() != 1) {
    SetError(error, "LongCat-Video-Avatar needs exactly one speaker");
    return false;
  }
  LongCatRequest job;
  job.int8_dir = Part(request, manifest, "int8");
  job.lora_dmd = Part(request, manifest, "lora_dmd");
  job.lora_opsd = Part(request, manifest, "lora_opsd");
  job.whisper = Part(request, manifest, "whisper");
  job.t5_root = Part(request, manifest, "t5");
  job.vae_dir = Part(request, manifest, "vae");
  job.segment_frames =
      static_cast<int>(manifest.member_double("segment_frames", 93));
  job.cond_frames = static_cast<int>(manifest.member_double("cond_frames", 13));
  if (const json::Value* cache = manifest.find("clean_cache");
      cache != nullptr && cache->is_bool())
    job.clean_cache = cache->as_bool();
  if (const double gb = manifest.member_double("clean_cache_gb", -1); gb >= 0)
    job.clean_cache_bytes = static_cast<std::size_t>(gb * 1073741824.0);
  job.prompt = request.prompt;
  job.width = request.width;
  job.height = request.height;
  job.frames = request.frames;
  job.steps = request.steps;
  job.seed = request.seed;
  const std::vector<std::uint8_t> first_frame = FitFirstFrame(request);
  if (first_frame.empty()) {
    SetError(error, "invalid first frame");
    return false;
  }
  job.first_frame = first_frame;
  const std::vector<float> speech = TalkMono16k(request.speakers[0]);
  job.speech16k = speech;
  // The soundtrack: the speaker's audio (32 kHz stereo), cut to the video.
  const std::filesystem::path soundtrack =
      request.output_path.string() + ".gufo-partial-talk.wav";
  {
    const auto& wave = request.speakers[0];
    if (wave.sample_rate != kSpeechSampleRate || wave.channels != 2) {
      SetError(error, "speaker audio must be decoded to 32 kHz stereo");
      return false;
    }
    if (!WriteWav(soundtrack, 2, kSpeechSampleRate, wave.pcm, error))
      return false;
  }
  LongCatCallbacks pipeline;
  pipeline.progress = [&callbacks](const std::string& phase, int done,
                                   int total) {
    if (callbacks.progress)
      callbacks.progress(phase, done, total);
  };
  pipeline.keep_going = [&callbacks] {
    return !callbacks.keep_going || callbacks.keep_going();
  };
  pipeline.log = callbacks.log;
  DecodedVideo video;
  LongCatTelemetry stages;
  std::error_code ignored;
  if (!GenerateLongCat(job, pipeline, &video, &stages, error) ||
      Cancelled(callbacks, error)) {
    std::filesystem::remove(soundtrack, ignored);
    return false;
  }
  Report(callbacks, "media", 0, 1);
  const auto media_start = Clock::now();
  const bool written =
      WriteMp4WithAudio(request.output_path, video,
                        Fps(Family::kLongCatAvatar), soundtrack, error);
  std::filesystem::remove(soundtrack, ignored);
  if (!written)
    return false;
  Report(callbacks, "media", 1, 1);
  if (telemetry != nullptr) {
    double denoise = 0;
    for (double ms : stages.step_ms)
      denoise += ms;
    json::Value extra = json::Value::object();
    extra["keyframe_ms"] = stages.image_ms + stages.encode_ms;
    extra["audio_guide_ms"] = stages.audio_ms;
    extra["audio_guides"] = 1;
    extra["segments"] = stages.segments;
    extra["peak_device_gb"] =
        static_cast<double>(stages.peak_device_bytes) / 1e9;
    extra["arena_gb"] = static_cast<double>(stages.arena_bytes) / 1e9;
    telemetry->prompt_ms = stages.text_ms;
    telemetry->denoise_ms = stages.dit_load_ms + denoise;
    telemetry->video_vae_ms = stages.decode_ms;
    telemetry->media_ms = Since(media_start);
    telemetry->total_ms = stages.total_ms + telemetry->media_ms;
    extra["total_ms"] = telemetry->total_ms;
    telemetry->extra_json = extra.dump();
  }
  return true;
}

// gufo.animate "fps" (all videos; default 16, Animate's rate; 0 = frame by
// frame) and "video_load"[input] {"fps", "skip_first_frames",
// "select_every_nth", "frame_load_cap"} (VHS_LoadVideo's options).
AnimateFrameRate AnimateInputRate(const json::Value& options,
                                  const char* input) {
  const json::Value* load = options.find("video_load");
  const json::Value* own =
      load != nullptr && load->is_object() ? load->find(input) : nullptr;
  const auto number = [&](const char* key, double fallback) {
    if (own != nullptr && own->is_object() && own->find(key) != nullptr)
      return own->member_double(key, fallback);
    return fallback;
  };
  const double fps = number("fps", options.member_double("fps", 16.0));
  AnimateFrameRate rate;
  rate.target_num = std::llround(std::max(0.0, fps) * 1000.0);
  rate.target_den = rate.target_num == 0 ? 1 : 1000;
  rate.skip_first_frames =
      static_cast<int>(std::lround(number("skip_first_frames", 0)));
  rate.select_every_nth =
      static_cast<int>(std::lround(number("select_every_nth", 1)));
  rate.frame_load_cap =
      static_cast<int>(std::lround(number("frame_load_cap", 0)));
  return rate;
}

// ReadFittedVideo on the animation's time line (AnimateFrameIndices): the
// file's frames resampled to `rate` by time, at most `max_frames`.
bool ReadAnimateVideo(const std::filesystem::path& path, int width, int height,
                      int max_frames, AnimateFrameRate rate,
                      std::vector<std::uint8_t>* frames, int* count,
                      std::string* error) {
  video_io::VideoInfo info;
  if (!video_io::ProbeVideo(path, &info, error))
    return false;
  if (info.fps_num > 0 && info.fps_den > 0) {
    rate.source_num = info.fps_num;
    rate.source_den = info.fps_den;
  } else {
    // No frame rate in the file: its frames are taken as they are.
    rate.target_num = 0;
  }
  if (AnimateFrameRateIsIdentity(rate))
    return ReadFittedVideo(path, width, height, max_frames, frames, count,
                           error);
  const std::vector<int> indices = AnimateFrameIndices(rate, max_frames, -1);
  if (indices.empty()) {
    SetError(error, "a video input has no frames at the requested frame rate "
                    "and frame options");
    return false;
  }
  if (info.width < 16 || info.height < 16 || info.width > 4096 ||
      info.height > 4096) {
    SetError(error, "a video input has an unsupported size");
    return false;
  }
  video_io::FrameReader reader;
  if (!reader.Open(path, info.width, info.height, error))
    return false;
  const std::size_t frame = static_cast<std::size_t>(width) * height * 3;
  std::vector<std::uint8_t> source(static_cast<std::size_t>(info.width) *
                                   info.height * 3);
  std::vector<std::uint8_t> fitted;
  frames->clear();
  *count = 0;
  int read = -1;  // index of the frame in `source`
  for (const int index : indices) {
    bool end = false;
    while (read < index) {
      if (!reader.Read(source.data(), &end, error)) {
        if (!end)
          return false;
        break;
      }
      ++read;
      fitted.clear();
    }
    if (end)
      break;
    if (fitted.empty()) {
      fitted = FitImage(source, info.width, info.height, width, height);
      if (fitted.size() != frame) {
        SetError(error, "cannot scale a video input");
        return false;
      }
    }
    frames->insert(frames->end(), fitted.begin(), fitted.end());
    ++*count;
  }
  reader.Close();
  if (*count == 0) {
    SetError(error, "a video input has no frames");
    return false;
  }
  return true;
}

bool RunWan22AnimateJob(const JobRequest& request,
                        const JobCallbacks& callbacks,
                        ext::VideoTelemetry* telemetry, std::string* error) {
  json::Value manifest;
  json::Value options = json::Value::object();
  if (!ReadManifest(request, "gufo-animate.json", &manifest, error))
    return false;
  try {
    if (!request.animate_json.empty())
      options = json::parse(request.animate_json);
  } catch (const std::exception& e) {
    SetError(error, std::string("gufo.animate: ") + e.what());
    return false;
  }
  const auto whole = [](const json::Value& object, const char* key,
                        int fallback) {
    return static_cast<int>(std::lround(object.member_double(key, fallback)));
  };
  Animate22Request job;
  job.vae_root = Part(request, manifest, "vae");
  job.clip_root = Part(request, manifest, "clip");
  if (job.clip_root.empty())
    job.clip_root = job.vae_root;
  job.t5_root = Part(request, manifest, "t5");
  job.dit_file = Part(request, manifest, "dit");
  job.lora_file = Part(request, manifest, "lora");
  job.lora_strength =
      static_cast<float>(manifest.member_double("lora_strength", 1.0));
  if (const json::Value* lora = options.find("lora");
      lora != nullptr && lora->is_bool() && !lora->as_bool())
    job.lora_file.clear();
  // gufo.animate.relight_lora: true (the bundle's strength) or a strength;
  // without it (or false / 0) no relight LoRA.
  if (const json::Value* relight = options.find("relight_lora");
      relight != nullptr &&
      (relight->is_bool() ? relight->as_bool()
                          : relight->as_double(0.0) != 0.0)) {
    job.relight_lora_file = Part(request, manifest, "relight_lora");
    if (job.relight_lora_file.empty()) {
      SetError(error, "gufo.animate.relight_lora: the Animate bundle names no "
                      "relight LoRA ('relight_lora' in gufo-animate.json)");
      return false;
    }
    job.relight_lora_strength = static_cast<float>(
        relight->is_bool()
            ? manifest.member_double("relight_lora_strength", 1.0)
            : relight->as_double(1.0));
  }
  job.shift = static_cast<float>(
      options.member_double("shift", manifest.member_double("shift", 5.0)));
  job.sampler =
      options.member_str("sampler", manifest.member_str("sampler", "lcm"));
  job.prompt = request.prompt;
  job.negative_prompt = request.negative_prompt;
  job.guidance = static_cast<float>(request.guidance);
  job.width = request.width;
  job.height = request.height;
  job.frames = request.frames;
  job.steps = request.steps;
  job.seed = request.seed;
  // Chunk length: the option, the bundle's, at most the video (4k + 1).
  job.length = std::min(whole(options, "length", whole(manifest, "length", 77)),
                        job.frames);
  job.continue_frames = whole(options, "continue_frames",
                              whole(manifest, "continue_frames", 5));
  job.continue_motion_max_frames =
      whole(options, "continue_motion_max_frames", 5);
  job.video_frame_offset = whole(options, "video_frame_offset", 0);
  if (const json::Value* trim = options.find("trim_continue");
      trim != nullptr && trim->is_bool())
    job.trim_continue = trim->as_bool();
  const int w = job.width, h = job.height;
  const std::size_t frame_pixels = static_cast<std::size_t>(w) * h;
  // Enough frames for every chunk from the seek on.
  const int needed = job.video_frame_offset + job.frames + job.length;

  Report(callbacks, "inputs", 0, 1);
  std::vector<std::uint8_t> reference;
  if (!request.first_frame.rgb.empty()) {
    reference = FitFirstFrame(request);
    if (reference.size() != frame_pixels * 3) {
      SetError(error, "invalid Animate reference image");
      return false;
    }
    job.reference = reference;
  }
  std::vector<std::uint8_t> pose, face, background, previous;
  if (!request.pose_video_path.empty()) {
    if (!ReadAnimateVideo(request.pose_video_path, w, h, needed,
                          AnimateInputRate(options, "pose_video"), &pose,
                          &job.pose_frames, error))
      return false;
    job.pose = pose;
  }
  if (!request.face_video_path.empty()) {
    if (!ReadAnimateVideo(request.face_video_path, kAnimateFaceSize,
                          kAnimateFaceSize, needed,
                          AnimateInputRate(options, "face_video"), &face,
                          &job.face_frames, error))
      return false;
    job.face = face;
  }
  if (!request.background_video_path.empty()) {
    if (!ReadAnimateVideo(request.background_video_path, w, h, needed,
                          AnimateInputRate(options, "background_video"),
                          &background, &job.background_frames, error))
      return false;
    job.background = background;
  }
  if (!request.continue_video_path.empty()) {
    // The node keeps the last continue_motion_max_frames frames.
    if (!ReadAnimateVideo(request.continue_video_path, w, h, 481,
                          AnimateInputRate(options, "continue_motion"),
                          &previous, &job.continue_motion_frames, error))
      return false;
    job.continue_motion = previous;
  }
  std::vector<float> mask;
  if (!request.mask_path.empty()) {
    const std::string channel = options.member_str("mask_channel", "red");
    const json::Value* invert_value = options.find("invert_mask");
    const bool invert = invert_value != nullptr && invert_value->is_bool() &&
                        invert_value->as_bool();
    const auto value = [&](const std::uint8_t* rgb) {
      float v;
      if (channel == "green")
        v = rgb[1];
      else if (channel == "blue")
        v = rgb[2];
      else if (channel == "luma")
        v = 0.299F * rgb[0] + 0.587F * rgb[1] + 0.114F * rgb[2];
      else
        v = rgb[0];
      v /= 255.0F;
      return invert ? 1.0F - v : v;
    };
    std::vector<std::uint8_t> rgb;
    if (request.mask_path.extension() == ".ppm") {
      // One still: the node repeats a one-frame mask for every frame.
      int mw = 0, mh = 0;
      std::vector<std::uint8_t> still;
      if (!ReadPpm(request.mask_path, &still, &mw, &mh, error))
        return false;
      rgb = FitImage(still, mw, mh, w, h);
      if (rgb.size() != frame_pixels * 3) {
        SetError(error, "cannot scale the Animate character mask");
        return false;
      }
      job.mask_frames = 1;
    } else if (!ReadAnimateVideo(request.mask_path, w, h, needed,
                                 AnimateInputRate(options, "character_mask"),
                                 &rgb, &job.mask_frames, error)) {
      return false;
    }
    mask.resize(frame_pixels * job.mask_frames);
    for (std::size_t p = 0; p < mask.size(); ++p)
      mask[p] = value(rgb.data() + 3 * p);
    job.mask = mask;
  }
  Report(callbacks, "inputs", 1, 1);

  const I2V21Callbacks pipeline = Wan21Callbacks(request, callbacks);
  DecodedVideo video;
  Animate22Telemetry stages;
  if (!GenerateAnimate22(job, pipeline, &video, &stages, error))
    return false;
  if (Cancelled(callbacks, error))
    return false;
  Report(callbacks, "media", 0, 1);
  const auto media_start = Clock::now();
  if (!WriteMp4(request.output_path, video, Fps(Family::kWan22Animate), error))
    return false;
  Report(callbacks, "media", 1, 1);
  if (telemetry != nullptr) {
    double denoise = 0;
    for (double ms : stages.step_ms)
      denoise += ms;
    json::Value extra = json::Value::object();
    extra["keyframe_ms"] = stages.clip_ms + stages.condition_ms;
    extra["face_ms"] = stages.face_ms;
    extra["chunks"] = stages.chunks;
    extra["preview_ms"] = stages.preview_ms;
    extra["previews"] = stages.previews;
    telemetry->prompt_ms = stages.text_ms;
    telemetry->denoise_ms = stages.dit_load_ms + stages.context_ms +
                            stages.face_ms + denoise;
    telemetry->video_vae_ms = stages.decode_ms;
    telemetry->media_ms = Since(media_start);
    telemetry->total_ms = stages.total_ms + telemetry->media_ms;
    extra["total_ms"] = telemetry->total_ms;
    telemetry->extra_json = extra.dump();
  }
  return true;
}

}  // namespace gufo::models::wan22
