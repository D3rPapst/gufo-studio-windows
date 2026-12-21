// Written with AI assistance (Claude Code).
// LongCat-Video-Avatar 1.6 test and run tool (no server):
//   longcat_probe whisper <speech.f32 (16 kHz mono)> <whisper.safetensors> <out_dir>
//   longcat_probe dit <int8_dir> <loraA> <loraB> <layers> <in_dir> <out_dir>
//       in_dir: latent.f32 [16,F,H,W], shape.txt "F H W rows timestep dmd opsd",
//               text.f32 [rows,4096], audio.f32 [4F-3][5][5][1280]
//   longcat_probe run <config.txt> <out.mp4>
//       config keys (key=value): int8, loraA, loraB, whisper, t5_root, vae_dir,
//       image (raw RGB8 at width x height), speech (raw f32 16 kHz mono),
//       audio_source (for muxing), prompt, width, height, seed, steps,
//       mix_steps, frames (4k+1, default 93), dump_dir (optional)
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/wan22/longcat_avatar.hpp"
#include "src/models/wan22/longcat_dit.hpp"
#include "src/models/wan22/request.hpp"
#include "src/models/wan22/runners.hpp"
#include "src/models/wan22/pipeline.hpp"
#include "src/models/wan22/text_encoder.hpp"
#include "src/models/wan22/tokenizer.hpp"
#include "src/models/wan22/vae.hpp"
#include "src/models/wan22/video_io.hpp"
#include "src/models/wan22/whisper_encoder.hpp"

namespace fs = std::filesystem;
using namespace gufo::models::wan22;
using Clock = std::chrono::steady_clock;

namespace {

double Seconds(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

template<typename T>
bool ReadRaw(const fs::path& p, std::vector<T>* out) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    return false;
  f.seekg(0, std::ios::end);
  const auto n = static_cast<std::size_t>(f.tellg());
  f.seekg(0);
  out->resize(n / sizeof(T));
  f.read(reinterpret_cast<char*>(out->data()),
         static_cast<std::streamsize>(out->size() * sizeof(T)));
  return static_cast<bool>(f);
}

void WriteRaw(const fs::path& p, const std::vector<float>& v) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()),
          static_cast<std::streamsize>(v.size() * 4));
}

std::size_t DeviceUsed() {
  std::size_t free = 0, total = 0;
  (void)hipMemGetInfo(&free, &total);
  return total - std::min(free, total);
}

int Fail(const std::string& what) {
  std::cerr << "FEHLER: " << what << "\n";
  return 1;
}

// The audio window of video frames [start, start + frames): frame i takes
// features i - 2 .. i + 2 (clamped), [frames][5][5][1280].
std::vector<float> AudioWindow(const std::vector<float>& features, int length,
                               int start, int frames) {
  constexpr std::size_t kFrame = 5ULL * 1280;
  std::vector<float> out(static_cast<std::size_t>(frames) * 5 * kFrame);
  for (int i = 0; i < frames; ++i)
    for (int w = 0; w < 5; ++w) {
      const int src = std::clamp(start + i + w - 2, 0, length - 1);
      std::copy_n(features.begin() + static_cast<std::size_t>(src) * kFrame,
                  kFrame,
                  out.begin() + (static_cast<std::size_t>(i) * 5 + w) * kFrame);
    }
  return out;
}

int Whisper(int argc, char** argv) {
  if (argc < 5)
    return Fail("whisper <speech.f32> <whisper.safetensors> <out_dir>");
  std::vector<float> speech;
  if (!ReadRaw(argv[2], &speech))
    return Fail("cannot read speech");
  std::string error;
  auto t0 = Clock::now();
  auto enc = WhisperEncoder::Load(argv[3], &error);
  if (!enc)
    return Fail(error);
  const double load = Seconds(t0);
  t0 = Clock::now();
  std::vector<float> features;
  int length = 0;
  if (!LongCatAudioFeatures(*enc, speech, 25, &features, &length, &error))
    return Fail(error);
  const double run = Seconds(t0);
  fs::create_directories(argv[4]);
  WriteRaw(fs::path(argv[4]) / "features.f32", features);
  std::cout << "frames " << length << " load_s " << load << " run_s " << run
            << " device_gb " << DeviceUsed() / 1e9 << "\n";
  return 0;
}

int Dit(int argc, char** argv) {
  if (argc < 8)
    return Fail("dit <int8_dir> <loraA> <loraB> <layers> <in_dir> <out_dir>");
  const fs::path in = argv[6], out = argv[7];
  int F = 0, H = 0, W = 0, rows = 0;
  float timestep = 0, dmd = 1, opsd = 0;
  {
    std::ifstream f(in / "shape.txt");
    f >> F >> H >> W >> rows >> timestep >> dmd >> opsd;
    if (!f)
      return Fail("bad shape.txt");
  }
  std::vector<float> latent, text, audio;
  if (!ReadRaw(in / "latent.f32", &latent) || !ReadRaw(in / "text.f32", &text) ||
      !ReadRaw(in / "audio.f32", &audio))
    return Fail("cannot read inputs");
  std::string error;
  auto t0 = Clock::now();
  std::vector<fs::path> loras = {argv[3], argv[4]};
  for (auto& l : loras)
    if (l == "-")
      l.clear();
  auto dit = LongCatDit::Load(argv[2], loras, std::atoi(argv[5]), &error);
  if (!dit)
    return Fail(error);
  std::cout << "load_s " << Seconds(t0) << " weights_gb "
            << dit->weight_bytes() / 1e9 << "\n";
  const int frames = 4 * (F - 1) + 1;
  if (!dit->SetText(text, rows, &error) ||
      !dit->SetAudio(audio, frames, &error))
    return Fail(error);
  LongCatDit::Input input;
  input.latent = latent;
  input.frames = F;
  input.height = H;
  input.width = W;
  input.timestep = timestep;
  input.dmd = dmd;
  input.opsd = opsd;
  LongCatDit::Probes probes;
  std::vector<float> result;
  t0 = Clock::now();
  if (!dit->Forward(input, &result, &probes, &error))
    return Fail(error);
  std::cout << "forward_s " << Seconds(t0) << " device_gb "
            << DeviceUsed() / 1e9 << "\n";
  fs::create_directories(out);
  WriteRaw(out / "out.f32", result);
  WriteRaw(out / "temb.f32", probes.temb);
  WriteRaw(out / "audio_tokens.f32", probes.audio);
  WriteRaw(out / "block0.f32", probes.block0);
  WriteRaw(out / "last.f32", probes.last);
  return 0;
}

int Run(int argc, char** argv) {
  if (argc < 4)
    return Fail("run <config.txt> <out.mp4>");
  std::map<std::string, std::string> c;
  {
    std::ifstream f(argv[2]);
    std::string line;
    while (std::getline(f, line)) {
      const auto eq = line.find('=');
      if (eq == std::string::npos || line[0] == '#')
        continue;
      c[line.substr(0, eq)] = line.substr(eq + 1);
    }
  }
  const auto get = [&](const std::string& k, const std::string& d = "") {
    const auto it = c.find(k);
    return it == c.end() ? d : it->second;
  };
  LongCatRequest r;
  r.int8_dir = get("int8");
  r.lora_dmd = get("loraA");
  r.lora_opsd = get("loraB");
  r.whisper = get("whisper");
  r.t5_root = get("t5_root");
  r.vae_dir = get("vae_dir");
  r.prompt = get("prompt");
  r.width = std::stoi(get("width", "832"));
  r.height = std::stoi(get("height", "480"));
  r.segment_frames = std::stoi(get("frames", "93"));
  r.steps = std::stoi(get("steps", "8"));
  r.mix_steps = std::stoi(get("mix_steps", "-1"));
  r.seed = std::stoull(get("seed", "42"));
  r.clean_cache = get("kv_cache", "1") != "0";
  if (const std::string gb = get("clean_cache_gb"); !gb.empty())
    r.clean_cache_bytes = static_cast<std::size_t>(std::stod(gb) * 1073741824.0);
  // Timing: max_steps=N runs N steps of the first segment, no VAE / MP4.
  r.timing_steps = std::stoi(get("max_steps", "0"));
  std::vector<std::uint8_t> image;
  std::vector<float> speech;
  if (!ReadRaw(get("image"), &image) ||
      image.size() != static_cast<std::size_t>(r.width) * r.height * 3)
    return Fail("image must be raw RGB8 at width x height");
  if (!ReadRaw(get("speech"), &speech))
    return Fail("cannot read speech");
  r.first_frame = image;
  r.speech16k = speech;
  // segments=N limits the output to N segments (frames of the first N).
  const int max_segments = std::stoi(get("segments", "0"));
  if (max_segments > 0)
    r.frames = r.segment_frames +
               (max_segments - 1) * (r.segment_frames - r.cond_frames);
  LongCatCallbacks cb;
  cb.log = [](const std::string& line) { std::cout << line << "\n" << std::flush; };
  DecodedVideo video;
  LongCatTelemetry tel;
  std::string error;
  if (!GenerateLongCat(r, cb, &video, &tel, &error))
    return Fail(error);
  const auto t0 = Clock::now();
  if (r.timing_steps <= 0 &&
      !WriteMp4WithAudio(argv[3], video, 25, get("audio_source"), &error))
    return Fail(error);
  double steps_s = 0;
  for (double ms : tel.step_ms)
    steps_s += ms / 1000;
  std::cout << "audio_s " << tel.audio_ms / 1000 << "\ntext_s "
            << tel.text_ms / 1000 << "\nimage_s " << tel.image_ms / 1000
            << "\ndit_load_s " << tel.dit_load_ms / 1000 << "\ndit_steps_s "
            << steps_s << "\ndecode_s " << tel.decode_ms / 1000
            << "\nencode_s " << tel.encode_ms / 1000 << "\nmp4_s "
            << Seconds(t0) << "\nframes_s " << video.frames << "\ntotal_s "
            << tel.total_ms / 1000 + Seconds(t0) << "\npeak_device_gb "
            << tel.peak_device_bytes / 1e9 << "\narena_gb "
            << tel.arena_bytes / 1e9 << "\n";
  return 0;
}

// The server path without HTTP: a /v1/videos JSON body through the
// provider's PrepareRequest / BuildJobRequest; "job" also runs the runner.
int Job(int argc, char** argv, bool run) {
  if (argc < (run ? 5 : 3))
    return Fail(run ? "job <model_root> <body.json> <out.mp4>"
                    : "request <body.json>");
  std::ifstream f(run ? argv[3] : argv[2], std::ios::binary);
  std::stringstream text;
  text << f.rdbuf();
  const std::string body = text.str();
  gufo::ext::VideoRequestInput input;
  input.model = kLongCatAvatarModelId;
  input.body_json = body;
  gufo::ext::VideoPreparedRequest prepared;
  gufo::ext::VideoRequestError rejected;
  if (!PrepareRequest(Family::kLongCatAvatar, input, &prepared, &rejected))
    return Fail("abgelehnt: " + rejected.code + ": " + rejected.message);
  gufo::ext::VideoRequest request;
  request.model_root = run ? fs::path(argv[2]) : fs::path();
  request.output_path = run ? fs::absolute(argv[4]) : fs::temp_directory_path() / "longcat-request.mp4";
  request.prompt = prepared.prompt;
  request.seed = prepared.seed;
  request.parameters = prepared.parameters;
  request.options_json = prepared.options_json;
  request.attachments = prepared.attachments;
  JobRequest job;
  std::string error;
  if (!BuildJobRequest(Family::kLongCatAvatar, request, &job, &error))
    return Fail(error);
  std::cout << "preset " << prepared.parameters.preset << " size " << job.width
            << "x" << job.height << " frames " << job.frames << " steps "
            << job.steps << " seed " << job.seed << " speakers "
            << job.speakers.size() << " first_frame " << job.first_frame.width
            << "x" << job.first_frame.height << "\n" << std::flush;
  if (!run)
    return 0;
  JobCallbacks callbacks;
  callbacks.progress = [](const std::string& phase, int done, int total) {
    std::cout << "progress " << phase << " " << done << "/" << total << "\n"
              << std::flush;
  };
  callbacks.log = [](const std::string& line) {
    std::cout << line << "\n" << std::flush;
  };
  gufo::ext::VideoTelemetry telemetry;
  const auto t0 = Clock::now();
  if (!RunLongCatAvatarJob(job, callbacks, &telemetry, &error))
    return Fail(error);
  std::cout << "total_s " << Seconds(t0) << "\ntelemetry " << telemetry.extra_json
            << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2)
    return Fail("modes: whisper | dit | run");
  const std::string mode = argv[1];
  if (mode == "whisper")
    return Whisper(argc, argv);
  if (mode == "dit")
    return Dit(argc, argv);
  if (mode == "run")
    return Run(argc, argv);
  if (mode == "request")
    return Job(argc, argv, false);
  if (mode == "job")
    return Job(argc, argv, true);
  return Fail("unknown mode " + mode);
}
