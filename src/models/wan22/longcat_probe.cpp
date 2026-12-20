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

#include "src/models/wan22/longcat_dit.hpp"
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

std::vector<double> Sigmas(int steps) {
  // LongCat 1.6 distilled: sigma_i = flip(125 * (1..8))[floor(linspace(0, 8,
  // steps))] / 1000, shifted by 7 (FP32 as the scheduler), then 0.
  std::vector<double> s;
  for (int i = 0; i < steps; ++i) {
    const int index = static_cast<int>(std::floor(8.0 * i / steps));
    const float sigma = static_cast<float>(1000 - 125 * index) / 1000.0F;
    s.push_back(7.0F * sigma / (1.0F + 6.0F * sigma));
  }
  s.push_back(0.0);
  return s;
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
  const int width = std::stoi(get("width", "832"));
  const int height = std::stoi(get("height", "480"));
  const int frames = std::stoi(get("frames", "93"));
  const int steps = std::stoi(get("steps", "8"));
  const int mix_steps = std::stoi(get("mix_steps", "4"));
  const std::uint64_t seed = std::stoull(get("seed", "42"));
  const fs::path dump_dir = get("dump_dir");
  std::string error;
  const auto total = Clock::now();
  std::map<std::string, double> times;
  std::size_t peak = 0;
  const auto track = [&] { peak = std::max(peak, DeviceUsed()); };
  const auto dump = [&](const std::string& name, const std::vector<float>& v) {
    if (!dump_dir.empty()) {
      fs::create_directories(dump_dir);
      WriteRaw(dump_dir / (name + ".f32"), v);
    }
  };

  std::vector<std::uint8_t> image;
  std::vector<float> speech;
  if (!ReadRaw(get("image"), &image) ||
      image.size() != static_cast<std::size_t>(width) * height * 3)
    return Fail("image must be raw RGB8 at width x height");
  if (!ReadRaw(get("speech"), &speech))
    return Fail("cannot read speech");
  const double audio_seconds = static_cast<double>(speech.size()) / 16000.0;
  // The reference pads the speech to the generated duration + 1 s
  // (segments of `frames`, each next one 13 frames shorter).
  const int all_segments =
      1 + std::max(0, (static_cast<int>(audio_seconds * 25.0) - frames + frames - 14) /
                          (frames - 13));
  const double needed =
      static_cast<double>(frames + (all_segments - 1) * (frames - 13)) / 25.0 + 1.0;
  if (speech.size() < static_cast<std::size_t>(needed * 16000))
    speech.resize(static_cast<std::size_t>(std::ceil(needed * 16000)), 0.0F);

  // 1. Audio features (Whisper-large-v3, 25 fps).
  std::vector<float> features;
  int feature_frames = 0;
  {
    auto t0 = Clock::now();
    auto enc = WhisperEncoder::Load(get("whisper"), &error);
    if (!enc || !LongCatAudioFeatures(*enc, speech, 25, &features,
                                      &feature_frames, &error))
      return Fail(error);
    track();
    times["audio"] = Seconds(t0);
  }
  dump("features", features);
  // 2. Prompt.
  std::vector<float> text;
  int text_rows = 0;
  {
    auto t0 = Clock::now();
    const fs::path root = get("t5_root");
    const auto tok = Tokenizer::Load(root / "tokenizer" / "tokenizer.json", &error);
    if (!tok)
      return Fail(error);
    auto enc = TextEncoder::Load(root / "text_encoder", &error);
    if (!enc)
      return Fail(error);
    const auto ids = tok->Encode(CleanPrompt(get("prompt")));
    if (!enc->Encode(ids, &text, &error))
      return Fail(error);
    text_rows = static_cast<int>(ids.size());
    track();
    times["text"] = Seconds(t0);
  }
  // 3. Start image latent.
  const int lf = 1 + (frames - 1) / 4, lh = height / 8, lw = width / 8;
  const std::size_t plane = static_cast<std::size_t>(lh) * lw;
  std::vector<float> cond;
  {
    auto t0 = Clock::now();
    auto enc = VaeEncoder::Load(fs::path(get("vae_dir")), &error);
    if (!enc)
      return Fail(error);
    std::vector<float> rgb(image.size());
    for (std::size_t i = 0; i < image.size(); ++i)
      rgb[i] = static_cast<float>(image[i]) / 127.5F - 1.0F;
    if (!enc->Encode(rgb, height, width, true, &cond, &error))
      return Fail(error);
    track();
    times["image"] = Seconds(t0);
  }
  // 4. DiT (8 steps per segment), VAE; segments of `frames` continue from
  // the last 13 decoded frames with the start image latent as reference
  // (RoPE index 10), as the reference's generate_avc without KV cache.
  constexpr int kCondFrames = 13;
  const int audio_len = static_cast<int>(audio_seconds * 25.0);
  const int step_frames = frames - kCondFrames;
  const int segments =
      std::max(1, 1 + (std::max(audio_len, frames) - frames + step_frames - 1) /
                          step_frames);
  const int max_segments = std::stoi(get("segments", "0"));
  const int use_segments = max_segments > 0 ? std::min(segments, max_segments) : segments;
  std::vector<std::uint8_t> output;  // RGB8 frames
  int out_frames = 0;
  {
    auto t0 = Clock::now();
    std::vector<fs::path> loras = {get("loraA"), get("loraB")};
    auto dit = LongCatDit::Load(get("int8"), loras, 0, &error);
    if (!dit)
      return Fail(error);
    times["dit_load"] = Seconds(t0);
    track();
    std::cout << "DiT geladen: " << dit->weight_bytes() / 1e9 << " GB, "
              << times["dit_load"] << " s; Segmente: " << use_segments << "\n"
              << std::flush;
    auto dec = VaeDecoder::Load(fs::path(get("vae_dir")), &error);
    auto enc = VaeEncoder::Load(fs::path(get("vae_dir")), &error);
    if (!dec || !enc)
      return Fail(error);
    if (!dit->SetText(text, text_rows, &error))
      return Fail(error);
    const auto sigmas = Sigmas(steps);
    const std::size_t fb = static_cast<std::size_t>(width) * height * 3;
    const int cond_latents = 1 + (kCondFrames - 1) / 4;  // 4
    std::vector<float> ref_latent(cond.begin(), cond.end());  // [16][lh][lw]
    std::vector<std::uint8_t> last;  // RGB8 of the previous segment
    double dit_s = 0;
    for (int seg = 0; seg < use_segments; ++seg) {
      const bool cont = seg > 0;
      const int C = cont ? 1 + cond_latents : 1;
      const int F = cont ? 1 + lf : lf;  // + reference latent
      const auto window = AudioWindow(features, feature_frames, seg * step_frames, frames);
      if (!dit->SetAudio(window, frames, &error))
        return Fail(error);
      std::vector<float> clean;  // [16][C][lh][lw]
      if (!cont) {
        clean = cond;
      } else {
        std::vector<float> rgb(fb * kCondFrames);
        for (std::size_t i = 0; i < rgb.size(); ++i)
          rgb[i] = static_cast<float>(last[fb * (frames - kCondFrames) + i]) / 127.5F - 1.0F;
        std::vector<float> enc_lat;
        if (!enc->EncodeVideo(rgb, kCondFrames, height, width, true, &enc_lat, &error))
          return Fail(error);
        clean.assign(16ULL * C * plane, 0.0F);
        for (int ch = 0; ch < 16; ++ch) {
          std::copy_n(ref_latent.begin() + ch * plane, plane,
                      clean.begin() + static_cast<std::size_t>(ch) * C * plane);
          std::copy_n(enc_lat.begin() + static_cast<std::size_t>(ch) * cond_latents * plane,
                      cond_latents * plane,
                      clean.begin() + (static_cast<std::size_t>(ch) * C + 1) * plane);
        }
      }
      std::vector<float> latents =
          GaussianNoise(16ULL * F * plane, seed + static_cast<std::uint64_t>(seg));
      for (int ch = 0; ch < 16; ++ch)
        std::copy_n(clean.begin() + static_cast<std::size_t>(ch) * C * plane, C * plane,
                    latents.begin() + static_cast<std::size_t>(ch) * F * plane);
      std::vector<float> v;
      for (int i = 0; i < steps; ++i) {
        auto ts = Clock::now();
        LongCatDit::Input in;
        in.latent = latents;
        in.frames = F;
        in.height = lh;
        in.width = lw;
        in.timestep = static_cast<float>(sigmas[i] * 1000.0);
        in.dmd = i < mix_steps ? 1.0F : 0.0F;
        in.opsd = i < mix_steps ? 0.0F : 1.0F;
        in.cond_latents = C;
        in.ref = cont;
        if (!dit->Forward(in, &v, nullptr, &error))
          return Fail(error);
        track();
        const float dt = static_cast<float>(sigmas[i + 1] - sigmas[i]);
        for (int ch = 0; ch < 16; ++ch)
          for (std::size_t j = static_cast<std::size_t>(C) * plane;
               j < static_cast<std::size_t>(F) * plane; ++j) {
            const std::size_t at = static_cast<std::size_t>(ch) * F * plane + j;
            latents[at] = latents[at] + dt * (-v[at]);
          }
        if (seg == 0 && i == 0)
          dump("velocity0", v);
        const double sec = Seconds(ts);
        dit_s += sec;
        times["seg" + std::to_string(seg) + "_step" + std::to_string(i)] = sec;
        std::cout << "Segment " << (seg + 1) << " von " << use_segments << ", Schritt "
                  << (i + 1) << " von " << steps << ": " << sec << " s\n" << std::flush;
      }
      // Drop the reference latent; decode the segment.
      std::vector<float> seg_lat(16ULL * lf * plane);
      for (int ch = 0; ch < 16; ++ch)
        std::copy_n(latents.begin() + (static_cast<std::size_t>(ch) * F + (F - lf)) * plane,
                    lf * plane, seg_lat.begin() + static_cast<std::size_t>(ch) * lf * plane);
      if (seg == 0)
        dump("latents", seg_lat);
      auto td = Clock::now();
      DecodedVideo video;
      if (!dec->Decode(seg_lat, lf, lh, lw, false, true, &video, nullptr, nullptr, &error))
        return Fail(error);
      track();
      times["decode"] += Seconds(td);
      const int skip = cont ? kCondFrames : 0;
      output.insert(output.end(), video.rgb8.begin() + fb * skip, video.rgb8.end());
      out_frames += video.frames - skip;
      last = std::move(video.rgb8);
    }
    times["dit_steps"] = dit_s;
    times["dit_total"] = Seconds(t0);
  }
  // 5. MP4 (cut to the audio length).
  {
    const int keep = std::min(out_frames, std::max(audio_len, 1));
    video_io::FrameWriter writer;
    if (!writer.Open(argv[3], width, height, 25, 1, get("audio_source"), &error))
      return Fail(error);
    const std::size_t fb = static_cast<std::size_t>(width) * height * 3;
    for (int f = 0; f < keep; ++f)
      if (!writer.Write(output.data() + f * fb, &error))
        return Fail(error);
    if (!writer.Finish(&error))
      return Fail(error);
    times["frames"] = keep;
  }
  times["total"] = Seconds(total);
  for (const auto& [k, v] : times)
    std::cout << k << "_s " << v << "\n";
  std::cout << "peak_device_gb " << peak / 1e9 << "\n";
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
  return Fail("unknown mode " + mode);
}
