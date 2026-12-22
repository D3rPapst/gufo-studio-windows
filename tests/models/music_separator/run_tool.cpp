// music_separator_run: separate one audio file without the server (checks
// and measurements).
//
//   music_separator_run --model melband-roformer-vocals.safetensors
//       --input song.wav --out DIR [--device gpu|cpu] [--threads N]
//       [--sample-format s16|f32]
//
// Writes DIR/vocals.wav and DIR/instrumental.wav (44.1 kHz, the input's
// channel count up to stereo, 16-bit PCM by default like the server, or
// 32-bit float with --sample-format f32) and prints one JSON line with
// timings and levels.
// Written with AI assistance (Claude Code).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "src/core/audio.hpp"
#include "src/models/music_separator/separator.hpp"
#include "src/models/music_separator/wav_out.hpp"

namespace ms = gufo::models::music_separator;

namespace {

double Db(const std::vector<float>& x, std::size_t from, std::size_t count) {
  double e = 0;
  for (std::size_t i = 0; i < count; ++i)
    e += static_cast<double>(x[from + i]) * x[from + i];
  return 10.0 * std::log10(e / std::max<double>(1.0, static_cast<double>(count)) + 1e-20);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, input, out_dir, device = "cpu", sample_format = "s16";
  int threads = 0;
  for (int i = 1; i + 1 < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model")
      model = argv[++i];
    else if (a == "--input")
      input = argv[++i];
    else if (a == "--out")
      out_dir = argv[++i];
    else if (a == "--device")
      device = argv[++i];
    else if (a == "--threads")
      threads = std::atoi(argv[++i]);
    else if (a == "--sample-format")
      sample_format = argv[++i];
  }
  if (model.empty() || input.empty() || out_dir.empty() ||
      (sample_format != "s16" && sample_format != "f32")) {
    std::fprintf(stderr, "usage: music_separator_run --model F --input F --out DIR "
                         "[--device gpu|cpu] [--threads N] [--sample-format s16|f32]\n");
    return 2;
  }
  const auto t_load = std::chrono::steady_clock::now();
  std::string error;
  std::unique_ptr<ms::Separator> sep =
      ms::Separator::Load(model, {.device = device, .threads = threads}, &error);
  if (sep == nullptr) {
    std::fprintf(stderr, "load: %s\n", error.c_str());
    return 1;
  }
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
  std::ifstream f(input, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  gufo::core::AudioLimits limits;
  limits.formats = gufo::core::AudioFormats::kAll;
  limits.max_seconds = 3600;
  limits.max_pcm_bits = 32;
  gufo::core::DecodedAudio decoded;
  try {
    decoded = gufo::core::DecodeAudio(
        std::as_bytes(std::span(bytes.data(), bytes.size())), limits);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "decode: %s\n", e.what());
    return 1;
  }
  const ms::Config& c = sep->config();
  const int in_ch = static_cast<int>(decoded.channels);
  const std::size_t in_frames = decoded.samples.size() / in_ch;
  // Planar at the model rate with the model's channels (mono duplicated,
  // more than two channels: the first two).
  std::vector<std::vector<float>> planes(c.channels());
  for (int s = 0; s < c.channels(); ++s) {
    const int src = std::min(s, in_ch - 1);
    std::vector<float> one(in_frames);
    for (std::size_t i = 0; i < in_frames; ++i)
      one[i] = decoded.samples[i * in_ch + src];
    planes[s] = static_cast<int>(decoded.sample_rate) == c.sample_rate
                    ? one
                    : gufo::core::Resample(one, decoded.sample_rate, c.sample_rate);
  }
  const std::size_t frames = planes[0].size();
  std::vector<float> mix(static_cast<std::size_t>(c.channels()) * frames);
  for (int s = 0; s < c.channels(); ++s)
    std::copy(planes[s].begin(), planes[s].begin() + static_cast<long long>(frames),
              mix.begin() + static_cast<long long>(s * frames));
  std::vector<float> stems;
  const auto t0 = std::chrono::steady_clock::now();
  if (!sep->Separate(mix.data(), frames, &stems, &error, [](double p) {
        std::fprintf(stderr, "\r%3.0f %%", p * 100);
        return true;
      })) {
    std::fprintf(stderr, "separate: %s\n", error.c_str());
    return 1;
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "\n");
  const int out_ch = std::min(in_ch, c.channels());
  std::vector<float> vocals(static_cast<std::size_t>(out_ch) * frames),
      rest(vocals.size());
  for (int s = 0; s < out_ch; ++s)
    for (std::size_t i = 0; i < frames; ++i) {
      vocals[s * frames + i] = stems[s * frames + i];
      rest[s * frames + i] = mix[s * frames + i] - stems[s * frames + i];
    }
  std::filesystem::create_directories(out_dir);
  for (const auto& [name, data] : {std::pair<std::string, const std::vector<float>*>{c.target, &vocals},
                                   {c.other, &rest}}) {
    const std::string wav = ms::EncodeWavPlanar(data->data(), out_ch, frames, c.sample_rate,
                                                 sample_format == "f32");
    std::ofstream o(std::filesystem::path(out_dir) / (name + ".wav"), std::ios::binary);
    o.write(wav.data(), static_cast<std::streamsize>(wav.size()));
  }
  std::printf("{\"device\":\"%s\",\"details\":\"%s\",\"load_seconds\":%.2f,"
              "\"input_seconds\":%.2f,\"seconds\":%.2f,\"realtime_factor\":%.3f,"
              "\"mix_db\":%.2f,\"vocals_db\":%.2f,\"instrumental_db\":%.2f}\n",
              sep->device().c_str(), sep->details().c_str(), load_s,
              static_cast<double>(frames) / c.sample_rate, secs,
              secs / (static_cast<double>(frames) / c.sample_rate),
              Db(mix, 0, out_ch * frames), Db(vocals, 0, vocals.size()),
              Db(rest, 0, rest.size()));
  return 0;
}
