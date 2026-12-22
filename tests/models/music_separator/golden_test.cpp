// Mel-Band RoFormer parity against the PyTorch reference
// (tests/models/music_separator/make_fixtures.py, tiny random model): mel
// bands, STFT / iSTFT, one chunk, and two tracks through the chunked render
// (reflect-padded long track; short track with reflect- and zero-padded
// chunks). Skips (77) without GUFO_MUSIC_SEPARATOR_FIXTURES.
//
// With GUFO_MUSIC_SEPARATOR_MODEL (the converted vocals checkpoint) it also
// loads the real model and separates 8 s of a synthetic test signal; with
// --device gpu it compares the GPU network against the CPU one on that chunk.
//
//   music_separator_golden_test [--device cpu|gpu] [--threads N]
// Written with AI assistance (Claude Code).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/music_separator/separator.hpp"
#include "tests/models/music_separator/run_summary.hpp"

namespace ms = gufo::models::music_separator;

namespace {

int failures = 0;

// music_separator_run prints Separator::details(), which quotes the device
// name; the summary line must stay parseable JSON (no model needed).
void SummaryJsonCheck() {
  ms::RunSummary s;
  s.device = "gpu";
  s.details = "device=\"AMD Radeon(TM) 8060S Graphics\" arch=gfx1151 precision=fp32\\x";
  s.input_seconds = 95;
  s.seconds = 44.15;
  s.vocals_db = -21.93;
  const std::string line = ms::RunSummaryJson(s);
  bool ok = false;
  try {
    const gufo::json::Value v = gufo::json::parse(line);
    const gufo::json::Value* d = v.find("details");
    const gufo::json::Value* r = v.find("realtime_factor");
    ok = d != nullptr && d->is_string() && d->str() == s.details && r != nullptr;
  } catch (const std::exception&) {
    ok = false;
  }
  std::printf("%s  run summary JSON with quoted device name: %s\n", ok ? "ok  " : "FAIL",
              line.c_str());
  if (!ok) ++failures;
}

std::vector<float> ReadF32(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "cannot read %s\n", path.string().c_str());
    std::exit(2);
  }
  const auto size = static_cast<std::size_t>(f.tellg());
  std::vector<float> out(size / 4);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(size));
  return out;
}

void Compare(const char* what, const std::vector<float>& got,
             const std::vector<float>& want, double max_abs_limit,
             double snr_limit) {
  if (got.size() != want.size()) {
    std::printf("FAIL %s: %zu values, expected %zu\n", what, got.size(), want.size());
    ++failures;
    return;
  }
  double max_abs = 0, err = 0, sig = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    max_abs = std::max(max_abs, std::abs(d));
    err += d * d;
    sig += static_cast<double>(want[i]) * want[i];
  }
  const double snr = 10.0 * std::log10(sig / std::max(err, 1e-30));
  const bool ok = max_abs <= max_abs_limit && snr >= snr_limit;
  std::printf("%s %s: max abs %.3g, SNR %.1f dB (limits %.1g / %.0f dB)\n",
              ok ? "ok  " : "FAIL", what, max_abs, snr, max_abs_limit, snr_limit);
  if (!ok)
    ++failures;
}

std::unique_ptr<ms::Separator> Make(std::shared_ptr<const ms::Weights> w,
                                    const std::string& device, int threads) {
  std::string error;
  std::unique_ptr<ms::Network> net =
      device == "gpu" ? ms::CreateHipNetwork(w, &error)
                      : ms::CreateCpuNetwork(w, threads);
  if (net == nullptr) {
    std::fprintf(stderr, "network (%s): %s\n", device.c_str(), error.c_str());
    std::exit(1);
  }
  return ms::Separator::FromNetwork(std::move(w), std::move(net));
}

int Fixtures(const std::filesystem::path& dir, const std::string& device,
             int threads) {
  std::ifstream mf(dir / "manifest.json");
  std::stringstream text;
  text << mf.rdbuf();
  const gufo::json::Value manifest = gufo::json::parse(text.str());
  auto weights = std::make_shared<ms::Weights>();
  std::string error;
  if (!ms::LoadWeights(dir / "tiny.safetensors", weights.get(), &error)) {
    std::printf("FAIL load: %s\n", error.c_str());
    return 1;
  }
  // Mel bands: the reference's freq_indices (stereo: 2 bin + channel).
  {
    std::vector<float> got, want;
    for (const auto& band : weights->band_bins)
      for (int k : band)
        for (int s = 0; s < weights->config.channels(); ++s)
          got.push_back(static_cast<float>(k * weights->config.channels() + s));
    for (const auto& v : manifest.find("freq_indices")->items())
      want.push_back(static_cast<float>(v.as_double()));
    Compare("mel band bins", got, want, 0.0, 300.0);
  }
  const int chunk = static_cast<int>(manifest.member_double("chunk_size"));
  const int overlap = static_cast<int>(manifest.member_double("num_overlap"));
  // STFT / iSTFT of channel 0.
  {
    const std::vector<float> in = ReadF32(dir / "forward_in.f32");
    gufo::models::voice_isolator::Stft stft(2048, 441);
    std::vector<float> spec, back;
    stft.Forward(in.data(), static_cast<std::size_t>(chunk), &spec);
    Compare("stft", spec, ReadF32(dir / "stft_ch0.f32"), 1e-4, 100.0);
    stft.Inverse(spec, stft.Frames(static_cast<std::size_t>(chunk)),
                 static_cast<std::size_t>(chunk), &back);
    Compare("istft", back, ReadF32(dir / "istft_ch0.f32"), 1e-5, 100.0);
  }
  std::unique_ptr<ms::Separator> sep = Make(weights, device, threads);
  {
    const std::vector<float> in = ReadF32(dir / "forward_in.f32");
    std::vector<float> out;
    if (!sep->Forward(in.data(), static_cast<std::size_t>(chunk), &out, &error)) {
      std::printf("FAIL forward: %s\n", error.c_str());
      return 1;
    }
    Compare("forward (one chunk)", out, ReadF32(dir / "forward_out.f32"), 2e-4, 80.0);
  }
  for (const char* name : {"long", "short"}) {
    const std::vector<float> in = ReadF32(dir / (std::string(name) + "_in.f32"));
    const std::size_t samples = in.size() / 2;
    std::vector<float> out;
    if (!sep->SeparateWith(in.data(), samples, chunk, overlap, &out, &error)) {
      std::printf("FAIL %s: %s\n", name, error.c_str());
      return 1;
    }
    Compare((std::string("track ") + name).c_str(), out,
            ReadF32(dir / (std::string(name) + "_out.f32")), 2e-4, 80.0);
  }
  return 0;
}

int RealModel(const std::filesystem::path& path, const std::string& device,
              int threads) {
  auto weights = std::make_shared<ms::Weights>();
  std::string error;
  auto t0 = std::chrono::steady_clock::now();
  if (!ms::LoadWeights(path, weights.get(), &error)) {
    std::printf("FAIL real model: %s\n", error.c_str());
    ++failures;
    return 1;
  }
  const ms::Config& c = weights->config;
  std::printf("real model: %d bands, %d features, dim %d, depth %d, load %.1f s\n",
              weights->bands(), weights->features, c.dim, c.depth,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  // 8 s: a "voice" (vibrato tone with harmonics, 300 Hz) over a "band"
  // (bass 55 Hz, chord pad, noise bursts like hi-hats).
  const std::size_t n = static_cast<std::size_t>(c.chunk_size);
  std::vector<float> mix(2 * n);
  unsigned seed = 7;
  for (std::size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / c.sample_rate;
    const double f0 = 300.0 * (1.0 + 0.01 * std::sin(2 * std::numbers::pi * 5.5 * t));
    double voice = 0;
    for (int h = 1; h <= 8; ++h)
      voice += std::sin(2 * std::numbers::pi * f0 * h * t) / h;
    voice *= 0.15 * (std::fmod(t, 2.0) < 1.4 ? 1.0 : 0.0);
    seed = seed * 1664525u + 1013904223u;
    const double noise = (static_cast<double>(seed >> 8) / 16777216.0 - 0.5);
    const double band = 0.2 * std::sin(2 * std::numbers::pi * 55.0 * t) +
                        0.05 * (std::sin(2 * std::numbers::pi * 261.6 * t) +
                                std::sin(2 * std::numbers::pi * 329.6 * t)) +
                        (std::fmod(t, 0.25) < 0.03 ? 0.2 * noise : 0.0);
    mix[i] = static_cast<float>(voice + band);
    mix[n + i] = static_cast<float>(0.9 * voice + band);
  }
  std::unique_ptr<ms::Separator> sep = Make(weights, device, threads);
  std::vector<float> out;
  t0 = std::chrono::steady_clock::now();
  if (!sep->Forward(mix.data(), n, &out, &error)) {
    std::printf("FAIL real forward (%s): %s\n", device.c_str(), error.c_str());
    ++failures;
    return 1;
  }
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double em = 0, ev = 0;
  for (std::size_t i = 0; i < 2 * n; ++i) {
    em += static_cast<double>(mix[i]) * mix[i];
    ev += static_cast<double>(out[i]) * out[i];
  }
  std::printf("real %s: 8 s chunk in %.2f s, vocals / mix energy %.1f dB, %s\n",
              device.c_str(), secs, 10 * std::log10(ev / em), sep->details().c_str());
  bool finite = true;
  for (float v : out)
    finite = finite && std::isfinite(v);
  if (!finite) {
    std::printf("FAIL real model output is not finite\n");
    ++failures;
  }
  if (device == "gpu") {
    std::unique_ptr<ms::Separator> cpu = Make(weights, "cpu", threads);
    std::vector<float> ref;
    if (!cpu->Forward(mix.data(), n, &ref, &error)) {
      std::printf("FAIL real cpu forward: %s\n", error.c_str());
      ++failures;
      return 1;
    }
    Compare("real model gpu vs cpu", out, ref, 2e-3, 50.0);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string device = "cpu";
  int threads = 0;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--device") == 0)
      device = argv[++i];
    else if (std::strcmp(argv[i], "--threads") == 0)
      threads = std::atoi(argv[++i]);
  }
  SummaryJsonCheck();
  if (failures != 0) return 1;
  const char* fixtures = std::getenv("GUFO_MUSIC_SEPARATOR_FIXTURES");
  const char* model = std::getenv("GUFO_MUSIC_SEPARATOR_MODEL");
  if ((fixtures == nullptr || *fixtures == 0) && (model == nullptr || *model == 0)) {
    std::printf("skip: set GUFO_MUSIC_SEPARATOR_FIXTURES (make_fixtures.py) "
                "and / or GUFO_MUSIC_SEPARATOR_MODEL\n");
    return 77;
  }
  if (fixtures != nullptr && *fixtures != 0 && Fixtures(fixtures, device, threads) != 0)
    ++failures;
  if (model != nullptr && *model != 0)
    RealModel(model, device, threads);
  std::printf(failures == 0 ? "all checks passed\n" : "%d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
