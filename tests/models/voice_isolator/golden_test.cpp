// Golden parity of the voice isolator against inworld's reference renders
// (tests/fixtures/offline_3s and offline_11s of
// github.com/inworld-ai/voice-isolator: input.wav, expected.npy, meta.json;
// CC BY 4.0 audio from LibriSpeech, see that README). Not checked in here:
//   GUFO_VOICE_ISOLATOR_MODEL     denoiser.safetensors (v1, SHA256 6473..ae53)
//   GUFO_VOICE_ISOLATOR_FIXTURES  the fixtures directory
// Skips (77) when either is missing. Arguments: [--device cpu|gpu]
// [--threads N] [--fixture NAME]... [--out DIR] (writes NAME.f32 renders)
// [--repeat N] (runs each fixture N times; the first includes warm-up).
// Pass: max abs error <= 1e-4 (the fixtures' own tolerance, meta.json) and
// SI-SDR to the reference >= 60 dB.
// Written with AI assistance (Claude Code).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "src/models/voice_isolator/isolator.hpp"

namespace vi = gufo::models::voice_isolator;

namespace {

bool ReadFile(const std::filesystem::path& path, std::string* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  out->assign(std::istreambuf_iterator<char>(in), {});
  return true;
}

// Mono PCM16 / float32 WAV.
bool ReadWav(const std::filesystem::path& path, std::vector<float>* samples,
             int* rate) {
  std::string data;
  if (!ReadFile(path, &data) || data.size() < 12 ||
      data.compare(0, 4, "RIFF") != 0 || data.compare(8, 4, "WAVE") != 0)
    return false;
  std::size_t pos = 12;
  int format = 0, channels = 0, bits = 0;
  while (pos + 8 <= data.size()) {
    std::uint32_t size = 0;
    std::memcpy(&size, data.data() + pos + 4, 4);
    const std::string id = data.substr(pos, 4);
    const std::size_t body = pos + 8;
    if (body + size > data.size())
      return false;
    if (id == "fmt ") {
      std::uint16_t f = 0, ch = 0, b = 0;
      std::uint32_t r = 0;
      std::memcpy(&f, data.data() + body, 2);
      std::memcpy(&ch, data.data() + body + 2, 2);
      std::memcpy(&r, data.data() + body + 4, 4);
      std::memcpy(&b, data.data() + body + 14, 2);
      format = f;
      channels = ch;
      *rate = static_cast<int>(r);
      bits = b;
    } else if (id == "data") {
      if (channels != 1)
        return false;
      if (format == 1 && bits == 16) {
        samples->resize(size / 2);
        for (std::size_t i = 0; i < samples->size(); ++i) {
          std::int16_t v = 0;
          std::memcpy(&v, data.data() + body + 2 * i, 2);
          (*samples)[i] = static_cast<float>(v) / 32768.0f;
        }
        return true;
      }
      if (format == 3 && bits == 32) {
        samples->resize(size / 4);
        std::memcpy(samples->data(), data.data() + body, size / 4 * 4);
        return true;
      }
      return false;
    }
    pos = body + size + (size & 1);
  }
  return false;
}

// 1-D little-endian float32 .npy.
bool ReadNpy(const std::filesystem::path& path, std::vector<float>* out) {
  std::string data;
  if (!ReadFile(path, &data) || data.size() < 10 ||
      data.compare(0, 6, "\x93NUMPY") != 0)
    return false;
  const int major = static_cast<unsigned char>(data[6]);
  std::size_t header = 0, offset = 0;
  if (major == 1) {
    header = static_cast<unsigned char>(data[8]) |
             (static_cast<unsigned char>(data[9]) << 8);
    offset = 10;
  } else {
    std::uint32_t h = 0;
    std::memcpy(&h, data.data() + 8, 4);
    header = h;
    offset = 12;
  }
  const std::string text = data.substr(offset, header);
  if (text.find("'<f4'") == std::string::npos ||
      text.find("'fortran_order': False") == std::string::npos)
    return false;
  const std::size_t begin = offset + header;
  out->resize((data.size() - begin) / 4);
  std::memcpy(out->data(), data.data() + begin, out->size() * 4);
  return true;
}

double SiSdr(const std::vector<float>& estimate,
             const std::vector<float>& reference) {
  double dot = 0, energy = 0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    dot += static_cast<double>(estimate[i]) * reference[i];
    energy += static_cast<double>(reference[i]) * reference[i];
  }
  const double alpha = dot / energy;
  double signal = 0, noise = 0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double target = alpha * reference[i];
    const double e = estimate[i] - target;
    signal += target * target;
    noise += e * e;
  }
  return noise > 0 ? 10.0 * std::log10(signal / noise) : 300.0;
}

}  // namespace

int main(int argc, char** argv) {
  const char* model_env = std::getenv("GUFO_VOICE_ISOLATOR_MODEL");
  const char* fixtures_env = std::getenv("GUFO_VOICE_ISOLATOR_FIXTURES");
  vi::IsolatorOptions options;
  std::vector<std::string> names;
  std::filesystem::path out_dir;
  int repeat = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc)
      options.device = argv[++i];
    else if (arg == "--threads" && i + 1 < argc)
      options.threads = std::atoi(argv[++i]);
    else if (arg == "--fixture" && i + 1 < argc)
      names.emplace_back(argv[++i]);
    else if (arg == "--out" && i + 1 < argc)
      out_dir = argv[++i];
    else if (arg == "--repeat" && i + 1 < argc)
      repeat = std::max(1, std::atoi(argv[++i]));
    else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  if (names.empty())
    names = {"offline_3s", "offline_11s"};
  if (model_env == nullptr || fixtures_env == nullptr ||
      !std::filesystem::is_regular_file(model_env) ||
      !std::filesystem::is_directory(fixtures_env)) {
    std::printf("SKIP: set GUFO_VOICE_ISOLATOR_MODEL and "
                "GUFO_VOICE_ISOLATOR_FIXTURES\n");
    return 77;
  }
  std::string error;
  const auto load_start = std::chrono::steady_clock::now();
  std::unique_ptr<vi::Isolator> isolator =
      vi::Isolator::Load(model_env, options, &error);
  if (isolator == nullptr) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }
  std::printf("loaded %s in %.2f s (%s)\n", model_env,
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            load_start)
                  .count(),
              isolator->details().c_str());
  int failures = 0;
  std::vector<std::string> runs;
  for (const std::string& name : names)
    for (int r = 0; r < repeat; ++r)
      runs.push_back(name);
  for (const std::string& name : runs) {
    const std::filesystem::path dir =
        std::filesystem::path(fixtures_env) / name;
    std::vector<float> input, expected, voice;
    int rate = 0;
    if (!ReadWav(dir / "input.wav", &input, &rate) || rate != 48000 ||
        !ReadNpy(dir / "expected.npy", &expected) ||
        expected.size() != input.size()) {
      std::fprintf(stderr, "%s: cannot read the fixture\n", name.c_str());
      ++failures;
      continue;
    }
    const auto start = std::chrono::steady_clock::now();
    if (!isolator->Isolate(input.data(), input.size(), &voice, &error)) {
      std::fprintf(stderr, "%s: %s\n", name.c_str(), error.c_str());
      ++failures;
      continue;
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    double max_error = 0, sum_sq = 0;
    std::size_t worst = 0;
    for (std::size_t i = 0; i < voice.size(); ++i) {
      const double e = std::fabs(static_cast<double>(voice[i]) - expected[i]);
      sum_sq += e * e;
      if (e > max_error) {
        max_error = e;
        worst = i;
      }
    }
    const double sisdr = SiSdr(voice, expected);
    const double audio_seconds = static_cast<double>(input.size()) / 48000.0;
    const bool ok = max_error <= 1e-4 && sisdr >= 60.0;
    std::printf("%s %s: max_abs=%.3g (sample %zu) rms=%.3g si_sdr=%.1f dB "
                "time=%.2f s rtf=%.3f\n",
                ok ? "PASS" : "FAIL", name.c_str(), max_error, worst,
                std::sqrt(sum_sq / voice.size()), sisdr, seconds,
                seconds / audio_seconds);
    if (!out_dir.empty()) {
      std::ofstream out(out_dir / (name + ".f32"), std::ios::binary);
      out.write(reinterpret_cast<const char*>(voice.data()),
                static_cast<std::streamsize>(voice.size() * 4));
    }
    if (!ok)
      ++failures;
  }
  return failures == 0 ? 0 : 1;
}
