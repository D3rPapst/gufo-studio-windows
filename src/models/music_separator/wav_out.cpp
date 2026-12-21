// WAV writer (see wav_out.hpp).
// Written with AI assistance (Claude Code).
#include "src/models/music_separator/wav_out.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace gufo::models::music_separator {
namespace {

void Put32(std::string* s, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    s->push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

void Put16(std::string* s, std::uint16_t v) {
  s->push_back(static_cast<char>(v & 0xFF));
  s->push_back(static_cast<char>((v >> 8) & 0xFF));
}

}  // namespace

std::string EncodeWavPlanar(const float* planar, int channels,
                            std::size_t frames, int sample_rate,
                            bool float32) {
  const std::uint32_t bytes_per_sample = float32 ? 4 : 2;
  const std::uint64_t data =
      static_cast<std::uint64_t>(frames) * channels * bytes_per_sample;
  std::string out;
  out.reserve(static_cast<std::size_t>(data) + 44);
  out += "RIFF";
  Put32(&out, static_cast<std::uint32_t>(36 + data));
  out += "WAVEfmt ";
  Put32(&out, 16);
  Put16(&out, float32 ? 3 : 1);
  Put16(&out, static_cast<std::uint16_t>(channels));
  Put32(&out, static_cast<std::uint32_t>(sample_rate));
  Put32(&out, static_cast<std::uint32_t>(sample_rate) * channels * bytes_per_sample);
  Put16(&out, static_cast<std::uint16_t>(channels * bytes_per_sample));
  Put16(&out, static_cast<std::uint16_t>(bytes_per_sample * 8));
  out += "data";
  Put32(&out, static_cast<std::uint32_t>(data));
  const std::size_t start = out.size();
  out.resize(start + static_cast<std::size_t>(data));
  char* p = out.data() + start;
  for (std::size_t f = 0; f < frames; ++f)
    for (int c = 0; c < channels; ++c) {
      const float v = planar[static_cast<std::size_t>(c) * frames + f];
      if (float32) {
        std::memcpy(p, &v, 4);
        p += 4;
      } else {
        const float clamped = std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
        const auto s = static_cast<std::int16_t>(std::lrint(clamped * 32767.0f));
        p[0] = static_cast<char>(s & 0xFF);
        p[1] = static_cast<char>((s >> 8) & 0xFF);
        p += 2;
      }
    }
  return out;
}

}  // namespace gufo::models::music_separator
