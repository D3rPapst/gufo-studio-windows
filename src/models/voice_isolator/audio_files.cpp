// WAV and FLAC writers (see audio_files.hpp). FLAC after the format
// specification (RFC 9639): fixed block size, frame header with the block
// size in 16 bits and rate / depth from STREAMINFO, one subframe per frame.
// Written with AI assistance (Claude Code).
#include "src/models/voice_isolator/audio_files.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gufo::models::voice_isolator {
namespace {

void Put16(std::string* out, std::uint32_t v) {
  out->push_back(static_cast<char>(v & 0xFF));
  out->push_back(static_cast<char>((v >> 8) & 0xFF));
}

void Put32(std::string* out, std::uint32_t v) {
  Put16(out, v & 0xFFFF);
  Put16(out, v >> 16);
}

class BitWriter {
public:
  void Put(std::uint64_t value, int bits) {
    for (int i = bits - 1; i >= 0; --i) {
      current_ = static_cast<std::uint8_t>((current_ << 1) |
                                           ((value >> i) & 1U));
      if (++filled_ == 8) {
        bytes_.push_back(static_cast<char>(current_));
        current_ = 0;
        filled_ = 0;
      }
    }
  }
  void PutSigned(std::int64_t value, int bits) {
    Put(static_cast<std::uint64_t>(value) & ((1ULL << bits) - 1), bits);
  }
  void PutUnary(std::uint32_t zeros) {
    for (std::uint32_t i = 0; i < zeros; ++i)
      Put(0, 1);
    Put(1, 1);
  }
  void Align() {
    if (filled_ != 0)
      Put(0, 8 - filled_);
  }
  [[nodiscard]] std::string& bytes() { return bytes_; }

private:
  std::string bytes_;
  std::uint8_t current_{0};
  int filled_{0};
};

std::uint8_t Crc8(const std::string& data, std::size_t begin) {
  std::uint8_t crc = 0;
  for (std::size_t i = begin; i < data.size(); ++i) {
    crc ^= static_cast<std::uint8_t>(data[i]);
    for (int b = 0; b < 8; ++b)
      crc = static_cast<std::uint8_t>((crc & 0x80) ? (crc << 1) ^ 0x07
                                                   : crc << 1);
  }
  return crc;
}

std::uint16_t Crc16(const std::string& data, std::size_t begin) {
  std::uint16_t crc = 0;
  for (std::size_t i = begin; i < data.size(); ++i) {
    crc ^= static_cast<std::uint16_t>(static_cast<std::uint8_t>(data[i]) << 8);
    for (int b = 0; b < 8; ++b)
      crc = static_cast<std::uint16_t>((crc & 0x8000) ? (crc << 1) ^ 0x8005
                                                      : crc << 1);
  }
  return crc;
}

// The frame number in FLAC's UTF-8-like coding.
void PutFrameNumber(BitWriter* w, std::uint64_t n) {
  if (n < 0x80) {
    w->Put(n, 8);
    return;
  }
  // k bytes carry 5 k + 1 bits: k leading ones, a zero, then 6 bits per
  // continuation byte.
  int bytes = 2;
  while (bytes < 7 && n >= (1ULL << (5 * bytes + 1)))
    ++bytes;
  const std::uint64_t lead = (0xFFULL << (8 - bytes)) & 0xFF;
  w->Put(lead | (n >> (6 * (bytes - 1))), 8);
  for (int i = bytes - 2; i >= 0; --i)
    w->Put(0x80 | ((n >> (6 * i)) & 0x3F), 8);
}

std::uint32_t ZigZag(std::int64_t r) {
  return static_cast<std::uint32_t>(r >= 0 ? 2 * r : -2 * r - 1);
}

constexpr int kBits = 24;
constexpr int kBlock = 4096;

}  // namespace

std::string EncodeWav(std::span<const float> samples, int sample_rate,
                      WavSamples format) {
  const bool f32 = format == WavSamples::kFloat32;
  const std::uint32_t bytes_per_sample = f32 ? 4 : 2;
  const std::uint32_t data_bytes =
      static_cast<std::uint32_t>(samples.size()) * bytes_per_sample;
  std::string out;
  out.reserve(44 + data_bytes);
  out += "RIFF";
  Put32(&out, 36 + data_bytes);
  out += "WAVEfmt ";
  Put32(&out, 16);
  Put16(&out, f32 ? 3 : 1);
  Put16(&out, 1);
  Put32(&out, static_cast<std::uint32_t>(sample_rate));
  Put32(&out, static_cast<std::uint32_t>(sample_rate) * bytes_per_sample);
  Put16(&out, bytes_per_sample);
  Put16(&out, bytes_per_sample * 8);
  out += "data";
  Put32(&out, data_bytes);
  for (const float s : samples) {
    if (f32) {
      std::uint32_t bits = 0;
      static_assert(sizeof(float) == 4);
      __builtin_memcpy(&bits, &s, 4);
      Put32(&out, bits);
    } else {
      const float c = std::clamp(s, -1.0f, 1.0f);
      const auto v = static_cast<std::int16_t>(std::lrint(c * 32767.0f));
      Put16(&out, static_cast<std::uint16_t>(v));
    }
  }
  return out;
}

std::string EncodeFlac(std::span<const float> samples, int sample_rate) {
  const std::int64_t scale = (1 << (kBits - 1)) - 1;
  std::vector<std::int32_t> pcm(samples.size());
  for (std::size_t i = 0; i < samples.size(); ++i)
    pcm[i] = static_cast<std::int32_t>(
        std::lrint(std::clamp(samples[i], -1.0f, 1.0f) *
                   static_cast<float>(scale)));
  BitWriter w;
  w.Put(0x664C6143, 32);  // "fLaC"
  w.Put(1, 1);            // last metadata block
  w.Put(0, 7);            // STREAMINFO
  w.Put(34, 24);
  w.Put(kBlock, 16);
  w.Put(kBlock, 16);
  w.Put(0, 24);  // frame sizes unknown
  w.Put(0, 24);
  w.Put(static_cast<std::uint64_t>(sample_rate), 20);
  w.Put(0, 3);  // one channel
  w.Put(kBits - 1, 5);
  w.Put(pcm.size(), 36);
  for (int i = 0; i < 16; ++i)  // MD5 unknown
    w.Put(0, 8);
  std::uint64_t frame = 0;
  for (std::size_t start = 0; start < pcm.size(); start += kBlock, ++frame) {
    const int n = static_cast<int>(
        std::min<std::size_t>(kBlock, pcm.size() - start));
    const std::int32_t* x = pcm.data() + start;
    const std::size_t frame_begin = w.bytes().size();
    w.Put(0x3FFE, 14);  // sync
    w.Put(0, 1);
    w.Put(0, 1);  // fixed block size
    w.Put(7, 4);  // block size - 1 in 16 bits after the number
    w.Put(0, 4);  // rate from STREAMINFO
    w.Put(0, 4);  // mono
    w.Put(0, 3);  // depth from STREAMINFO
    w.Put(0, 1);
    PutFrameNumber(&w, frame);
    w.Put(static_cast<std::uint64_t>(n - 1), 16);
    w.Put(Crc8(w.bytes(), frame_begin), 8);
    // Fixed order 2 residuals and the cheapest Rice parameter.
    constexpr int kOrder = 2;
    std::vector<std::uint32_t> u;
    if (n > kOrder) {
      u.resize(static_cast<std::size_t>(n - kOrder));
      for (int i = kOrder; i < n; ++i)
        u[i - kOrder] = ZigZag(static_cast<std::int64_t>(x[i]) -
                               2 * static_cast<std::int64_t>(x[i - 1]) +
                               x[i - 2]);
    }
    std::uint64_t best_cost = ~0ULL;
    int best_k = 0;
    for (int k = 0; k <= 14 && !u.empty(); ++k) {
      std::uint64_t cost = 0;
      for (const std::uint32_t v : u)
        cost += (v >> k) + 1 + static_cast<std::uint64_t>(k);
      if (cost < best_cost) {
        best_cost = cost;
        best_k = k;
      }
    }
    const std::uint64_t fixed_bits =
        u.empty() ? ~0ULL : 8 + kOrder * kBits + 2 + 4 + 4 + best_cost;
    const std::uint64_t verbatim_bits =
        8 + static_cast<std::uint64_t>(n) * kBits;
    if (fixed_bits < verbatim_bits) {
      w.Put(0, 1);
      w.Put(0x08 | kOrder, 6);  // FIXED, order 2
      w.Put(0, 1);
      for (int i = 0; i < kOrder; ++i)
        w.PutSigned(x[i], kBits);
      w.Put(0, 2);  // Rice, 4-bit parameters
      w.Put(0, 4);  // partition order 0
      w.Put(static_cast<std::uint64_t>(best_k), 4);
      for (const std::uint32_t v : u) {
        w.PutUnary(v >> best_k);
        if (best_k > 0)
          w.Put(v & ((1U << best_k) - 1), best_k);
      }
    } else {
      w.Put(0, 1);
      w.Put(0x01, 6);  // VERBATIM
      w.Put(0, 1);
      for (int i = 0; i < n; ++i)
        w.PutSigned(x[i], kBits);
    }
    w.Align();
    w.Put(Crc16(w.bytes(), frame_begin), 16);
  }
  return std::move(w.bytes());
}

}  // namespace gufo::models::voice_isolator
