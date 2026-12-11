// YuE2's lossless 12-bit decode rows (packed_format.hpp, upstream
// gufo-org/gufo#1233) on the host: every BF16 weight packs and unpacks to
// its exact bits (zeros, signed zeros, subnormals, very small weights as
// escapes, infinities, NaN payloads, rows of only escapes), the escape lists
// hold just the weights below the row's 15-binade window, and the packed
// row takes three quarters of the BF16 bytes. CPU only; the GPU kernels use
// the same bit operations and verify every weight at load.
// Written with AI assistance (Claude Code).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/yue2/packed_format.hpp"

namespace y = gufo::models::yue2;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

std::uint32_t Exponent(std::uint16_t bf16) { return (bf16 >> 7U) & 0xFFU; }

// Packs and unpacks one row; returns the number of escapes.
std::size_t RoundTrip(const std::vector<std::uint16_t>& row,
                      const std::string& name) {
  std::vector<std::uint32_t> words(y::PackedRowWords(row.size()));
  std::vector<y::PackedEscape> escapes;
  escapes.push_back({999999U, 0xDEADBEEFU});  // another row's escape
  const y::PackedRow header = y::PackRowHost(row, words, &escapes);
  Expect(header.escape_begin == 1, name + ": escape range starts after "
                                          "earlier rows");
  Expect(escapes.size() == 1 + header.escape_count,
         name + ": escape count matches the list");
  std::uint32_t largest = 0;
  for (const std::uint16_t w : row)
    largest = std::max(largest, Exponent(w));
  const std::uint32_t base = largest > 15 ? largest - 15 : 0;
  std::size_t expected_escapes = 0;
  for (const std::uint16_t w : row)
    expected_escapes += Exponent(w) > base ? 0 : 1;
  Expect(header.escape_count == expected_escapes,
         name + ": exactly the weights at or below the base escape");
  std::size_t wrong = 0;
  for (std::size_t unit = 0; unit < row.size() / y::kPackedUnitWeights;
       ++unit) {
    std::uint32_t decoded[y::kPackedUnitWeights];
    y::UnpackUnitHost(words.data() + unit * y::kPackedUnitWords, header,
                      escapes, static_cast<std::uint32_t>(unit), decoded);
    for (std::size_t k = 0; k < y::kPackedUnitWeights; ++k)
      wrong += decoded[k] ==
                       std::uint32_t(row[unit * y::kPackedUnitWeights + k])
                           << 16U
                   ? 0
                   : 1;
  }
  Expect(wrong == 0, name + ": every weight decodes to its BF16 bits (" +
                         std::to_string(wrong) + " differ)");
  return header.escape_count;
}

}  // namespace

int main() {
  static_assert(y::PackedRowWords(2048) * 4 == 2048 * 2 * 3 / 4,
                "a packed row takes three quarters of the BF16 bytes");
  std::mt19937 rng(1233);
  // Weight-like rows: normal values around 2^-6 with a long small tail.
  for (int trial = 0; trial < 64; ++trial) {
    std::vector<std::uint16_t> row(2048);
    std::normal_distribution<float> normal(0.0F, 0.02F);
    for (auto& w : row) {
      float value = normal(rng);
      if (rng() % 1000 == 0)
        value *= 1e-6F;  // far below the row's window
      std::uint32_t bits;
      std::memcpy(&bits, &value, 4);
      w = static_cast<std::uint16_t>(bits >> 16U);
    }
    RoundTrip(row, "normal row " + std::to_string(trial));
  }
  // Every BF16 bit pattern, 8 per unit, in rows of 2048.
  for (std::uint32_t first = 0; first < 65536; first += 2048) {
    std::vector<std::uint16_t> row(2048);
    for (std::uint32_t i = 0; i < 2048; ++i)
      row[i] = static_cast<std::uint16_t>(first + i);
    RoundTrip(row, "bit patterns from " + std::to_string(first));
  }
  // Special rows.
  RoundTrip(std::vector<std::uint16_t>(64, 0x0000), "zeros");
  RoundTrip(std::vector<std::uint16_t>(64, 0x8000), "negative zeros");
  {
    std::vector<std::uint16_t> row(64, 0x0001);  // subnormals only
    row[5] = 0x8003;
    Expect(RoundTrip(row, "subnormals") == 64, "subnormals all escape");
  }
  {
    std::vector<std::uint16_t> row(64, 0x3F80);  // 1.0
    row[1] = 0x7F80;                             // +inf
    row[2] = 0xFFC1;                             // NaN with payload
    row[3] = 0x0000;
    row[4] = 0x3080;  // 2^-30: more than 14 binades below inf -> escape
    row[63] = 0xBF80;
    RoundTrip(row, "infinity and NaN");
  }
  {
    // The window: largest exponent e, e - 14 packs, e - 15 escapes.
    std::vector<std::uint16_t> row(16, 0x4000);  // 2.0, exponent 128
    row[1] = static_cast<std::uint16_t>((128U - 14U) << 7U);
    row[2] = static_cast<std::uint16_t>((128U - 15U) << 7U);
    Expect(RoundTrip(row, "window edges") == 1,
           "only the weight 15 binades down escapes");
  }
  if (failures == 0)
    std::cout << "YuE2 packed decode rows: all checks passed\n";
  return failures == 0 ? 0 : 1;
}
