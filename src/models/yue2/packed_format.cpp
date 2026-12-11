// Host reference of the 12-bit decode rows; see packed_format.hpp. The bit
// operations mirror PackedRowsScan/Write and UnpackUnit in packed.hip.
// Written with AI assistance (Claude Code).
#include "src/models/yue2/packed_format.hpp"

#include <algorithm>

namespace gufo::models::yue2 {
namespace {

std::uint32_t Exponent(std::uint32_t bf16) { return (bf16 >> 7U) & 0xFFU; }

}  // namespace

void UnpackUnitHost(const std::uint32_t* words, const PackedRow& row,
                    std::span<const PackedEscape> escapes, std::uint32_t unit,
                    std::uint32_t* weights) {
  const std::uint32_t a = words[0], b = words[1], c = words[2];
  // Each field moved to bits [20, 32): sign, exponent code, mantissa.
  const std::uint32_t fields[kPackedUnitWeights] = {
      a << 20U, a << 8U, (a >> 4U) | (b << 28U), b << 16U,
      b << 4U,  (b >> 8U) | (c << 24U), c << 12U, c};
  for (std::size_t k = 0; k < kPackedUnitWeights; ++k) {
    weights[k] = (fields[k] & 0x80000000U) |
                 (((fields[k] >> 4U) & 0x07FF0000U) + row.exponent_base);
    if ((fields[k] & 0x78000000U) != 0)
      continue;
    const std::uint32_t column =
        unit * static_cast<std::uint32_t>(kPackedUnitWeights) +
        static_cast<std::uint32_t>(k);
    std::uint32_t bits = 0;
    for (std::uint32_t e = 0; e < row.escape_count; ++e) {
      const PackedEscape& escape = escapes[row.escape_begin + e];
      if (escape.column == column)
        bits = escape.bits;
    }
    weights[k] = bits;
  }
}

PackedRow PackRowHost(std::span<const std::uint16_t> weights,
                      std::span<std::uint32_t> words,
                      std::vector<PackedEscape>* escapes) {
  std::uint32_t largest = 0;
  for (const std::uint16_t w : weights)
    largest = std::max(largest, Exponent(w));
  const std::uint32_t base = largest > 15U ? largest - 15U : 0U;
  PackedRow row{base << 23U, static_cast<std::uint32_t>(escapes->size()), 0U,
                0U};
  const std::size_t units = weights.size() / kPackedUnitWeights;
  for (std::size_t unit = 0; unit < units; ++unit) {
    std::uint32_t fields[kPackedUnitWeights];
    for (std::size_t k = 0; k < kPackedUnitWeights; ++k) {
      const std::size_t column = unit * kPackedUnitWeights + k;
      const std::uint32_t weight = weights[column];
      const std::uint32_t exponent = Exponent(weight);
      fields[k] = 0;
      if (exponent > base) {
        fields[k] = ((weight >> 4U) & 0x800U) | ((exponent - base) << 7U) |
                    (weight & 0x7FU);
      } else {
        escapes->push_back({static_cast<std::uint32_t>(column), weight << 16U});
        ++row.escape_count;
      }
    }
    std::uint32_t* out = words.data() + unit * kPackedUnitWords;
    out[0] = fields[0] | (fields[1] << 12U) | (fields[2] << 24U);
    out[1] = (fields[2] >> 8U) | (fields[3] << 4U) | (fields[4] << 16U) |
             (fields[5] << 28U);
    out[2] = (fields[5] >> 4U) | (fields[6] << 8U) | (fields[7] << 20U);
  }
  return row;
}

}  // namespace gufo::models::yue2
