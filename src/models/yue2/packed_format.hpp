// Lossless 12-bit rows of BF16 weights for YuE2's one-token decode (port of
// upstream gufo-org/gufo#1233, "decode YuE2 from lossless 12-bit weight
// rows"). Decode reads every AR weight once per token and is bound by
// memory bandwidth, so the decode copy keeps each BF16 value in 12 bits:
// a row stores its largest exponent; a weight is its sign, a 4-bit exponent
// code relative to the row and its 7 mantissa bits. Weights 15 or more
// binades below the row's largest (zeros, subnormals and the very small
// ones, about 0.04 % of YuE2's) take code 0 and their bits from the row's
// escape list. Every weight decodes to its exact BF16 value.
//
// This header is the format, shared by the HIP kernels (packed.hip) and the
// host reference the CPU test checks; no HIP types.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_YUE2_PACKED_FORMAT_HPP_
#define GUFO_MODELS_YUE2_PACKED_FORMAT_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::yue2 {

/// Weights per packed unit: eight 12-bit fields in three 32-bit words, field
/// `k` at bits [12 k, 12 k + 12) of the little-endian 96-bit unit. A field is
/// `sign << 11 | code << 7 | mantissa`; code 0 marks an escape.
inline constexpr std::size_t kPackedUnitWeights = 8;
inline constexpr std::size_t kPackedUnitWords = 3;

struct PackedRow {
  /// `(largest exponent - 15) << 23` (0 when the largest is below 16): added
  /// to `code << 23` it gives a weight's FP32 exponent field.
  std::uint32_t exponent_base{0};
  /// The row's escapes in the escape list.
  std::uint32_t escape_begin{0};
  std::uint32_t escape_count{0};
  std::uint32_t reserved{0};
};

struct PackedEscape {
  std::uint32_t column{0};
  /// The weight as FP32 bits (`bf16 << 16`).
  std::uint32_t bits{0};
};

/// Words of one packed row of `columns` weights (a multiple of 8).
[[nodiscard]] constexpr std::size_t PackedRowWords(std::size_t columns) {
  return columns / kPackedUnitWeights * kPackedUnitWords;
}

/// The eight weights of unit `unit` (words `w0..w2`) of a row as FP32 bits,
/// escapes resolved from `escapes` (the row's own range). The same bit
/// operations as the GPU decoder.
void UnpackUnitHost(const std::uint32_t* words, const PackedRow& row,
                    std::span<const PackedEscape> escapes, std::uint32_t unit,
                    std::uint32_t* weights);

/// Host reference of one row: packs `columns` BF16 weights into `words`
/// (PackedRowWords(columns)) and returns the row header; its escapes are
/// appended to `escapes` (escape_begin = their first index).
PackedRow PackRowHost(std::span<const std::uint16_t> weights,
                      std::span<std::uint32_t> words,
                      std::vector<PackedEscape>* escapes);

}  // namespace gufo::models::yue2

#endif  // GUFO_MODELS_YUE2_PACKED_FORMAT_HPP_
