// HIP side of YuE2's lossless 12-bit decode rows (packed_format.hpp; port
// of upstream gufo-org/gufo#1233): packing and verification at load, and
// the one-token GEMV and logits kernels that read them.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_YUE2_PACKED_HPP_
#define GUFO_MODELS_YUE2_PACKED_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "src/models/yue2/packed_format.hpp"

namespace gufo::models::yue2 {

/// A packed matrix on the device: PackedRowWords(columns) words and one
/// PackedRow per row, and the escape list the rows index.
struct PackedMatrix {
  std::uint32_t* units{nullptr};
  PackedRow* rows{nullptr};
  PackedEscape* escapes{nullptr};
};

/// First packing pass over `rows` BF16 rows of `columns` weights (a multiple
/// of 8): writes each row's exponent_base and escape_count to
/// `matrix.rows + first_row` and adds the escapes to `*escape_total`.
void LaunchPackedRowsScan(const std::uint16_t* weights, std::size_t rows,
                          std::size_t columns, const PackedMatrix& matrix,
                          std::size_t first_row, std::uint32_t* escape_total,
                          hipStream_t stream);

/// Second pass: writes the units and escapes of the scanned rows, taking
/// each row's escape range from `*escape_cursor`.
void LaunchPackedRowsWrite(const std::uint16_t* weights, std::size_t rows,
                           std::size_t columns, const PackedMatrix& matrix,
                           std::size_t first_row, std::uint32_t* escape_cursor,
                           hipStream_t stream);

/// Decodes the packed rows as the kernels do and adds the number of weights
/// that differ from the BF16 rows to `*mismatches` (the load check).
void LaunchPackedRowsVerify(const std::uint16_t* weights, std::size_t rows,
                            std::size_t columns, const PackedMatrix& matrix,
                            std::size_t first_row, std::uint32_t* mismatches,
                            hipStream_t stream);

/// One-token projection: out[r] = bf16(sum_c W[r][c] * input[c]) for `rows`
/// rows of `columns` (a multiple of 8) weights; FP32 sums, one rounding.
/// W is `packed` when not null, else the BF16 matrix `weights`. Both read
/// the same weights in the same order, so their outputs are identical bit
/// for bit (the packed one reads three quarters of the bytes). `input` and
/// `weights` must be 16-byte aligned.
void LaunchDecodeGemv(const PackedMatrix* packed, const std::uint16_t* weights,
                      std::size_t rows, std::size_t columns,
                      const std::uint16_t* input, std::uint16_t* output,
                      hipStream_t stream);

/// FP32 logits of packed rows [first_row, first_row + count) against the
/// FP32 vector `x` of `width` values, in the order of model.hip's
/// LogitsKernel (one wave per row), so the results equal it bit for bit.
void LaunchPackedLogits(const PackedMatrix& matrix, std::size_t first_row,
                        std::size_t count, const float* x, std::size_t width,
                        float* output, hipStream_t stream);

}  // namespace gufo::models::yue2

#endif  // GUFO_MODELS_YUE2_PACKED_HPP_
