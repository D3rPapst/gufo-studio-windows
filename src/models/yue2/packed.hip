// Kernels of YuE2's lossless 12-bit decode rows; see packed.hpp. Packing,
// verification and the GEMV follow upstream gufo-org/gufo#1233
// (src/models/yue2/hip/kernels.hip, 89a26ffe), adapted to this port: the
// GEMV writes BF16 projections like the hipBLASLt path it replaces for one
// token, and the logits keep model.hip's LogitsKernel order.
// Written with AI assistance (Claude Code).
#include <hip/hip_runtime.h>

#include <stdexcept>

#include "src/models/yue2/packed.hpp"

namespace gufo::models::yue2 {
namespace {

constexpr unsigned kThreads = 256;

struct PackedUnit {
  std::uint32_t words[kPackedUnitWords];
};

__device__ __forceinline__ std::uint32_t Bfloat16Exponent(std::uint32_t bits) {
  return (bits >> 7U) & 0xFFU;
}

__device__ __forceinline__ float LowBfloat16(std::uint32_t word) {
  return __uint_as_float(word << 16U);
}

__device__ __forceinline__ float HighBfloat16(std::uint32_t word) {
  return __uint_as_float(word & 0xFFFF0000U);
}

// Round to nearest even, NaN kept quiet.
__device__ __forceinline__ std::uint16_t RoundBfloat16(float value) {
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<std::uint16_t>((bits | 0x00400000U) >> 16U);
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >>
                                    16U);
}

// One workgroup per row, thread t owning units t, t + 256, ... A weight
// escapes when its exponent is not above the row's base, which covers zeros
// and subnormals.
__launch_bounds__(256) __global__
    void PackedRowsScanKernel(const std::uint16_t* __restrict__ weights,
                              std::uint32_t units_per_row,
                              PackedRow* __restrict__ rows,
                              std::uint32_t* __restrict__ escape_total) {
  __shared__ std::uint32_t reduced[kThreads];
  const std::uint16_t* row = weights + static_cast<std::size_t>(blockIdx.x) *
                                           units_per_row * kPackedUnitWeights;
  std::uint32_t largest = 0;
  for (std::uint32_t unit = threadIdx.x; unit < units_per_row;
       unit += kThreads) {
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k)
      largest =
          max(largest, Bfloat16Exponent(row[unit * kPackedUnitWeights + k]));
  }
  reduced[threadIdx.x] = largest;
  __syncthreads();
  for (unsigned t = 0; t < kThreads; ++t)
    largest = max(largest, reduced[t]);
  __syncthreads();
  const std::uint32_t base = largest > 15U ? largest - 15U : 0U;
  std::uint32_t count = 0;
  for (std::uint32_t unit = threadIdx.x; unit < units_per_row;
       unit += kThreads) {
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k)
      count +=
          Bfloat16Exponent(row[unit * kPackedUnitWeights + k]) > base ? 0U : 1U;
  }
  reduced[threadIdx.x] = count;
  __syncthreads();
  if (threadIdx.x != 0)
    return;
  count = 0;
  for (unsigned t = 0; t < kThreads; ++t)
    count += reduced[t];
  rows[blockIdx.x] = PackedRow{base << 23U, 0U, count, 0U};
  if (count != 0)
    atomicAdd(escape_total, count);
}

__launch_bounds__(256) __global__
    void PackedRowsWriteKernel(const std::uint16_t* __restrict__ weights,
                               std::uint32_t units_per_row,
                               PackedUnit* __restrict__ units,
                               PackedRow* __restrict__ rows,
                               PackedEscape* __restrict__ escapes,
                               std::uint32_t* __restrict__ escape_cursor) {
  __shared__ std::uint32_t counts[kThreads];
  __shared__ std::uint32_t begin;
  const std::uint16_t* row = weights + static_cast<std::size_t>(blockIdx.x) *
                                           units_per_row * kPackedUnitWeights;
  const PackedRow info = rows[blockIdx.x];
  const std::uint32_t base = info.exponent_base >> 23U;
  std::uint32_t slot = 0;
  if (info.escape_count != 0) {
    // Thread t's escapes follow those of the threads before it.
    std::uint32_t count = 0;
    for (std::uint32_t unit = threadIdx.x; unit < units_per_row;
         unit += kThreads) {
#pragma unroll
      for (unsigned k = 0; k < kPackedUnitWeights; ++k)
        count += Bfloat16Exponent(row[unit * kPackedUnitWeights + k]) > base
                     ? 0U
                     : 1U;
    }
    counts[threadIdx.x] = count;
    if (threadIdx.x == 0) {
      begin = atomicAdd(escape_cursor, info.escape_count);
      rows[blockIdx.x].escape_begin = begin;
    }
    __syncthreads();
    slot = begin;
    for (unsigned t = 0; t < threadIdx.x; ++t)
      slot += counts[t];
  }
  for (std::uint32_t unit = threadIdx.x; unit < units_per_row;
       unit += kThreads) {
    std::uint32_t fields[kPackedUnitWeights];
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k) {
      const std::uint32_t column = unit * kPackedUnitWeights + k;
      const std::uint32_t weight = row[column];
      const std::uint32_t exponent = Bfloat16Exponent(weight);
      fields[k] = 0;
      if (exponent > base)
        fields[k] = ((weight >> 4U) & 0x800U) | ((exponent - base) << 7U) |
                    (weight & 0x7FU);
      else
        escapes[slot++] = PackedEscape{column, weight << 16U};
    }
    PackedUnit packed;
    packed.words[0] = fields[0] | (fields[1] << 12U) | (fields[2] << 24U);
    packed.words[1] = (fields[2] >> 8U) | (fields[3] << 4U) |
                      (fields[4] << 16U) | (fields[5] << 28U);
    packed.words[2] =
        (fields[5] >> 4U) | (fields[6] << 8U) | (fields[7] << 20U);
    units[static_cast<std::size_t>(blockIdx.x) * units_per_row + unit] = packed;
  }
}

/// The eight weights of unit `index` of a row as FP32 (packed_format.cpp's
/// UnpackUnitHost on the device).
__device__ __forceinline__ void UnpackUnit(
    PackedUnit unit, PackedRow info, const PackedEscape* __restrict__ escapes,
    std::uint32_t index, float* weights) {
  const std::uint32_t a = unit.words[0], b = unit.words[1], c = unit.words[2];
  const std::uint32_t fields[kPackedUnitWeights] = {
      a << 20U, a << 8U, (a >> 4U) | (b << 28U),
      b << 16U, b << 4U, (b >> 8U) | (c << 24U),
      c << 12U, c};
#pragma unroll
  for (unsigned k = 0; k < kPackedUnitWeights; ++k)
    weights[k] = __uint_as_float(
        (fields[k] & 0x80000000U) |
        (((fields[k] >> 4U) & 0x07FF0000U) + info.exponent_base));
  if (info.escape_count == 0)
    return;
#pragma unroll
  for (unsigned k = 0; k < kPackedUnitWeights; ++k) {
    if ((fields[k] & 0x78000000U) != 0)
      continue;
    const std::uint32_t column = index * kPackedUnitWeights + k;
    std::uint32_t bits = 0;
    for (std::uint32_t e = 0; e < info.escape_count; ++e) {
      const PackedEscape escape = escapes[info.escape_begin + e];
      if (escape.column == column)
        bits = escape.bits;
    }
    weights[k] = __uint_as_float(bits);
  }
}

__launch_bounds__(256) __global__
    void PackedRowsVerifyKernel(const std::uint16_t* __restrict__ weights,
                                std::uint32_t units_per_row,
                                const PackedUnit* __restrict__ units,
                                const PackedRow* __restrict__ rows,
                                const PackedEscape* __restrict__ escapes,
                                std::uint32_t* __restrict__ mismatches) {
  const std::uint16_t* row = weights + static_cast<std::size_t>(blockIdx.x) *
                                           units_per_row * kPackedUnitWeights;
  const PackedRow info = rows[blockIdx.x];
  std::uint32_t wrong = 0;
  for (std::uint32_t unit = threadIdx.x; unit < units_per_row;
       unit += kThreads) {
    float decoded[kPackedUnitWeights];
    UnpackUnit(
        units[static_cast<std::size_t>(blockIdx.x) * units_per_row + unit],
        info, escapes, unit, decoded);
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k)
      wrong +=
          __float_as_uint(decoded[k]) ==
                  static_cast<std::uint32_t>(row[unit * kPackedUnitWeights + k])
                      << 16U
              ? 0U
              : 1U;
  }
  if (wrong != 0)
    atomicAdd(mismatches, wrong);
}

struct GemvArgs {
  const PackedUnit* units;
  const PackedRow* rows;
  const PackedEscape* escapes;
  const uint4* weights;  // BF16 rows, 8 weights per uint4
};

// Eight waves stream a row with their own coalesced loads (thread t owns
// units t, t + 256, ...), shuffle-reduce per wave and one thread adds the
// eight wave sums in order. A workgroup takes kRows rows in turn: 4 KiB rows
// are too short for one workgroup each to keep the stream at the memory
// rate (upstream measured 3 rows best for 2048 columns, 1 for 6144). The
// packed and the BF16 variant differ only in how a unit's eight weights are
// read, so their sums are identical.
template<unsigned kRows, bool kPacked>
__launch_bounds__(256) __global__
    void DecodeGemvKernel(GemvArgs args, const uint4* __restrict__ input,
                          std::uint32_t units_per_row, std::uint32_t rows,
                          std::uint16_t* __restrict__ output) {
#pragma clang fp contract(off)
  __shared__ float wave_sums[kRows][8];
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
#pragma unroll
  for (unsigned r = 0; r < kRows; ++r) {
    const std::uint32_t row = blockIdx.x * kRows + r;
    if (row >= rows)
      break;
    float sum = 0.0F;
    for (std::uint32_t index = wave * 32 + lane; index < units_per_row;
         index += 256) {
      const uint4 x = input[index];
      float weights[kPackedUnitWeights];
      if constexpr (kPacked) {
        UnpackUnit(
            args.units[static_cast<std::size_t>(row) * units_per_row + index],
            args.rows[row], args.escapes, index, weights);
      } else {
        const uint4 w =
            args.weights[static_cast<std::size_t>(row) * units_per_row + index];
        weights[0] = LowBfloat16(w.x);
        weights[1] = HighBfloat16(w.x);
        weights[2] = LowBfloat16(w.y);
        weights[3] = HighBfloat16(w.y);
        weights[4] = LowBfloat16(w.z);
        weights[5] = HighBfloat16(w.z);
        weights[6] = LowBfloat16(w.w);
        weights[7] = HighBfloat16(w.w);
      }
      sum +=
          (weights[0] * LowBfloat16(x.x)) + (weights[1] * HighBfloat16(x.x)) +
          (weights[2] * LowBfloat16(x.y)) + (weights[3] * HighBfloat16(x.y)) +
          (weights[4] * LowBfloat16(x.z)) + (weights[5] * HighBfloat16(x.z)) +
          (weights[6] * LowBfloat16(x.w)) + (weights[7] * HighBfloat16(x.w));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      sum += __shfl_down(sum, offset, 32);
    if (lane == 0)
      wave_sums[r][wave] = sum;
  }
  __syncthreads();
  const std::uint32_t row = blockIdx.x * kRows + threadIdx.x;
  if (threadIdx.x >= kRows || row >= rows)
    return;
  float total = 0.0F;
#pragma unroll
  for (unsigned index = 0; index < 8; ++index)
    total += wave_sums[threadIdx.x][index];
  output[row] = RoundBfloat16(total);
}

__device__ __forceinline__ float WaveSum(float value) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    value += __shfl_down(value, offset);
  return value;
}

// model.hip's LogitsKernel over packed rows: one wave per row, lane l owning
// columns 8 l + 256 j (unit l + 32 j), weights added one by one in column
// order, then the wave sum. Same products in the same order.
__global__ void PackedLogitsKernel(const PackedUnit* __restrict__ units,
                                   const PackedRow* __restrict__ rows,
                                   const PackedEscape* __restrict__ escapes,
                                   const float* x, int width, int count,
                                   float* out) {
#pragma clang fp contract(off)
  extern __shared__ float xs[];
  for (int c = threadIdx.x; c < width; c += blockDim.x)
    xs[c] = x[c];
  __syncthreads();
  const int waves = blockDim.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  const int row = blockIdx.x * waves + threadIdx.x / warpSize;
  if (row >= count)
    return;
  const auto units_per_row = static_cast<std::uint32_t>(width / 8);
  const PackedUnit* packed = units + static_cast<std::size_t>(row) *
                                         units_per_row;
  const PackedRow info = rows[row];
  float sum = 0;
  for (std::uint32_t unit = lane; unit < units_per_row; unit += warpSize) {
    float weights[kPackedUnitWeights];
    UnpackUnit(packed[unit], info, escapes, unit, weights);
    const int c = static_cast<int>(unit) * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      sum += weights[k] * xs[c + k];
  }
  sum = WaveSum(sum);
  if (lane == 0)
    out[row] = sum;
}

std::uint32_t PackedUnitsPerRow(std::size_t rows, std::size_t columns) {
  if (rows == 0 || columns == 0 || columns % kPackedUnitWeights != 0)
    throw std::invalid_argument("unsupported YuE2 packed rows");
  return static_cast<std::uint32_t>(columns / kPackedUnitWeights);
}

}  // namespace

void LaunchPackedRowsScan(const std::uint16_t* weights, std::size_t rows,
                          std::size_t columns, const PackedMatrix& matrix,
                          std::size_t first_row, std::uint32_t* escape_total,
                          hipStream_t stream) {
  const std::uint32_t units_per_row = PackedUnitsPerRow(rows, columns);
  PackedRowsScanKernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      weights, units_per_row, matrix.rows + first_row, escape_total);
}

void LaunchPackedRowsWrite(const std::uint16_t* weights, std::size_t rows,
                           std::size_t columns, const PackedMatrix& matrix,
                           std::size_t first_row, std::uint32_t* escape_cursor,
                           hipStream_t stream) {
  const std::uint32_t units_per_row = PackedUnitsPerRow(rows, columns);
  PackedRowsWriteKernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      weights, units_per_row,
      reinterpret_cast<PackedUnit*>(matrix.units) + first_row * units_per_row,
      matrix.rows + first_row, matrix.escapes, escape_cursor);
}

void LaunchPackedRowsVerify(const std::uint16_t* weights, std::size_t rows,
                            std::size_t columns, const PackedMatrix& matrix,
                            std::size_t first_row, std::uint32_t* mismatches,
                            hipStream_t stream) {
  const std::uint32_t units_per_row = PackedUnitsPerRow(rows, columns);
  PackedRowsVerifyKernel<<<static_cast<unsigned>(rows), kThreads, 0,
                           stream>>>(
      weights, units_per_row,
      reinterpret_cast<const PackedUnit*>(matrix.units) +
          first_row * units_per_row,
      matrix.rows + first_row, matrix.escapes, mismatches);
}

void LaunchDecodeGemv(const PackedMatrix* packed, const std::uint16_t* weights,
                      std::size_t rows, std::size_t columns,
                      const std::uint16_t* input, std::uint16_t* output,
                      hipStream_t stream) {
  const std::uint32_t units_per_row = PackedUnitsPerRow(rows, columns);
  if (reinterpret_cast<std::uintptr_t>(input) % sizeof(uint4) != 0 ||
      (packed == nullptr &&
       (weights == nullptr ||
        reinterpret_cast<std::uintptr_t>(weights) % sizeof(uint4) != 0)))
    throw std::invalid_argument("unaligned YuE2 decode GEMV operands");
  GemvArgs args{};
  if (packed != nullptr) {
    args.units = reinterpret_cast<const PackedUnit*>(packed->units);
    args.rows = packed->rows;
    args.escapes = packed->escapes;
  } else {
    args.weights = reinterpret_cast<const uint4*>(weights);
  }
  const auto* x = reinterpret_cast<const uint4*>(input);
  const auto count = static_cast<std::uint32_t>(rows);
  if (columns <= 2048) {
    const unsigned blocks = (count + 2U) / 3U;
    if (packed != nullptr)
      DecodeGemvKernel<3, true><<<blocks, kThreads, 0, stream>>>(
          args, x, units_per_row, count, output);
    else
      DecodeGemvKernel<3, false><<<blocks, kThreads, 0, stream>>>(
          args, x, units_per_row, count, output);
  } else if (packed != nullptr) {
    DecodeGemvKernel<1, true><<<count, kThreads, 0, stream>>>(
        args, x, units_per_row, count, output);
  } else {
    DecodeGemvKernel<1, false><<<count, kThreads, 0, stream>>>(
        args, x, units_per_row, count, output);
  }
}

void LaunchPackedLogits(const PackedMatrix& matrix, std::size_t first_row,
                        std::size_t count, const float* x, std::size_t width,
                        float* output, hipStream_t stream) {
  const std::uint32_t units_per_row = PackedUnitsPerRow(count, width);
  const unsigned waves = kThreads / 32;
  PackedLogitsKernel<<<static_cast<unsigned>((count + waves - 1) / waves),
                       kThreads, width * sizeof(float), stream>>>(
      reinterpret_cast<const PackedUnit*>(matrix.units) +
          first_row * units_per_row,
      matrix.rows + first_row, matrix.escapes, x, static_cast<int>(width),
      static_cast<int>(count), output);
}

}  // namespace gufo::models::yue2
