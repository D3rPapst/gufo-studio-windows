// Block-sparse self-attention for the MiniMax H3 DiT (stage A, experimental,
// off by default). Routing (mean-Q . mean-K Top-K over 64-key video blocks)
// and the Reweight summaries (anchor-softmax-weighted K/V with a log-mass
// bias) are ports of Spark-H3, Apache-2.0 (see sparse_plan.hpp and
// THIRD_PARTY_NOTICES.md). The attention kernel is a copy of WmmaAttention
// (attention.hip, which adapts Composable Kernel's short-path softmax
// ordering, MIT): the same 32-key tile arithmetic, run over the dense
// context tiles, the selected video blocks and the summary keys.
//
// Written with AI assistance (Claude Code).

#include <cstddef>
#include <type_traits>

#include "src/models/minimax_h3/sparse_attention.hip.hpp"

namespace gufo::minimax_h3::dit_ops {
using SparseBufferResource = __attribute__((ext_vector_type(4))) unsigned;
__device__ SparseBufferResource
SparseLoadBuffer(SparseBufferResource, unsigned, unsigned,
                 unsigned) __asm("llvm.amdgcn.raw.buffer.load.v4i32");

namespace {

using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ SparseBufferResource
MakeBuffer(const std::uint16_t* pointer, unsigned bytes) {
  const auto address = reinterpret_cast<std::uintptr_t>(pointer);
  return {unsigned(address), unsigned(address >> 32), bytes, 0x31004000U};
}
__device__ __forceinline__ uint4 LoadBufferVector(SparseBufferResource resource,
                                                  unsigned offset) {
  union {
    SparseBufferResource vector;
    uint4 packed;
  } result;
  result.vector = SparseLoadBuffer(resource, offset, 0, 0);
  return result.packed;
}

__device__ __forceinline__ Fragment LoadFragment(const std::uint16_t* source) {
  union {
    Fragment fragment;
    uint4 words[2];
  } value;
  value.words[0] = *reinterpret_cast<const uint4*>(source);
  value.words[1] = *reinterpret_cast<const uint4*>(source + 8);
  return value.fragment;
}

__device__ __forceinline__ std::uint16_t Bf16(float value) {
  const unsigned bits = __float_as_uint(value);
  const unsigned nan = 0U - unsigned((bits & 0x7fffffffU) > 0x7f800000U);
  const unsigned rounded = bits + 0x7fffU + ((bits >> 16U) & 1U);
  return ((rounded & ~nan) | ((bits | 0x00400000U) & nan)) >> 16U;
}

__device__ __forceinline__ float Bf16ToFloat(std::uint16_t value) {
  return __uint_as_float(unsigned(value) << 16U);
}

// A workgroup-uniform word in a scalar register (loop control).
__device__ __forceinline__ std::uint32_t Uniform(std::uint32_t value) {
  return static_cast<std::uint32_t>(
      __builtin_amdgcn_readfirstlane(static_cast<int>(value)));
}

__device__ __forceinline__ std::uint32_t Source(const std::uint32_t* order,
                                                std::uint32_t position) {
  return order != nullptr ? order[position] : position;
}

// PackValues (attention.hip) with a row gather: column p of the packed
// values takes source row order[p].
__global__ void PackValuesOrdered(const std::uint16_t* input,
                                  std::uint16_t* output,
                                  const std::uint32_t* order, unsigned rows) {
  __shared__ __align__(16) std::uint16_t tile[32][136];
  const unsigned tid = threadIdx.x;
  const unsigned padded_rows = (rows + 31U) & ~31U;
  input += std::size_t(blockIdx.y) * rows * 128;
  output += std::size_t(blockIdx.y) * padded_rows * 128;
#pragma unroll
  for (unsigned z = 0; z < 2; ++z) {
    const unsigned r = tid / 16 + z * 16, d = (tid % 16) * 8;
    uint4 x{};
    const unsigned position = blockIdx.x * 32 + r;
    if (position < rows)
      x = *reinterpret_cast<const uint4*>(
          input + std::size_t(Source(order, position)) * 128 + d);
    *reinterpret_cast<uint4*>(tile[r] + d) = x;
  }
  __syncthreads();
#pragma unroll
  for (unsigned z = 0; z < 2; ++z) {
    const unsigned d = tid / 4 + z * 64, r = (tid % 4) * 8;
    union {
      uint4 packed;
      std::uint16_t half[8];
    } value;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      value.half[i] = tile[r + i][d];
    *reinterpret_cast<uint4*>(output + std::size_t(d) * padded_rows +
                              blockIdx.x * 32 + r) = value.packed;
  }
}

// Mean query of each sparse 128-row tile: [heads][tiles][128] FP32.
__global__ __launch_bounds__(128) void SparseQueryTileMeans(
    const std::uint16_t* query, const std::uint32_t* order, float* means,
    std::uint32_t rows, std::uint32_t first_tile, std::uint32_t tiles) {
  const unsigned d = threadIdx.x, tile = blockIdx.x, head = blockIdx.y;
  const std::uint16_t* q = query + std::size_t(head) * rows * 128;
  const std::uint32_t begin = (first_tile + tile) * 128U;
  float sum = 0.0F;
  for (std::uint32_t r = 0; r < 128U; ++r)
    sum += Bf16ToFloat(q[std::size_t(Source(order, begin + r)) * 128 + d]);
  means[(std::size_t(head) * tiles + tile) * 128 + d] = sum * (1.0F / 128.0F);
}

// Mean key of each 64-key video block: [heads][blocks][128] FP32.
__global__ __launch_bounds__(128) void SparseKeyBlockMeans(
    const std::uint16_t* key, const std::uint32_t* order, float* means,
    std::uint32_t rows, std::uint32_t key_begin, std::uint32_t blocks) {
  const unsigned d = threadIdx.x, block = blockIdx.x, head = blockIdx.y;
  const std::uint16_t* k = key + std::size_t(head) * rows * 128;
  const std::uint32_t begin = key_begin + block * 64U;
  float sum = 0.0F;
  for (std::uint32_t r = 0; r < 64U; ++r)
    sum += Bf16ToFloat(k[std::size_t(Source(order, begin + r)) * 128 + d]);
  means[(std::size_t(head) * blocks + block) * 128 + d] = sum * (1.0F / 64.0F);
}

// Partial sums of all video queries (source order), 32 chunks per head.
__global__ __launch_bounds__(128) void SparseAnchorPartial(
    const std::uint16_t* query, float* partial, std::uint32_t rows,
    std::uint32_t video_begin) {
  const unsigned d = threadIdx.x, chunk = blockIdx.x, head = blockIdx.y;
  const std::uint16_t* q = query + std::size_t(head) * rows * 128;
  const std::uint64_t count = rows - video_begin;
  const std::uint32_t begin =
      video_begin + std::uint32_t(count * chunk / kSparseAnchorChunks);
  const std::uint32_t end =
      video_begin + std::uint32_t(count * (chunk + 1U) / kSparseAnchorChunks);
  float sum = 0.0F;
  for (std::uint32_t row = begin; row < end; ++row)
    sum += Bf16ToFloat(q[std::size_t(row) * 128 + d]);
  partial[(std::size_t(head) * kSparseAnchorChunks + chunk) * 128 + d] = sum;
}

// Top-K routing of one (query tile, head): score = mean Q . mean K per
// video block; the topk largest are selected, NaN counts as -inf and ties
// go to the lower block index. Writes the mask words [heads][tiles][words].
__global__ __launch_bounds__(256) void SparseRoute(
    const float* query_means, const float* key_means, std::uint32_t* mask,
    std::uint32_t tiles, std::uint32_t blocks, std::uint32_t words,
    std::uint32_t topk) {
  __shared__ float query_mean[128];
  __shared__ float scores[kSparseMaxBlocks];
  __shared__ unsigned selected[kSparseMaxBlocks / 32];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned tile = blockIdx.x, head = blockIdx.y;
  if (tid < 128)
    query_mean[tid] = query_means[(std::size_t(head) * tiles + tile) * 128 + tid];
  for (unsigned w = tid; w < words; w += 256)
    selected[w] = 0U;
  __syncthreads();
  if (topk >= blocks) {
    for (unsigned b = tid; b < blocks; b += 256)
      atomicOr(&selected[b / 32], 1U << (b % 32));
  } else {
    const float* means = key_means + std::size_t(head) * blocks * 128;
    for (unsigned b = wave; b < blocks; b += 8) {
      const float4 k = *reinterpret_cast<const float4*>(
          means + std::size_t(b) * 128 + lane * 4);
      float s = query_mean[lane * 4] * k.x;
      s = fmaf(query_mean[lane * 4 + 1], k.y, s);
      s = fmaf(query_mean[lane * 4 + 2], k.z, s);
      s = fmaf(query_mean[lane * 4 + 3], k.w, s);
#pragma unroll
      for (unsigned offset = 16; offset != 0; offset /= 2)
        s += __shfl_xor(s, offset);
      if (lane == 0)
        scores[b] = s == s ? s : -INFINITY;
    }
    __syncthreads();
    for (unsigned b = tid; b < blocks; b += 256) {
      const float s = scores[b];
      unsigned rank = 0;
      for (unsigned j = 0; j < blocks; ++j) {
        const float t = scores[j];
        rank += (t > s || (t == s && j < b)) ? 1U : 0U;
      }
      if (rank < topk)
        atomicOr(&selected[b / 32], 1U << (b % 32));
    }
  }
  __syncthreads();
  for (unsigned w = tid; w < words; w += 256)
    mask[(std::size_t(head) * tiles + tile) * words + w] = selected[w];
}

// Spark-Reweight summaries of one (video block, head) against the head's
// anchor a (BF16-rounded mean of all video queries): softmax weights
// p = softmax(a.k/sqrt(128)) over the block's 64 keys, ak = sum p k,
// av = sum p v (stored BF16) and the log-mass bias
// lm = logsumexp(a.k/sqrt(128)) - a.ak/sqrt(128), stored in log2 units.
// Padding blocks get zero keys/values.
__global__ __launch_bounds__(128) void SparseSummaries(
    const std::uint16_t* key, const std::uint16_t* packed_values,
    const std::uint32_t* order, const float* anchor_partial,
    std::uint16_t* summary_key, std::uint16_t* summary_value,
    float* summary_bias, std::uint32_t rows, std::uint32_t video_begin,
    std::uint32_t key_begin, std::uint32_t blocks,
    std::uint32_t padded_blocks) {
  __shared__ float anchor[128];
  __shared__ std::uint16_t keys[64][130];
  __shared__ float weight[64];
  __shared__ float reduce[128];
  __shared__ float stats[2];
  const unsigned d = threadIdx.x, block = blockIdx.x, head = blockIdx.y;
  const std::size_t out = std::size_t(head) * padded_blocks + block;
  if (block >= blocks) {
    summary_key[out * 128 + d] = 0;
    summary_value[(std::size_t(head) * 128 + d) * padded_blocks + block] = 0;
    if (d == 0)
      summary_bias[out] = 0.0F;
    return;
  }
  float a = 0.0F;
  for (unsigned c = 0; c < kSparseAnchorChunks; ++c)
    a += anchor_partial[(std::size_t(head) * kSparseAnchorChunks + c) * 128 + d];
  a = Bf16ToFloat(Bf16(a / float(rows - video_begin)));
  anchor[d] = a;
  const std::uint16_t* k = key + std::size_t(head) * rows * 128;
  const std::uint32_t first = key_begin + block * 64U;
  for (unsigned r = 0; r < 64U; ++r)
    keys[r][d] = k[std::size_t(Source(order, first + r)) * 128 + d];
  __syncthreads();
  if (d < 64) {
    float logit = 0.0F;
    for (unsigned e = 0; e < 128; ++e)
      logit = fmaf(anchor[e], Bf16ToFloat(keys[d][e]), logit);
    weight[d] = logit * 0.08838834764831845F;
  }
  __syncthreads();
  if (d == 0) {
    float maximum = weight[0];
    for (unsigned r = 1; r < 64; ++r)
      maximum = fmaxf(maximum, weight[r]);
    float denominator = 0.0F;
    for (unsigned r = 0; r < 64; ++r) {
      weight[r] = expf(weight[r] - maximum);
      denominator += weight[r];
    }
    stats[0] = maximum;
    stats[1] = denominator;
  }
  __syncthreads();
  const float denominator = stats[1];
  const unsigned padded_rows = (rows + 31U) & ~31U;
  const std::uint16_t* v = packed_values +
                           (std::size_t(head) * 128 + d) * padded_rows + first;
  float weighted_key = 0.0F, weighted_value = 0.0F;
  for (unsigned r = 0; r < 64; ++r) {
    weighted_key = fmaf(weight[r], Bf16ToFloat(keys[r][d]), weighted_key);
    weighted_value = fmaf(weight[r], Bf16ToFloat(v[r]), weighted_value);
  }
  const std::uint16_t stored_key = Bf16(weighted_key / denominator);
  summary_key[out * 128 + d] = stored_key;
  summary_value[(std::size_t(head) * 128 + d) * padded_blocks + block] =
      Bf16(weighted_value / denominator);
  reduce[d] = anchor[d] * Bf16ToFloat(stored_key);
  __syncthreads();
  if (d == 0) {
    float shift = 0.0F;
    for (unsigned e = 0; e < 128; ++e)
      shift += reduce[e];
    const float log_mass =
        stats[0] + logf(denominator) - shift * 0.08838834764831845F;
    summary_bias[out] = log_mass * 1.4426950408889634F;
  }
}

struct SparseKernelParams {
  const std::uint16_t* query;
  const std::uint16_t* key;
  const std::uint16_t* value;
  std::uint16_t* output;
  const std::uint32_t* order;
  const std::uint32_t* mask;
  const std::uint16_t* summary_key;
  const std::uint16_t* summary_value;
  const float* summary_bias;
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t key_begin;
  std::uint32_t blocks;
  std::uint32_t padded_blocks;
  std::uint32_t words;
  std::uint32_t first_tile;
  std::uint32_t tiles;
  std::uint32_t summaries;
};

// WmmaAttention (attention.hip) over a key subset. Dense tiles (context
// queries, tiles that are not wholly video) visit every key; sparse tiles
// visit the dense context keys, the selected video blocks in ascending
// order, the dense video tail and then the summary keys of the blocks they
// did not select (virtual keys with an additive log2-mass bias). The order
// of 32-key tiles at density 1 equals the dense order, so the arithmetic
// is then the same as WmmaAttention's.
template<bool PackedOutput>
__global__ __launch_bounds__(256, 1) void SparseWmmaAttention(
    SparseKernelParams params) {
  union Staging {
    std::uint16_t key[32][136];
    std::uint16_t value[128][40];
  };
  __shared__ Staging staging;
  auto& staged_key = staging.key;
  auto& staged_value = staging.value;
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const std::uint32_t rows = params.rows;
  const std::uint32_t* order = params.order;
  const int first_query = blockIdx.x * 128 + wave * 16;
  const std::size_t head_base = std::size_t(blockIdx.y) * rows * 128;
  const std::uint16_t* query = params.query + head_base;
  const std::uint16_t* key = params.key + head_base;
  const unsigned padded_rows = (rows + 31U) & ~31U;
  const std::uint16_t* value =
      params.value + std::size_t(blockIdx.y) * padded_rows * 128;
  const auto key_buffer = MakeBuffer(key, rows * 256);
  const auto value_buffer = MakeBuffer(value, padded_rows * 256);
  const unsigned padded_blocks = params.padded_blocks;
  const auto summary_key_buffer = MakeBuffer(
      params.summary_key + std::size_t(blockIdx.y) * padded_blocks * 128,
      padded_blocks * 256);
  const auto summary_value_buffer = MakeBuffer(
      params.summary_value + std::size_t(blockIdx.y) * padded_blocks * 128,
      padded_blocks * 256);
  const float* summary_bias =
      params.summary_bias + std::size_t(blockIdx.y) * padded_blocks;
  Fragment q[8];
  const std::uint32_t own = first_query + lane % 16;
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    q[d] = {};
    if (own < rows)
      q[d] = LoadFragment(query + std::size_t(Source(order, own)) * 128 +
                          d * 16);
  }
  Accumulator result[8]{};
  float maximum = -INFINITY, sum = 0;

  const auto step = [&](std::uint32_t base, auto summary_tag,
                        std::uint32_t selected_bits)
                        __attribute__((always_inline)) {
    constexpr bool kSummary = decltype(summary_tag)::value;
    // Share each global K/V vector across all eight query waves.
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int kr = tid / 16 + z * 16, d = (tid % 16) * 8;
      uint4 k;
      if constexpr (kSummary) {
        k = LoadBufferVector(summary_key_buffer, ((base + kr) * 128 + d) * 2);
      } else {
        std::uint32_t row = base + kr;
        if (order != nullptr && row < rows)
          row = order[row];
        k = LoadBufferVector(key_buffer, (row * 128 + d) * 2);
      }
      *reinterpret_cast<uint4*>(staged_key[kr] + d) = k;
    }
    __syncthreads();
    Accumulator scores[2]{};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const Fragment k =
            LoadFragment(staged_key[half * 16 + lane % 16] + d * 16);
        scores[half] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k, q[d], scores[half]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int vd = tid / 4 + z * 64, vk = (tid % 4) * 8;
      uint4 v;
      if constexpr (kSummary)
        v = LoadBufferVector(summary_value_buffer,
                             (vd * padded_blocks + base + vk) * 2);
      else
        v = LoadBufferVector(value_buffer, (vd * padded_rows + base + vk) * 2);
      *reinterpret_cast<uint4*>(staged_value[vd] + vk) = v;
    }
    if constexpr (kSummary) {
      // Selected blocks and padding are not virtual keys.
#pragma unroll
      for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const unsigned j = half * 16 + 2 * i + lane / 16;
          if (((selected_bits >> j) & 1U) != 0 || base + j >= params.blocks)
            scores[half][i] = -INFINITY;
        }
    } else if (base + 32 > rows) {
#pragma unroll
      for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (base + half * 16 + 2 * i + lane / 16 >= rows)
            scores[half][i] = -INFINITY;
    }
    float next = maximum;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        // log2(e) / sqrt(128), for the base-two online softmax.
        scores[half][i] *= 0.12751743082459868F;
        if constexpr (kSummary)
          scores[half][i] += summary_bias[base + half * 16 + 2 * i + lane / 16];
        next = fmaxf(next, scores[half][i]);
      }
    }
    next = fmaxf(next, __uint_as_float(__builtin_amdgcn_permlanex16(
                           __float_as_uint(next), __float_as_uint(next),
                           0x76543210U, 0xfedcba98U, false, false)));
    __syncthreads();
    const float correction = __builtin_amdgcn_exp2f(maximum - next);
    float subtotal = 0;
    Fragment probability_fragments[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float p = __builtin_amdgcn_exp2f(scores[half][i] - next);
        subtotal += p;
        const unsigned own_p = Bf16(p);
        const unsigned peer = __builtin_amdgcn_permlanex16(
            own_p, own_p, 0x76543210U, 0xfedcba98U, false, false);
        probability_fragments[half][2 * i] = lane < 16 ? own_p : peer;
        probability_fragments[half][2 * i + 1] = lane < 16 ? peer : own_p;
      }
    }
    subtotal += __uint_as_float(__builtin_amdgcn_permlanex16(
        __float_as_uint(subtotal), __float_as_uint(subtotal), 0x76543210U,
        0xfedcba98U, false, false));
    sum = sum * correction + subtotal;
    maximum = next;
#pragma unroll
    for (int d = 0; d < 8; ++d)
      result[d] *= correction;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const Fragment p = probability_fragments[half];
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const Fragment v =
            LoadFragment(staged_value[d * 16 + lane % 16] + half * 16);
        result[d] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v, p, result[d]);
        if (d % 2 == 1)
          __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  };
  using Exact = std::integral_constant<bool, false>;
  using Virtual = std::integral_constant<bool, true>;

  const std::uint32_t tile = blockIdx.x;
  const bool sparse = params.mask != nullptr && tile >= params.first_tile &&
                      tile < params.first_tile + params.tiles;
  if (!sparse) {
    for (std::uint32_t base = 0; base < rows; base += 32)
      step(base, Exact{}, 0U);
  } else {
    const std::uint32_t* mask =
        params.mask +
        (std::size_t(blockIdx.y) * params.tiles + (tile - params.first_tile)) *
            params.words;
    for (std::uint32_t base = 0; base < params.key_begin; base += 32)
      step(base, Exact{}, 0U);
    for (std::uint32_t w = 0; w < params.words; ++w) {
      std::uint32_t bits = Uniform(mask[w]);
      while (bits != 0U) {
        const std::uint32_t block = w * 32U + __builtin_ctz(bits);
        bits &= bits - 1U;
        const std::uint32_t base = params.key_begin + block * 64U;
        step(base, Exact{}, 0U);
        step(base + 32U, Exact{}, 0U);
      }
    }
    for (std::uint32_t base = params.key_begin + params.blocks * 64U;
         base < rows; base += 32)
      step(base, Exact{}, 0U);
    if (params.summaries != 0U) {
      for (std::uint32_t w = 0; w < params.words; ++w) {
        const std::uint32_t bits = Uniform(mask[w]);
        const std::uint32_t remaining = params.blocks - w * 32U;
        const std::uint32_t valid =
            remaining >= 32U ? 0xffffffffU : ((1U << remaining) - 1U);
        if ((~bits & valid) != 0U)
          step(w * 32U, Virtual{}, bits);
      }
    }
  }
  const std::uint32_t row = first_query + lane % 16;
  if (row < rows) {
    const std::uint32_t target = Source(order, row);
    const float reciprocal = __builtin_amdgcn_rcpf(sum);
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        params.output[PackedOutput
                          ? ((std::size_t(blockIdx.y) * 8 + d) * rows +
                             target) * 16 + 2 * i + lane / 16
                          : (std::size_t(target) * params.heads + blockIdx.y) *
                                    128 +
                                d * 16 + 2 * i + lane / 16] =
            Bf16(result[d][i] * reciprocal);
    }
  }
}

template<typename T>
T* At(void* base, std::size_t offset) {
  return reinterpret_cast<T*>(static_cast<std::byte*>(base) + offset);
}

}  // namespace

void LaunchPackValuesOrdered(const std::uint16_t* values,
                             std::uint16_t* packed_values,
                             const std::uint32_t* order, std::uint32_t rows,
                             std::uint32_t heads, hipStream_t stream) {
  PackValuesOrdered<<<dim3((rows + 31) / 32, heads), 256, 0, stream>>>(
      values, packed_values, order, rows);
}

bool LaunchSparseAttention(const SparseAttentionLaunch& launch,
                           hipStream_t stream) {
  const SparseGeometry geometry = MakeSparseGeometry(
      launch.rows, launch.heads, launch.video_begin, launch.density);
  if (!geometry.valid() || launch.query == nullptr || launch.key == nullptr ||
      launch.packed_values == nullptr || launch.output == nullptr ||
      launch.scratch == nullptr) {
    return false;
  }
  const SparseScratchLayout layout = MakeSparseScratchLayout(geometry);
  if (layout.bytes > launch.scratch_bytes) {
    return false;
  }
  float* query_means = At<float>(launch.scratch, layout.query_means);
  float* key_means = At<float>(launch.scratch, layout.key_means);
  float* anchor_partial = At<float>(launch.scratch, layout.anchor_partial);
  auto* mask = At<std::uint32_t>(launch.scratch, layout.mask);
  auto* summary_key = At<std::uint16_t>(launch.scratch, layout.summary_key);
  auto* summary_value = At<std::uint16_t>(launch.scratch, layout.summary_value);
  float* summary_bias = At<float>(launch.scratch, layout.summary_bias);
  const dim3 per_tile(geometry.tiles, geometry.heads);
  if (geometry.topk < geometry.blocks) {
    SparseQueryTileMeans<<<per_tile, 128, 0, stream>>>(
        launch.query, launch.order, query_means, geometry.rows,
        geometry.first_tile, geometry.tiles);
    SparseKeyBlockMeans<<<dim3(geometry.blocks, geometry.heads), 128, 0,
                          stream>>>(launch.key, launch.order, key_means,
                                    geometry.rows, geometry.key_begin,
                                    geometry.blocks);
  }
  SparseRoute<<<per_tile, 256, 0, stream>>>(query_means, key_means, mask,
                                            geometry.tiles, geometry.blocks,
                                            geometry.words, geometry.topk);
  const bool summaries = launch.summaries && geometry.topk < geometry.blocks;
  if (summaries) {
    SparseAnchorPartial<<<dim3(kSparseAnchorChunks, geometry.heads), 128, 0,
                          stream>>>(launch.query, anchor_partial, geometry.rows,
                                    geometry.video_begin);
    SparseSummaries<<<dim3(geometry.padded_blocks, geometry.heads), 128, 0,
                      stream>>>(launch.key, launch.packed_values, launch.order,
                                anchor_partial, summary_key, summary_value,
                                summary_bias, geometry.rows,
                                geometry.video_begin, geometry.key_begin,
                                geometry.blocks, geometry.padded_blocks);
  }
  const SparseKernelParams params{
      .query = launch.query,
      .key = launch.key,
      .value = launch.packed_values,
      .output = launch.output,
      .order = launch.order,
      .mask = mask,
      .summary_key = summary_key,
      .summary_value = summary_value,
      .summary_bias = summary_bias,
      .rows = geometry.rows,
      .heads = geometry.heads,
      .key_begin = geometry.key_begin,
      .blocks = geometry.blocks,
      .padded_blocks = geometry.padded_blocks,
      .words = geometry.words,
      .first_tile = geometry.first_tile,
      .tiles = geometry.tiles,
      .summaries = summaries ? 1U : 0U,
  };
  const dim3 grid((geometry.rows + 127) / 128, geometry.heads);
  if (launch.packed_output)
    SparseWmmaAttention<true><<<grid, 256, 0, stream>>>(params);
  else
    SparseWmmaAttention<false><<<grid, 256, 0, stream>>>(params);
  return true;
}

}  // namespace gufo::minimax_h3::dit_ops
