// Block-sparse attention plan for the MiniMax H3 DiT; see sparse_plan.hpp.
// Hilbert ordering, Top-K routing and the Reweight summaries follow Spark-H3
// (Apache-2.0; h3_sparse_attention/mahalanobis_kmeans.py,
// spark_integration.py, sol_numerator_virtual_q.py).
//
// Written with AI assistance (Claude Code).

#include "src/models/minimax_h3/sparse_plan.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>

namespace gufo::minimax_h3 {
namespace {

constexpr double kLog2E = 1.4426950408889634;
constexpr float kScale = 0.08838834764831845F;  // 1 / sqrt(128)

std::size_t AlignUp(std::size_t value, std::size_t alignment) {
  return (value + alignment - 1U) / alignment * alignment;
}

bool ParseFlag(const char* text, bool fallback) {
  if (text == nullptr) {
    return fallback;
  }
  return ParseSparseAttentionSwitch(text).value_or(fallback);
}

bool ParseDouble(const char* text, double* value) {
  if (text == nullptr || *text == '\0') {
    return false;
  }
  char* end = nullptr;
  const double parsed = std::strtod(text, &end);
  if (end == text || *end != '\0' || !std::isfinite(parsed)) {
    return false;
  }
  *value = parsed;
  return true;
}

float Bf16(std::uint16_t value) { return SparseBf16ToFloat(value); }

std::uint32_t SourceRow(std::span<const std::uint32_t> order,
                        std::uint32_t position) {
  return order.empty() ? position : order[position];
}

// Whether permuted position p lies in a sparse query tile; *tile receives
// the tile's index among the sparse tiles.
bool SparseTileOf(const SparseGeometry& geometry, std::uint32_t position,
                  std::uint32_t* tile) {
  const std::uint32_t index = position / kSparseQueryTile;
  if (!geometry.valid() || index < geometry.first_tile ||
      index >= geometry.first_tile + geometry.tiles) {
    return false;
  }
  *tile = index - geometry.first_tile;
  return true;
}

bool Selected(std::span<const std::uint32_t> mask,
              const SparseGeometry& geometry, std::uint32_t tile,
              std::uint32_t block) {
  return ((mask[static_cast<std::size_t>(tile) * geometry.words + block / 32U] >>
           (block % 32U)) &
          1U) != 0;
}

// The kernel's key positions of one query tile, in its order.
template<typename Visit>
void ForEachKeyTile(const SparseGeometry& geometry, bool sparse,
                    std::span<const std::uint32_t> mask, std::uint32_t tile,
                    Visit visit) {
  if (!sparse) {
    for (std::uint32_t base = 0; base < geometry.rows; base += kSparseKeyTile)
      visit(base);
    return;
  }
  for (std::uint32_t base = 0; base < geometry.key_begin;
       base += kSparseKeyTile)
    visit(base);
  for (std::uint32_t block = 0; block < geometry.blocks; ++block) {
    if (Selected(mask, geometry, tile, block)) {
      visit(geometry.key_begin + block * kSparseKeyBlock);
      visit(geometry.key_begin + block * kSparseKeyBlock + kSparseKeyTile);
    }
  }
  for (std::uint32_t base = geometry.tail_begin(); base < geometry.rows;
       base += kSparseKeyTile)
    visit(base);
}

}  // namespace

float SparseBf16ToFloat(std::uint16_t value) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16U;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

std::uint16_t SparseFloatToBf16(float value) noexcept {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return static_cast<std::uint16_t>((bits | 0x00400000U) >> 16U);
  }
  return static_cast<std::uint16_t>(
      (bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

std::optional<bool> ParseSparseAttentionSwitch(std::string_view value) {
  if (value == "1" || value == "on" || value == "true" || value == "yes") {
    return true;
  }
  if (value == "0" || value == "off" || value == "false" || value == "no") {
    return false;
  }
  return std::nullopt;
}

SparseAttentionConfig ParseSparseAttentionConfig(const char* enabled,
                                                 const char* density,
                                                 const char* warmup,
                                                 const char* dense_layers,
                                                 const char* summaries,
                                                 bool requested) {
  SparseAttentionConfig config;
  config.enabled = ParseFlag(enabled, requested);
  config.summaries = ParseFlag(summaries, true);
  double value = 0.0;
  if (ParseDouble(density, &value) && value > 0.0 && value <= 1.0) {
    config.density = static_cast<float>(value);
  }
  if (ParseDouble(warmup, &value) && value >= 0.0) {
    config.warmup = value;
  }
  if (ParseDouble(dense_layers, &value) && value >= 0.0 && value <= 1.0e6) {
    config.dense_layers = static_cast<std::size_t>(value);
  }
  return config;
}

const SparseAttentionConfig& SparseAttentionConfigFromEnvironment(
    bool requested) {
  const auto parse = [](bool job) {
    return ParseSparseAttentionConfig(
        std::getenv("GUFO_H3_SPARSE"), std::getenv("GUFO_H3_SPARSE_DENSITY"),
        std::getenv("GUFO_H3_SPARSE_WARMUP"),
        std::getenv("GUFO_H3_SPARSE_DENSE_LAYERS"),
        std::getenv("GUFO_H3_SPARSE_SUMMARIES"), job);
  };
  static const SparseAttentionConfig on = parse(true);
  static const SparseAttentionConfig off = parse(false);
  return requested ? on : off;
}

int SparseWarmupEvaluations(const SparseAttentionConfig& config,
                            int evaluations) {
  if (evaluations <= 0) {
    return 0;
  }
  double warmup = config.warmup >= 1.0
                      ? std::floor(config.warmup)
                      : std::ceil(config.warmup * evaluations - 1.0e-9);
  warmup = std::clamp(warmup, 0.0, static_cast<double>(evaluations));
  return static_cast<int>(warmup);
}

bool SparseBlockActive(const SparseAttentionConfig& config, int step,
                       int evaluations, std::size_t block_index,
                       std::size_t rows) {
  return config.enabled && rows >= kSparseMinRows &&
         block_index >= config.dense_layers &&
         step >= SparseWarmupEvaluations(config, evaluations);
}

SparseGeometry MakeSparseGeometry(std::size_t rows, std::size_t heads,
                                  std::size_t video_begin, float density) {
  SparseGeometry geometry;
  if (rows == 0 || rows > std::numeric_limits<std::uint32_t>::max() / 2U ||
      video_begin >= rows || heads == 0) {
    return geometry;
  }
  geometry.rows = static_cast<std::uint32_t>(rows);
  geometry.heads = static_cast<std::uint32_t>(heads);
  geometry.video_begin = static_cast<std::uint32_t>(video_begin);
  geometry.key_begin = static_cast<std::uint32_t>(
      std::min<std::size_t>(AlignUp(video_begin, kSparseKeyTile), rows));
  geometry.blocks = (geometry.rows - geometry.key_begin) / kSparseKeyBlock;
  geometry.padded_blocks =
      static_cast<std::uint32_t>(AlignUp(geometry.blocks, 32U));
  geometry.words = geometry.padded_blocks / 32U;
  geometry.first_tile = static_cast<std::uint32_t>(
      AlignUp(geometry.key_begin, kSparseQueryTile) / kSparseQueryTile);
  const std::uint32_t full_tiles = geometry.rows / kSparseQueryTile;
  geometry.tiles =
      full_tiles > geometry.first_tile ? full_tiles - geometry.first_tile : 0U;
  if (geometry.blocks != 0) {
    const double wanted =
        std::round(static_cast<double>(std::clamp(density, 0.0F, 1.0F)) *
                   geometry.blocks);
    geometry.topk = static_cast<std::uint32_t>(
        std::clamp(wanted, 1.0, static_cast<double>(geometry.blocks)));
  }
  return geometry;
}

SparseScratchLayout MakeSparseScratchLayout(const SparseGeometry& geometry) {
  SparseScratchLayout layout;
  std::size_t total = 0;
  const auto add = [&](std::size_t bytes) {
    total = AlignUp(total, 256);
    const std::size_t offset = total;
    total += bytes;
    return offset;
  };
  const std::size_t heads = geometry.heads;
  const std::size_t dim = kSparseHeadDimension;
  layout.query_means = add(heads * geometry.tiles * dim * sizeof(float));
  layout.key_means = add(heads * geometry.blocks * dim * sizeof(float));
  layout.anchor_partial = add(heads * kSparseAnchorChunks * dim * sizeof(float));
  layout.mask =
      add(heads * geometry.tiles * geometry.words * sizeof(std::uint32_t));
  layout.summary_key =
      add(heads * geometry.padded_blocks * dim * sizeof(std::uint16_t));
  layout.summary_value =
      add(heads * geometry.padded_blocks * dim * sizeof(std::uint16_t));
  layout.summary_bias = add(heads * geometry.padded_blocks * sizeof(float));
  layout.bytes = AlignUp(total, 256);
  return layout;
}

std::size_t SparseScratchBytesBound(std::size_t rows, std::size_t heads) {
  // video_begin = 0 maximizes tiles and blocks.
  SparseGeometry geometry;
  geometry.heads = static_cast<std::uint32_t>(heads);
  geometry.tiles = static_cast<std::uint32_t>(rows / kSparseQueryTile);
  geometry.blocks = static_cast<std::uint32_t>(rows / kSparseKeyBlock);
  geometry.padded_blocks =
      static_cast<std::uint32_t>(AlignUp(geometry.blocks, 32U));
  geometry.words = geometry.padded_blocks / 32U;
  return MakeSparseScratchLayout(geometry).bytes;
}

std::uint64_t SparseAttentionDeviceBytes(std::size_t rows) {
  return 2ULL * rows * sizeof(std::uint32_t);
}

std::uint64_t HilbertDistance3D(std::uint32_t x0, std::uint32_t x1,
                                std::uint32_t x2, int bits) {
  // Port of Spark-H3 hilbert_distances_3d (Skilling's transpose form).
  std::uint64_t values[3] = {x0, x1, x2};
  for (std::uint64_t q = 1ULL << (bits - 1); q > 1; q >>= 1U) {
    const std::uint64_t mask = q - 1U;
    for (int axis = 0; axis < 3; ++axis) {
      if ((values[axis] & q) != 0) {
        values[0] ^= mask;
      } else {
        const std::uint64_t exchange = (values[0] ^ values[axis]) & mask;
        values[0] ^= exchange;
        values[axis] ^= exchange;
      }
    }
  }
  values[1] ^= values[0];
  values[2] ^= values[1];
  std::uint64_t exchange = 0;
  for (std::uint64_t q = 1ULL << (bits - 1); q > 1; q >>= 1U) {
    if ((values[2] & q) != 0) {
      exchange ^= q - 1U;
    }
  }
  for (std::uint64_t& value : values) {
    value ^= exchange;
  }
  std::uint64_t distance = 0;
  for (int bit = bits - 1; bit >= 0; --bit) {
    for (const std::uint64_t value : values) {
      distance = (distance << 1U) | ((value >> bit) & 1U);
    }
  }
  return distance;
}

std::vector<std::uint32_t> HilbertOrder3D(int frames, int height, int width) {
  if (frames <= 0 || height <= 0 || width <= 0) {
    return {};
  }
  const std::uint32_t largest =
      static_cast<std::uint32_t>(std::max({frames, height, width}));
  const int bits = std::max(1, static_cast<int>(std::bit_width(largest - 1U)));
  const std::size_t tokens = static_cast<std::size_t>(frames) * height * width;
  std::vector<std::uint64_t> distance(tokens);
  std::size_t index = 0;
  for (int t = 0; t < frames; ++t) {
    for (int h = 0; h < height; ++h) {
      for (int w = 0; w < width; ++w) {
        distance[index++] = HilbertDistance3D(
            static_cast<std::uint32_t>(t), static_cast<std::uint32_t>(h),
            static_cast<std::uint32_t>(w), bits);
      }
    }
  }
  std::vector<std::uint32_t> order(tokens);
  std::iota(order.begin(), order.end(), 0U);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::uint32_t a, std::uint32_t b) {
                     return distance[a] < distance[b];
                   });
  return order;
}

std::vector<std::uint32_t> SparseRowOrder(std::size_t rows,
                                          std::size_t video_begin, int frames,
                                          int height, int width) {
  if (frames <= 0 || height <= 0 || width <= 0 || video_begin > rows ||
      rows > std::numeric_limits<std::uint32_t>::max() ||
      static_cast<std::size_t>(frames) * height * width != rows - video_begin) {
    return {};
  }
  std::vector<std::uint32_t> order(rows);
  std::iota(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(video_begin),
            0U);
  const std::vector<std::uint32_t> video = HilbertOrder3D(frames, height, width);
  for (std::size_t i = 0; i < video.size(); ++i) {
    order[video_begin + i] = static_cast<std::uint32_t>(video_begin + video[i]);
  }
  return order;
}

std::vector<std::uint32_t> InvertRowOrder(std::span<const std::uint32_t> order) {
  std::vector<std::uint32_t> position(order.size(),
                                      std::numeric_limits<std::uint32_t>::max());
  for (std::size_t p = 0; p < order.size(); ++p) {
    if (order[p] >= order.size() ||
        position[order[p]] != std::numeric_limits<std::uint32_t>::max()) {
      return {};
    }
    position[order[p]] = static_cast<std::uint32_t>(p);
  }
  return position;
}

std::vector<std::uint32_t> SparseTopKMask(std::span<const float> scores,
                                          std::uint32_t topk) {
  const std::size_t blocks = scores.size();
  std::vector<std::uint32_t> mask((blocks + 31U) / 32U, 0U);
  const auto clean = [&](std::size_t i) {
    return std::isnan(scores[i]) ? -std::numeric_limits<float>::infinity()
                                 : scores[i];
  };
  for (std::size_t b = 0; b < blocks; ++b) {
    std::size_t rank = 0;
    if (topk < blocks) {
      const float s = clean(b);
      for (std::size_t j = 0; j < blocks; ++j) {
        const float t = clean(j);
        rank += (t > s || (t == s && j < b)) ? 1U : 0U;
      }
    }
    if (rank < topk) {
      mask[b / 32U] |= 1U << (b % 32U);
    }
  }
  return mask;
}

std::vector<std::uint32_t> SparseRouteHead(const SparseGeometry& geometry,
                                           std::span<const std::uint32_t> order,
                                           std::span<const std::uint16_t> query,
                                           std::span<const std::uint16_t> key) {
  std::vector<std::uint32_t> mask(
      static_cast<std::size_t>(geometry.tiles) * geometry.words, 0U);
  if (!geometry.valid()) {
    return mask;
  }
  const std::size_t dim = kSparseHeadDimension;
  std::vector<float> key_means(geometry.blocks * dim, 0.0F);
  for (std::uint32_t block = 0; block < geometry.blocks; ++block) {
    for (std::size_t d = 0; d < dim; ++d) {
      float sum = 0.0F;
      for (std::uint32_t r = 0; r < kSparseKeyBlock; ++r) {
        const std::uint32_t row =
            SourceRow(order, geometry.key_begin + block * kSparseKeyBlock + r);
        sum += Bf16(key[row * dim + d]);
      }
      key_means[block * dim + d] = sum * (1.0F / kSparseKeyBlock);
    }
  }
  std::vector<float> query_mean(dim);
  std::vector<float> scores(geometry.blocks);
  for (std::uint32_t tile = 0; tile < geometry.tiles; ++tile) {
    for (std::size_t d = 0; d < dim; ++d) {
      float sum = 0.0F;
      for (std::uint32_t r = 0; r < kSparseQueryTile; ++r) {
        const std::uint32_t row = SourceRow(
            order, (geometry.first_tile + tile) * kSparseQueryTile + r);
        sum += Bf16(query[row * dim + d]);
      }
      query_mean[d] = sum * (1.0F / kSparseQueryTile);
    }
    for (std::uint32_t block = 0; block < geometry.blocks; ++block) {
      float score = 0.0F;
      for (std::size_t d = 0; d < dim; ++d) {
        score = std::fma(query_mean[d], key_means[block * dim + d], score);
      }
      scores[block] = score;
    }
    const std::vector<std::uint32_t> words =
        SparseTopKMask(scores, geometry.topk);
    std::copy(words.begin(), words.end(),
              mask.begin() + static_cast<std::ptrdiff_t>(tile) * geometry.words);
  }
  return mask;
}

SparseSummaries SparseSummariesHead(const SparseGeometry& geometry,
                                    std::span<const std::uint32_t> order,
                                    std::span<const std::uint16_t> query,
                                    std::span<const std::uint16_t> key,
                                    std::span<const std::uint16_t> value) {
  SparseSummaries summaries;
  const std::size_t dim = kSparseHeadDimension;
  summaries.key.assign(geometry.padded_blocks * dim, 0.0F);
  summaries.value.assign(geometry.padded_blocks * dim, 0.0F);
  summaries.bias.assign(geometry.padded_blocks, 0.0F);
  summaries.anchor.assign(dim, 0.0F);
  if (!geometry.valid()) {
    return summaries;
  }
  // Anchor: mean of all video queries, in 32 partial sums (kernel order).
  const std::uint32_t count = geometry.rows - geometry.video_begin;
  for (std::size_t d = 0; d < dim; ++d) {
    float total = 0.0F;
    for (std::uint32_t chunk = 0; chunk < kSparseAnchorChunks; ++chunk) {
      const std::uint32_t begin =
          geometry.video_begin +
          static_cast<std::uint32_t>(std::uint64_t(count) * chunk /
                                     kSparseAnchorChunks);
      const std::uint32_t end =
          geometry.video_begin +
          static_cast<std::uint32_t>(std::uint64_t(count) * (chunk + 1U) /
                                     kSparseAnchorChunks);
      float partial = 0.0F;
      for (std::uint32_t row = begin; row < end; ++row) {
        partial += Bf16(query[row * dim + d]);
      }
      total += partial;
    }
    summaries.anchor[d] = Bf16(SparseFloatToBf16(total / static_cast<float>(count)));
  }
  std::vector<float> logits(kSparseKeyBlock);
  std::vector<float> ak(dim);
  for (std::uint32_t block = 0; block < geometry.blocks; ++block) {
    const std::uint32_t first = geometry.key_begin + block * kSparseKeyBlock;
    for (std::uint32_t r = 0; r < kSparseKeyBlock; ++r) {
      const std::uint32_t row = SourceRow(order, first + r);
      float logit = 0.0F;
      for (std::size_t d = 0; d < dim; ++d) {
        logit = std::fma(summaries.anchor[d], Bf16(key[row * dim + d]), logit);
      }
      logits[r] = logit * kScale;
    }
    float maximum = logits[0];
    for (const float logit : logits) {
      maximum = std::max(maximum, logit);
    }
    float denominator = 0.0F;
    for (float& logit : logits) {
      logit = std::exp(logit - maximum);
      denominator += logit;
    }
    float shift = 0.0F;
    for (std::size_t d = 0; d < dim; ++d) {
      float weighted_key = 0.0F;
      float weighted_value = 0.0F;
      for (std::uint32_t r = 0; r < kSparseKeyBlock; ++r) {
        const std::uint32_t row = SourceRow(order, first + r);
        weighted_key = std::fma(logits[r], Bf16(key[row * dim + d]), weighted_key);
        weighted_value =
            std::fma(logits[r], Bf16(value[row * dim + d]), weighted_value);
      }
      const float stored_key =
          Bf16(SparseFloatToBf16(weighted_key / denominator));
      summaries.key[block * dim + d] = stored_key;
      summaries.value[block * dim + d] =
          Bf16(SparseFloatToBf16(weighted_value / denominator));
      ak[d] = summaries.anchor[d] * stored_key;
    }
    for (std::size_t d = 0; d < dim; ++d) {
      shift += ak[d];
    }
    summaries.bias[block] =
        maximum + std::log(denominator) - shift * kScale;
  }
  return summaries;
}

void SparseAttentionReferenceRow(const SparseGeometry& geometry,
                                 std::span<const std::uint32_t> order,
                                 std::span<const std::uint16_t> query,
                                 std::span<const std::uint16_t> key,
                                 std::span<const std::uint16_t> value,
                                 std::span<const std::uint32_t> mask,
                                 const SparseSummaries* summaries,
                                 std::uint32_t position, double* output) {
  const std::size_t dim = kSparseHeadDimension;
  const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
  const std::uint32_t source = SourceRow(order, position);
  std::vector<double> q(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    q[d] = Bf16(query[source * dim + d]);
  }
  std::vector<double> logits;
  std::vector<const float*> virtual_values;
  std::vector<std::uint32_t> rows;
  const auto add_key = [&](std::uint32_t p) {
    const std::uint32_t row = SourceRow(order, p);
    double logit = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      logit += q[d] * Bf16(key[row * dim + d]);
    }
    logits.push_back(logit * scale);
    rows.push_back(row);
  };
  std::uint32_t tile = 0;
  const bool sparse = SparseTileOf(geometry, position, &tile);
  if (!sparse) {
    for (std::uint32_t p = 0; p < geometry.rows; ++p) {
      add_key(p);
    }
  } else {
    for (std::uint32_t p = 0; p < geometry.key_begin; ++p) {
      add_key(p);
    }
    for (std::uint32_t block = 0; block < geometry.blocks; ++block) {
      if (Selected(mask, geometry, tile, block)) {
        for (std::uint32_t r = 0; r < kSparseKeyBlock; ++r) {
          add_key(geometry.key_begin + block * kSparseKeyBlock + r);
        }
      }
    }
    for (std::uint32_t p = geometry.tail_begin(); p < geometry.rows; ++p) {
      add_key(p);
    }
  }
  const std::size_t exact = logits.size();
  if (sparse && summaries != nullptr) {
    for (std::uint32_t block = 0; block < geometry.blocks; ++block) {
      if (Selected(mask, geometry, tile, block)) {
        continue;
      }
      double logit = 0.0;
      for (std::size_t d = 0; d < dim; ++d) {
        logit += q[d] * summaries->key[block * dim + d];
      }
      logits.push_back(logit * scale + summaries->bias[block]);
      virtual_values.push_back(summaries->value.data() + block * dim);
    }
  }
  double maximum = -std::numeric_limits<double>::infinity();
  for (const double logit : logits) {
    maximum = std::max(maximum, logit);
  }
  std::vector<double> accumulator(dim, 0.0);
  double denominator = 0.0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const double weight = std::exp(logits[i] - maximum);
    denominator += weight;
    if (i < exact) {
      for (std::size_t d = 0; d < dim; ++d) {
        accumulator[d] += weight * Bf16(value[rows[i] * dim + d]);
      }
    } else {
      const float* v = virtual_values[i - exact];
      for (std::size_t d = 0; d < dim; ++d) {
        accumulator[d] += weight * v[d];
      }
    }
  }
  for (std::size_t d = 0; d < dim; ++d) {
    output[d] = accumulator[d] / denominator;
  }
}

void SparseAttentionEmulateTile(const SparseGeometry& geometry,
                                std::span<const std::uint32_t> order,
                                std::span<const std::uint16_t> query,
                                std::span<const std::uint16_t> key,
                                std::span<const std::uint16_t> value,
                                std::span<const std::uint32_t> mask,
                                const SparseSummaries* summaries,
                                std::uint32_t tile, std::uint16_t* output) {
  constexpr float kScoreScale = 0.12751743082459868F;  // log2(e) / sqrt(128)
  const std::size_t dim = kSparseHeadDimension;
  const bool sparse = geometry.valid() && tile >= geometry.first_tile &&
                      tile < geometry.first_tile + geometry.tiles;
  const std::uint32_t sparse_tile = sparse ? tile - geometry.first_tile : 0U;
  for (std::uint32_t r = 0; r < kSparseQueryTile; ++r) {
    const std::uint32_t position = tile * kSparseQueryTile + r;
    if (position >= geometry.rows) {
      break;
    }
    const std::uint32_t source = SourceRow(order, position);
    const std::uint16_t* q = query.data() + source * dim;
    std::vector<float> result(dim, 0.0F);
    float maximum = -std::numeric_limits<float>::infinity();
    float sum = 0.0F;
    float scores[kSparseKeyTile];
    const auto online = [&](const auto& value_at) {
      float next = maximum;
      for (std::uint32_t j = 0; j < kSparseKeyTile; ++j) {
        next = std::max(next, scores[j]);
      }
      const float correction = std::exp2(maximum - next);
      float subtotal = 0.0F;
      float probability[kSparseKeyTile];
      for (std::uint32_t j = 0; j < kSparseKeyTile; ++j) {
        const float p = std::exp2(scores[j] - next);
        subtotal += p;
        probability[j] = Bf16(SparseFloatToBf16(p));
      }
      sum = sum * correction + subtotal;
      maximum = next;
      for (std::size_t d = 0; d < dim; ++d) {
        float accumulated = result[d] * correction;
        for (std::uint32_t j = 0; j < kSparseKeyTile; ++j) {
          if (probability[j] != 0.0F) {
            accumulated = std::fma(probability[j], value_at(j, d), accumulated);
          }
        }
        result[d] = accumulated;
      }
    };
    ForEachKeyTile(geometry, sparse, mask, sparse_tile, [&](std::uint32_t base) {
      for (std::uint32_t j = 0; j < kSparseKeyTile; ++j) {
        const std::uint32_t p = base + j;
        if (p >= geometry.rows) {
          scores[j] = -std::numeric_limits<float>::infinity();
          continue;
        }
        const std::uint32_t row = SourceRow(order, p);
        float score = 0.0F;
        for (std::size_t d = 0; d < dim; ++d) {
          score = std::fma(Bf16(q[d]), Bf16(key[row * dim + d]), score);
        }
        scores[j] = score * kScoreScale;
      }
      online([&](std::uint32_t j, std::size_t d) {
        const std::uint32_t p = base + j;
        return p < geometry.rows ? Bf16(value[SourceRow(order, p) * dim + d])
                                 : 0.0F;
      });
    });
    if (sparse && summaries != nullptr) {
      for (std::uint32_t base = 0; base < geometry.padded_blocks;
           base += kSparseKeyTile) {
        const std::uint32_t word =
            mask[static_cast<std::size_t>(sparse_tile) * geometry.words +
                 base / 32U];
        const std::uint32_t valid =
            geometry.blocks - base >= 32U
                ? 0xffffffffU
                : ((1U << (geometry.blocks - base)) - 1U);
        if ((~word & valid) == 0U) {
          continue;
        }
        for (std::uint32_t j = 0; j < kSparseKeyTile; ++j) {
          const std::uint32_t block = base + j;
          if (((valid >> j) & 1U) == 0U || ((word >> j) & 1U) != 0U) {
            scores[j] = -std::numeric_limits<float>::infinity();
            continue;
          }
          float score = 0.0F;
          for (std::size_t d = 0; d < dim; ++d) {
            score = std::fma(Bf16(q[d]), summaries->key[block * dim + d], score);
          }
          scores[j] = score * kScoreScale +
                      summaries->bias[block] * static_cast<float>(kLog2E);
        }
        online([&](std::uint32_t j, std::size_t d) {
          return summaries->value[(base + j) * dim + d];
        });
      }
    }
    const float reciprocal = 1.0F / sum;
    for (std::size_t d = 0; d < dim; ++d) {
      output[static_cast<std::size_t>(r) * dim + d] =
          SparseFloatToBf16(result[d] * reciprocal);
    }
  }
}

}  // namespace gufo::minimax_h3
