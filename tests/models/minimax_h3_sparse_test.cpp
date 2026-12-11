// MiniMax H3 block-sparse attention on the host (sparse_plan.hpp): settings
// and schedule, geometry and scratch, the Hilbert permutation (bijection and
// locality), Top-K routing determinism, the Reweight summaries against a
// straightforward FP64 formula, and the kernel's algorithm (host emulation)
// against an FP64 reference of the full sparse attention.
//
// Written with AI assistance (Claude Code).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include "src/models/minimax_h3/sparse_plan.hpp"

namespace {

namespace h3 = gufo::minimax_h3;

int failures = 0;

#define CHECK(condition)                                          \
  do {                                                            \
    if (!(condition)) {                                           \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                            \
      ++failures;                                                 \
    }                                                             \
  } while (false)

constexpr std::size_t kDim = h3::kSparseHeadDimension;

void TestConfigAndSchedule() {
  const auto defaults =
      h3::ParseSparseAttentionConfig(nullptr, nullptr, nullptr, nullptr, nullptr);
  CHECK(!defaults.enabled);
  CHECK(defaults.density == 0.1F);
  CHECK(defaults.warmup == 0.2);
  CHECK(defaults.dense_layers == 1);
  CHECK(defaults.summaries);
  const auto custom =
      h3::ParseSparseAttentionConfig("1", "0.25", "3", "2", "0");
  CHECK(custom.enabled);
  CHECK(custom.density == 0.25F);
  CHECK(custom.warmup == 3.0);
  CHECK(custom.dense_layers == 2);
  CHECK(!custom.summaries);
  const auto invalid =
      h3::ParseSparseAttentionConfig("maybe", "1.5", "-1", "x", "");
  CHECK(!invalid.enabled);
  CHECK(invalid.density == 0.1F);
  CHECK(invalid.warmup == 0.2);
  CHECK(invalid.dense_layers == 1);

  // The job's choice (request option and server switch, 2.2.27) and the
  // environment's override.
  CHECK(h3::ParseSparseAttentionConfig(nullptr, nullptr, nullptr, nullptr,
                                       nullptr, true)
            .enabled);
  CHECK(!h3::ParseSparseAttentionConfig("0", nullptr, nullptr, nullptr,
                                        nullptr, true)
             .enabled);
  CHECK(h3::ParseSparseAttentionConfig("1", nullptr, nullptr, nullptr,
                                       nullptr, false)
            .enabled);
  CHECK(h3::ParseSparseAttentionConfig("", nullptr, nullptr, nullptr, nullptr,
                                       true)
            .enabled);
  CHECK(h3::ParseSparseAttentionConfig("maybe", nullptr, nullptr, nullptr,
                                       nullptr, true)
            .enabled);
  const auto tuned =
      h3::ParseSparseAttentionConfig(nullptr, "0.2", "4", "0", nullptr, true);
  CHECK(tuned.enabled && tuned.density == 0.2F && tuned.warmup == 4.0 &&
        tuned.dense_layers == 0);
  CHECK(h3::ParseSparseAttentionSwitch("on") == std::optional<bool>(true));
  CHECK(h3::ParseSparseAttentionSwitch("1") == std::optional<bool>(true));
  CHECK(h3::ParseSparseAttentionSwitch("off") == std::optional<bool>(false));
  CHECK(h3::ParseSparseAttentionSwitch("false") == std::optional<bool>(false));
  CHECK(!h3::ParseSparseAttentionSwitch("").has_value());
  CHECK(!h3::ParseSparseAttentionSwitch("On").has_value());
  CHECK(h3::SparseAttentionRequested(true, std::nullopt));
  CHECK(h3::SparseAttentionRequested(true, true));
  CHECK(!h3::SparseAttentionRequested(true, false));
  CHECK(!h3::SparseAttentionRequested(false, std::nullopt));
  CHECK(!h3::SparseAttentionRequested(false, true));

  h3::SparseAttentionConfig config;
  config.enabled = true;
  // ceil(0.2 x 19) = 4 (Spark's ratio mode); 8 steps -> 2; fixed count.
  CHECK(h3::SparseWarmupEvaluations(config, 19) == 4);
  CHECK(h3::SparseWarmupEvaluations(config, 8) == 2);
  CHECK(h3::SparseWarmupEvaluations(config, 10) == 2);
  config.warmup = 5.0;
  CHECK(h3::SparseWarmupEvaluations(config, 8) == 5);
  CHECK(h3::SparseWarmupEvaluations(config, 3) == 3);
  config.warmup = 0.2;
  CHECK(!h3::SparseBlockActive(config, 1, 8, 5, 40000));   // warm-up
  CHECK(!h3::SparseBlockActive(config, 2, 8, 0, 40000));   // dense layer 0
  CHECK(h3::SparseBlockActive(config, 2, 8, 1, 40000));
  CHECK(!h3::SparseBlockActive(config, 2, 8, 1, 8191));    // short
  CHECK(h3::SparseBlockActive(config, 7, 8, 49, 8192));
  config.enabled = false;
  CHECK(!h3::SparseBlockActive(config, 7, 8, 49, 40000));
}

void TestGeometry() {
  // 37,716 rows with 5,460 context rows (a 1344x768 film job).
  const auto g = h3::MakeSparseGeometry(37716, 56, 5460, 0.1F);
  CHECK(g.valid());
  CHECK(g.key_begin == 5472);
  CHECK(g.blocks == (37716 - 5472) / 64);
  CHECK(g.tail_begin() <= g.rows && g.rows - g.tail_begin() < 64);
  CHECK(g.padded_blocks % 32 == 0 && g.padded_blocks >= g.blocks);
  CHECK(g.first_tile * 128 >= g.key_begin);
  CHECK((g.first_tile + g.tiles) * 128 <= g.rows);
  CHECK(g.topk == static_cast<std::uint32_t>(std::lround(0.1 * g.blocks)));
  const auto full = h3::MakeSparseGeometry(37716, 56, 5460, 1.0F);
  CHECK(full.topk == full.blocks);
  const auto tiny = h3::MakeSparseGeometry(37716, 56, 5460, 1.0e-6F);
  CHECK(tiny.topk == 1);
  CHECK(!h3::MakeSparseGeometry(1000, 56, 990, 0.1F).valid());
  CHECK(!h3::MakeSparseGeometry(1000, 56, 1000, 0.1F).valid());
  const auto layout = h3::MakeSparseScratchLayout(g);
  CHECK(layout.bytes > 0);
  CHECK(layout.bytes <= h3::SparseScratchBytesBound(37716, 56));
  CHECK(layout.summary_bias + 56ULL * g.padded_blocks * 4 <= layout.bytes);
  // The scratch fits the dead output-projection region of the native path
  // (rows x 5376 BF16) at film sizes.
  for (const std::size_t rows : {32768U, 37716U, 60000U, 131072U}) {
    CHECK(h3::SparseScratchBytesBound(rows, 56) <= rows * 5376U * 2U);
  }
  CHECK(h3::SparseAttentionDeviceBytes(37716) == 37716ULL * 8U);
  std::cout << "film geometry: blocks " << g.blocks << ", sparse tiles "
            << g.tiles << ", topk " << g.topk << ", scratch "
            << layout.bytes / (1 << 20) << " MiB\n";
}

void TestHilbert() {
  // Full cube: every step of the curve moves to a face neighbour.
  {
    const auto order = h3::HilbertOrder3D(16, 16, 16);
    CHECK(order.size() == 4096);
    std::vector<std::uint32_t> sorted = order;
    std::sort(sorted.begin(), sorted.end());
    for (std::uint32_t i = 0; i < sorted.size(); ++i) {
      CHECK(sorted[i] == i);
      if (sorted[i] != i) break;
    }
    int jumps = 0;
    for (std::size_t i = 1; i < order.size(); ++i) {
      const int a = static_cast<int>(order[i - 1]);
      const int b = static_cast<int>(order[i]);
      const int distance = std::abs(a / 256 - b / 256) +
                           std::abs(a / 16 % 16 - b / 16 % 16) +
                           std::abs(a % 16 - b % 16);
      jumps += distance != 1 ? 1 : 0;
    }
    CHECK(jumps == 0);
    // Distances of the cube's points are a permutation of 0..n-1.
    std::set<std::uint64_t> distances;
    for (std::uint32_t t = 0; t < 4; ++t)
      for (std::uint32_t h = 0; h < 4; ++h)
        for (std::uint32_t w = 0; w < 4; ++w)
          distances.insert(h3::HilbertDistance3D(t, h, w, 2));
    CHECK(distances.size() == 64 && *distances.rbegin() == 63);
  }
  // A film-like grid (frames 5, 24 x 42 patches): a bijection whose 64-token
  // blocks are far more compact than raster blocks.
  const int frames = 5, height = 24, width = 42;
  const auto order = h3::HilbertOrder3D(frames, height, width);
  CHECK(order.size() == static_cast<std::size_t>(frames * height * width));
  std::vector<std::uint8_t> seen(order.size(), 0);
  bool bijection = true;
  for (const std::uint32_t id : order) {
    bijection = bijection && id < seen.size() && seen[id] == 0;
    if (id < seen.size()) seen[id] = 1;
  }
  CHECK(bijection);
  // Mean distance of a block's tokens to the block centroid.
  const auto extent = [&](const auto& ids) {
    double total = 0.0;
    std::size_t blocks = 0;
    for (std::size_t first = 0; first + 64 <= ids.size(); first += 64) {
      double centre[3] = {0.0, 0.0, 0.0};
      std::vector<std::array<double, 3>> points;
      for (std::size_t i = first; i < first + 64; ++i) {
        const int id = static_cast<int>(ids[i]);
        const std::array<double, 3> c = {double(id / (height * width)),
                                         double(id / width % height),
                                         double(id % width)};
        points.push_back(c);
        for (int axis = 0; axis < 3; ++axis) centre[axis] += c[axis] / 64.0;
      }
      double spread = 0.0;
      for (const auto& c : points)
        spread += std::sqrt((c[0] - centre[0]) * (c[0] - centre[0]) +
                            (c[1] - centre[1]) * (c[1] - centre[1]) +
                            (c[2] - centre[2]) * (c[2] - centre[2]));
      total += spread / 64.0;
      ++blocks;
    }
    return total / static_cast<double>(blocks);
  };
  std::vector<std::uint32_t> raster(order.size());
  std::iota(raster.begin(), raster.end(), 0U);
  const double hilbert_extent = extent(order);
  const double raster_extent = extent(raster);
  std::cout << "mean distance to the 64-block centroid: hilbert "
            << hilbert_extent << ", raster " << raster_extent << '\n';
  CHECK(hilbert_extent * 2.0 < raster_extent);
  CHECK(hilbert_extent < 6.0);

  // Row order: context untouched, video permuted, inverse consistent.
  const std::size_t context = 1000;
  const auto rows = h3::SparseRowOrder(context + order.size(), context, frames,
                                       height, width);
  CHECK(rows.size() == context + order.size());
  for (std::size_t p = 0; p < context; ++p) {
    CHECK(rows[p] == p);
    if (rows[p] != p) break;
  }
  CHECK(rows[context] == context + order[0]);
  const auto position = h3::InvertRowOrder(rows);
  CHECK(position.size() == rows.size());
  bool inverse = true;
  for (std::size_t p = 0; p < rows.size(); ++p)
    inverse = inverse && position[rows[p]] == p;
  CHECK(inverse);
  CHECK(h3::SparseRowOrder(context + order.size() + 1, context, frames, height,
                           width)
            .empty());
  CHECK(h3::InvertRowOrder(std::vector<std::uint32_t>{0, 0}).empty());
}

void TestTopK() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> scores = {1.0F, 3.0F, 3.0F, -2.0F, nan,
                                     3.0F, 0.5F, 2.0F};
  const auto two = h3::SparseTopKMask(scores, 2);
  CHECK(two.size() == 1 && two[0] == ((1U << 1) | (1U << 2)));  // ties: low
  const auto four = h3::SparseTopKMask(scores, 4);
  CHECK(four[0] == ((1U << 1) | (1U << 2) | (1U << 5) | (1U << 7)));
  const auto all = h3::SparseTopKMask(scores, 8);
  CHECK(all[0] == 0xffU);
  // All equal (and NaN as -inf): the lowest indices win.
  const std::vector<float> flat(70, 0.25F);
  const auto low = h3::SparseTopKMask(flat, 33);
  CHECK(low.size() == 3 && low[0] == 0xffffffffU && low[1] == 1U && low[2] == 0U);
  std::vector<float> with_nan(40, nan);
  with_nan[39] = -1.0e30F;
  const auto picked = h3::SparseTopKMask(with_nan, 1);
  CHECK(picked[1] == (1U << 7));
  // Exactly topk bits for random scores, repeatable.
  std::mt19937 random(7);
  std::normal_distribution<float> normal;
  std::vector<float> noisy(300);
  for (float& value : noisy) value = normal(random);
  const auto first = h3::SparseTopKMask(noisy, 30);
  const auto second = h3::SparseTopKMask(noisy, 30);
  CHECK(first == second);
  int bits = 0;
  for (const std::uint32_t word : first) bits += std::popcount(word);
  CHECK(bits == 30);
}

std::uint16_t RandomBf16(std::mt19937& random, float scale) {
  std::normal_distribution<float> normal(0.0F, scale);
  return h3::SparseFloatToBf16(normal(random));
}

// Synthetic head with local structure: video features vary smoothly with the
// (frame, row, column) position so nearby tokens attend to each other.
struct Head {
  std::vector<std::uint16_t> query, key, value;
};

Head MakeHead(std::size_t context, int frames, int height, int width,
              unsigned seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
  const std::size_t rows = context + std::size_t(frames) * height * width;
  Head head;
  head.query.resize(rows * kDim);
  head.key.resize(rows * kDim);
  head.value.resize(rows * kDim);
  std::vector<float> frequency(kDim * 3), phase(kDim);
  for (float& f : frequency) f = 0.6F * uniform(random);
  for (float& p : phase) p = 3.14159265F * uniform(random);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t d = 0; d < kDim; ++d) {
      float q = 0.0F, k = 0.0F;
      if (row < context) {
        q = 0.5F * uniform(random);
        k = 0.5F * uniform(random);
      } else {
        const std::size_t id = row - context;
        const float t = float(id / (height * width));
        const float y = float(id / width % height);
        const float x = float(id % width);
        const float base = std::cos(frequency[d * 3] * t +
                                    frequency[d * 3 + 1] * y +
                                    frequency[d * 3 + 2] * x + phase[d]);
        q = 0.8F * base + 0.2F * uniform(random);
        k = 0.8F * base + 0.3F * uniform(random);
      }
      head.query[row * kDim + d] = h3::SparseFloatToBf16(q);
      head.key[row * kDim + d] = h3::SparseFloatToBf16(k);
      head.value[row * kDim + d] = RandomBf16(random, 1.0F);
    }
  }
  return head;
}

void TestRoutingDeterminism() {
  const Head head = MakeHead(300, 3, 16, 16, 11);
  const std::size_t rows = 300 + 3 * 16 * 16;
  const auto order = h3::SparseRowOrder(rows, 300, 3, 16, 16);
  const auto g = h3::MakeSparseGeometry(rows, 1, 300, 0.2F);
  CHECK(g.valid());
  const auto first = h3::SparseRouteHead(g, order, head.query, head.key);
  const auto second = h3::SparseRouteHead(g, order, head.query, head.key);
  CHECK(first == second);
  CHECK(first.size() == std::size_t(g.tiles) * g.words);
  for (std::uint32_t tile = 0; tile < g.tiles; ++tile) {
    int bits = 0;
    for (std::uint32_t w = 0; w < g.words; ++w)
      bits += std::popcount(first[tile * g.words + w]);
    CHECK(bits == static_cast<int>(g.topk));
  }
  // Locality: a tile's own key blocks are usually among its selection.
  int own = 0, total = 0;
  for (std::uint32_t tile = 0; tile < g.tiles; ++tile) {
    const std::uint32_t first_block =
        ((g.first_tile + tile) * 128 - g.key_begin) / 64;
    for (std::uint32_t b = first_block; b < first_block + 2 && b < g.blocks;
         ++b) {
      ++total;
      own += (first[tile * g.words + b / 32] >> (b % 32)) & 1U;
    }
  }
  std::cout << "routing keeps " << own << " of " << total
            << " own blocks at density 0.2\n";
  CHECK(own * 2 > total);
}

void TestSummaries() {
  const Head head = MakeHead(200, 2, 16, 16, 21);
  const std::size_t rows = 200 + 2 * 16 * 16;
  const auto order = h3::SparseRowOrder(rows, 200, 2, 16, 16);
  const auto g = h3::MakeSparseGeometry(rows, 1, 200, 0.25F);
  const auto summaries =
      h3::SparseSummariesHead(g, order, head.query, head.key, head.value);
  CHECK(summaries.key.size() == g.padded_blocks * kDim);
  // FP64 anchor from all video queries.
  std::vector<double> anchor(kDim, 0.0);
  for (std::size_t row = 200; row < rows; ++row)
    for (std::size_t d = 0; d < kDim; ++d)
      anchor[d] += h3::SparseBf16ToFloat(head.query[row * kDim + d]);
  double anchor_error = 0.0;
  for (std::size_t d = 0; d < kDim; ++d) {
    anchor[d] /= double(rows - 200);
    anchor_error = std::max(anchor_error,
                            std::abs(anchor[d] - summaries.anchor[d]));
  }
  CHECK(anchor_error < 1.0e-2);
  const double scale = 1.0 / std::sqrt(double(kDim));
  double key_error = 0.0, value_error = 0.0, bias_error = 0.0, mass_error = 0.0;
  for (std::uint32_t block = 0; block < g.blocks; ++block) {
    // Straightforward FP64 formula with the stored (BF16) anchor.
    std::vector<double> logits(64);
    double maximum = -1.0e300;
    for (std::uint32_t r = 0; r < 64; ++r) {
      const std::uint32_t row = order[g.key_begin + block * 64 + r];
      double logit = 0.0;
      for (std::size_t d = 0; d < kDim; ++d)
        logit += double(summaries.anchor[d]) *
                 h3::SparseBf16ToFloat(head.key[row * kDim + d]);
      logits[r] = logit * scale;
      maximum = std::max(maximum, logits[r]);
    }
    double denominator = 0.0;
    for (const double logit : logits) denominator += std::exp(logit - maximum);
    const double lse = maximum + std::log(denominator);
    double shift = 0.0;
    for (std::size_t d = 0; d < kDim; ++d) {
      double ak = 0.0, av = 0.0;
      for (std::uint32_t r = 0; r < 64; ++r) {
        const std::uint32_t row = order[g.key_begin + block * 64 + r];
        const double p = std::exp(logits[r] - lse);
        ak += p * h3::SparseBf16ToFloat(head.key[row * kDim + d]);
        av += p * h3::SparseBf16ToFloat(head.value[row * kDim + d]);
      }
      key_error = std::max(key_error,
                           std::abs(ak - summaries.key[block * kDim + d]));
      value_error = std::max(value_error,
                             std::abs(av - summaries.value[block * kDim + d]));
      shift += double(summaries.anchor[d]) * summaries.key[block * kDim + d];
    }
    const double bias = lse - shift * scale;
    bias_error = std::max(bias_error, std::abs(bias - summaries.bias[block]));
    // At q = anchor the virtual key carries the block's exact mass:
    // exp(a.ak/sqrt(d) + lm) = sum_j exp(a.k_j/sqrt(d)).
    mass_error = std::max(
        mass_error, std::abs(shift * scale + summaries.bias[block] - lse));
  }
  std::cout << "summaries: |ak| " << key_error << ", |av| " << value_error
            << ", |lm| " << bias_error << ", mass " << mass_error << '\n';
  CHECK(key_error < 1.0e-2);
  CHECK(value_error < 1.0e-2);
  CHECK(bias_error < 1.0e-3);
  CHECK(mass_error < 1.0e-3);
  for (std::uint32_t block = g.blocks; block < g.padded_blocks; ++block)
    CHECK(summaries.key[block * kDim] == 0.0F);
}

struct Errors {
  double max_abs{0.0};
  double sum_sq_error{0.0};
  double sum_sq_reference{0.0};
  void Add(double value, double reference) {
    max_abs = std::max(max_abs, std::abs(value - reference));
    sum_sq_error += (value - reference) * (value - reference);
    sum_sq_reference += reference * reference;
  }
  double relative() const {
    return std::sqrt(sum_sq_error / std::max(sum_sq_reference, 1.0e-300));
  }
};

// 2 heads, 1,024 context rows + 4,096 video rows (4 x 32 x 32).
void TestFullAttention() {
  constexpr std::size_t kContext = 1024;
  constexpr int kFrames = 4, kHeight = 32, kWidth = 32;
  const std::size_t rows = kContext + std::size_t(kFrames) * kHeight * kWidth;
  const auto order =
      h3::SparseRowOrder(rows, kContext, kFrames, kHeight, kWidth);
  CHECK(order.size() == rows);
  for (const float density : {1.0F, 0.2F, 0.1F}) {
    const auto g = h3::MakeSparseGeometry(rows, 2, kContext, density);
    CHECK(g.valid());
    Errors emulation, versus_dense;
    bool identity_bitwise = true;
    for (unsigned head_index = 0; head_index < 2; ++head_index) {
      const Head head =
          MakeHead(kContext, kFrames, kHeight, kWidth, 100 + head_index);
      const auto mask = h3::SparseRouteHead(g, order, head.query, head.key);
      const auto summaries =
          h3::SparseSummariesHead(g, order, head.query, head.key, head.value);
      const h3::SparseSummaries* virtual_keys =
          g.topk < g.blocks ? &summaries : nullptr;
      std::vector<std::uint16_t> tile_output(128 * kDim);
      std::vector<std::uint16_t> dense_output(128 * kDim);
      std::vector<double> reference(kDim), dense(kDim);
      // Every second sparse tile plus the dense (context) tiles.
      for (std::uint32_t tile = 0; tile * 128 < rows; ++tile) {
        const bool sparse =
            tile >= g.first_tile && tile < g.first_tile + g.tiles;
        if (sparse && tile % 2 != 0) continue;
        h3::SparseAttentionEmulateTile(g, order, head.query, head.key,
                                       head.value, mask, virtual_keys, tile,
                                       tile_output.data());
        if (density == 1.0F && tile % 4 == 0) {
          // Identity order + density 1 is the dense kernel, bit for bit.
          const h3::SparseGeometry dense_geometry =
              h3::MakeSparseGeometry(rows, 2, kContext, 1.0F);
          const auto all = h3::SparseRouteHead(dense_geometry, {}, head.query,
                                               head.key);
          std::vector<std::uint16_t> identity(128 * kDim);
          h3::SparseAttentionEmulateTile(dense_geometry, {}, head.query,
                                         head.key, head.value, all, nullptr,
                                         tile, identity.data());
          h3::SparseGeometry none = dense_geometry;
          none.tiles = 0;  // every tile dense
          h3::SparseAttentionEmulateTile(none, {}, head.query, head.key,
                                         head.value, {}, nullptr, tile,
                                         dense_output.data());
          identity_bitwise = identity_bitwise && identity == dense_output;
        }
        for (std::uint32_t r = 0; r < 128; r += 7) {
          const std::uint32_t position = tile * 128 + r;
          if (position >= rows) break;
          h3::SparseAttentionReferenceRow(g, order, head.query, head.key,
                                          head.value, mask, virtual_keys,
                                          position, reference.data());
          h3::SparseGeometry none = g;
          none.tiles = 0;
          h3::SparseAttentionReferenceRow(none, order, head.query, head.key,
                                          head.value, {}, nullptr, position,
                                          dense.data());
          for (std::size_t d = 0; d < kDim; ++d) {
            emulation.Add(
                h3::SparseBf16ToFloat(tile_output[r * kDim + d]),
                reference[d]);
            versus_dense.Add(reference[d], dense[d]);
          }
        }
      }
    }
    std::cout << "density " << density << ": emulation vs FP64 sparse max "
              << emulation.max_abs << " rel " << emulation.relative()
              << "; FP64 sparse vs dense rel " << versus_dense.relative()
              << '\n';
    CHECK(emulation.max_abs < 2.0e-2);
    CHECK(emulation.relative() < 1.0e-2);
    if (density == 1.0F) {
      CHECK(identity_bitwise);
      CHECK(versus_dense.max_abs < 1.0e-9);
    } else {
      CHECK(versus_dense.relative() < 0.8);
    }
  }
}

// Summaries off: the non-selected blocks simply drop out (Spark without
// Reweight); the reference and emulation still agree.
void TestWithoutSummaries() {
  constexpr std::size_t kContext = 512;
  const std::size_t rows = kContext + 2 * 16 * 32;
  const auto order = h3::SparseRowOrder(rows, kContext, 2, 16, 32);
  const auto g = h3::MakeSparseGeometry(rows, 1, kContext, 0.25F);
  const Head head = MakeHead(kContext, 2, 16, 32, 5);
  const auto mask = h3::SparseRouteHead(g, order, head.query, head.key);
  Errors errors;
  std::vector<std::uint16_t> output(128 * kDim);
  std::vector<double> reference(kDim);
  for (std::uint32_t tile = g.first_tile; tile < g.first_tile + g.tiles;
       ++tile) {
    h3::SparseAttentionEmulateTile(g, order, head.query, head.key, head.value,
                                   mask, nullptr, tile, output.data());
    for (std::uint32_t r = 0; r < 128; r += 9) {
      h3::SparseAttentionReferenceRow(g, order, head.query, head.key,
                                      head.value, mask, nullptr,
                                      tile * 128 + r, reference.data());
      for (std::size_t d = 0; d < kDim; ++d)
        errors.Add(h3::SparseBf16ToFloat(output[r * kDim + d]), reference[d]);
    }
  }
  CHECK(errors.max_abs < 2.0e-2);
}

}  // namespace

int main() {
  TestConfigAndSchedule();
  TestGeometry();
  TestHilbert();
  TestTopK();
  TestRoutingDeterminism();
  TestSummaries();
  TestFullAttention();
  TestWithoutSummaries();
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "minimax_h3_sparse_test passed\n";
  return 0;
}
