// Written with AI assistance (Claude Code).
// LongCat-Video-Avatar memory plan (src/models/wan22/longcat_memory.hpp):
// the arena cursor (views while they fit, own allocations past the end,
// measuring adds the same spans), the DiT activation sizes, the clean-cache
// budget decision and the arena size of the 832x480 job (3 segments of 93
// frames, 13 condition frames).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/models/wan22/longcat_memory.hpp"

namespace {

namespace wan22 = gufo::models::wan22;
namespace lm = gufo::models::wan22::longcat_memory;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL wan22_longcat_memory_test: " << message << '\n';
    std::exit(1);
  }
}

struct FakeBuffer {
  void* data{nullptr};
  std::size_t bytes{0};
  bool owned{false};
  void View(void* d, std::size_t b) {
    data = d;
    bytes = b;
    owned = false;
  }
  bool Allocate(std::size_t b, std::string*) {
    data = reinterpret_cast<void*>(std::uintptr_t{1});
    bytes = b;
    owned = true;
    return true;
  }
};

void TestCursor() {
  alignas(256) static std::byte block[4096];
  const wan22::DeviceArena arena{block, sizeof(block)};
  wan22::ArenaCursor cursor(&arena, false);
  FakeBuffer a, b, c, d;
  Check(cursor.Take(a, 100, nullptr) && !a.owned && a.data == block &&
            a.bytes == 256,
        "small buffer is a 256-byte view at offset 0");
  Check(cursor.Take(b, 1000, nullptr) && !b.owned &&
            b.data == block + 256 && b.bytes == 1000,
        "next view follows at a 256-byte boundary");
  Check(cursor.used() == 256 + 1024, "used counts spans");
  Check(cursor.Take(c, 2816, nullptr) && !c.owned && cursor.used() == 4096,
        "a buffer that exactly fills the arena is a view");
  Check(cursor.Take(d, 1, nullptr) && d.owned,
        "past the end: own allocation");
  Check(cursor.used() == 4096, "own allocations are not counted");

  wan22::ArenaCursor measure(nullptr, true);
  FakeBuffer m;
  Check(measure.Take(m, 100, nullptr) && measure.Take(m, 1000, nullptr) &&
            m.data == nullptr,
        "measuring touches no buffer");
  Check(measure.used() == 256 + 1024, "measuring adds the same spans");

  wan22::ArenaCursor none(nullptr, false);
  FakeBuffer o;
  Check(none.Take(o, 10, nullptr) && o.owned, "no arena: own allocations");

  wan22::ArenaCursor later(&arena, false, 3840);
  FakeBuffer p, q;
  Check(later.Take(p, 256, nullptr) && !p.owned && p.data == block + 3840,
        "a cursor can start after earlier buffers");
  Check(later.Take(q, 256, nullptr) && q.owned, "and still stops at the end");
}

void TestShapes() {
  // 832x480: latent 104x60, 52x30 = 1560 tokens per latent frame.
  const lm::Shape first = lm::PassShape(24, 60, 104, 1);
  Check(first.tokens == 37440 && first.clean == 1560 && first.rows == 35880,
        "first segment: 24 latent frames, 1 clean");
  const lm::Shape next = lm::PassShape(25, 60, 104, 5);
  Check(next.tokens == 39000 && next.clean == 7800 && next.rows == 31200,
        "continuation: ref + 24 latent frames, 5 clean");
  const auto sizes = lm::ActivationSizes(37440, 35880, 24);
  Check(sizes[2] == 35880ULL * 4096 * 4, "hidden FP32 [rows, 4096]");
  Check(sizes[4] == 35880ULL * 3 * 4096 * 2, "linear holds qkv of the rows");
  Check(sizes[8] == (37440ULL + 64) * 4096 * 2, "packed values, padded");
  Check(sizes[10] == 8192ULL * 11008 * 2, "FFN chunk of 8192 rows");
  Check(lm::PaddedRows(37441) == 37472 && lm::PaddedRows(32) == 32,
        "key padding to 32");
}

void TestCleanBudget() {
  constexpr std::size_t kBudget = std::size_t{2} << 30U;
  Check(lm::CacheAllLayers(true, 1560, 48, kBudget),
        "832x480 first segment caches all layers (1.23 GB)");
  Check(!lm::CacheAllLayers(true, 7800, 48, kBudget),
        "832x480 continuation does not (6.1 GB)");
  Check(lm::CacheAllLayers(true, 1950, 48, kBudget),
        "416x240 continuation caches all layers (1.53 GB)");
  Check(!lm::CacheAllLayers(false, 1560, 48, kBudget),
        "no reuse: interleaved");
  Check(lm::CacheAllLayers(true, 7800, 48, SIZE_MAX), "no limit: cached");
  Check(lm::CleanElements(7800, 48, false) == 7800ULL * 4096,
        "interleaved keeps one layer");
  Check(lm::CleanElements(1560, 48, true) == 48ULL * 1560 * 4096,
        "cached keeps all layers");
  Check(lm::ParkedBytes(7800, false) == 7800ULL * 4096 * 4 &&
            lm::ParkedBytes(1560, true) == 0,
        "only the interleaved mode parks a residual stream");
}

double Gb(std::size_t bytes) { return static_cast<double>(bytes) / 1e9; }

void TestArena832() {
  constexpr std::size_t kBudget = std::size_t{2} << 30U;
  const lm::Shape first = lm::PassShape(24, 60, 104, 1);
  const lm::Shape next = lm::PassShape(25, 60, 104, 5);
  const std::size_t a = lm::DitArenaBytes(first, 48, true, kBudget);
  const std::size_t b = lm::DitArenaBytes(next, 48, true, kBudget);
  std::size_t activations = 0;
  for (std::size_t s : lm::ActivationSizes(37440, 35880, 24))
    activations += s;
  // Before: activations + all-layer clean cache of the continuation.
  std::size_t old_next = 0;
  for (std::size_t s : lm::ActivationSizes(39000, 31200, 25))
    old_next += s;
  old_next += 2 * lm::CleanElements(7800, 48, true) * 2;
  std::cout << "832x480 DiT activations (segment 1) " << Gb(activations)
            << " GB; arena segment 1 " << Gb(a) << " GB, continuation "
            << Gb(b) << " GB; continuation before (all-layer cache) "
            << Gb(old_next) << " GB\n";
  Check(a > activations && a < activations + 1300000000ULL,
        "segment 1: activations + 1.23 GB clean cache");
  Check(b < a, "the interleaved continuation needs less than segment 1");
  Check(std::max(a, b) < 5200000000ULL, "DiT arena below 5.2 GB");
  Check(old_next > 9500000000ULL, "the old continuation needed > 9.5 GB");
  const std::size_t unlimited = lm::DitArenaBytes(next, 48, true, SIZE_MAX);
  Check(unlimited > 9500000000ULL, "without a budget it is the old size");
}

}  // namespace

int main() {
  TestCursor();
  TestShapes();
  TestCleanBudget();
  TestArena832();
  std::cout << "wan22_longcat_memory_test: ok\n";
  return 0;
}
