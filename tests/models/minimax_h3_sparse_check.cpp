// Written with AI assistance (Claude Code).
// GPU check of the MiniMax H3 block-sparse attention (sparse_attention.hip)
// against the dense projection-attention kernel on synthetic data. Video
// rows get smooth position features (nearby tokens attend to each other),
// context rows random ones; values are random. For each shape:
//   (a) dense kernel (LaunchProjectionAttention), timed;
//   (b) sparse kernel, density 1, identity order, no summaries: must be
//       byte-identical to (a);
//   (c) density 1 with the Hilbert order: max abs error against (a);
//   (d) densities 0.2 and 0.1 (with summaries, and 0.1 without): error
//       against (a) and timing;
//   (e) density 0.1: sampled rows of two heads against the FP64 sparse
//       reference with the kernel's own routing (kernel correctness).
// Manual tool: needs a gfx1151 device, allocates only its own buffers and
// prints their size before allocating.
//
//   minimax_h3_sparse_check film [--heads N] [--repeats N]
//       the 37,716-row film shape (5,460 context rows + 8 x 48 x 84 video)
//       and a 57,876-row one (13 latent frames)
//   minimax_h3_sparse_check <context rows> <frames> <patch rows> <patch cols>
//       [--heads N] [--repeats N]
// Exit status: 0 all checks passed, 1 a check failed, 2 usage or HIP error.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/sparse_attention.hip.hpp"
#include "src/models/minimax_h3/sparse_plan.hpp"

namespace {

namespace h3 = gufo::minimax_h3;
namespace ops = gufo::minimax_h3::dit_ops;

constexpr std::size_t kDim = 128;

struct Shape {
  std::size_t context{0};
  int frames{0};
  int height{0};
  int width{0};
  std::size_t rows() const {
    return context + std::size_t(frames) * height * width;
  }
};

bool Ok(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what,
                 hipGetErrorString(status));
    return false;
  }
  return true;
}

std::uint64_t Mix(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}

// Deterministic uniform value in [-1, 1).
float Uniform(std::uint64_t a, std::uint64_t b, std::uint64_t c,
              std::uint64_t d) {
  const std::uint64_t x = Mix(Mix(Mix(Mix(a) ^ b) ^ c) ^ d);
  return float((x >> 40U) * (1.0 / 8388608.0)) - 1.0F;
}

template<typename Function>
void ParallelFor(std::size_t count, Function function) {
  const std::size_t threads =
      std::max<std::size_t>(1, std::min<std::size_t>(
                                   std::thread::hardware_concurrency(), 16));
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (std::size_t i = t; i < count; i += threads) function(i);
    });
  }
  for (std::thread& thread : pool) thread.join();
}

// One head's synthetic Q or K ([rows][128] BF16, source row order).
void MakeFeatures(const Shape& shape, std::uint32_t head, bool is_key,
                  std::vector<std::uint16_t>* out) {
  const std::size_t rows = shape.rows();
  out->resize(rows * kDim);
  std::vector<float> frequency(kDim * 3), phase(kDim);
  for (std::size_t d = 0; d < kDim; ++d) {
    for (int axis = 0; axis < 3; ++axis)
      frequency[d * 3 + axis] = 0.6F * Uniform(1, head, d, axis);
    phase[d] = 3.14159265F * Uniform(2, head, d, 0);
  }
  const float amplitude = 0.9F + 0.3F * Uniform(3, head, 0, 0);
  const std::size_t plane = std::size_t(shape.height) * shape.width;
  ParallelFor(rows, [&](std::size_t row) {
    for (std::size_t d = 0; d < kDim; ++d) {
      const float noise = Uniform(is_key ? 5 : 4, head, row, d);
      float value;
      if (row < shape.context) {
        value = 0.5F * noise;
      } else {
        const std::size_t id = row - shape.context;
        const float t = float(id / plane);
        const float y = float(id / shape.width % shape.height);
        const float x = float(id % shape.width);
        const float base =
            std::cos(frequency[d * 3] * t + frequency[d * 3 + 1] * y +
                     frequency[d * 3 + 2] * x + phase[d]);
        value = amplitude * base + (is_key ? 0.3F : 0.2F) * noise;
      }
      (*out)[row * kDim + d] = h3::SparseFloatToBf16(value);
    }
  });
}

float ValueAt(std::uint32_t head, std::size_t row, std::size_t d) {
  return Uniform(6, head, row, d);
}

// One head's values: row-major [rows][128] (host reference).
void MakeValues(const Shape& shape, std::uint32_t head,
                std::vector<std::uint16_t>* out) {
  const std::size_t rows = shape.rows();
  out->resize(rows * kDim);
  ParallelFor(rows, [&](std::size_t row) {
    for (std::size_t d = 0; d < kDim; ++d)
      (*out)[row * kDim + d] = h3::SparseFloatToBf16(ValueAt(head, row, d));
  });
}

// One head's packed values [128][padded rows], column p = row order[p].
void MakePackedValues(const Shape& shape, std::uint32_t head,
                      const std::vector<std::uint32_t>* order,
                      std::vector<std::uint16_t>* out) {
  const std::size_t rows = shape.rows();
  const std::size_t padded = (rows + 31U) & ~std::size_t(31U);
  out->assign(padded * kDim, 0);
  ParallelFor(kDim, [&](std::size_t d) {
    for (std::size_t p = 0; p < rows; ++p) {
      const std::size_t row = order != nullptr ? (*order)[p] : p;
      (*out)[d * padded + p] = h3::SparseFloatToBf16(ValueAt(head, row, d));
    }
  });
}

struct Device {
  std::uint16_t* query{nullptr};
  std::uint16_t* key{nullptr};
  std::uint16_t* value{nullptr};
  std::uint16_t* dense{nullptr};
  std::uint16_t* sparse{nullptr};
  std::uint32_t* order{nullptr};
  void* scratch{nullptr};
  std::size_t scratch_bytes{0};
  ~Device() {
    for (void* pointer : {static_cast<void*>(query), static_cast<void*>(key),
                          static_cast<void*>(value), static_cast<void*>(dense),
                          static_cast<void*>(sparse),
                          static_cast<void*>(order), scratch})
      if (pointer != nullptr) (void)hipFree(pointer);
  }
};

struct Comparison {
  double max_abs{0.0};
  double sum_sq_error{0.0};
  double sum_sq_reference{0.0};
  bool identical{true};
  double relative() const {
    return std::sqrt(sum_sq_error / std::max(sum_sq_reference, 1.0e-300));
  }
};

// Output layout [heads*8][rows][16]: one head is 8*rows*16 contiguous.
bool Compare(const Device& device, std::size_t rows, std::uint32_t heads,
             Comparison* result) {
  const std::size_t elements = 8 * rows * 16;
  std::vector<std::uint16_t> a(elements), b(elements);
  *result = {};
  for (std::uint32_t head = 0; head < heads; ++head) {
    if (!Ok(hipMemcpy(a.data(), device.dense + head * elements,
                      elements * 2, hipMemcpyDeviceToHost),
            "read dense output") ||
        !Ok(hipMemcpy(b.data(), device.sparse + head * elements,
                      elements * 2, hipMemcpyDeviceToHost),
            "read sparse output"))
      return false;
    if (std::memcmp(a.data(), b.data(), elements * 2) != 0)
      result->identical = false;
    for (std::size_t i = 0; i < elements; ++i) {
      const double x = h3::SparseBf16ToFloat(a[i]);
      const double y = h3::SparseBf16ToFloat(b[i]);
      const double error = std::isfinite(y) ? std::abs(x - y) : 1.0e30;
      result->max_abs = std::max(result->max_abs, error);
      result->sum_sq_error += error * error;
      result->sum_sq_reference += x * x;
    }
  }
  return true;
}

struct Timing {
  double min_ms{0.0};
  double mean_ms{0.0};
};

template<typename Launch>
bool Time(int repeats, Launch launch, Timing* timing) {
  hipEvent_t start, stop;
  if (!Ok(hipEventCreate(&start), "event") || !Ok(hipEventCreate(&stop), "event"))
    return false;
  double total = 0.0, best = 1.0e300;
  bool ok = true;
  for (int r = 0; r < repeats && ok; ++r) {
    ok = Ok(hipEventRecord(start, nullptr), "record") && launch() &&
         Ok(hipEventRecord(stop, nullptr), "record") &&
         Ok(hipEventSynchronize(stop), "synchronize");
    float ms = 0.0F;
    ok = ok && Ok(hipEventElapsedTime(&ms, start, stop), "elapsed");
    total += ms;
    best = std::min(best, double(ms));
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  timing->min_ms = best;
  timing->mean_ms = total / std::max(repeats, 1);
  return ok;
}

int RunShape(const Shape& shape, std::uint32_t heads, int repeats) {
  const std::size_t rows = shape.rows();
  const std::size_t padded = (rows + 31U) & ~std::size_t(31U);
  const auto order = h3::SparseRowOrder(rows, shape.context, shape.frames,
                                        shape.height, shape.width);
  const h3::SparseGeometry geometry =
      h3::MakeSparseGeometry(rows, heads, shape.context, 0.1F);
  if (order.empty() || !geometry.valid()) {
    std::fprintf(stderr, "shape has no sparse tile\n");
    return 2;
  }
  const std::size_t qk_bytes = heads * rows * kDim * 2;
  const std::size_t value_bytes = heads * padded * kDim * 2;
  const std::size_t output_bytes = heads * rows * kDim * 2;
  const std::size_t scratch_bytes = h3::MakeSparseScratchLayout(geometry).bytes;
  const std::size_t total = 2 * qk_bytes + value_bytes + 2 * output_bytes +
                            rows * 4 + scratch_bytes;
  std::printf(
      "\n== rows %zu (context %zu, video %d x %d x %d), heads %u: %zu video "
      "blocks, %u sparse tiles\n"
      "   device allocation: %.1f MiB (Q %.1f, K %.1f, V %.1f, 2 outputs "
      "%.1f, order %.2f, scratch %.1f)\n",
      rows, shape.context, shape.frames, shape.height, shape.width, heads,
      std::size_t(geometry.blocks), geometry.tiles, total / 1048576.0,
      qk_bytes / 1048576.0, qk_bytes / 1048576.0, value_bytes / 1048576.0,
      2 * output_bytes / 1048576.0, rows * 4 / 1048576.0,
      scratch_bytes / 1048576.0);
  std::fflush(stdout);
  Device device;
  if (!Ok(hipMalloc(&device.query, qk_bytes), "allocate Q") ||
      !Ok(hipMalloc(&device.key, qk_bytes), "allocate K") ||
      !Ok(hipMalloc(&device.value, value_bytes), "allocate V") ||
      !Ok(hipMalloc(&device.dense, output_bytes), "allocate dense output") ||
      !Ok(hipMalloc(&device.sparse, output_bytes), "allocate sparse output") ||
      !Ok(hipMalloc(&device.order, rows * 4), "allocate order") ||
      !Ok(hipMalloc(&device.scratch, scratch_bytes), "allocate scratch"))
    return 2;
  device.scratch_bytes = scratch_bytes;
  const auto begin = std::chrono::steady_clock::now();
  std::vector<std::uint16_t> host;
  for (std::uint32_t head = 0; head < heads; ++head) {
    MakeFeatures(shape, head, false, &host);
    if (!Ok(hipMemcpy(device.query + head * rows * kDim, host.data(),
                      rows * kDim * 2, hipMemcpyHostToDevice),
            "upload Q"))
      return 2;
    MakeFeatures(shape, head, true, &host);
    if (!Ok(hipMemcpy(device.key + head * rows * kDim, host.data(),
                      rows * kDim * 2, hipMemcpyHostToDevice),
            "upload K"))
      return 2;
    MakePackedValues(shape, head, nullptr, &host);
    if (!Ok(hipMemcpy(device.value + head * padded * kDim, host.data(),
                      padded * kDim * 2, hipMemcpyHostToDevice),
            "upload V"))
      return 2;
  }
  if (!Ok(hipMemcpy(device.order, order.data(), rows * 4,
                    hipMemcpyHostToDevice),
          "upload order"))
    return 2;
  std::printf("   inputs ready in %.1f s\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            begin)
                  .count());

  int failures = 0;
  // (a) dense.
  Timing dense_time;
  if (!Time(repeats,
            [&] {
              ops::LaunchProjectionAttention(device.query, device.key,
                                             device.value, device.dense,
                                             std::uint32_t(rows), heads,
                                             nullptr);
              return Ok(hipGetLastError(), "dense attention");
            },
            &dense_time))
    return 2;
  const auto sparse_launch = [&](const std::uint32_t* order_device,
                                 float density, bool summaries) {
    ops::SparseAttentionLaunch launch{
        .query = device.query,
        .key = device.key,
        .packed_values = device.value,
        .output = device.sparse,
        .packed_output = true,
        .order = order_device,
        .rows = std::uint32_t(rows),
        .heads = heads,
        .video_begin = std::uint32_t(shape.context),
        .density = density,
        .summaries = summaries,
        .scratch = device.scratch,
        .scratch_bytes = device.scratch_bytes,
    };
    return ops::LaunchSparseAttention(launch, nullptr) &&
           Ok(hipGetLastError(), "sparse attention");
  };
  std::printf("   %-34s %10s %10s %12s %12s\n", "case", "min ms", "mean ms",
              "max abs", "rel L2");
  std::printf("   %-34s %10.2f %10.2f %12s %12s\n", "(a) dense", dense_time.min_ms,
              dense_time.mean_ms, "-", "-");
  // (b) identity order, density 1, no summaries.
  Timing time;
  Comparison comparison;
  if (!Time(1, [&] { return sparse_launch(nullptr, 1.0F, false); }, &time) ||
      !Ok(hipDeviceSynchronize(), "sparse (b)") ||
      !Compare(device, rows, heads, &comparison))
    return 2;
  std::printf("   %-34s %10.2f %10.2f %12.3g %12.3g  %s\n",
              "(b) d=1 identity, byte check", time.min_ms, time.mean_ms,
              comparison.max_abs, comparison.relative(),
              comparison.identical ? "IDENTICAL" : "DIFFERENT (FAIL)");
  failures += comparison.identical ? 0 : 1;

  // Values in Hilbert order for (c) to (e).
  for (std::uint32_t head = 0; head < heads; ++head) {
    MakePackedValues(shape, head, &order, &host);
    if (!Ok(hipMemcpy(device.value + head * padded * kDim, host.data(),
                      padded * kDim * 2, hipMemcpyHostToDevice),
            "upload ordered V"))
      return 2;
  }
  struct Case {
    const char* name;
    float density;
    bool summaries;
  };
  const Case cases[] = {{"(c) d=1 hilbert", 1.0F, true},
                        {"(d) d=0.2 hilbert + summaries", 0.2F, true},
                        {"(d) d=0.1 hilbert + summaries", 0.1F, true},
                        {"(d) d=0.1 hilbert, no summaries", 0.1F, false}};
  for (const Case& c : cases) {
    if (!Time(repeats,
              [&] { return sparse_launch(device.order, c.density, c.summaries); },
              &time) ||
        !Compare(device, rows, heads, &comparison))
      return 2;
    std::printf("   %-34s %10.2f %10.2f %12.3g %12.3g  x%.2f\n", c.name,
                time.min_ms, time.mean_ms, comparison.max_abs,
                comparison.relative(), dense_time.min_ms / time.min_ms);
    if (c.density == 1.0F && comparison.max_abs > 3.0e-2) {
      std::printf("   FAIL: density 1 differs from dense by more than 3e-2\n");
      ++failures;
    }
  }
  std::fflush(stdout);

  // (e) density 0.1 + summaries again; sampled rows of two heads against
  // the FP64 sparse reference with the kernel's routing.
  if (!sparse_launch(device.order, 0.1F, true) ||
      !Ok(hipDeviceSynchronize(), "sparse (e)"))
    return 2;
  const h3::SparseScratchLayout layout = h3::MakeSparseScratchLayout(geometry);
  std::vector<std::uint32_t> mask(std::size_t(geometry.tiles) * geometry.words);
  double worst = 0.0;
  std::size_t checked = 0;
  for (const std::uint32_t head : {0U, heads - 1U}) {
    if (!Ok(hipMemcpy(mask.data(),
                      static_cast<std::byte*>(device.scratch) + layout.mask +
                          std::size_t(head) * mask.size() * 4,
                      mask.size() * 4, hipMemcpyDeviceToHost),
            "read mask"))
      return 2;
    std::vector<std::uint16_t> query, key, value;
    MakeFeatures(shape, head, false, &query);
    MakeFeatures(shape, head, true, &key);
    MakeValues(shape, head, &value);
    const h3::SparseSummaries summaries =
        h3::SparseSummariesHead(geometry, order, query, key, value);
    const std::size_t elements = 8 * rows * 16;
    std::vector<std::uint16_t> output(elements);
    if (!Ok(hipMemcpy(output.data(), device.sparse + head * elements,
                      elements * 2, hipMemcpyDeviceToHost),
            "read sparse output"))
      return 2;
    std::vector<std::uint32_t> positions;
    for (int i = 0; i < 48; ++i) {
      const std::uint32_t tile =
          geometry.first_tile + std::uint32_t(i * 7919U % geometry.tiles);
      positions.push_back(tile * 128 + std::uint32_t(i * 37 % 128));
    }
    for (std::uint32_t p = 0; p < 4; ++p)
      positions.push_back(std::uint32_t(p * (shape.context / 4)));
    std::vector<double> reference(kDim);
    for (const std::uint32_t position : positions) {
      h3::SparseAttentionReferenceRow(geometry, order, query, key, value, mask,
                                      &summaries, position, reference.data());
      const std::uint32_t row = order[position];
      for (std::size_t d = 0; d < kDim; ++d) {
        const std::size_t index = ((d / 16) * rows + row) * 16 + d % 16;
        worst = std::max(worst, std::abs(reference[d] - h3::SparseBf16ToFloat(
                                                            output[index])));
      }
      ++checked;
    }
  }
  std::printf("   (e) d=0.1 kernel vs FP64 sparse reference: %zu rows, max "
              "abs %.3g  %s\n",
              checked, worst, worst < 2.0e-2 ? "ok" : "FAIL");
  failures += worst < 2.0e-2 ? 0 : 1;
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<Shape> shapes;
  std::uint32_t heads = 56;
  int repeats = 3;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--heads" && i + 1 < argc) {
      heads = std::uint32_t(std::max(1, std::atoi(argv[++i])));
    } else if (argument == "--repeats" && i + 1 < argc) {
      repeats = std::max(1, std::atoi(argv[++i]));
    } else {
      positional.push_back(argument);
    }
  }
  if (positional.size() == 1 && positional[0] == "film") {
    shapes.push_back({5460, 8, 48, 84});
    shapes.push_back({5460, 13, 48, 84});
  } else if (positional.size() == 4) {
    shapes.push_back({std::size_t(std::atoll(positional[0].c_str())),
                      std::atoi(positional[1].c_str()),
                      std::atoi(positional[2].c_str()),
                      std::atoi(positional[3].c_str())});
  } else {
    std::fprintf(stderr,
                 "usage: %s film [--heads N] [--repeats N]\n"
                 "       %s <context rows> <frames> <patch rows> <patch cols> "
                 "[--heads N] [--repeats N]\n",
                 argv[0], argv[0]);
    return 2;
  }
  for (const Shape& shape : shapes) {
    if (shape.frames <= 0 || shape.height <= 0 || shape.width <= 0 ||
        shape.rows() > 131072 || shape.rows() < 8192) {
      std::fprintf(stderr, "rows must be 8192..131072\n");
      return 2;
    }
  }
  int status = 0;
  for (const Shape& shape : shapes) {
    const int result = RunShape(shape, heads, repeats);
    if (result == 2) return 2;
    status = std::max(status, result);
  }
  std::printf("\n%s\n", status == 0 ? "all checks passed" : "CHECKS FAILED");
  return status;
}
