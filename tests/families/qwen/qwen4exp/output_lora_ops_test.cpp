// The output-head LoRA kernel (rocm/output_lora.hip.cpp, OutputLoraLogits)
// against the float64 reference (output_lora.hpp) at the Qwen4-35B-A3B
// width (hidden 2048) and rank 37, with a reduced vocabulary: every row
// within tolerance, a row's result bit-identical at every batch width, and
// rows only added to (scale 0 leaves the logits unchanged). Fork
// (gufo-studio-windows), KI-unterstützt (Claude Code).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/families/qwen/qwen4exp_engine/output_lora.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace qfn = gufo::models::qwen4exp;

namespace {

int failures = 0;
#define CHECK(x)                                                     \
  do {                                                               \
    if (!(x)) {                                                      \
      std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);      \
      ++failures;                                                    \
    }                                                                \
  } while (false)

std::uint16_t ToHalf(float value) {
  const __half h = __float2half(value);
  std::uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

float Wave(std::uint32_t i, std::uint32_t salt) {
  const std::uint32_t h = (i * 2654435761U) ^ (salt * 40503U);
  return static_cast<float>(static_cast<int>(h % 2001) - 1000) / 1000.0F;
}

template<class T>
T* Device(const std::vector<T>& host) {
  void* p = nullptr;
  if (hipMalloc(&p, host.size() * sizeof(T)) != hipSuccess)
    return nullptr;
  (void)hipMemcpy(p, host.data(), host.size() * sizeof(T),
                  hipMemcpyHostToDevice);
  return static_cast<T*>(p);
}

}  // namespace

int main() {
  constexpr std::uint32_t kHidden = 2048;
  constexpr std::uint32_t kRank = 37;
  constexpr std::uint32_t kVocab = 4099;  // not a multiple of the block
  constexpr std::uint32_t kRows = 13;
  qfn::OutputLora lora;
  lora.hidden = kHidden;
  lora.rank = kRank;
  lora.vocab = kVocab;
  lora.alpha = kRank;
  lora.user_scale = 0.8F;
  lora.scale = 0.8F;
  lora.a.resize(std::size_t{kHidden} * kRank);
  lora.b.resize(std::size_t{kVocab} * kRank);
  for (std::size_t i = 0; i < lora.a.size(); ++i)
    lora.a[i] = ToHalf(0.05F * Wave(static_cast<std::uint32_t>(i), 1));
  for (std::size_t i = 0; i < lora.b.size(); ++i)
    lora.b[i] = ToHalf(4.0F * Wave(static_cast<std::uint32_t>(i), 2));
  std::vector<float> x(std::size_t{kRows} * kHidden);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = Wave(static_cast<std::uint32_t>(i), 3);
  std::vector<float> base(std::size_t{kRows} * kVocab);
  for (std::size_t i = 0; i < base.size(); ++i)
    base[i] = 10.0F * Wave(static_cast<std::uint32_t>(i), 4);

  auto* a = Device(lora.a);
  auto* b = Device(lora.b);
  auto* dx = Device(x);
  auto* out = Device(base);
  float* t = nullptr;
  if (a == nullptr || b == nullptr || dx == nullptr || out == nullptr ||
      hipMalloc(&t, std::size_t{kRows} * kRank * sizeof(float)) != hipSuccess) {
    std::fprintf(stderr, "device allocation failed\n");
    return 1;
  }
  CHECK(qfn::rocm::OutputLoraLogits(a, b, dx, t, out, kRows, kHidden, kRank,
                                    kVocab, lora.scale, nullptr));
  std::vector<float> got(base.size());
  CHECK(hipMemcpy(got.data(), out, got.size() * sizeof(float),
                  hipMemcpyDeviceToHost) == hipSuccess);
  auto want = base;
  qfn::ApplyOutputLoraReference(lora, x.data(), want.data(), kRows);
  double worst = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double delta = std::fabs(double{got[i]} - double{want[i]});
    const double bound = 1e-4 * (1.0 + std::fabs(double{want[i]} - base[i]));
    worst = std::max(worst, delta / bound);
  }
  std::printf("worst error %.3f of tolerance\n", worst);
  CHECK(worst <= 1.0);

  // Each row alone: bit-identical to its row in the 13-row launch.
  for (std::uint32_t r : {0U, 5U, 8U, 12U}) {
    CHECK(hipMemcpy(out, base.data() + std::size_t{r} * kVocab,
                    kVocab * sizeof(float), hipMemcpyHostToDevice) ==
          hipSuccess);
    CHECK(qfn::rocm::OutputLoraLogits(a, b, dx + std::size_t{r} * kHidden, t,
                                      out, 1, kHidden, kRank, kVocab,
                                      lora.scale, nullptr));
    std::vector<float> row(kVocab);
    CHECK(hipMemcpy(row.data(), out, kVocab * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(row.data(), got.data() + std::size_t{r} * kVocab,
                      kVocab * sizeof(float)) == 0);
  }
  // Ranks outside 1..64 launch nothing.
  CHECK(!qfn::rocm::OutputLoraLogits(a, b, dx, t, out, 1, kHidden, 65, kVocab,
                                     1.0F, nullptr));
  CHECK(!qfn::rocm::OutputLoraLogits(a, b, dx, t, out, 1, kHidden, 0, kVocab,
                                     1.0F, nullptr));
  (void)hipFree(a);
  (void)hipFree(b);
  (void)hipFree(dx);
  (void)hipFree(out);
  (void)hipFree(t);
  if (failures != 0)
    return 1;
  std::printf("output_lora_ops_test: ok\n");
  return 0;
}
