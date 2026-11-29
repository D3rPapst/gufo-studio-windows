// Voice-isolator CPU kernels (generic and, when the processor has it,
// AVX-512) against plain double loops: GEMM in both B layouts with odd
// sizes, bias and accumulation, serial and parallel; softmax; the Mamba-1
// scan forwards and backwards. No model needed.
// Written with AI assistance (Claude Code).
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "src/models/voice_isolator/cpu_kernels.hpp"

namespace vi = gufo::models::voice_isolator;

namespace {

int failures = 0;

void Expect(bool ok, const char* what, const char* kernels, double err) {
  if (!ok) {
    std::printf("FAIL %s (%s): error %.3g\n", what, kernels, err);
    ++failures;
  }
}

std::vector<float> Random(std::mt19937& rng, std::size_t n, float scale = 1) {
  std::uniform_real_distribution<float> d(-scale, scale);
  std::vector<float> v(n);
  for (float& x : v)
    x = d(rng);
  return v;
}

void TestGemm(const vi::CpuKernels& k, std::mt19937& rng) {
  const int shapes[][3] = {{1, 1, 1},   {7, 5, 3},     {37, 70, 300},
                           {130, 33, 513}, {801, 64, 64}, {300, 2100, 40}};
  for (const auto& s : shapes) {
    const int m = s[0], n = s[1], kk = s[2];
    for (int layout = 0; layout < 2; ++layout)
      for (int mode = 0; mode < 4; ++mode) {
        const bool b_nk = layout == 0;
        const bool accumulate = (mode & 1) != 0;
        const bool parallel = (mode & 2) != 0;
        const int lda = kk + 3, ldb = (b_nk ? kk : n) + 5, ldc = n + 2;
        std::vector<float> a = Random(rng, static_cast<std::size_t>(m) * lda);
        std::vector<float> b = Random(
            rng, static_cast<std::size_t>(b_nk ? n : kk) * ldb);
        std::vector<float> bias = Random(rng, n);
        std::vector<float> c = Random(rng, static_cast<std::size_t>(m) * ldc);
        std::vector<float> ref = c;
        k.gemm(m, n, kk, a.data(), lda, b.data(), ldb, b_nk, c.data(), ldc,
               bias.data(), accumulate, parallel);
        double worst = 0;
        for (int i = 0; i < m; ++i)
          for (int j = 0; j < n; ++j) {
            double sum = bias[j];
            for (int p = 0; p < kk; ++p)
              sum += static_cast<double>(a[i * lda + p]) *
                     (b_nk ? b[j * ldb + p] : b[p * ldb + j]);
            if (accumulate)
              sum += ref[i * ldc + j];
            worst = std::fmax(worst, std::fabs(sum - c[i * ldc + j]) /
                                         (1.0 + std::sqrt(kk)));
          }
        Expect(worst < 1e-5, "gemm", k.name, worst);
      }
  }
}

void TestSoftmax(const vi::CpuKernels& k, std::mt19937& rng) {
  for (int n : {1, 3, 16, 46, 801}) {
    const int rows = 5, ld = n + 1;
    std::vector<float> x = Random(rng, static_cast<std::size_t>(rows) * ld, 8);
    std::vector<float> ref = x;
    k.softmax(x.data(), rows, n, ld, 0.125f);
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
      double mx = -1e300, sum = 0;
      for (int j = 0; j < n; ++j)
        mx = std::fmax(mx, 0.125 * ref[r * ld + j]);
      for (int j = 0; j < n; ++j)
        sum += std::exp(0.125 * ref[r * ld + j] - mx);
      for (int j = 0; j < n; ++j)
        worst = std::fmax(worst,
                          std::fabs(std::exp(0.125 * ref[r * ld + j] - mx) /
                                        sum -
                                    x[r * ld + j]));
    }
    Expect(worst < 1e-6, "softmax", k.name, worst);
  }
}

void TestScan(const vi::CpuKernels& k, std::mt19937& rng) {
  const int length = 37, channels = 48, ldbc = 40;
  std::vector<float> u = Random(rng, length * channels);
  std::vector<float> delta = Random(rng, length * channels, 0.5f);
  for (float& d : delta)
    d = std::fabs(d) + 0.01f;
  std::vector<float> bc = Random(rng, length * ldbc);
  std::vector<float> a_t = Random(rng, 16 * channels);
  for (float& a : a_t)
    a = -std::fabs(a) * 16 - 0.1f;
  std::vector<float> d = Random(rng, channels);
  std::vector<float> z = Random(rng, length * channels, 3);
  for (int reverse = 0; reverse < 2; ++reverse) {
    std::vector<float> y(length * channels, 0.0f);
    k.scan(length, channels, 0, channels, u.data(), channels, delta.data(),
           channels, bc.data() + 8, bc.data() + 24, ldbc, a_t.data(), d.data(),
           z.data(), channels, y.data(), channels, reverse != 0);
    double worst = 0;
    for (int ch = 0; ch < channels; ++ch) {
      double h[16] = {};
      for (int step = 0; step < length; ++step) {
        const int t = reverse ? length - 1 - step : step;
        const double dt = delta[t * channels + ch], x = u[t * channels + ch];
        double out = 0;
        for (int s = 0; s < 16; ++s) {
          h[s] = std::exp(dt * a_t[s * channels + ch]) * h[s] +
                 dt * x * bc[t * ldbc + 8 + s];
          out += h[s] * bc[t * ldbc + 24 + s];
        }
        out += x * d[ch];
        const double g = z[t * channels + ch];
        out *= g / (1 + std::exp(-g));
        worst = std::fmax(worst, std::fabs(out - y[t * channels + ch]));
      }
    }
    Expect(worst < 1e-5, reverse ? "scan backward" : "scan forward", k.name,
           worst);
  }
}

}  // namespace

int main() {
  std::mt19937 rng(1234);
  std::vector<const vi::CpuKernels*> tables = {&vi::GenericKernels()};
  if (vi::Avx512Kernels() != nullptr)
    tables.push_back(vi::Avx512Kernels());
  for (const vi::CpuKernels* k : tables) {
    TestGemm(*k, rng);
    TestSoftmax(*k, rng);
    TestScan(*k, rng);
    std::printf("checked %s kernels\n", k->name);
  }
  std::printf("selected: %s\n", vi::Kernels().name);
  if (failures == 0)
    std::printf("PASS\n");
  return failures == 0 ? 0 : 1;
}
