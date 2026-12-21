// MiniMax H3 latent upscaler on the host (latent_upscaler.hpp): the FP32 CPU
// forward of a small synthetic network against PyTorch golden values
// (tools/h3/latent_upscaler_reference.py golden, same weight formula),
// bilinear taps, the generation canvas of gufo.latent_upscale, and, when
// GUFO_H3_LATENT_UPSCALER names the released 2D checkpoint, its header check.
//
// Written with AI assistance (Claude Code).

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/minimax_h3/latent_upscaler.hpp"

namespace {

namespace h3 = gufo::minimax_h3;

#include "tests/models/minimax_h3_latent_upscaler_golden.inc"

int failures = 0;

#define CHECK(condition)                                          \
  do {                                                            \
    if (!(condition)) {                                           \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                            \
      ++failures;                                                 \
    }                                                             \
  } while (false)

bool IsNormWeight(std::string_view name) {
  return name.find(".in_layers.0.") != std::string_view::npos ||
         name.find(".out_norm.") != std::string_view::npos ||
         name.find(".norm.") != std::string_view::npos ||
         name.find("norm_out") != std::string_view::npos;
}

// The formula of synthetic_weights() in the reference script.
h3::LatentUpscalerWeights SyntheticWeights() {
  h3::LatentUpscalerWeights weights;
  weights.config = {.channels = 64,
                    .embed_dim = 16,
                    .in_blocks = 2,
                    .out_blocks = 2,
                    .temporal_kernel = 5};
  int n = 0;
  const bool ok = h3::VisitLatentUpscalerTensors(
      &weights, [&](std::string_view name, std::span<const std::uint64_t> shape,
                    std::vector<float>* tensor) {
        const bool is_weight = name.ends_with("weight");
        const bool norm = is_weight && IsNormWeight(name);
        const double fan_in =
            static_cast<double>(tensor->size()) / static_cast<double>(shape[0]);
        for (std::size_t i = 0; i < tensor->size(); ++i) {
          const double base =
              std::sin(0.61 * static_cast<double>(i) + 1.37 * n + 0.25);
          double value = 0.1 * base;
          if (norm) {
            value = 1.0 + 0.25 * base;
          } else if (is_weight) {
            value = base / std::sqrt(fan_in);
          }
          (*tensor)[i] = static_cast<float>(value);
        }
        ++n;
        return true;
      });
  CHECK(ok);
  return weights;
}

std::vector<float> SyntheticInput(int frames, int height, int width,
                                  int seed) {
  std::vector<float> values(static_cast<std::size_t>(24) * frames * height *
                            width);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(
        1.5 * std::sin(0.37 * static_cast<double>(i) + 0.11 * seed));
  }
  return values;
}

bool Near(double actual, double expected, double relative, double absolute) {
  return std::abs(actual - expected) <=
         absolute + relative * std::abs(expected);
}

template <std::size_t N>
void CheckCase(const h3::LatentUpscalerWeights& weights, const char* name,
               int frames, int height, int width, int target_height,
               int target_width, int tier, int seed, double sum, double abs,
               double squares, const float (&samples)[N]) {
  std::vector<float> output;
  std::string error;
  const bool ok = h3::UpscaleLatentReference(
      weights, SyntheticInput(frames, height, width, seed), frames, height,
      width, target_height, target_width, tier, &output, &error);
  CHECK(ok);
  if (!ok) {
    std::cerr << name << ": " << error << '\n';
    return;
  }
  CHECK(output.size() == static_cast<std::size_t>(24) * frames *
                             target_height * target_width);
  double s = 0.0;
  double a = 0.0;
  double q = 0.0;
  for (const float v : output) {
    s += v;
    a += std::abs(v);
    q += static_cast<double>(v) * v;
  }
  double worst = 0.0;
  for (std::size_t k = 0; k < N; ++k) {
    const double d = std::abs(output[k * 37] - samples[k]) /
                     (1.0 + std::abs(static_cast<double>(samples[k])));
    worst = std::max(worst, d);
  }
  std::cout << name << ": sum " << s << " (" << sum << "), abs " << a << " ("
            << abs << "), worst sample error " << worst << '\n';
  CHECK(Near(s, sum, 1e-4, 1e-2));
  CHECK(Near(a, abs, 1e-5, 1e-3));
  CHECK(Near(q, squares, 1e-5, 1e-3));
  CHECK(worst < 2e-5);
}

void TestGolden() {
  const h3::LatentUpscalerWeights weights = SyntheticWeights();
  CheckCase(weights, "x2", 3, 3, 4, 6, 8, 1, 1, kGolden_x2_sum, kGolden_x2_abs,
            kGolden_x2_sq, kGolden_x2_samples);
  CheckCase(weights, "x1p5_t4", 6, 4, 4, 6, 6, 4, 2, kGolden_x1p5_t4_sum,
            kGolden_x1p5_t4_abs, kGolden_x1p5_t4_sq, kGolden_x1p5_t4_samples);
}

void TestBilinear() {
  // 2x: PyTorch taps of 0.25 / 0.75, edges clamped.
  const h3::BilinearAxis two = h3::ResolveBilinearAxis(3, 6);
  CHECK(two.i0[0] == 0 && two.i1[0] == 1 && two.lambda[0] == 0.0F);
  CHECK(two.i0[1] == 0 && two.i1[1] == 1 && two.lambda[1] == 0.25F);
  CHECK(two.i0[2] == 0 && two.lambda[2] == 0.75F);
  CHECK(two.i0[5] == 2 && two.i1[5] == 2);
  // Same size: identity.
  const h3::BilinearAxis same = h3::ResolveBilinearAxis(5, 5);
  for (int o = 0; o < 5; ++o) {
    CHECK(same.i0[o] == o && same.lambda[o] == 0.0F);
  }
}

void TestCanvas() {
  const auto half = h3::ResolveLatentUpscaleCanvas(1344, 768, 2.0);
  CHECK(half.has_value() && half->width == 672 && half->height == 384);
  const auto third = h3::ResolveLatentUpscaleCanvas(1344, 768, 3.0);
  CHECK(third.has_value() && third->width == 448 && third->height == 256);
  const auto film = h3::ResolveLatentUpscaleCanvas(832, 512, 1.5);
  CHECK(film.has_value() && film->width == 544 && film->height == 352);
  std::string error;
  CHECK(!h3::ResolveLatentUpscaleCanvas(448, 448, 4.0, &error).has_value());
  CHECK(!error.empty());
  CHECK(!h3::ResolveLatentUpscaleCanvas(1344, 768, 1.0).has_value());
  CHECK(!h3::ResolveLatentUpscaleCanvas(1344, 768, 4.5).has_value());
}

void TestRejects() {
  const h3::LatentUpscalerWeights weights = SyntheticWeights();
  std::vector<float> output;
  const std::vector<float> input = SyntheticInput(2, 3, 3, 0);
  CHECK(!h3::UpscaleLatentReference(weights, input, 2, 3, 3, 13, 6, 1,
                                    &output));  // > 4x
  CHECK(!h3::UpscaleLatentReference(weights, input, 2, 3, 3, 2, 6, 1,
                                    &output));  // shrink
  CHECK(!h3::UpscaleLatentReference(weights, input, 2, 3, 3, 6, 6, 7,
                                    &output));  // tier
  CHECK(!h3::UpscaleLatentReference(weights, input, 3, 3, 3, 6, 6, 1,
                                    &output));  // size
}

void TestCheckpointHeader() {
  const char* path = std::getenv("GUFO_H3_LATENT_UPSCALER");
  if (path == nullptr || *path == '\0') {
    std::cout << "GUFO_H3_LATENT_UPSCALER not set: checkpoint check skipped\n";
    return;
  }
  h3::LatentUpscalerConfig config;
  std::string error;
  const bool ok = h3::CheckLatentUpscalerFile(path, &config, &error);
  if (!ok) {
    std::cerr << error << '\n';
  }
  CHECK(ok);
  CHECK(config.channels == 640 && config.embed_dim == 128 &&
        config.in_blocks == 12 && config.out_blocks == 12 &&
        config.temporal_kernel == 5);
}

}  // namespace

int main() {
  TestBilinear();
  TestCanvas();
  TestRejects();
  TestGolden();
  TestCheckpointHeader();
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "minimax_h3_latent_upscaler_test passed\n";
  return 0;
}
