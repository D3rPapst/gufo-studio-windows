// Kandinsky-ImageSR-2.0 on the host (src/models/kandinsky_sr/model.hpp): the
// FP32 CPU forward of a small synthetic model against PyTorch golden values
// (tools/kandinsky_sr/reference.py golden, same weight formula): DiT, VAE
// encode / decode, the tiled x2 and x1 pipeline, PyTorch bicubic taps, the
// tile plan and the creativity table; with GUFO_KANDINSKY_SR naming the
// bundle folder also the config and header check of the released weights.
//
// Written with AI assistance (Claude Code).

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "src/models/kandinsky_sr/model.hpp"

namespace {

namespace ksr = gufo::models::kandinsky_sr;

#include "tests/models/kandinsky_sr/golden.inc"

int failures = 0;

#define CHECK(condition)                                          \
  do {                                                            \
    if (!(condition)) {                                           \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                            \
      ++failures;                                                 \
    }                                                             \
  } while (false)

bool IsNormWeight(const std::string& name) {
  if (!name.ends_with(".weight"))
    return false;
  const std::string stem = name.substr(0, name.size() - 7);
  const std::size_t dot = stem.rfind('.');
  const std::string last = dot == std::string::npos ? stem : stem.substr(dot + 1);
  return last.find("norm") != std::string::npos;
}

// synthetic_tensor() of the reference script.
std::vector<float> SyntheticTensor(const std::string& name,
                                   const std::vector<std::uint64_t>& shape,
                                   int n) {
  std::uint64_t count = 1;
  for (std::uint64_t d : shape)
    count *= d;
  std::vector<float> values(count);
  for (std::uint64_t i = 0; i < count; ++i) {
    const double base =
        std::sin(0.61 * static_cast<double>(i) + 1.37 * n + 0.25);
    double v = 0.1 * base;
    if (IsNormWeight(name))
      v = 1.0 + 0.25 * base;
    else if (name.ends_with("_table"))
      v = 0.1 * base;
    else if (name.ends_with(".weight"))
      v = base / std::sqrt(static_cast<double>(count) /
                           static_cast<double>(shape[0]));
    values[i] = static_cast<float>(v);
  }
  return values;
}

std::vector<float> SyntheticInput(std::size_t count, int seed, double lo,
                                  double hi) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    const double base =
        0.5 + 0.5 * std::sin(0.37 * static_cast<double>(i) + 0.91 * seed);
    values[i] = static_cast<float>(lo + (hi - lo) * base);
  }
  return values;
}

struct Synthetic {
  ksr::DitConfig dit;
  ksr::VaeConfig vae;
  std::map<std::string, std::vector<float>, std::less<>> tensors;
  ksr::TensorSource source() const {
    return [this](std::string_view name, std::vector<float>* values,
                  std::string* error) {
      const auto it = tensors.find(name);
      if (it == tensors.end()) {
        *error = "missing synthetic tensor " + std::string(name);
        return false;
      }
      *values = it->second;
      return true;
    };
  }
};

Synthetic MakeSynthetic() {
  Synthetic s;
  s.dit.model_dim = 256;
  s.dit.ff_dim = 512;
  s.dit.blocks = 2;
  s.dit.time_dim = 32;
  s.dit.baked_latent = 4;
  s.dit.timesteps = {0.05F, 0.15F, 0.3F};
  s.vae.channels = {32, 32, 64, 64};
  s.vae.layers = 2;
  int n = 0;
  for (const auto& [name, shape] : ksr::DitTensors(s.dit))
    s.tensors[name] = SyntheticTensor(name, shape, n++);
  n = 0;
  for (const auto& [name, shape] : ksr::VaeTensors(s.vae))
    s.tensors[name] = SyntheticTensor(name, shape, n++);
  return s;
}

void Compare(const char* label, const std::vector<float>& values, double sum,
             double abs_sum, double sq, const float* samples,
             std::size_t sample_count, int stride) {
  double s = 0, a = 0, q = 0;
  for (float v : values) {
    s += v;
    a += std::abs(v);
    q += static_cast<double>(v) * v;
  }
  const auto near = [](double x, double y) {
    return std::abs(x - y) <= 2e-4 * std::max(1.0, std::abs(y));
  };
  bool ok = near(a, abs_sum) && near(q, sq) &&
            std::abs(s - sum) <= 2e-4 * std::max(1.0, a);
  double worst = 0;
  std::size_t expected = (values.size() + stride - 1) / stride;
  ok = ok && expected == sample_count;
  for (std::size_t i = 0; i < sample_count && i * stride < values.size(); ++i) {
    const double d = std::abs(values[i * stride] - samples[i]);
    worst = std::max(worst, d / std::max(1.0, std::abs(double(samples[i]))));
  }
  ok = ok && worst <= 2e-4;
  std::cout << label << ": sum " << s << " (" << sum << "), worst sample "
            << worst << (ok ? " ok" : " FAILED") << '\n';
  if (!ok)
    ++failures;
}

#define COMPARE(label, values)                                              \
  Compare(#label, values, kGolden_##label##_sum, kGolden_##label##_abs,     \
          kGolden_##label##_sq, kGolden_##label##_samples,                  \
          std::size(kGolden_##label##_samples), kGolden_##label##_stride)

void TestForward(const Synthetic& s) {
  const ksr::TensorSource src = s.source();
  std::string error;
  std::vector<float> v;
  const auto z = SyntheticInput(16 * 6 * 8, 1, -1.0, 1.0);
  CHECK(ksr::DitReference(s.dit, src, z, 6, 8, 1, &v, &error));
  COMPARE(dit, v);
  std::vector<float> latent;
  const auto rgb = SyntheticInput(3 * 32 * 24, 2, 0.0, 1.0);
  CHECK(ksr::VaeEncodeReference(s.vae, src, rgb, 32, 24, &latent, &error));
  COMPARE(encode, latent);
  std::vector<float> decoded;
  const auto zl = SyntheticInput(16 * 4 * 3, 3, -1.0, 1.0);
  CHECK(ksr::VaeDecodeReference(s.vae, src, zl, 4, 3, &decoded, &error));
  COMPARE(decode, decoded);
  if (!error.empty())
    std::cerr << error << '\n';
}

void TestPipeline(const Synthetic& s) {
  const ksr::TileRunner run =
      ksr::ReferenceTileRunner(s.dit, s.vae, s.source(), s.source(), 32);
  std::string error;
  std::unique_ptr<ksr::TileBlender> blender;
  const auto img = SyntheticInput(3 * 20 * 28, 4, 0.0, 1.0);
  CHECK(ksr::UpscaleWithRunner(img, 28, 20, 2, 32, 0.25, 0.3F, 2, run, &blender,
                               &error));
  if (blender != nullptr) {
    COMPARE(pipeline_x2, blender->Finish(28, 20));
    const std::vector<std::uint8_t> u8 = blender->FinishRgb8(28, 20);
    // Golden bytes are planar (C order of [3][H][W]) every 13th value.
    const std::size_t hw = 40 * 56;
    int off = 0;
    for (std::size_t i = 0; i < std::size(kGolden_pipeline_x2_u8); ++i) {
      const std::size_t flat = i * 13;
      const int c = static_cast<int>(flat / hw);
      const std::size_t p = flat % hw;
      off = std::max(off, std::abs(int(u8[p * 3 + c]) -
                                   int(kGolden_pipeline_x2_u8[i])));
    }
    std::cout << "pipeline_x2 8-bit: largest difference " << off << '\n';
    CHECK(off <= 1);
  }
  const auto img1 = SyntheticInput(3 * 40 * 24, 5, 0.0, 1.0);
  CHECK(ksr::UpscaleWithRunner(img1, 24, 40, 1, 32, 0.25, 0.05F, 0, run,
                               &blender, &error));
  if (blender != nullptr)
    COMPARE(pipeline_x1, blender->Finish(24, 40));
  if (!error.empty())
    std::cerr << error << '\n';
}

void TestBicubic() {
  const ksr::BicubicAxis axis = ksr::ResolveBicubicAxis(13, 32);
  std::vector<float> out(32);
  for (int o = 0; o < 32; ++o) {
    float acc = 0;
    for (int k = 0; k < 4; ++k) {
      const int i = axis.index[o * 4 + k];
      acc += axis.weight[o * 4 + k] * (float(i) * float(i) / 16.0F);
    }
    out[o] = acc;
  }
  COMPARE(bicubic, out);
}

void TestPlanAndTables() {
  // 1024 x 768 input at x4: 256-pixel input tiles, stride 192.
  const ksr::TilePlan plan = ksr::PlanTiles(1024, 768, 4, 1024, 0.25);
  CHECK(plan.lq_tile == 256);
  CHECK((plan.lefts == std::vector<int>{0, 192, 384, 576, 768}));
  CHECK((plan.tops == std::vector<int>{0, 192, 384, 512}));
  // Small input: padded to one tile.
  const ksr::TilePlan small = ksr::PlanTiles(100, 60, 2, 1024, 0.25);
  CHECK(small.padded_width == 512 && small.padded_height == 512);
  CHECK(small.tops.size() == 1 && small.lefts.size() == 1);
  CHECK(ksr::CreativityTimestep(4, -1) == 0.244F);
  CHECK(ksr::CreativityTimestep(2, 4) == 0.15F);
  CHECK(ksr::CreativityTimestep(1, 4) == 0.05F);
  CHECK(ksr::CreativityTimestep(1, 8) == 0.118F);
  CHECK(!ksr::CreativityTimestep(3, 4).has_value());
  CHECK(!ksr::CreativityTimestep(2, 9).has_value());
  const std::vector<float> win = ksr::HannWindow(4, 4, true, false, false, true);
  CHECK(win[0 * 4 + 3] == 1.0F);         // top rows and right columns
  CHECK(win[3 * 4 + 0] == 0.0F);         // interior bottom-left corner
  CHECK(std::abs(ksr::RopeAngle(16, 3, 5) - 3.0) < 1e-12);
  CHECK(std::abs(ksr::RopeAngle(40, 3, 5) - 5.0) < 1e-12);
  CHECK(ksr::RopeAngle(15, 3, 5) == 0.0);
}

void TestRealBundle() {
  const char* root = std::getenv("GUFO_KANDINSKY_SR");
  if (root == nullptr || *root == '\0') {
    std::cout << "GUFO_KANDINSKY_SR not set: released bundle check skipped\n";
    return;
  }
  std::string error;
  const auto bundle = ksr::OpenBundle(root, &error);
  CHECK(bundle.has_value());
  if (!bundle) {
    std::cerr << error << '\n';
    return;
  }
  CHECK(bundle->dit.model_dim == 2560 && bundle->dit.blocks == 50);
  CHECK(bundle->dit.timesteps.size() == 26);
  CHECK(ksr::TimestepIndex(bundle->dit, 0.244F) == 19);
  CHECK(ksr::TimestepIndex(bundle->dit, 0.15F) == 12);
  CHECK(ksr::TimestepIndex(bundle->dit, 0.05F) == 6);
  CHECK(ksr::CheckBundleWeights(*bundle, &error));
  if (!error.empty())
    std::cerr << error << '\n';
  std::cout << "released bundle " << root << " checked\n";
}

}  // namespace

int main() {
  const Synthetic s = MakeSynthetic();
  TestForward(s);
  TestPipeline(s);
  TestBicubic();
  TestPlanAndTables();
  TestRealBundle();
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "kandinsky_sr_test passed\n";
  return 0;
}
