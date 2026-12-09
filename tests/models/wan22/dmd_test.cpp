// Written with AI assistance (Claude Code).
// FastVideo DMD sampling helpers of the Wan 2.2 TI2V-5B port
// (src/models/wan22/scheduler.hpp): the shift-8 flow-match sigma table
// lookup of DmdDenoisingStage, x0 = x - sigma * v, the renoise to the next
// timestep and the per-step noise seeds. Reference sigmas from numpy FP32
// (np.linspace(1, 1000, 1000)[::-1] / 1000, 8u / (1 + 7u), argmin over
// sigma * 1000), as FlowMatchEulerDiscreteScheduler(shift=8) builds them.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "src/models/wan22/scheduler.hpp"

namespace {

namespace wan22 = gufo::models::wan22;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL wan22_dmd_test: " << message << '\n';
    std::exit(1);
  }
}

void TestValidate() {
  const std::vector<int> fastwan{1000, 757, 522};
  Check(wan22::ValidateDmdTimesteps(fastwan), "FastWan timesteps are valid");
  Check(wan22::ValidateDmdTimesteps(std::vector<int>{1}), "single step 1");
  std::string error;
  Check(!wan22::ValidateDmdTimesteps(std::vector<int>{}, &error) &&
            !error.empty(),
        "empty list is rejected");
  Check(!wan22::ValidateDmdTimesteps(std::vector<int>{757, 1000}),
        "ascending list is rejected");
  Check(!wan22::ValidateDmdTimesteps(std::vector<int>{1000, 1000}),
        "repeated timestep is rejected");
  Check(!wan22::ValidateDmdTimesteps(std::vector<int>{1001}),
        "timestep above 1000 is rejected");
  Check(!wan22::ValidateDmdTimesteps(std::vector<int>{0}),
        "timestep 0 is rejected");
  Check(!wan22::ValidateDmdTimesteps(
            std::vector<int>{900, 800, 700, 600, 500, 400, 300, 200, 100}),
        "nine steps are rejected");
}

void TestSigma() {
  struct Case {
    int t;
    float sigma;
  };
  const Case cases[] = {{1000, 1.0F},
                        {757, 0.7567567229270935F},
                        {522, 0.52173912525177F},
                        {500, 0.49971863627433777F},
                        {250, 0.25F},
                        {1, 0.007944390177726746F}};
  for (const auto& c : cases)
    Check(wan22::DmdSigma(c.t) == c.sigma,
          "sigma(" + std::to_string(c.t) + ") = " +
              std::to_string(wan22::DmdSigma(c.t)) + ", expected " +
              std::to_string(c.sigma));
  // Monotone: a later timestep never has a larger sigma.
  for (int t = 2; t <= 1000; ++t)
    Check(wan22::DmdSigma(t) >= wan22::DmdSigma(t - 1), "sigma is monotone");
}

void TestDenoiseRenoise() {
  // x0 = x - sigma * v, rounded to BF16.
  const std::vector<float> sample{1.0F, -0.5F, 2.0F, 0.0F};
  const std::vector<float> prediction{0.5F, 0.25F, -1.0F, 3.0F};
  std::vector<float> x0(4);
  wan22::DmdDenoise(sample, prediction, 0.5F, x0);
  Check(x0 == std::vector<float>{0.75F, -0.625F, 2.5F, -1.5F}, "x0");
  // sigma 1 (t = 1000): x0 = x - v.
  wan22::DmdDenoise(sample, prediction, wan22::DmdSigma(1000), x0);
  Check(x0 == std::vector<float>{0.5F, -0.75F, 3.0F, -3.0F}, "x0 at t=1000");
  // BF16 rounding of the result: 1 + 2^-9 rounds to 1.
  std::vector<float> one(1);
  wan22::DmdDenoise(std::vector<float>{1.001953125F},
                    std::vector<float>{0.0F}, 0.5F, one);
  Check(one[0] == 1.0F, "x0 is rounded to BF16");

  // (1 - sigma) * x0 + sigma * noise, BF16.
  const std::vector<float> clean{1.0F, -1.0F, 0.5F, 0.0F};
  const std::vector<float> noise{0.0F, 1.0F, -0.5F, 2.0F};
  std::vector<float> next(4);
  wan22::DmdRenoise(clean, noise, 0.25F, next);
  Check(next == std::vector<float>{0.75F, -0.5F, 0.25F, 0.5F}, "renoise");
  wan22::DmdRenoise(clean, noise, 1.0F, next);
  Check(next == noise, "renoise at sigma 1 is pure noise");
}

void TestNoiseSeeds() {
  std::set<std::uint64_t> seen;
  for (std::uint64_t seed : {0ULL, 1ULL, 42ULL, 1024ULL})
    for (int step = 0; step < wan22::kDmdMaxSteps; ++step) {
      const std::uint64_t value = wan22::DmdNoiseSeed(seed, step);
      Check(value != seed, "step seed differs from the request seed");
      Check(value == wan22::DmdNoiseSeed(seed, step), "seeds are stable");
      seen.insert(value);
    }
  Check(seen.size() == 4U * wan22::kDmdMaxSteps, "step seeds are distinct");
}

// The whole FastVideo loop on a tiny latent with a fake transformer whose
// flow prediction is v = noise - target (a perfect model): each x0 is the
// target, so the result is the target and the intermediate samples are
// (1 - sigma(t_next)) * target + sigma(t_next) * fresh noise.
void TestLoop() {
  const std::vector<int> timesteps{1000, 757, 522};
  const std::vector<float> target{0.5F, -0.25F, 1.0F, 0.0F};
  std::vector<float> latents{0.125F, 1.5F, -0.75F, 2.0F};  // initial noise
  std::vector<float> x0(latents.size()), fresh(latents.size());
  for (std::size_t step = 0; step < timesteps.size(); ++step) {
    const float sigma = wan22::DmdSigma(timesteps[step]);
    // v with x = (1 - s) * target + s * n  =>  v = (x - target) / s.
    std::vector<float> v(latents.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      v[i] = static_cast<float>((static_cast<double>(latents[i]) - target[i]) /
                                sigma);
    wan22::DmdDenoise(latents, v, sigma, x0);
    for (std::size_t i = 0; i < x0.size(); ++i)
      Check(std::fabs(x0[i] - target[i]) < 1e-2F,
            "x0 recovers the target at step " + std::to_string(step));
    if (step + 1 < timesteps.size()) {
      for (std::size_t i = 0; i < fresh.size(); ++i)
        fresh[i] = 0.5F * static_cast<float>(i) - 0.25F;
      const float next_sigma = wan22::DmdSigma(timesteps[step + 1]);
      wan22::DmdRenoise(x0, fresh, next_sigma, latents);
      for (std::size_t i = 0; i < latents.size(); ++i) {
        const float expected =
            (1.0F - next_sigma) * x0[i] + next_sigma * fresh[i];
        Check(std::fabs(latents[i] - expected) < 1e-2F, "renoised sample");
      }
    } else {
      latents = x0;
    }
  }
  for (std::size_t i = 0; i < latents.size(); ++i)
    Check(std::fabs(latents[i] - target[i]) < 1e-2F, "final x0 is the target");
}

}  // namespace

int main() {
  TestValidate();
  TestSigma();
  TestDenoiseRenoise();
  TestNoiseSeeds();
  TestLoop();
  std::cout << "PASS wan22_dmd_test\n";
  return 0;
}
