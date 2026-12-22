// Written with AI assistance (Claude Code).
// LongCat-Video-Avatar 1.6 sigma table against the reference
// get_timesteps_sigmas (model_type "avatar-v1.5", 8 distilled steps):
// sigma_i = flip(linspace(0, 1, 1000))[1000 - 125 j] = 1 - 125 i / 999, then
// shift 7. Reference values computed with numpy (float32) from that code.
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/wan22/longcat_sigmas.hpp"

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL wan22_longcat_sigmas_test: " << message << '\n';
    std::exit(1);
  }
}

}  // namespace

int main() {
  // Shifted reference sigmas for the 8 distilled steps.
  const double ref[8] = {1.0,        0.97997755, 0.9544875,  0.9209361,
                         0.8747809,  0.8072772,  0.69915766, 0.49799198};
  const auto s8 = gufo::models::wan22::LongCatSigmas(8);
  Check(s8.size() == 9, "8 steps give 9 values");
  for (int i = 0; i < 8; ++i)
    Check(std::fabs(s8[i] - ref[i]) < 1e-6, "step " + std::to_string(i) + " = " + std::to_string(s8[i]));
  Check(s8[8] == 0.0, "last value 0");
  // The old table ((1000 - 125 i) / 1000) gave 0.5 at i = 7.
  Check(std::fabs(s8[7] - 0.5) > 1e-3, "i = 7 differs from the old 0.5");
  // Fewer steps pick floor(linspace(0, 8, n)) from the 8-step table.
  const auto s4 = gufo::models::wan22::LongCatSigmas(4);
  const int pick4[4] = {0, 2, 4, 6};
  Check(s4.size() == 5, "4 steps give 5 values");
  for (int i = 0; i < 4; ++i) Check(std::fabs(s4[i] - ref[pick4[i]]) < 1e-6, "4 steps, step " + std::to_string(i));
  const auto s3 = gufo::models::wan22::LongCatSigmas(3);
  const int pick3[3] = {0, 2, 5};
  for (int i = 0; i < 3; ++i) Check(std::fabs(s3[i] - ref[pick3[i]]) < 1e-6, "3 steps, step " + std::to_string(i));
  std::cout << "PASS wan22_longcat_sigmas_test\n";
  return 0;
}
