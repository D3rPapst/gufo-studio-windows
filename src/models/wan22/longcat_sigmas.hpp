// Written with AI assistance (Claude Code).
// LongCat-Video-Avatar 1.6 distilled sigma table, header-only so CPU tests can
// check it without the HIP pipeline.
#ifndef GUFO_MODELS_WAN22_LONGCAT_SIGMAS_HPP_
#define GUFO_MODELS_WAN22_LONGCAT_SIGMAS_HPP_

#include <cmath>
#include <vector>

namespace gufo::models::wan22 {

/// Sigmas of the distilled schedule for `steps` (<= 8), then 0. The reference
/// (`get_timesteps_sigmas`, model_type "avatar-v1.5", which the 1.6 demo uses)
/// indexes flip(linspace(0, 1, 1000)) at 1000 - 125 j, so sigma_i =
/// 1 - 125 i / 999 (i = 0..7); fewer steps pick floor(linspace(0, 8, steps))
/// from that table. Shifted by 7 like the scheduler.
inline std::vector<double> LongCatSigmas(int steps) {
  std::vector<double> s;
  for (int i = 0; i < steps; ++i) {
    const int index = static_cast<int>(std::floor(8.0 * i / steps));
    const float sigma = 1.0F - static_cast<float>(125 * index) / 999.0F;
    s.push_back(7.0F * sigma / (1.0F + 6.0F * sigma));
  }
  s.push_back(0.0);
  return s;
}

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_LONGCAT_SIGMAS_HPP_
