#include "src/models/fish_drama3/sampling.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>

namespace gufo::models::fish_drama3 {

Drama3Sampling ResolveDrama3Sampling(const ext::TtsSamplingOptions& sampling) {
  const ext::TtsSamplingOptions core;  // the core's fill-in values
  Drama3Sampling out;
  if (sampling.temperature != core.temperature) {
    out.temperature = sampling.temperature;
  }
  if (sampling.top_k != core.top_k) {
    out.top_k = static_cast<int>(
        std::min<std::size_t>(sampling.top_k, static_cast<std::size_t>(INT_MAX)));
  }
  if (sampling.top_p != core.top_p) {
    out.top_p = sampling.top_p;
  }
  if (!sampling.sample) {
    out.temperature = 0.0F;
  }
  return out;
}

}  // namespace gufo::models::fish_drama3
