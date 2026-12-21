// Written with AI assistance (Claude Code). Noise and solver ported from the
// official ACE Music V1 Flash C++ backend (src/cpp/src/dit-generate.h,
// Apache-2.0); the token sampler follows src/cpp/tools/acemusic-lm.cpp.
#include "src/models/ace_music/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace gufo::models::ace_music {
namespace {

float Erfinv(float y) {
  static const float a[4] = {0.886226899f, -1.645349621f, 0.914624893f, -0.140543331f};
  static const float b[4] = {-2.118377725f, 1.442710462f, -0.329097515f, 0.012229801f};
  static const float c[4] = {-1.970840454f, -1.624906493f, 3.429567803f, 1.641345311f};
  static const float d[2] = {3.543889200f, 1.637067800f};
  const float size = std::fabs(y);
  float x, z, num, dem;
  if (size <= 0.7f) {
    z = y * y;
    num = (((a[3] * z + a[2]) * z + a[1]) * z + a[0]);
    dem = ((((b[3] * z + b[2]) * z + b[1]) * z + b[0]) * z + 1.0f);
    x = y * num / dem;
  } else {
    z = std::sqrt(-std::log((1.0f - size) / 2.0f));
    num = ((c[3] * z + c[2]) * z + c[1]) * z + c[0];
    dem = (d[1] * z + d[0]) * z + 1.0f;
    x = std::copysign(num, y) / dem;
  }
  const float slope = 2.0f / static_cast<float>(std::sqrt(std::acos(-1.0)));
  x = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
  x = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
  return x;
}

std::vector<double> FlowTimes(int steps, float shift) {
  std::vector<double> times(steps + 1);
  const float step = (0.0f - 1.0f) / static_cast<float>(steps);
  for (int i = 0; i <= steps; i++) {
    const float u = i < (steps + 1) / 2 ? 1.0f + step * static_cast<float>(i)
                                        : 0.0f - step * static_cast<float>(steps - i);
    times[i] = static_cast<double>(shift * u / (1.0f + (shift - 1.0f) * u));
  }
  return times;
}

std::vector<double> AbWeights(const std::vector<double>& nodes, double start,
                              double end) {
  const double middle = (start + end) / 2, half = (start - end) / 2;
  const double points[2] = {middle - half / std::sqrt(3.0), middle + half / std::sqrt(3.0)};
  std::vector<double> weights(nodes.size());
  for (std::size_t index = 0; index < nodes.size(); index++) {
    double sum = 0;
    for (double x : points) {
      double value = 1.0;
      for (std::size_t other = 0; other < nodes.size(); other++)
        if (other != index) value *= (x - nodes[other]) / (nodes[index] - nodes[other]);
      sum += value;
    }
    weights[index] = sum / 2;
  }
  return weights;
}

}  // namespace

std::vector<float> SeededNormal(std::size_t n, std::uint64_t seed) {
  const std::uint32_t half = static_cast<std::uint32_t>(n / 2);
  const std::uint32_t key_hi = static_cast<std::uint32_t>(seed >> 32),
                      key_lo = static_cast<std::uint32_t>(seed);
  const std::uint32_t keys[3] = {key_hi, key_lo, key_hi ^ key_lo ^ 0x1bd11bdaU};
  static const int rotations[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
  const float upper = std::nextafter(1.0f, 0.0f);
  const float root_two = static_cast<float>(std::sqrt(2.0));
  std::vector<float> noise(static_cast<std::size_t>(half) * 2);
  for (std::uint32_t i = 0; i < half; i++) {
    std::uint32_t pair[2] = {i + key_hi, half + i + key_lo};
    for (int block = 0; block < 5; block++) {
      for (int shift : rotations[block % 2]) {
        pair[0] += pair[1];
        pair[1] = pair[0] ^ ((pair[1] << shift) | (pair[1] >> (32 - shift)));
      }
      pair[0] += keys[(block + 1) % 3];
      pair[1] += keys[(block + 2) % 3] + static_cast<std::uint32_t>(block) + 1;
    }
    for (int side = 0; side < 2; side++) {
      float uniform = static_cast<float>(pair[side]) * 0x1p-32f;
      uniform = std::fmin(uniform, upper);
      uniform = uniform * 2.0f - upper;
      noise[static_cast<std::size_t>(side) * half + i] = Erfinv(uniform) * root_two;
    }
  }
  return noise;
}

int FlowForwards(const std::string& sampler, int steps) {
  return sampler == "midpoint" ? 2 * steps : steps + (sampler == "ab3" ? 1 : 0);
}

bool FlowSample(const std::string& sampler, const FlowPredict& predict,
                const FlowState& noise, int forwards, float shift,
                FlowState* result) {
  const bool ab3 = sampler == "ab3";
  const bool midpoint = sampler == "midpoint";
  const int intervals = midpoint ? forwards / 2 : (ab3 ? forwards - 1 : forwards);
  const std::vector<double> times = FlowTimes(intervals, shift);
  const std::size_t n = noise.size();
  FlowState x0(n, 0.0f), eps = noise, state(n), increment(n), velocity;
  std::vector<std::pair<double, FlowState>> history;
  for (std::size_t index = 0; index + 1 < times.size(); index++) {
    const double time = times[index], step = time - times[index + 1];
    const float keep = static_cast<float>(1 - time), mix = static_cast<float>(time);
    for (std::size_t i = 0; i < n; i++) state[i] = keep * x0[i] + mix * eps[i];
    if (!predict(x0, eps, time, &velocity)) return false;
    if (!ab3 && !midpoint) {
      increment = velocity;
    } else if (midpoint || index == 0) {
      FlowState a(n), b(n);
      for (std::size_t i = 0; i < n; i++) {
        a[i] = state[i] - mix * velocity[i];
        b[i] = state[i] + keep * velocity[i];
      }
      if (!predict(a, b, time - step / 2, &increment)) return false;
      if (ab3) history.insert(history.begin(), {time, velocity});
    } else {
      history.insert(history.begin(), {time, velocity});
      if (history.size() > 3) history.pop_back();
      std::vector<double> nodes;
      for (auto& entry : history) nodes.push_back(entry.first);
      const std::vector<double> weights = AbWeights(nodes, time, time - step);
      std::fill(increment.begin(), increment.end(), 0.0f);
      for (std::size_t j = 0; j < weights.size(); j++) {
        const float w = static_cast<float>(weights[j]);
        for (std::size_t i = 0; i < n; i++) increment[i] += w * history[j].second[i];
      }
    }
    for (std::size_t i = 0; i < n; i++) {
      x0[i] = state[i] - mix * increment[i];
      eps[i] = state[i] + keep * increment[i];
    }
  }
  *result = std::move(x0);
  return true;
}

int SampleToken(const std::vector<float>& logits, const TokenRecipe& r,
                const std::vector<int>& history, std::mt19937_64& rng) {
  const int count = static_cast<int>(logits.size());
  auto allowed = [&](int id) {
    if (r.block_first >= 0 && id >= r.block_first && id <= r.block_last) return false;
    if (r.allow_first >= 0 && !(id >= r.allow_first && id <= r.allow_last) &&
        std::find(r.stops.begin(), r.stops.end(), id) == r.stops.end())
      return false;
    return true;
  };
  std::vector<float> value(logits);
  if (r.window > 0 && r.penalty != 1.0f) {
    const int from = std::max(0, static_cast<int>(history.size()) - r.window);
    for (int i = from; i < static_cast<int>(history.size()); ++i) {
      const int index = history[i] - r.first;
      if (index < 0 || index >= count) continue;
      // Once per occurrence, as the official sampler: multiply negative
      // logits by the penalty, divide positive ones.
      float& v = value[index];
      v = v < 0 ? v * r.penalty : v / r.penalty;
    }
  }
  std::vector<std::pair<float, int>> cand;
  cand.reserve(count);
  for (int i = 0; i < count; ++i) {
    const int id = r.first + i;
    if (!std::isfinite(value[i]) || !allowed(id)) continue;
    cand.emplace_back(value[i], id);
  }
  if (cand.empty()) return r.stops.empty() ? r.first : r.stops.front();
  const int k = r.top_k > 0 ? std::min<int>(r.top_k, static_cast<int>(cand.size()))
                            : static_cast<int>(cand.size());
  std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
  cand.resize(k);
  std::vector<double> p(k);
  double total = 0;
  for (int i = 0; i < k; ++i) {
    p[i] = std::exp((static_cast<double>(cand[i].first) - cand[0].first) /
                    std::max(1e-6f, r.temperature));
    total += p[i];
  }
  int kept = 0;
  double acc = 0;
  while (kept < k && acc < r.top_p * total) acc += p[kept++];
  kept = std::max(kept, 1);
  std::uniform_real_distribution<double> u(0.0, acc);
  double x = u(rng);
  for (int i = 0; i < kept; ++i) {
    x -= p[i];
    if (x <= 0) return cand[i].second;
  }
  return cand[kept - 1].second;
}

int RepeatLimit(const TokenRecipe& recipe) {
  return recipe.penalty > 1.0F && recipe.window > 0 ? kRepeatLimit : kRepeatLimitUnpenalized;
}

int MusicTokenBudget(double requested_seconds, int max_seconds) {
  const double maximum = std::min(600.0, static_cast<double>(std::max(1, max_seconds)));
  const double seconds = requested_seconds > 0 ? std::min(requested_seconds, maximum) : maximum;
  return static_cast<int>(std::floor(seconds * 25));
}

}  // namespace gufo::models::ace_music
