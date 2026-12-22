#include "src/models/fish_drama3/audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>

namespace gufo::models::fish_drama3 {
namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

std::vector<float> ResampleLikeTorchaudio(std::span<const float> input,
                                          std::int64_t from, std::int64_t to) {
  if (from == to || input.empty() || from <= 0 || to <= 0)
    return {input.begin(), input.end()};
  const std::int64_t g = std::gcd(from, to);
  const std::int64_t orig = from / g, fresh = to / g;
  constexpr double kRolloff = 0.99;
  constexpr double kWidth = 6.0;  // lowpass_filter_width
  const double base_freq = double(std::min(orig, fresh)) * kRolloff;
  const auto width = static_cast<std::int64_t>(
      std::ceil(kWidth * double(orig) / base_freq));
  const std::int64_t taps = 2 * width + orig;
  std::vector<float> kernels(std::size_t(fresh) * std::size_t(taps));
  for (std::int64_t i = 0; i < fresh; ++i)
    for (std::int64_t j = 0; j < taps; ++j) {
      double t = -double(i) / double(fresh) + double(j - width) / double(orig);
      t *= base_freq;
      t = std::max(-kWidth, std::min(kWidth, t));
      const double window = std::pow(std::cos(t * kPi / kWidth / 2.0), 2.0);
      t *= kPi;
      const double sinc = t == 0.0 ? 1.0 : std::sin(t) / t;
      kernels[std::size_t(i * taps + j)] =
          static_cast<float>(sinc * window * base_freq / double(orig));
    }
  const auto length = static_cast<std::int64_t>(input.size());
  const auto target = static_cast<std::int64_t>(
      std::ceil(double(fresh) * double(length) / double(orig)));
  // conv1d over the input padded by `width` in front and `width + orig`
  // behind, stride `orig`.
  const std::int64_t padded = length + 2 * width + orig;
  const std::int64_t frames = (padded - taps) / orig + 1;
  std::vector<float> out(std::size_t(frames) * std::size_t(fresh));
  for (std::int64_t f = 0; f < frames; ++f)
    for (std::int64_t i = 0; i < fresh; ++i) {
      double sum = 0;
      const float* kernel = kernels.data() + std::size_t(i * taps);
      for (std::int64_t j = 0; j < taps; ++j) {
        const std::int64_t n = f * orig + j - width;
        if (n >= 0 && n < length)
          sum += double(kernel[j]) * double(input[std::size_t(n)]);
      }
      out[std::size_t(f * fresh + i)] = static_cast<float>(sum);
    }
  out.resize(std::size_t(std::min(target, frames * fresh)));
  return out;
}

}  // namespace gufo::models::fish_drama3
