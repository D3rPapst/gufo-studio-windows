#include "src/models/ace_music/output.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace gufo::models::ace_music {
namespace {

constexpr std::size_t kBlock = kOutputRate * 4;
constexpr std::size_t kHop = kOutputRate / 10;
constexpr std::size_t kContext = 70;
constexpr float kMaxPcm = 32.0F;
constexpr int kHalf = 135;  // FIR taps -135..135
constexpr double kPi = 3.14159265358979323846;

// BS.1770 K-weighting at 48 kHz: two biquads [b0 b1 b2 a0 a1 a2].
constexpr std::array<std::array<double, 6>, 2> kKWeight = {{
    {1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241,
     0.73248077421585},
    {1, -2, 1, 1, -1.99004745483398, 0.99007225036621},
}};

// _phase = arange(-135, 136) * (0.95 / 4); FIR = sinc(_phase) *
// cos(clip(_phase, -32, 32) * pi / 64)^2 * (0.95 / 4), float32.
const std::array<float, 2 * kHalf + 1>& Fir() {
  static const std::array<float, 2 * kHalf + 1> fir = [] {
    std::array<float, 2 * kHalf + 1> h{};
    for (int k = -kHalf; k <= kHalf; ++k) {
      const double phase = k * (0.95 / 4.0);
      const double sinc = phase == 0.0 ? 1.0 : std::sin(kPi * phase) / (kPi * phase);
      const double window = std::cos(std::clamp(phase, -32.0, 32.0) * kPi / 64.0);
      h[std::size_t(k + kHalf)] = static_cast<float>(sinc * window * window * (0.95 / 4.0));
    }
    return h;
  }();
  return fir;
}

// _listening_samples over [start, end) of channel-interleaved stereo:
// samples beyond +-32 or not finite are bridged linearly between their
// valid neighbours (the original raises for runs over 0.1 s; here those
// are bridged too, zero at the edges).
std::vector<float> ListeningSlice(std::span<const float> audio, std::size_t start,
                                  std::size_t end) {
  std::vector<float> out(audio.begin() + std::ptrdiff_t(2 * start),
                         audio.begin() + std::ptrdiff_t(2 * end));
  const auto bad = [](float v) { return !(std::fabs(v) <= kMaxPcm); };
  if (std::none_of(out.begin(), out.end(), bad))
    return out;
  const std::size_t frames = audio.size() / 2;
  for (int c = 0; c < 2; ++c) {
    for (std::size_t i = start; i < end; ++i) {
      if (!bad(audio[2 * i + std::size_t(c)]))
        continue;
      std::size_t first = i;
      while (first > 0 && bad(audio[2 * (first - 1) + std::size_t(c)]))
        --first;
      std::size_t stop = i;
      while (stop < frames && bad(audio[2 * stop + std::size_t(c)]))
        ++stop;
      const double before = first > 0 ? audio[2 * (first - 1) + std::size_t(c)] : 0.0;
      const double after = stop < frames ? audio[2 * stop + std::size_t(c)] : 0.0;
      const double x0 = double(first) - 1.0, x1 = double(stop);
      for (std::size_t j = std::max(first, start); j < std::min(stop, end); ++j)
        out[2 * (j - start) + std::size_t(c)] =
            static_cast<float>(before + (after - before) * (double(j) - x0) / (x1 - x0));
      i = stop;
    }
  }
  return out;
}

}  // namespace

double TrackLoudness(std::span<const float> interleaved) {
  const std::size_t frames = interleaved.size() / 2;
  if (frames == 0)
    return -std::numeric_limits<double>::infinity();
  const std::vector<float> audio = ListeningSlice(interleaved, 0, frames);
  // Continuous K-weighting (sosfilt with carried state), power summed over
  // both channels, means over 100 ms hops; a track under 400 ms is padded
  // with silence to four hops.
  std::array<std::array<double, 2>, 4> z{};  // [section * 2 + channel][state]
  std::vector<double> energies;
  double sum = 0.0;
  std::size_t in_hop = 0;
  for (std::size_t i = 0; i < frames; ++i) {
    double power = 0.0;
    for (int c = 0; c < 2; ++c) {
      double x = audio[2 * i + std::size_t(c)];
      for (int s = 0; s < 2; ++s) {
        const auto& q = kKWeight[std::size_t(s)];
        auto& st = z[std::size_t(s * 2 + c)];
        const double y = q[0] * x + st[0];
        st[0] = q[1] * x - q[4] * y + st[1];
        st[1] = q[2] * x - q[5] * y;
        x = y;
      }
      power += x * x;
    }
    sum += power;
    if (++in_hop == kHop) {
      energies.push_back(sum / double(kHop));
      sum = 0.0;
      in_hop = 0;
    }
  }
  if (frames < 4 * kHop) {
    // np.pad(power, (0, 4 * HOP - len)): the partial hop and zero hops.
    energies.push_back(sum / double(kHop));
    while (energies.size() < 4)
      energies.push_back(0.0);
  }
  if (energies.size() < 4)
    return -std::numeric_limits<double>::infinity();
  std::vector<double> blocks;
  for (std::size_t k = 0; k + 3 < energies.size(); ++k)
    blocks.push_back(0.25 * (energies[k] + energies[k + 1] + energies[k + 2] + energies[k + 3]));
  const double absolute = std::pow(10.0, (-70.0 + 0.691) / 10.0);
  std::vector<double> audible;
  for (const double b : blocks)
    if (b > absolute)
      audible.push_back(b);
  if (audible.empty())
    return -std::numeric_limits<double>::infinity();
  double mean = 0.0;
  for (const double b : audible)
    mean += b;
  mean /= double(audible.size());
  double gated = 0.0;
  std::size_t count = 0;
  for (const double b : audible)
    if (b >= mean * 0.1) {
      gated += b;
      ++count;
    }
  return -0.691 + 10.0 * std::log10(gated / double(count));
}

double TrackGain(std::span<const float> interleaved) {
  const double loudness = TrackLoudness(interleaved);
  if (!std::isfinite(loudness))
    return 1.0;
  return std::pow(10.0, (kTargetLufs - loudness) / 20.0);
}

std::vector<float> SoftClip(std::span<const float> interleaved) {
  const std::size_t n = interleaved.size() / 2;
  std::vector<float> out(2 * n);
  if (n == 0)
    return out;
  const auto& h = Fir();
  const float threshold = static_cast<float>(std::pow(10.0, -0.01 / 20.0));
  const float knee = static_cast<float>(std::pow(10.0, -2.0 / 20.0));
  const float room = threshold - knee;
  std::vector<float> up(4 * n);
  for (int c = 0; c < 2; ++c) {
    // resample_poly(x, 4, 1, window=FIR): up[m] = 4 * sum_k FIR[k] *
    // xup[m + 135 - k] with xup[4 i] = x[i] (zero-stuffed, zeros outside).
    for (std::size_t m = 0; m < 4 * n; ++m) {
      double acc = 0.0;
      // m + 135 - k = 4 i  ->  k = m + 135 - 4 i
      const std::int64_t mm = std::int64_t(m) + kHalf;
      std::int64_t i_lo = (mm - 2 * kHalf + 3) / 4;
      if (mm - 2 * kHalf + 3 < 0)
        i_lo = 0;
      const std::int64_t i_hi = std::min<std::int64_t>(mm / 4, std::int64_t(n) - 1);
      for (std::int64_t i = std::max<std::int64_t>(i_lo, 0); i <= i_hi; ++i) {
        const std::int64_t k = mm - 4 * i;
        if (k < 0 || k > 2 * kHalf)
          continue;
        acc += double(h[std::size_t(k)]) * double(interleaved[2 * std::size_t(i) + std::size_t(c)]);
      }
      float u = static_cast<float>(4.0 * acc);
      const float mag = std::fabs(u);
      if (mag > knee)
        u = std::copysign(threshold - room * std::exp(-(mag - knee) / room), u);
      up[m] = u;
    }
    // resample_poly(up, 1, 4, window=FIR): y[i] = sum_k FIR[k] *
    // up[4 i + 135 - k].
    for (std::size_t i = 0; i < n; ++i) {
      double acc = 0.0;
      const std::int64_t centre = 4 * std::int64_t(i) + kHalf;
      const std::int64_t k_lo = std::max<std::int64_t>(0, centre - (4 * std::int64_t(n) - 1));
      const std::int64_t k_hi = std::min<std::int64_t>(2 * kHalf, centre);
      for (std::int64_t k = k_lo; k <= k_hi; ++k)
        acc += double(h[std::size_t(k)]) * double(up[std::size_t(centre - k)]);
      out[2 * i + std::size_t(c)] = std::clamp(static_cast<float>(acc), -1.0F, 1.0F);
    }
  }
  return out;
}

std::vector<float> ListeningMaster(std::span<const float> interleaved, double gain) {
  const std::size_t frames = interleaved.size() / 2;
  std::vector<float> out;
  out.reserve(2 * frames);
  const auto g = static_cast<float>(gain);
  for (std::size_t start = 0; start < frames; start += kBlock) {
    const std::size_t end = std::min(start + kBlock, frames);
    const std::size_t left = start > kContext ? start - kContext : 0;
    const std::size_t right = std::min(frames, end + kContext);
    std::vector<float> slice = ListeningSlice(interleaved, left, right);
    for (float& v : slice)
      v *= g;
    const std::vector<float> clipped = SoftClip(slice);
    out.insert(out.end(), clipped.begin() + std::ptrdiff_t(2 * (start - left)),
               clipped.begin() + std::ptrdiff_t(2 * (end - left)));
  }
  return out;
}

}  // namespace gufo::models::ace_music
