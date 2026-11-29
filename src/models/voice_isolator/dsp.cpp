// STFT, correction, inverse STFT and render windows (see dsp.hpp).
// Written with AI assistance (Claude Code).
#include "src/models/voice_isolator/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace gufo::models::voice_isolator {

Stft::Stft(int n_fft, int hop) : n_fft_(n_fft), hop_(hop) {
  window_.resize(n_fft);
  for (int i = 0; i < n_fft; ++i)  // torch.hann_window (periodic)
    window_[i] = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / n_fft);
  twiddles_.resize(n_fft / 2);
  for (int i = 0; i < n_fft / 2; ++i)
    twiddles_[i] = std::polar(1.0, -2.0 * std::numbers::pi * i / n_fft);
  int bits = 0;
  while ((1 << bits) < n_fft)
    ++bits;
  bit_reverse_.resize(n_fft);
  for (int i = 0; i < n_fft; ++i) {
    int r = 0;
    for (int b = 0; b < bits; ++b)
      if (i & (1 << b))
        r |= 1 << (bits - 1 - b);
    bit_reverse_[i] = r;
  }
}

int Stft::Frames(std::size_t samples) const {
  return 1 + static_cast<int>(samples / static_cast<std::size_t>(hop_));
}

void Stft::Fft(std::complex<double>* data, bool inverse) const {
  const int n = n_fft_;
  for (int i = 0; i < n; ++i)
    if (i < bit_reverse_[i])
      std::swap(data[i], data[bit_reverse_[i]]);
  for (int size = 2; size <= n; size <<= 1) {
    const int half = size / 2;
    const int step = n / size;
    for (int start = 0; start < n; start += size)
      for (int j = 0; j < half; ++j) {
        std::complex<double> w = twiddles_[j * step];
        if (inverse)
          w = std::conj(w);
        const std::complex<double> t = w * data[start + j + half];
        data[start + j + half] = data[start + j] - t;
        data[start + j] += t;
      }
  }
}

void Stft::Forward(const float* audio, std::size_t samples,
                   std::vector<float>* spectrum) const {
  const int frames = Frames(samples);
  const int bins = this->bins();
  const long long pad = n_fft_ / 2;
  const bool reflect = samples > static_cast<std::size_t>(pad);
  const long long n = static_cast<long long>(samples);
  spectrum->assign(static_cast<std::size_t>(frames) * bins * 2, 0.0f);
  std::vector<std::complex<double>> buffer(n_fft_);
  for (int f = 0; f < frames; ++f) {
    for (int i = 0; i < n_fft_; ++i) {
      long long index = static_cast<long long>(f) * hop_ + i - pad;
      double value = 0;
      if (reflect) {
        if (index < 0)
          index = -index;
        if (index >= n)
          index = 2 * (n - 1) - index;
        value = audio[index];
      } else if (index >= 0 && index < n) {
        value = audio[index];
      }
      buffer[i] = {value * window_[i], 0.0};
    }
    Fft(buffer.data(), false);
    float* out = spectrum->data() + static_cast<std::size_t>(f) * bins * 2;
    for (int k = 0; k < bins; ++k) {
      out[2 * k] = static_cast<float>(buffer[k].real());
      out[2 * k + 1] = static_cast<float>(buffer[k].imag());
    }
  }
}

void Stft::Inverse(const std::vector<float>& spectrum, int frames,
                   std::size_t samples, std::vector<float>* audio) const {
  const int bins = this->bins();
  const std::size_t total =
      static_cast<std::size_t>(n_fft_) + static_cast<std::size_t>(hop_) *
                                             static_cast<std::size_t>(frames - 1);
  std::vector<double> sum(total, 0.0), envelope(total, 0.0);
  std::vector<std::complex<double>> buffer(n_fft_);
  for (int f = 0; f < frames; ++f) {
    const float* in = spectrum.data() + static_cast<std::size_t>(f) * bins * 2;
    for (int k = 0; k < bins; ++k)
      buffer[k] = {in[2 * k], in[2 * k + 1]};
    // c2r: the imaginary parts of DC and Nyquist do not count.
    buffer[0] = {buffer[0].real(), 0.0};
    buffer[n_fft_ / 2] = {buffer[n_fft_ / 2].real(), 0.0};
    for (int k = bins; k < n_fft_; ++k)
      buffer[k] = std::conj(buffer[n_fft_ - k]);
    Fft(buffer.data(), true);
    const std::size_t offset = static_cast<std::size_t>(f) * hop_;
    for (int i = 0; i < n_fft_; ++i) {
      sum[offset + i] += buffer[i].real() / n_fft_ * window_[i];
      envelope[offset + i] += window_[i] * window_[i];
    }
  }
  audio->assign(samples, 0.0f);
  const std::size_t start = static_cast<std::size_t>(n_fft_ / 2);
  for (std::size_t i = 0; i < samples && start + i < total; ++i) {
    const double env = envelope[start + i];
    (*audio)[i] =
        env > 1e-11 ? static_cast<float>(sum[start + i] / env) : 0.0f;
  }
}

void Correction(const std::vector<float>& spectrum,
                const std::vector<float>& raw, float bound,
                std::vector<float>* correction) {
  const std::size_t cells = spectrum.size() / 2;
  correction->resize(spectrum.size());
  for (std::size_t i = 0; i < cells; ++i) {
    const float sr = spectrum[2 * i], si = spectrum[2 * i + 1];
    const float* r = raw.data() + 4 * i;
    const float mr = 2.0f * std::tanh(r[0]);
    const float mi = 2.0f * std::tanh(r[1]);
    const float c0 = std::tanh(r[2]);
    const float c1 = std::tanh(r[3]);
    const float norm = std::max(std::sqrt(c0 * c0 + c1 * c1), 1.0f);
    const float magnitude = bound * std::sqrt(sr * sr + si * si);
    (*correction)[2 * i] = sr * mr - si * mi + c0 / norm * magnitude;
    (*correction)[2 * i + 1] = sr * mi + si * mr + c1 / norm * magnitude;
  }
}

namespace {

// torch.linspace(start, end, steps) in float32 (its two-sided CPU kernel).
std::vector<float> Linspace(float start, float end, std::size_t steps) {
  std::vector<float> out(steps);
  if (steps == 1) {
    out[0] = start;
    return out;
  }
  const float step = (end - start) / static_cast<float>(steps - 1);
  const std::size_t halfway = steps / 2;
  for (std::size_t i = 0; i < steps; ++i)
    out[i] = i < halfway ? start + step * static_cast<float>(i)
                         : end - step * static_cast<float>(steps - i - 1);
  return out;
}

}  // namespace

std::vector<RenderWindow> RenderWindows(std::size_t samples, std::size_t chunk,
                                        std::size_t overlap) {
  std::vector<RenderWindow> windows;
  if (samples <= chunk) {
    windows.push_back({0, std::vector<float>(samples, 1.0f)});
    return windows;
  }
  std::vector<std::size_t> starts;
  for (std::size_t s = 0; s < samples - chunk; s += chunk - overlap)
    starts.push_back(s);
  starts.push_back(samples - chunk);
  const std::vector<float> fade_in = Linspace(0.0f, 1.0f, overlap);
  const std::vector<float> fade_out = Linspace(1.0f, 0.0f, overlap);
  for (std::size_t index = 0; index < starts.size(); ++index) {
    RenderWindow w{starts[index], std::vector<float>(chunk, 1.0f)};
    if (index > 0) {
      const std::size_t begin = starts[index - 1] + chunk - overlap - w.start;
      std::fill(w.weight.begin(),
                w.weight.begin() + static_cast<long long>(begin), 0.0f);
      for (std::size_t i = 0; i < overlap && begin + i < chunk; ++i)
        w.weight[begin + i] = fade_in[i];
    }
    if (overlap > 0 && w.start + chunk < samples)
      for (std::size_t i = 0; i < overlap; ++i)
        w.weight[chunk - overlap + i] = fade_out[i];
    windows.push_back(std::move(w));
  }
  return windows;
}

}  // namespace gufo::models::voice_isolator
