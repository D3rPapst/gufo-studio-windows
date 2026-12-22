// Separator front (see separator.hpp): STFT, band gathering, network, mask
// averaging, inverse STFT per chunk, and the overlapping render of a track.
// Written with AI assistance (Claude Code).
#include "src/models/music_separator/separator.hpp"

#include <algorithm>
#include <cmath>

namespace gufo::models::music_separator {

#if !defined(GUFO_MUSIC_SEPARATOR_HIP)
std::unique_ptr<Network> CreateHipNetwork(std::shared_ptr<const Weights>,
                                          std::string* error) {
  *error = "this gufo build has no HIP music separator (use --device cpu)";
  return nullptr;
}
#endif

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

Separator::Separator(std::shared_ptr<const Weights> weights,
                     std::unique_ptr<Network> network)
    : weights_(std::move(weights)),
      network_(std::move(network)),
      stft_(weights_->config.n_fft, weights_->config.hop) {}

std::unique_ptr<Separator> Separator::Load(const std::filesystem::path& path,
                                           const SeparatorOptions& options,
                                           std::string* error) {
  auto weights = std::make_shared<Weights>();
  if (!LoadWeights(path, weights.get(), error))
    return nullptr;
  std::unique_ptr<Network> network;
  if (options.device == "cpu") {
    network = CreateCpuNetwork(weights, options.threads);
  } else if (options.device == "gpu") {
    network = CreateHipNetwork(weights, error);
    if (network == nullptr)
      return nullptr;
  } else {
    *error = "device must be cpu or gpu";
    return nullptr;
  }
  return std::unique_ptr<Separator>(
      new Separator(std::move(weights), std::move(network)));
}

std::unique_ptr<Separator> Separator::FromNetwork(
    std::shared_ptr<const Weights> weights, std::unique_ptr<Network> network) {
  return std::unique_ptr<Separator>(
      new Separator(std::move(weights), std::move(network)));
}

bool Separator::Forward(const float* audio, std::size_t samples,
                        std::vector<float>* out, std::string* error) {
  const Weights& w = *weights_;
  const Config& c = w.config;
  const int ch = c.channels(), bins = c.bins(), F = w.features;
  if (samples == 0 || samples % static_cast<std::size_t>(c.hop) != 0) {
    *error = "music separator: a chunk must be a multiple of the hop";
    return false;
  }
  const int frames = stft_.Frames(samples);
  const std::size_t plane = static_cast<std::size_t>(frames) * bins * 2;
  spectrum_.resize(plane * ch);
  for (int s = 0; s < ch; ++s) {
    stft_.Forward(audio + static_cast<std::size_t>(s) * samples, samples,
                  &channel_);
    std::copy(channel_.begin(), channel_.end(),
              spectrum_.begin() + static_cast<long long>(plane * s));
  }
  features_.resize(static_cast<std::size_t>(frames) * F);
  for (int t = 0; t < frames; ++t) {
    float* row = features_.data() + static_cast<std::size_t>(t) * F;
    for (int b = 0; b < w.bands(); ++b) {
      const std::vector<int>& band = w.band_bins[b];
      float* f = row + w.band_offset[b];
      for (std::size_t j = 0; j < band.size(); ++j)
        for (int s = 0; s < ch; ++s) {
          const float* z = spectrum_.data() + plane * s +
                           (static_cast<std::size_t>(t) * bins + band[j]) * 2;
          f[(j * ch + s) * 2] = z[0];
          f[(j * ch + s) * 2 + 1] = z[1];
        }
    }
  }
  if (!network_->Run(features_, frames, &masks_, error))
    return false;
  out->assign(static_cast<std::size_t>(c.num_stems) * ch * samples, 0.0f);
  mixed_.resize(plane * ch);
  for (int n = 0; n < c.num_stems; ++n) {
    std::fill(mixed_.begin(), mixed_.end(), 0.0f);
    const float* m_stem = masks_.data() + static_cast<std::size_t>(n) * frames * F;
    for (int t = 0; t < frames; ++t) {
      const float* m_row = m_stem + static_cast<std::size_t>(t) * F;
      for (int b = 0; b < w.bands(); ++b) {
        const std::vector<int>& band = w.band_bins[b];
        const float* m = m_row + w.band_offset[b];
        for (std::size_t j = 0; j < band.size(); ++j)
          for (int s = 0; s < ch; ++s) {
            float* z = mixed_.data() + plane * s +
                       (static_cast<std::size_t>(t) * bins + band[j]) * 2;
            z[0] += m[(j * ch + s) * 2];
            z[1] += m[(j * ch + s) * 2 + 1];
          }
      }
    }
    for (int s = 0; s < ch; ++s)
      for (int t = 0; t < frames; ++t)
        for (int k = 0; k < bins; ++k) {
          const std::size_t at = plane * s + (static_cast<std::size_t>(t) * bins + k) * 2;
          const float denom = static_cast<float>(w.bands_per_bin[k]);
          const float mr = mixed_[at] / denom, mi = mixed_[at + 1] / denom;
          const float sr = spectrum_[at], si = spectrum_[at + 1];
          mixed_[at] = sr * mr - si * mi;
          mixed_[at + 1] = sr * mi + si * mr;
        }
    for (int s = 0; s < ch; ++s) {
      const std::vector<float> one(mixed_.begin() + static_cast<long long>(plane * s),
                                   mixed_.begin() + static_cast<long long>(plane * (s + 1)));
      stft_.Inverse(one, frames, samples, &channel_);
      std::copy(channel_.begin(), channel_.end(),
                out->begin() + static_cast<long long>(
                                   (static_cast<std::size_t>(n) * ch + s) * samples));
    }
  }
  return true;
}

bool Separator::Separate(const float* audio, std::size_t samples,
                         std::vector<float>* stems, std::string* error,
                         const Progress& progress) {
  return SeparateWith(audio, samples, weights_->config.chunk_size,
                      weights_->config.num_overlap, stems, error, progress);
}

bool Separator::SeparateWith(const float* audio, std::size_t samples,
                             int chunk_size, int num_overlap,
                             std::vector<float>* stems, std::string* error,
                             const Progress& progress) {
  const Config& c = weights_->config;
  const int ch = c.channels(), S = c.num_stems;
  if (samples == 0) {
    *error = "the audio is empty: there is nothing to separate";
    return false;
  }
  for (std::size_t i = 0; i < samples * ch; ++i)
    if (!std::isfinite(audio[i])) {
      *error = "the audio contains NaN or infinite samples";
      return false;
    }
  if (chunk_size <= 0 || chunk_size % c.hop != 0 || num_overlap < 1) {
    *error = "chunk size must be a multiple of the hop";
    return false;
  }
  const std::size_t C = static_cast<std::size_t>(chunk_size);
  const std::size_t step = C / static_cast<std::size_t>(num_overlap);
  const std::size_t fade = C / 10;
  const std::size_t border = C - step;
  const bool padded = samples > 2 * border && border > 0;
  const std::size_t total = padded ? samples + 2 * border : samples;
  // mix[channel][total], reflect-padded by `border` (F.pad mode='reflect').
  std::vector<float> mix(static_cast<std::size_t>(ch) * total);
  for (int s = 0; s < ch; ++s) {
    const float* src = audio + static_cast<std::size_t>(s) * samples;
    float* dst = mix.data() + static_cast<std::size_t>(s) * total;
    if (!padded) {
      std::copy(src, src + samples, dst);
      continue;
    }
    for (std::size_t j = 0; j < total; ++j) {
      long long index = static_cast<long long>(j) - static_cast<long long>(border);
      if (index < 0)
        index = -index;
      const long long n = static_cast<long long>(samples);
      if (index >= n)
        index = 2 * (n - 1) - index;
      dst[j] = src[index];
    }
  }
  // get_windowing_array: fade-out then fade-in, linspace in FP32.
  std::vector<float> base(C, 1.0f);
  const std::vector<float> fade_in = Linspace(0.0f, 1.0f, fade);
  const std::vector<float> fade_out = Linspace(1.0f, 0.0f, fade);
  for (std::size_t j = 0; j < fade; ++j)
    base[C - fade + j] *= fade_out[j];
  for (std::size_t j = 0; j < fade; ++j)
    base[j] *= fade_in[j];
  std::vector<float> result(static_cast<std::size_t>(S) * ch * total, 0.0f);
  std::vector<float> counter(total, 0.0f);
  std::vector<float> part(static_cast<std::size_t>(ch) * C), x, window;
  const std::size_t chunks = (total + step - 1) / step;
  std::size_t done = 0;
  for (std::size_t i = 0; i < total; i += step) {
    const std::size_t length = std::min(C, total - i);
    for (int s = 0; s < ch; ++s) {
      const float* src = mix.data() + static_cast<std::size_t>(s) * total + i;
      float* dst = part.data() + static_cast<std::size_t>(s) * C;
      std::copy(src, src + length, dst);
      if (length < C) {
        if (length > C / 2 + 1) {
          for (std::size_t k = 0; k < C - length; ++k)
            dst[length + k] = dst[length - 2 - k];
        } else {
          std::fill(dst + length, dst + C, 0.0f);
        }
      }
    }
    if (!Forward(part.data(), C, &x, error))
      return false;
    window = base;
    if (i == 0)
      std::fill(window.begin(), window.begin() + static_cast<long long>(fade), 1.0f);
    else if (i + C >= total)
      std::fill(window.end() - static_cast<long long>(fade), window.end(), 1.0f);
    for (int n = 0; n < S; ++n)
      for (int s = 0; s < ch; ++s) {
        const float* xs = x.data() + (static_cast<std::size_t>(n) * ch + s) * C;
        float* rs = result.data() + (static_cast<std::size_t>(n) * ch + s) * total + i;
        for (std::size_t j = 0; j < length; ++j)
          rs[j] += xs[j] * window[j];
      }
    for (std::size_t j = 0; j < length; ++j)
      counter[i + j] += window[j];
    ++done;
    if (progress && !progress(static_cast<double>(done) / static_cast<double>(chunks))) {
      *error = "cancelled";
      return false;
    }
  }
  const std::size_t offset = padded ? border : 0;
  stems->assign(static_cast<std::size_t>(S) * ch * samples, 0.0f);
  for (int n = 0; n < S; ++n)
    for (int s = 0; s < ch; ++s) {
      const float* rs = result.data() + (static_cast<std::size_t>(n) * ch + s) * total;
      float* out = stems->data() + (static_cast<std::size_t>(n) * ch + s) * samples;
      for (std::size_t j = 0; j < samples; ++j) {
        const float v = rs[offset + j] / counter[offset + j];
        out[j] = std::isfinite(v) ? v : 0.0f;
      }
    }
  return true;
}

}  // namespace gufo::models::music_separator
