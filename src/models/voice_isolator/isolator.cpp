// Voice isolator front (see isolator.hpp): STFT, network, correction and
// inverse STFT per window, and the overlapping render of longer clips.
// Written with AI assistance (Claude Code).
#include "src/models/voice_isolator/isolator.hpp"

#include <algorithm>
#include <cmath>

namespace gufo::models::voice_isolator {

#if !defined(GUFO_VOICE_ISOLATOR_HIP)
std::unique_ptr<Network> CreateHipNetwork(std::shared_ptr<const Weights>,
                                          std::string* error) {
  *error = "this gufo build has no HIP voice isolator (use --device cpu)";
  return nullptr;
}
#endif

Isolator::Isolator(std::shared_ptr<const Weights> weights,
                   std::unique_ptr<Network> network)
    : weights_(std::move(weights)),
      network_(std::move(network)),
      stft_(weights_->config.n_fft, weights_->config.hop_length) {}

std::unique_ptr<Isolator> Isolator::Load(const std::filesystem::path& path,
                                         const IsolatorOptions& options,
                                         std::string* error) {
  auto weights = std::make_shared<Weights>();
  if (!LoadWeights(path, weights.get(), error))
    return nullptr;
  if (weights->config.sample_rate != kSampleRate) {
    *error = "the checkpoint runs at " +
             std::to_string(weights->config.sample_rate) + " Hz, not 48000";
    return nullptr;
  }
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
  return std::unique_ptr<Isolator>(
      new Isolator(std::move(weights), std::move(network)));
}

bool Isolator::Forward(const float* audio, std::size_t samples, float* out,
                       std::string* error) {
  const int frames = stft_.Frames(samples);
  stft_.Forward(audio, samples, &spectrum_);
  if (!network_->Run(spectrum_, frames, &raw_, error))
    return false;
  Correction(spectrum_, raw_, weights_->config.correction_bound, &correction_);
  stft_.Inverse(correction_, frames, samples, &delta_);
  for (std::size_t i = 0; i < samples; ++i)
    out[i] = audio[i] + delta_[i];
  return true;
}

bool Isolator::Isolate(const float* audio, std::size_t samples,
                       std::vector<float>* voice, std::string* error,
                       const Progress& progress, int passes) {
  if (samples == 0) {
    *error = "the audio is empty: there is nothing to isolate";
    return false;
  }
  for (std::size_t i = 0; i < samples; ++i)
    if (!std::isfinite(audio[i])) {
      *error = "the audio contains NaN or infinite samples";
      return false;
    }
  const Config& c = weights_->config;
  if (passes <= 0)
    passes = c.offline_passes;
  const std::size_t chunk =
      static_cast<std::size_t>(c.chunk_seconds * c.sample_rate);
  const std::size_t overlap = std::min(
      static_cast<std::size_t>(c.overlap_seconds * c.sample_rate), chunk / 2);
  const std::vector<RenderWindow> windows =
      RenderWindows(samples, chunk, overlap);
  const double steps = static_cast<double>(windows.size()) * passes;
  double done = 0;
  std::vector<float> input(audio, audio + samples);
  std::vector<float> out(samples), weight, piece;
  for (int pass = 0; pass < passes; ++pass) {
    if (windows.size() == 1) {
      if (!Forward(input.data(), samples, out.data(), error))
        return false;
      done += 1;
      if (progress && !progress(done / steps)) {
        *error = "cancelled";
        return false;
      }
    } else {
      std::fill(out.begin(), out.end(), 0.0f);
      weight.assign(samples, 0.0f);
      piece.resize(chunk);
      for (const RenderWindow& w : windows) {
        if (!Forward(input.data() + w.start, chunk, piece.data(), error))
          return false;
        for (std::size_t i = 0; i < chunk; ++i) {
          out[w.start + i] += piece[i] * w.weight[i];
          weight[w.start + i] += w.weight[i];
        }
        done += 1;
        if (progress && !progress(done / steps)) {
          *error = "cancelled";
          return false;
        }
      }
      for (std::size_t i = 0; i < samples; ++i)
        out[i] /= std::max(weight[i], 1e-6f);
    }
    input.swap(out);
  }
  *voice = std::move(input);
  return true;
}

}  // namespace gufo::models::voice_isolator
