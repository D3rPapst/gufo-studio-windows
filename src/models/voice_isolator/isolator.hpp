// inworld voice-isolator v1 for gufo (Apache-2.0; code and weights from
// huggingface.co/inworld/voice-isolator, github.com/inworld-ai): keeps the
// voice of a recording and removes noise, music, other (quieter) speakers
// and late reverberation. 48 kHz mono in and out; the model's own
// 8-second windows with 2-second linear crossfades (VoiceIsolator.isolate,
// offline mode). Background = input - voice.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_VOICE_ISOLATOR_ISOLATOR_HPP_
#define GUFO_MODELS_VOICE_ISOLATOR_ISOLATOR_HPP_

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/models/voice_isolator/dsp.hpp"
#include "src/models/voice_isolator/network.hpp"
#include "src/models/voice_isolator/weights.hpp"

namespace gufo::models::voice_isolator {

inline constexpr int kSampleRate = 48000;

struct IsolatorOptions {
  std::string device{"cpu"};  // cpu | gpu
  int threads{0};             // cpu: OpenMP threads, 0 = default
};

/// Fraction done (0..1); false cancels.
using Progress = std::function<bool(double)>;

class Isolator {
public:
  /// Loads denoiser.safetensors for `options.device`. nullptr and *error on
  /// failure.
  [[nodiscard]] static std::unique_ptr<Isolator> Load(
      const std::filesystem::path& weights, const IsolatorOptions& options,
      std::string* error);

  [[nodiscard]] const Config& config() const { return weights_->config; }
  [[nodiscard]] std::string device() const { return network_->device(); }
  [[nodiscard]] std::string details() const { return network_->details(); }

  /// The isolated voice of `samples` mono samples at 48 kHz (any length;
  /// `passes` 0 = the checkpoint's offline_passes). Not thread-safe: one
  /// call at a time.
  [[nodiscard]] bool Isolate(const float* audio, std::size_t samples,
                             std::vector<float>* voice, std::string* error,
                             const Progress& progress = {}, int passes = 0);

  /// One window: audio + iSTFT(correction(network(STFT(audio)))).
  [[nodiscard]] bool Forward(const float* audio, std::size_t samples,
                             float* out, std::string* error);

private:
  Isolator(std::shared_ptr<const Weights> weights,
           std::unique_ptr<Network> network);

  std::shared_ptr<const Weights> weights_;
  std::unique_ptr<Network> network_;
  Stft stft_;
  std::vector<float> spectrum_, raw_, correction_, delta_;
};

}  // namespace gufo::models::voice_isolator

#endif  // GUFO_MODELS_VOICE_ISOLATOR_ISOLATOR_HPP_
