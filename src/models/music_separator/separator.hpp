// Music source separation for gufo (`gufo serve separate`): Mel-Band
// RoFormer vocals model (KimberleyJSN/melbandroformer, MIT) at 44.1 kHz
// stereo. Chunks of chunk_size samples with num_overlap overlap, linear
// fades of chunk_size / 10, reflect padding of the track and of the last
// chunk, as demix_track of the reference inference (Mel-Band-Roformer-Vocal-
// Model utils.py). The other stem is mix - target.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_MUSIC_SEPARATOR_SEPARATOR_HPP_
#define GUFO_MODELS_MUSIC_SEPARATOR_SEPARATOR_HPP_

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/models/music_separator/network.hpp"
#include "src/models/music_separator/weights.hpp"
#include "src/models/voice_isolator/dsp.hpp"

namespace gufo::models::music_separator {

struct SeparatorOptions {
  std::string device{"cpu"};  // cpu | gpu
  int threads{0};             // cpu: OpenMP threads, 0 = default
};

/// Fraction done (0..1); false cancels.
using Progress = std::function<bool(double)>;

class Separator {
public:
  /// Loads the converted safetensors file. nullptr and *error on failure.
  [[nodiscard]] static std::unique_ptr<Separator> Load(
      const std::filesystem::path& weights, const SeparatorOptions& options,
      std::string* error);
  /// For tests: an already loaded network.
  [[nodiscard]] static std::unique_ptr<Separator> FromNetwork(
      std::shared_ptr<const Weights> weights, std::unique_ptr<Network> network);

  [[nodiscard]] const Config& config() const { return weights_->config; }
  [[nodiscard]] const Weights& weights() const { return *weights_; }
  [[nodiscard]] std::string device() const { return network_->device(); }
  [[nodiscard]] std::string details() const { return network_->details(); }

  /// One chunk: audio[channel][samples] (planar, samples a multiple of the
  /// hop) -> out[stem][channel][samples] = iSTFT(STFT * averaged mask).
  [[nodiscard]] bool Forward(const float* audio, std::size_t samples,
                             std::vector<float>* out, std::string* error);

  /// The whole track: audio[channel][samples] planar at the model rate with
  /// config().channels() channels -> stems[stem][channel][samples] (the
  /// model's num_stems targets). Not thread-safe: one call at a time.
  [[nodiscard]] bool Separate(const float* audio, std::size_t samples,
                              std::vector<float>* stems, std::string* error,
                              const Progress& progress = {});

  /// Separate() with chunk size / overlap other than the checkpoint's (tests).
  [[nodiscard]] bool SeparateWith(const float* audio, std::size_t samples,
                                  int chunk_size, int num_overlap,
                                  std::vector<float>* stems, std::string* error,
                                  const Progress& progress = {});

private:
  Separator(std::shared_ptr<const Weights> weights,
            std::unique_ptr<Network> network);

  std::shared_ptr<const Weights> weights_;
  std::unique_ptr<Network> network_;
  voice_isolator::Stft stft_;
  std::vector<float> spectrum_, features_, masks_, mixed_, channel_;
};

}  // namespace gufo::models::music_separator

#endif  // GUFO_MODELS_MUSIC_SEPARATOR_SEPARATOR_HPP_
