// The Mel-Band RoFormer network over one chunk: band features in, complex
// masks out. A CPU (OpenMP) and a HIP implementation share the host STFT,
// band gathering, mask averaging and chunking of separator.cpp.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_MUSIC_SEPARATOR_NETWORK_HPP_
#define GUFO_MODELS_MUSIC_SEPARATOR_NETWORK_HPP_

#include <memory>
#include <string>
#include <vector>

#include "src/models/music_separator/weights.hpp"

namespace gufo::models::music_separator {

class Network {
public:
  virtual ~Network() = default;
  /// masks[stem][frame][feature] of features[frame][feature] (features =
  /// Weights::features, the band layout of weights.hpp) for `frames` frames:
  /// band split, `depth` x (time transformer, band transformer), mask
  /// estimators with GLU.
  [[nodiscard]] virtual bool Run(const std::vector<float>& features,
                                 int frames, std::vector<float>* masks,
                                 std::string* error) = 0;
  /// "cpu" or "gpu".
  [[nodiscard]] virtual std::string device() const = 0;
  /// Runtime details for the load log.
  [[nodiscard]] virtual std::string details() const = 0;
};

/// threads 0 = the OpenMP default.
[[nodiscard]] std::unique_ptr<Network> CreateCpuNetwork(
    std::shared_ptr<const Weights> weights, int threads);

/// nullptr and *error without a HIP build or GPU.
[[nodiscard]] std::unique_ptr<Network> CreateHipNetwork(
    std::shared_ptr<const Weights> weights, std::string* error);

}  // namespace gufo::models::music_separator

#endif  // GUFO_MODELS_MUSIC_SEPARATOR_NETWORK_HPP_
