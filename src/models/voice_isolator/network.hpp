// The voice isolator's network over one chunk: spectrum in, the decoder's
// raw mask / residual values out. A CPU (OpenMP) and a HIP implementation
// share the host STFT and render code of isolator.cpp.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_VOICE_ISOLATOR_NETWORK_HPP_
#define GUFO_MODELS_VOICE_ISOLATOR_NETWORK_HPP_

#include <memory>
#include <string>
#include <vector>

#include "src/models/voice_isolator/weights.hpp"

namespace gufo::models::voice_isolator {

class Network {
public:
  virtual ~Network() = default;
  /// raw[frame][bin][4] (mask re, im, residual re, im) of
  /// spectrum[frame][bin][re, im] for `frames` frames.
  [[nodiscard]] virtual bool Run(const std::vector<float>& spectrum,
                                 int frames, std::vector<float>* raw,
                                 std::string* error) = 0;
  /// "cpu" or "gpu".
  [[nodiscard]] virtual std::string device() const = 0;
  /// Runtime details for the load log (kernels, threads, device name).
  [[nodiscard]] virtual std::string details() const = 0;
};

/// threads 0 = the OpenMP default.
[[nodiscard]] std::unique_ptr<Network> CreateCpuNetwork(
    std::shared_ptr<const Weights> weights, int threads);

/// nullptr and *error without a HIP build or GPU.
[[nodiscard]] std::unique_ptr<Network> CreateHipNetwork(
    std::shared_ptr<const Weights> weights, std::string* error);

}  // namespace gufo::models::voice_isolator

#endif  // GUFO_MODELS_VOICE_ISOLATOR_NETWORK_HPP_
