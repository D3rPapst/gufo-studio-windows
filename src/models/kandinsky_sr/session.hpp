// Kandinsky-ImageSR-2.0 on the GPU (session.hip; HIP builds only).
//
// BF16 weights stay on the device; every projection / convolution is a
// hipBLAS GEMM with BF16 operands and FP32 accumulation into FP32 outputs.
// The DiT keeps its residual stream in FP32 (as the vendor's accelerated
// path does), attention runs as per-head GEMMs over query chunks with FP32
// scores and BF16 probabilities. The FLUX VAE keeps NHWC FP32 activations;
// GroupNorm (+ SiLU), nearest 2x upsampling and the (0, 1, 0, 1) padded
// stride-2 downsampling are folded into the BF16 im2col of each 3x3
// convolution. The CPU forward in model.hpp is the oracle
// (tests/models/kandinsky_sr/check.cpp compares the two).
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_KANDINSKY_SR_SESSION_HPP_
#define GUFO_MODELS_KANDINSKY_SR_SESSION_HPP_

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/kandinsky_sr/model.hpp"

namespace gufo::models::kandinsky_sr {

struct SessionTelemetry {
  double load_seconds{0};
  std::uint64_t weight_bytes{0};
  // Accumulated over Upscale calls since the last ResetTimes().
  double prepare_seconds{0};
  double encode_seconds{0};
  double dit_seconds{0};
  double decode_seconds{0};
  double blend_seconds{0};
  int tiles{0};
};

class Session {
public:
  /// Uploads both weight files (BF16 as stored, tables and biases in FP32).
  [[nodiscard]] static std::unique_ptr<Session> Load(
      const Bundle& bundle, std::string* error = nullptr);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Interleaved RGB8 w x h -> RGB8 (w * factor) x (h * factor); factor 1, 2
  /// or 4; creativity 0..8 (-1: the default level 4). `progress(done,
  /// total)` after every tile.
  [[nodiscard]] bool Upscale(
      const std::uint8_t* rgb24, int width, int height, int factor,
      int creativity, std::vector<std::uint8_t>* out,
      std::string* error = nullptr,
      const std::function<void(int, int)>& progress = {});

  /// The stages on host buffers (planar layouts of model.hpp), for the
  /// comparison with the CPU forward.
  [[nodiscard]] bool Encode(std::span<const float> rgb, int height, int width,
                            std::vector<float>* latent,
                            std::string* error = nullptr);
  [[nodiscard]] bool Dit(std::span<const float> latent, int height, int width,
                         int t_index, std::vector<float>* velocity,
                         std::string* error = nullptr);
  [[nodiscard]] bool Decode(std::span<const float> latent, int height,
                            int width, std::vector<float>* rgb,
                            std::string* error = nullptr);

  [[nodiscard]] const Bundle& bundle() const;
  [[nodiscard]] const SessionTelemetry& telemetry() const;
  void ResetTimes();

private:
  struct Impl;
  explicit Session(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::kandinsky_sr

#endif  // GUFO_MODELS_KANDINSKY_SR_SESSION_HPP_
