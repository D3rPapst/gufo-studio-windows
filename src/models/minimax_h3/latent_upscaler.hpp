// MiniMax H3 latent upscaler (gufo-studio-windows): the 2D release of
// LBH-123-AI/Minimax_h3_latent_Upscaler (`minimax_h3_latent_upscaler_2d_conv_v1`,
// Apache-2.0 weights; network as in the MIT-licensed ComfyUI node
// LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler). It resizes the 24-channel
// H3 video latent spatially by 1x..4x (time unchanged), so a clip can be
// generated at a smaller canvas and decoded at the full one without the
// decode -> pixel upscale -> encode round trip.
//
// Network (per latent frame, frames as the batch; GroupNorm(32, eps 1e-5)):
//   u    = (z - mean) / std            z: the VAE-normalized latent the DiT
//                                       uses; the network was trained on it
//                                       normalized a second time
//   emb  = Linear(SiLU(Linear(fourier(scale_h) | fourier(scale_w) |
//          fourier(tier - 1))))         16 frequencies 2^k, no pi: 96 -> E -> E
//   x    = conv3x3(u)                   24 -> C
//   12 x ResBlock (+ temporal block 0 after blocks 0, 2, ..., 10)
//   x    = bilinear(x, target)          align_corners false, no antialias
//   12 x ResBlock (+ temporal block 1 after blocks 0, 2, ..., 10)
//   out  = conv3x3(SiLU(GroupNorm(x)))  C -> 24;  z' = out * std + mean
// ResBlock:  h = conv3x3(SiLU(GN(x)));  [scale | shift] = Linear(SiLU(emb));
//            x += conv3x3(SiLU(GN(h) * (1 + scale) + shift))
// Temporal:  x += conv1x1(dwconv_t5(SiLU(GN(x))))   zero padding in time
//
// tools/h3/latent_upscaler_reference.py is the PyTorch reference; the CPU
// forward here (UpscaleLatentReference) is the test oracle of the HIP path.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_MINIMAX_H3_LATENT_UPSCALER_HPP_
#define GUFO_MODELS_MINIMAX_H3_LATENT_UPSCALER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::minimax_h3 {

inline constexpr int kLatentUpscalerLatentChannels = 24;
inline constexpr int kLatentUpscalerFrequencies = 16;
inline constexpr int kLatentUpscalerTierDim = 32;
inline constexpr int kLatentUpscalerEmbedInput =
    4 * kLatentUpscalerFrequencies + kLatentUpscalerTierDim;
inline constexpr int kLatentUpscalerGroups = 32;
inline constexpr float kLatentUpscalerEpsilon = 1e-5F;
inline constexpr int kLatentUpscalerMinimumTier = 1;
inline constexpr int kLatentUpscalerMaximumTier = 6;
// The released scale range (per axis).
inline constexpr double kLatentUpscalerMinimumScale = 1.0;
inline constexpr double kLatentUpscalerMaximumScale = 4.0;

/// The H3 VisualVAE latent statistics (FL2VA video_vae/config.json; the
/// checkpoint's family index lists the same values).
extern const std::array<float, kLatentUpscalerLatentChannels>
    kLatentUpscalerMean;
extern const std::array<float, kLatentUpscalerLatentChannels>
    kLatentUpscalerStd;

struct LatentUpscalerConfig {
  int channels{640};
  int embed_dim{128};
  int in_blocks{12};
  int out_blocks{12};
  int temporal_kernel{5};
};

/// All tensors FP32, in the checkpoint's PyTorch layout:
/// conv weights [out][in][ky][kx], linear weights [out][in], the depthwise
/// temporal conv [C][k], the pointwise one [C_out][C_in].
struct LatentUpscalerResBlock {
  std::vector<float> norm1_weight, norm1_bias;
  std::vector<float> conv1_weight, conv1_bias;
  std::vector<float> emb_weight, emb_bias;  // [2C][E]: scale rows, shift rows
  std::vector<float> norm2_weight, norm2_bias;
  std::vector<float> conv2_weight, conv2_bias;
};

struct LatentUpscalerTemporalBlock {
  std::vector<float> norm_weight, norm_bias;
  std::vector<float> dw_weight, dw_bias;
  std::vector<float> pw_weight, pw_bias;
};

struct LatentUpscalerWeights {
  LatentUpscalerConfig config;
  std::vector<float> conv_in_weight, conv_in_bias;
  std::vector<float> embed0_weight, embed0_bias;
  std::vector<float> embed2_weight, embed2_bias;
  std::vector<LatentUpscalerResBlock> in_blocks;
  std::vector<LatentUpscalerResBlock> out_blocks;
  std::array<LatentUpscalerTemporalBlock, 2> temporal;
  std::vector<float> norm_out_weight, norm_out_bias;
  std::vector<float> conv_out_weight, conv_out_bias;
};

/// Calls `visit(name, shape, tensor)` for every tensor in the canonical
/// order of tools/h3/latent_upscaler_reference.py (tensor_names), with the
/// shape of `weights.config`; the tensors are resized to that shape first.
using LatentUpscalerTensorVisitor = std::function<bool(
    std::string_view name, std::span<const std::uint64_t> shape,
    std::vector<float>* tensor)>;
[[nodiscard]] bool VisitLatentUpscalerTensors(
    LatentUpscalerWeights* weights, const LatentUpscalerTensorVisitor& visit);

/// Reads a released 2D checkpoint (F16, BF16 or F32 safetensors; an
/// "upscaler." prefix is stripped). Refuses other layouts (3D release,
/// CoordConv / SE / PixelShuffle variants, no sharpness tier) by name.
[[nodiscard]] std::optional<LatentUpscalerWeights> LoadLatentUpscalerWeights(
    const std::filesystem::path& path, std::string* error = nullptr);

/// Header-only check of a checkpoint (layout and shapes, no payload read):
/// what `serve video --h3-latent-upscaler` runs at startup.
[[nodiscard]] bool CheckLatentUpscalerFile(const std::filesystem::path& path,
                                           LatentUpscalerConfig* config,
                                           std::string* error = nullptr);

/// The conditioning vector (embed_dim values) for a target size.
[[nodiscard]] std::vector<float> LatentUpscalerEmbedding(
    const LatentUpscalerWeights& weights, double scale_h, double scale_w,
    int tier);

/// The out_norm affine of every ResBlock (in blocks, then out blocks) with
/// the embedding's modulation folded in: weight * (1 + scale) and
/// bias * (1 + scale) + shift, `2 * channels` values per block.
[[nodiscard]] std::vector<std::vector<float>> LatentUpscalerModulation(
    const LatentUpscalerWeights& weights, std::span<const float> embedding);

/// PyTorch's bilinear source taps (align_corners false, size given):
/// output index o reads input i0[o] and i1[o] with weight 1 - l[o], l[o].
struct BilinearAxis {
  std::vector<int> i0;
  std::vector<int> i1;
  std::vector<float> lambda;
};
[[nodiscard]] BilinearAxis ResolveBilinearAxis(int input, int output);

/// FP32 CPU forward (the test oracle). `latent` and `output` are
/// [24][frames][height][width] VAE-normalized latents; target sizes are
/// latent cells and must lie in 1x..4x of the input per axis.
[[nodiscard]] bool UpscaleLatentReference(const LatentUpscalerWeights& weights,
                                          std::span<const float> latent,
                                          int frames, int height, int width,
                                          int target_height, int target_width,
                                          int tier, std::vector<float>* output,
                                          std::string* error = nullptr);

/// `gufo.latent_upscale` of a video request: generate at the output canvas
/// divided by `factor` (each side rounded to a multiple of 32, at least
/// kLatentUpscaleMinimumSide), upscale the latent to the output canvas.
inline constexpr int kLatentUpscaleMinimumSide = 128;
inline constexpr double kLatentUpscaleMinimumFactor = 1.25;
inline constexpr double kLatentUpscaleMaximumFactor = 4.0;
struct LatentUpscaleCanvas {
  int width{0};
  int height{0};
};
[[nodiscard]] std::optional<LatentUpscaleCanvas> ResolveLatentUpscaleCanvas(
    int output_width, int output_height, double factor,
    std::string* error = nullptr);

/// Telemetry of one GPU upscale.
struct LatentUpscalerTelemetry {
  double load_ms{0.0};
  double upload_ms{0.0};
  double forward_ms{0.0};
  std::uint64_t weight_bytes{0};
  std::uint64_t activation_bytes{0};
};

/// The HIP forward (latent_upscaler.hip; HIP builds only): FP16 weights and
/// activations into FP32 accumulation, FP32 residual stream. Holds the
/// weights on the device until destroyed.
class LatentUpscalerSession {
public:
  [[nodiscard]] static std::unique_ptr<LatentUpscalerSession> Create(
      const LatentUpscalerWeights& weights, LatentUpscalerTelemetry* telemetry,
      std::string* error = nullptr);
  ~LatentUpscalerSession();
  LatentUpscalerSession(const LatentUpscalerSession&) = delete;
  LatentUpscalerSession& operator=(const LatentUpscalerSession&) = delete;

  /// Device bytes the activations of one call need (checked before use).
  [[nodiscard]] static std::uint64_t ActivationBytes(
      const LatentUpscalerConfig& config, int frames, int height, int width,
      int target_height, int target_width);

  /// Same contract as UpscaleLatentReference.
  [[nodiscard]] bool Upscale(std::span<const float> latent, int frames,
                             int height, int width, int target_height,
                             int target_width, int tier,
                             std::vector<float>* output,
                             LatentUpscalerTelemetry* telemetry,
                             std::string* error = nullptr);

private:
  struct Impl;
  explicit LatentUpscalerSession(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_LATENT_UPSCALER_HPP_
