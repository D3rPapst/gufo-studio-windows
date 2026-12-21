#ifndef GUFO_MODELS_WAN22_VAE_HPP_
#define GUFO_MODELS_WAN22_VAE_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gufo::models::wan22 {

struct DeviceArena;  // longcat_memory.hpp

/// Decoded video: frame-major, row-major, interleaved RGB.
struct DecodedVideo {
  int frames{0};
  int height{0};
  int width{0};
  std::vector<float> rgb;          // [-1, 1] after the final clamp (optional)
  std::vector<std::uint8_t> rgb8;  // trunc(255 * (x / 2 + 0.5)) (optional)
};

/// Decoder of the Wan 2.2 VAE (Diffusers AutoencoderKLWan, z_dim 48,
/// decoder_base_dim 256, patch 2: 16x spatial and 4x temporal expansion), or
/// of the Wan 2.1 VAE (z_dim 16, base_dim 96, 8x spatial, 4x temporal), chosen
/// by the config. The constants below are the Wan 2.2 values.
/// Weights are uploaded as BF16; convolutions are BF16 GEMMs with FP32
/// accumulation (im2col in bounded row passes), norms and softmax in FP32.
/// The decode runs one latent frame at a time with causal caches, exactly
/// like Diffusers' untiled `_decode`, so no launch grows with the length of
/// the video and every GEMM is split into short launches.
class VaeDecoder {
public:
  static constexpr int kLatentChannels = 48;
  static constexpr int kSpatialRatio = 16;
  static constexpr int kTemporalRatio = 4;

  /// Loads `<diffusers root>/vae` (config.json and the safetensors file).
  [[nodiscard]] static std::unique_ptr<VaeDecoder> Load(
      const std::filesystem::path& vae_dir, std::string* error);
  /// Loads a LightVAE decoder for Wan 2.1 latents (lightvae.hpp,
  /// lightvae-{lite,pro}-wan21-decoder*.safetensors, folded or not): the
  /// same Decode contract as the Wan 2.1 VAE decoder.
  [[nodiscard]] static std::unique_ptr<VaeDecoder> LoadLight(
      const std::filesystem::path& file, std::string* error);
  ~VaeDecoder();
  /// True for a LoadLight decoder.
  [[nodiscard]] bool light() const;
  VaeDecoder(const VaeDecoder&) = delete;
  VaeDecoder& operator=(const VaeDecoder&) = delete;

  /// Latent channels and spatial expansion of the loaded VAE.
  [[nodiscard]] int latent_channels() const;
  [[nodiscard]] int spatial_ratio() const;

  /// Decodes model-space latents [z, frames, height, width] (FP32, as the
  /// transformer produces them; the latents_mean/std de-normalization is
  /// applied here). Fills `video->rgb` and/or `video->rgb8` as requested.
  /// `progress(done, total)` is called after every latent frame; returning
  /// false from `keep_going` cancels.
  bool Decode(std::span<const float> latent, int frames, int height, int width,
              bool want_float, bool want_rgb8, DecodedVideo* video,
              const std::function<void(int, int)>& progress,
              const std::function<bool()>& keep_going, std::string* error);

  [[nodiscard]] std::size_t weight_bytes() const;
  [[nodiscard]] std::size_t activation_bytes() const;

  /// Arena bytes of the buffers a Decode of height x width latents takes.
  [[nodiscard]] std::size_t ArenaBytes(int height, int width) const;
  /// Geometry-dependent buffers from now on as views into `arena` (from
  /// offset 0, own allocations past its end; nullptr = own allocations).
  /// Releases the current ones. The arena must outlive their use.
  void UseArena(const DeviceArena* arena);
  /// Frees the geometry-dependent buffers (the next Decode takes them anew).
  void ReleaseActivations();

private:
  struct Impl;
  explicit VaeDecoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

/// The decoder for `<root>/vae`: the LightVAE decoder of this process
/// (LightVaeDecoderFile, `serve video --vae-decoder`) when one is set and
/// the VAE there is the Wan 2.1 VAE (z_dim 16), else VaeDecoder::Load.
[[nodiscard]] std::unique_ptr<VaeDecoder> LoadWanVaeDecoder(
    const std::filesystem::path& vae_dir, std::string* error);

/// Fast decoder for Wan 2.2 TI2V-5B latents: TAEW2.2-Super of TAEHV
/// (github.com/madebyollin/taehv, MIT), a small 2D-convolution decoder with
/// per-block memory of the previous frame instead of causal 3D kernels.
/// Close to the Wan 2.2 VAE (rFVD 4.0 against it on world-model rollouts)
/// at a small fraction of its cost. Weights: the decoder tensors of
/// taew2_2_super.pth as an F32 safetensors file. It decodes the same
/// model-space latents as VaeDecoder (no latents_mean/std; TAEHV works on
/// the normalized latents directly), one latent frame at a time; each gives
/// four frames, the first three of the video are dropped (1 + 4k frames).
class TaeDecoder {
public:
  [[nodiscard]] static std::unique_ptr<TaeDecoder> Load(
      const std::filesystem::path& safetensors_file, std::string* error);
  ~TaeDecoder();
  TaeDecoder(const TaeDecoder&) = delete;
  TaeDecoder& operator=(const TaeDecoder&) = delete;

  /// As VaeDecoder::Decode (latents [48, frames, height, width]).
  bool Decode(std::span<const float> latent, int frames, int height, int width,
              bool want_float, bool want_rgb8, DecodedVideo* video,
              const std::function<void(int, int)>& progress,
              const std::function<bool()>& keep_going, std::string* error);

  [[nodiscard]] std::size_t weight_bytes() const;

private:
  struct Impl;
  explicit TaeDecoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

/// Encoder of the same VAE for one image (the image-to-video first frame),
/// as Diffusers' untiled `_encode` of a single frame: every causal 3x3x3
/// convolution sees two zero frames before the image, so only its last
/// temporal tap is loaded, and the temporal downsampling convolutions are
/// skipped (Diffusers only caches on the first chunk). BF16 weights and
/// activations, FP32 accumulation, attention and norms in FP32.
class VaeEncoder {
public:
  /// Loads the encoder half of `<diffusers root>/vae`.
  [[nodiscard]] static std::unique_ptr<VaeEncoder> Load(
      const std::filesystem::path& vae_dir, std::string* error);
  /// As Load, but with the full 3x3x3 kernels of the Wan 2.2 VAE so that
  /// EncodeVideo can encode videos (the Wan 2.1 VAE always loads them).
  [[nodiscard]] static std::unique_ptr<VaeEncoder> LoadForVideo(
      const std::filesystem::path& vae_dir, std::string* error);
  ~VaeEncoder();
  VaeEncoder(const VaeEncoder&) = delete;
  VaeEncoder& operator=(const VaeEncoder&) = delete;

  /// `rgb` is [height, width, 3] in [-1, 1] (height, width multiples of 16).
  /// Writes the posterior mean [48, height / 16, width / 16] (the "argmax"
  /// latent), with `normalize` as (mean - latents_mean) / latents_std, the
  /// model-space condition of the image-to-video pipeline.
  bool Encode(std::span<const float> rgb, int height, int width, bool normalize,
              std::vector<float>* latent, std::string* error);

  /// Encodes a video `rgb` [frames, height, width, 3] in [-1, 1]
  /// (frames = 4k + 1, height, width multiples of 16) like Diffusers'
  /// untiled `_encode` (first frame, then chunks of four with causal caches).
  /// Writes the posterior mean [z, 1 + (frames - 1) / 4, height / s,
  /// width / s] (Wan 2.1: z 16, s 8; Wan 2.2: z 48, s 16), normalized as
  /// above when `normalize`. The Wan 2.2 VAE needs LoadForVideo. With the
  /// Wan 2.1 VAE, `Encode` is this with one frame.
  bool EncodeVideo(std::span<const float> rgb, int frames, int height,
                   int width, bool normalize, std::vector<float>* latent,
                   std::string* error);
  /// EncodeVideo of `frames` frames: the image `first` [height, width, 3],
  /// then mid-grey frames (0 in [-1, 1]), without holding the whole video.
  bool EncodeStartFrameVideo(std::span<const float> first, int frames,
                             int height, int width, bool normalize,
                             std::vector<float>* latent, std::string* error);

  [[nodiscard]] int latent_channels() const;

  [[nodiscard]] std::size_t weight_bytes() const;
  [[nodiscard]] std::size_t activation_bytes() const;

  /// Arena bytes of the buffers an Encode / EncodeVideo of height x width
  /// pixels takes.
  [[nodiscard]] std::size_t ArenaBytes(int height, int width) const;
  /// As VaeDecoder::UseArena.
  void UseArena(const DeviceArena* arena);
  /// Frees the geometry-dependent buffers (the next encode takes them anew).
  void ReleaseActivations();

private:
  struct Impl;
  explicit VaeEncoder(std::unique_ptr<Impl> impl);
  // `frame_at(f)` returns pixel frame f [height, width, 3].
  bool EncodeFrames(const std::function<const float*(int)>& frame_at,
                    int frames, int height, int width, bool normalize,
                    std::vector<float>* latent, std::string* error);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_VAE_HPP_
