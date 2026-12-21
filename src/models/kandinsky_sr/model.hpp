// Kandinsky-ImageSR-2.0 (gufo-studio-windows): one-step image super
// resolution x1 / x2 / x4 of kandinskylab/Kandinsky-ImageSR-2.0 (MIT) with the
// FLUX.1-schnell AutoencoderKL (Apache-2.0).
//
// The bundle is a Kandinsky 5 visual DiT whose zero-text cross attention and
// time modulation are baked into per-timestep tables (26 timesteps for
// 128 x 128 latents, i.e. 1024-pixel tiles). Per tile:
//   pixels  1024/f input tile -> bicubic (PyTorch, A = -0.75, align_corners
//           false) to 1024 x 1024, clamp [0, 1]
//   encode  FLUX VAE encoder, z = mean * 0.3611 (no shift, as the vendor
//           pipeline does)
//   DiT     one call at the baked timestep t: x = Linear(patches 2x2, order
//           (ph, pw, c)); 50 blocks of
//             x += gate_a * Attn(LN(x) * (1 + scale_a) + shift_a)
//             x += xattn_bias_table[t]
//             x += gate_f * W2 GELU(W1 (LN(x) * (1 + scale_f) + shift_f))
//           (Q/K/V/out with bias, per-head RMSNorm with FP32 epsilon,
//           interleaved 3D RoPE 32/48/48 with the time axis at 0, 20 heads of
//           128); out = Linear(LN(x) * (1 + scale) + shift), [shift | scale]
//           = Linear(SiLU(time_embed_table[t])), output order (c, ph, pw)
//   update  x0 = z - t * v
//   decode  FLUX VAE decoder of x0 / 0.3611, (clamp(-1, 1) + 1) / 2
// Tiles overlap by 25 % of the input tile and are blended with the vendor's
// boundary-aware Hann window; 8-bit output truncates like tensor_to_pil.
//
// tools/kandinsky_sr/reference.py is the PyTorch reference of every step; the
// FP32 CPU forward here is the test oracle of the HIP session (session.hpp).
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_KANDINSKY_SR_MODEL_HPP_
#define GUFO_MODELS_KANDINSKY_SR_MODEL_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::kandinsky_sr {

inline constexpr int kLatentChannels = 16;
inline constexpr int kPatch = 2;
inline constexpr int kPatchValues = kPatch * kPatch * kLatentChannels;  // 64
inline constexpr int kHeadDim = 128;
inline constexpr std::array<int, 3> kRopeAxes{32, 48, 48};
inline constexpr float kScaling = 0.3611F;
inline constexpr int kGroups = 32;
inline constexpr float kVaeEpsilon = 1e-6F;
inline constexpr float kLayerEpsilon = 1e-5F;
inline constexpr float kRmsEpsilon = 1.1920928955078125e-07F;  // FP32 eps
inline constexpr int kVaeFactor = 8;

struct DitConfig {
  int model_dim{2560};
  int ff_dim{10240};
  int blocks{50};
  int time_dim{512};
  int baked_latent{128};
  std::vector<float> timesteps;  // baked t values, table rows
  [[nodiscard]] int heads() const { return model_dim / kHeadDim; }
};

struct VaeConfig {
  std::vector<int> channels{128, 256, 512, 512};
  int layers{2};  // resnets per encoder block (decoder: layers + 1)
};

/// The Diffusers bundle folder (model_index.json, transformer/, vae/).
struct Bundle {
  std::filesystem::path root;
  std::filesystem::path transformer;  // safetensors
  std::filesystem::path vae;          // safetensors
  DitConfig dit;
  VaeConfig vae_config;
  int tile_size{1024};
  double overlap{0.25};
  std::vector<int> factors{1, 2, 4};
};

/// Reads the bundle's configs and checks the files exist; does not read
/// weights. Refuses the Flash variant (flash_layout) and unbaked bundles.
[[nodiscard]] std::optional<Bundle> OpenBundle(const std::filesystem::path& root,
                                               std::string* error = nullptr);

/// True when `root` looks like a Kandinsky-ImageSR bundle folder.
[[nodiscard]] bool IsBundleFolder(const std::filesystem::path& root);

/// The vendor's calibrated "creativity" levels 0..8 per factor (level 4 is
/// the default): CREATIVITY_TIMESTEPS of pipeline.py.
[[nodiscard]] std::optional<float> CreativityTimestep(int factor,
                                                      int creativity);
/// Row of `t` in the baked tables, -1 when it is not baked.
[[nodiscard]] int TimestepIndex(const DitConfig& config, float t);

// ---------------------------------------------------------------------------
// Weights

/// One safetensors file: header parsed once, tensors read on demand (F32,
/// F16 or BF16) with a positioned read, so the CPU forward holds one block
/// at a time and the GPU loader streams.
class SafetensorsFile {
public:
  struct Entry {
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset{0};  // absolute file offset
    std::uint64_t bytes{0};
    [[nodiscard]] std::uint64_t count() const;
  };
  [[nodiscard]] static std::unique_ptr<SafetensorsFile> Open(
      const std::filesystem::path& path, std::string* error = nullptr);
  [[nodiscard]] const Entry* Find(std::string_view name) const;
  [[nodiscard]] const std::map<std::string, Entry, std::less<>>& entries()
      const {
    return entries_;
  }
  [[nodiscard]] const std::filesystem::path& path() const { return path_; }
  /// Raw bytes of a tensor.
  bool ReadRaw(const Entry& entry, void* destination, std::string* error) const;
  /// Values converted to FP32.
  bool ReadFloat(std::string_view name, std::vector<float>* values,
                 std::string* error) const;

private:
  std::filesystem::path path_;
  std::map<std::string, Entry, std::less<>> entries_;
};

/// Tensor provider of the CPU forward: FP32 values by Diffusers name, shape
/// checked by the caller. Implementations: a SafetensorsFile, or the
/// synthetic weights of the tests.
using TensorSource = std::function<bool(std::string_view name,
                                        std::vector<float>* values,
                                        std::string* error)>;
[[nodiscard]] TensorSource FileSource(const SafetensorsFile& file);

/// (name, shape) of every DiT / VAE tensor in the canonical order shared with
/// tools/kandinsky_sr/reference.py (dit_names / vae_names).
using NamedShape = std::pair<std::string, std::vector<std::uint64_t>>;
[[nodiscard]] std::vector<NamedShape> DitTensors(const DitConfig& config);
[[nodiscard]] std::vector<NamedShape> VaeTensors(const VaeConfig& config);

/// Header check of both files against the configs (names, shapes, dtypes).
[[nodiscard]] bool CheckBundleWeights(const Bundle& bundle,
                                      std::string* error = nullptr);

// ---------------------------------------------------------------------------
// FP32 CPU forward (test oracle). Images are planar [3][H][W] in [0, 1],
// latents [16][h][w].

/// v = DiT(z) at table row `t_index`; H and W even.
[[nodiscard]] bool DitReference(const DitConfig& config,
                                const TensorSource& weights,
                                std::span<const float> latent, int height,
                                int width, int t_index,
                                std::vector<float>* velocity,
                                std::string* error = nullptr);
/// z = mean(encoder(2 * rgb - 1)) * 0.3611; H and W multiples of 8.
[[nodiscard]] bool VaeEncodeReference(const VaeConfig& config,
                                      const TensorSource& weights,
                                      std::span<const float> rgb, int height,
                                      int width, std::vector<float>* latent,
                                      std::string* error = nullptr);
/// rgb = (clamp(decoder(z / 0.3611), -1, 1) + 1) / 2.
[[nodiscard]] bool VaeDecodeReference(const VaeConfig& config,
                                      const TensorSource& weights,
                                      std::span<const float> latent, int height,
                                      int width, std::vector<float>* rgb,
                                      std::string* error = nullptr);

/// RoPE angle of pair p (0..63) at token (row, col) of the 2x2-patch grid.
[[nodiscard]] double RopeAngle(int pair, int row, int col);

// ---------------------------------------------------------------------------
// Tiling (pipeline.py / tiling.py)

/// tile_positions(length, tile, stride).
[[nodiscard]] std::vector<int> TilePositions(int length, int tile, int stride);

/// The tile grid of one image: input tiles of `lq_tile` pixels on the
/// replicate-padded input (at least lq_tile per side), output tiles of
/// `tile_size` pixels at position * factor.
struct TilePlan {
  int factor{1};
  int tile_size{1024};
  int lq_tile{1024};
  int padded_width{0};
  int padded_height{0};
  std::vector<int> tops;
  std::vector<int> lefts;
};
[[nodiscard]] TilePlan PlanTiles(int width, int height, int factor,
                                 int tile_size, double overlap);

/// Boundary-aware Hann window (height x width, row-major).
[[nodiscard]] std::vector<float> HannWindow(int height, int width, bool top,
                                            bool bottom, bool left, bool right);

/// PyTorch bicubic taps (align_corners false, size given, A = -0.75,
/// border-clamped indices): output o reads index[4 * o + k] with weight[4 *
/// o + k].
struct BicubicAxis {
  std::vector<int> index;
  std::vector<float> weight;
};
[[nodiscard]] BicubicAxis ResolveBicubicAxis(int input, int output);

/// Interleaved RGB8 -> planar [3][H][W] float, v / 255.
[[nodiscard]] std::vector<float> PlanarFromRgb8(const std::uint8_t* rgb24,
                                                int width, int height);

/// One input tile of the plan as the planar float tile the VAE encodes:
/// crop of the replicate-padded planar image, bicubic to tile_size (factor
/// > 1), clamp [0, 1].
void PrepareTile(const float* image, int width, int height,
                 const TilePlan& plan, int row, int col, float* tile);

/// Accumulates blended tiles and finishes the image.
class TileBlender {
public:
  explicit TileBlender(const TilePlan& plan);
  /// `planar` [3][tile][tile] in [0, 1].
  void Add(int row, int col, const float* planar);
  /// Planar float result cropped to width * factor x height * factor.
  [[nodiscard]] std::vector<float> Finish(int width, int height) const;
  /// 8-bit interleaved RGB (truncation, as tensor_to_pil).
  [[nodiscard]] std::vector<std::uint8_t> FinishRgb8(int width,
                                                     int height) const;

private:
  TilePlan plan_;
  int out_w_{0}, out_h_{0};
  std::vector<float> acc_;
  std::vector<float> weight_;
};

/// The whole CPU pipeline (tests): `run_tile(planar tile, t, t_index, out)`
/// defaults to encode -> DiT -> x0 -> decode with the reference forward.
using TileRunner = std::function<bool(const float* tile, float t, int t_index,
                                      float* output, std::string* error)>;
[[nodiscard]] TileRunner ReferenceTileRunner(const DitConfig& dit,
                                             const VaeConfig& vae,
                                             TensorSource dit_weights,
                                             TensorSource vae_weights,
                                             int tile_size);
/// Plans, prepares, runs and blends every tile of a planar [3][H][W] image.
[[nodiscard]] bool UpscaleWithRunner(std::span<const float> image, int width,
                                     int height, int factor, int tile_size,
                                     double overlap, float t, int t_index,
                                     const TileRunner& run_tile,
                                     std::unique_ptr<TileBlender>* blender,
                                     std::string* error = nullptr);

}  // namespace gufo::models::kandinsky_sr

#endif  // GUFO_MODELS_KANDINSKY_SR_MODEL_HPP_
