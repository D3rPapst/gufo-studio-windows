// Written with AI assistance (Claude Code).
// LightVAE decoders for the Wan 2.1 VAE (lightx2v / ModelTC LightVAE,
// huggingface.co/lightx2v/LightVAE, Apache-2.0): the Wan 2.1 decoder with
// pruned residual blocks ("Lite") and every retained causal 3x3x3 (or 3x1x1)
// convolution replaced by a temporal low-rank convolution (TLR).
//
// A TLR layer with output channels co and rank r is one spatial convolution
// `down` [co + 2r, ci, kh, kw] of the current frame x[t] followed by
//   out[t] = P[t][0, co) + U (Z1[t - 1] + Z2[t - 2])
// where P[t] = down * x[t] + packed_bias, Z1 = P[t][co, co + r),
// Z2 = P[t][co + r, co + 2r) and U = up [co, r] (a 1x1 convolution). The
// projections Z of the two previous frames are the causal cache (zeros before
// the first frame). Rank 0 is a plain spatial convolution of the current
// frame. Checkpoints come unfolded (`bias` [co], down[0, co) still holds the
// sum weight; see FoldTlr) or folded (`packed_bias` [co + 2r]).
//
// This file is the CPU part: checkpoint metadata, the Wan 2.1 decoder
// geometry it must match, the fold and a CPU reference of the streaming TLR
// convolution in the channels-last layout of vae.hip.
#ifndef GUFO_MODELS_WAN22_LIGHTVAE_HPP_
#define GUFO_MODELS_WAN22_LIGHTVAE_HPP_

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::wan22 {

/// Residual blocks of the Wan 2.1 decoder in module order: 0, 1 the mid
/// block, then three per up block (2..4, 5..7, 8..10, 11..13).
inline constexpr int kWan21ResidualBlocks = 14;

/// One retained temporal convolution of a LightVAE checkpoint
/// ("packed_records"): native Wan module path below "decoder.", the shape of
/// the original 3D kernel [co, ci, kt, kh, kw], its spatial padding and rank.
struct LightVaeConv {
  std::string path;
  int co{0}, ci{0}, kt{0}, kh{0}, kw{0};
  int padding{0};
  int rank{-1};  // -1: geometry only (Wan21TemporalConvs)
  bool bias{true};
};

struct LightVaeArchitecture {
  std::vector<int> kept;            // retained residual blocks, ascending
  std::vector<LightVaeConv> convs;  // retained temporal convolutions
  bool folded{false};               // tensors carry `packed_bias`
  [[nodiscard]] bool Kept(int block) const;
  [[nodiscard]] const LightVaeConv* Find(std::string_view path) const;
};

/// Native module path of residual block `index` ("middle.0", "middle.2",
/// "upsamples.N"); empty when out of range.
[[nodiscard]] std::string Wan21ResidualBlockPath(int index);
/// Input and output channels of residual block `index`.
void Wan21ResidualBlockChannels(int index, int* cin, int* cout);

/// The temporal convolutions a Wan 2.1 decoder keeps with these residual
/// blocks (rank -1): conv1, residual.2 / residual.6 of each kept block, both
/// upsampler time_conv layers and head.2.
[[nodiscard]] std::vector<LightVaeConv> Wan21TemporalConvs(
    const std::vector<int>& kept);

/// Reads the architecture from a safetensors header (the JSON text after the
/// 8-byte length): __metadata__.checkpoint_metadata holds family, kept and
/// packed_records; `folded` is set when the tensors carry packed_bias.
bool ParseLightVaeHeader(std::string_view header_json,
                         LightVaeArchitecture* architecture,
                         std::string* error);
/// ParseLightVaeHeader of a .safetensors file.
bool ReadLightVaeArchitecture(const std::filesystem::path& path,
                              LightVaeArchitecture* architecture,
                              std::string* error);

/// Checks family wan21, the kept blocks and that the records are exactly
/// Wan21TemporalConvs(kept) with valid ranks (0 <= r <= min(co, 2 ci kh kw)).
bool CheckWan21LightVae(const LightVaeArchitecture& architecture,
                        std::string* error);

/// Folds an unfolded TLR kernel in place, as LightVAE's TLR.fold:
/// down[o] -= sum_r up[o, r] (down[co + r] + down[co + rank + r]) for the
/// first co output rows. `down` is [co + 2 rank, ci, kh, kw], `up` [co, rank].
void FoldTlr(std::span<float> down, std::span<const float> up, int co, int ci,
             int kh, int kw, int rank);

/// The LightVAE decoder file of this process (`serve video --vae-decoder`,
/// router preset `vae-decoder = ...`); empty (the default) keeps the Wan 2.1
/// VAE decoder. LoadWanVaeDecoder (vae.hpp) reads it.
void SetLightVaeDecoderFile(std::filesystem::path file);
[[nodiscard]] std::filesystem::path LightVaeDecoderFile();

/// CPU reference of a folded TLR convolution over a chunk of frames in the
/// layout of vae.hip: `in` [frames, height, width, ci] channels-last, `down`
/// [co + 2 rank, ci, kh, kw] (kh = kw, padding kh / 2), `packed_bias`
/// [co + 2 rank], `up` [co, rank], `history` [2, height, width, 2 rank] the
/// projections Z of the last two stream frames (updated), `out`
/// [frames, height, width, co]. The GPU path computes P with a GEMM, gathers
/// Z1[t - 1] + Z2[t - 2] from P and `history`, multiplies by U and adds.
void TlrReference(std::span<const float> in, int frames, int height, int width,
                  int ci, std::span<const float> down,
                  std::span<const float> packed_bias, std::span<const float> up,
                  int co, int rank, int kernel, std::vector<float>* history,
                  std::vector<float>* out);

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_LIGHTVAE_HPP_
