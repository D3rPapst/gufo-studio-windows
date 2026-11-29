// Hi3D: PTv3 mesh decoder (vae/model.safetensors: SparconvVAE.decoder = PTv3MeshDecoder,
// 94 M parameters, F32), FP32 CPU reference.
//   z_to_f    SubM conv 32 -> 512
//   mid       ResBlock 512, 2 x serialized attention block (window 48 along the z-order
//             curve, then the transposed z-order curve; 32 heads x 16; cpe = SubM conv +
//             Linear + LayerNorm), ResBlock 512
//   dec3..0   2 ResBlocks each (512 -> 512, 512 -> 256, 256 -> 128, 128 -> 128), the first
//             three followed by unpooling x2: an occupancy head (GroupNorm, Swish, conv -> 8
//             logits) keeps child k where logit > 0, features from Linear(C, 8C)
//   conv_out  GroupNorm, Swish, conv 128 -> 40: 8 sign logits, 8 sdf + 24 deform (tanh)
// ResBlock = GroupNorm(32) -> Swish -> conv -> GroupNorm -> Swish -> conv, + Linear skip
// when the width changes. Sparse convs, GroupNorm statistics and the unpooling follow the
// official code; the reference runs Linear layers and the window attention in FP16 under
// autocast, this path in FP32.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/models/hi3d/config.hpp"
#include "src/models/hi3d/ops_cpu.hpp"

namespace gufo::hi3d {

struct GroupNormWeights {
    std::vector<float> w, b;
};

struct ResBlockWeights {
    int in = 0, out = 0;
    GroupNormWeights gn1, gn2;
    std::vector<float> conv1_wt, conv1_b;   // [27 * in, out]
    std::vector<float> conv2_wt, conv2_b;   // [27 * out, out]
    std::vector<float> res_wt, res_b;       // [in, out] (empty = identity)
};

struct AttnBlockWeights {
    int channels = 0;
    std::vector<float> cpe_conv_wt, cpe_conv_b;   // [27 * C, C]
    std::vector<float> cpe_lin_wt, cpe_lin_b;     // [C, C]
    std::vector<float> cpe_ln_w, cpe_ln_b;
    std::vector<float> norm1_w, norm1_b, norm2_w, norm2_b;
    std::vector<float> qkv_wt, qkv_b;             // [C, 3C]
    std::vector<float> proj_wt, proj_b;           // [C, C]
    std::vector<float> fc1_wt, fc1_b;             // [C, 4C]
    std::vector<float> fc2_wt, fc2_b;             // [4C, C]
};

struct UnpoolWeights {
    int channels = 0;
    GroupNormWeights gn;
    std::vector<float> cls_wt, cls_b;             // [27 * C, 8]
    std::vector<float> proj_wt;                   // [C, 8C], no bias
};

struct DecoderWeights {
    std::vector<float> z_to_f_wt, z_to_f_b;       // [27 * 32, 512]
    ResBlockWeights mid_in, mid_out;
    AttnBlockWeights mid_attn[DecoderConfig::mid_depth];
    ResBlockWeights stage_blocks[DecoderConfig::stages][DecoderConfig::depth];   // index = s (dec<s>)
    UnpoolWeights unpool[DecoderConfig::stages];  // s = 3, 2, 1 (dec0 has none)
    GroupNormWeights out_gn;
    std::vector<float> out_wt, out_b;             // [27 * 128, 40]

    // vae/model.safetensors ("decoder." names as in the checkpoint).
    static bool FromFile(const std::filesystem::path& file, DecoderWeights* out, std::string* error);
    std::size_t parameter_count() const;
};

// Decoded points at the final resolution (the original's decoded Point).
struct DecodedPoints {
    int resolution = 0;                 // 8 x the latent grid (64 -> 512)
    std::vector<Coord> coords;          // grid_coord
    std::vector<float> feat;            // [n, 32]: tanh(sdf 8 | deform 8 x 3)
    std::vector<float> sign;            // [n, 8] sign logits (sdf_sign)
    float matrix[16] = {};              // grid -> normalised frame (from the LATENT grid coords)
};

struct DecoderTrace {
    std::vector<std::size_t> points_per_level;   // after z_to_f and each unpooling
};

// Point._build_matrix of the latent grid: centre = mean, scale = max |c - centre| + 1e-8.
void grid_matrix(const std::vector<Coord>& coords, float matrix[16]);

// PTv3 serialization: argsort of the z-order code ("z") or of the code with x and y
// swapped ("z-trans"); codes are unique for unique coordinates.
std::vector<std::int32_t> serialized_order(const std::vector<Coord>& coords, bool transposed);

// Window attention of one block over `order` (see SerializedAttention: windows of `patch`
// consecutive points; when n > patch and n % patch != 0 the last r points attend over the
// last `patch` points). qkv [n, 3C] -> out [n, C] (before proj).
void window_attention(const float* qkv, int n, int channels, int heads, int patch, const std::vector<std::int32_t>& order,
                      float* out);

// latents: [n, 32] (already z * std + mean) at `coords` of a `resolution`^3 grid.
bool decode_cpu(const DecoderWeights& w, const std::vector<Coord>& coords, const float* latents, int resolution,
                DecodedPoints* out, std::string* error, DecoderTrace* trace = nullptr);

#if GUFO_HI3D_HIP
// GPU path (decoder_hip.hip): F32 weights resident; occupancy masks, child lists and the
// window index arrays are built on the host (one [n, 8] download per unpooling).
class DecoderHip {
public:
    ~DecoderHip();
    static std::unique_ptr<DecoderHip> Create(const std::filesystem::path& file, std::string* error);
    bool Decode(const std::vector<Coord>& coords, const float* latents, int resolution, DecodedPoints* out,
                std::string* error, DecoderTrace* trace = nullptr);
    std::size_t device_bytes() const;

private:
    struct Impl;
    explicit DecoderHip(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace gufo::hi3d
