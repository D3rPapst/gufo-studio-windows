// Hi3D: flow transformer (Sparc3DTransformer), FP32 CPU reference with streamed blocks.
// Same torso as TRELLIS.2's flow DiT (trellis2/dit.hpp: shared AdaLN modulation 6 x width
// plus a learned vector per block, self-attention with RoPE + qk RMS norm, cross-attention
// on the image tokens, GELU(tanh) MLP), but
//   * width 2112, 22 heads of 96, 24 blocks, MLP 8448, condition 2917 x 2048;
//   * RoPE before the RMS norm, 16 frequencies per axis, frequency adjustment for
//     coordinates >= 64; cross-attention without qk norm;
//   * TRELLIS v1 IO path: input_layer 32 -> 256, two SparseResBlock3d (the second
//     downsamples x2 and widens to 2112), the blocks run on the coarse voxels, two
//     out blocks (the first upsamples) with skip concatenation, LayerNorm, out_layer 256 -> 32.
// Weights are read straight from the official transformer_*/model.safetensors (F16 matrices
// widened to F32, spconv kernels [Co,3,3,3,Ci] = [Co, 27*Ci]); no converter needed.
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

struct DitShape {
    int width = DitConfig::width;
    int heads = DitConfig::heads;
    int layers = DitConfig::layers;
    int mlp = DitConfig::mlp;
    int cond_dim = DitConfig::cond_dim;
    int time_freq = DitConfig::time_freq;
    int latent = DitConfig::latent_channels;
    int io = DitConfig::io_channels;
    int head_dim() const { return width / heads; }
};

// SparseResBlock3d; all matrices transposed ([in, out]).
struct IoBlockWeights {
    int channels = 0, out_channels = 0, hidden = 0;
    bool downsample = false, upsample = false;
    std::vector<float> norm1_w, norm1_b;     // [channels] (affine LayerNorm, eps 1e-6)
    std::vector<float> conv1_wt, conv1_b;    // [27 * channels, hidden]
    std::vector<float> conv2_wt, conv2_b;    // [27 * hidden, hidden]
    std::vector<float> emb_wt, emb_b;        // [width, 2 * hidden] -> scale | shift
    std::vector<float> lin_wt, lin_b;        // [hidden, out]
    std::vector<float> skip_wt, skip_b;      // [channels, out] (empty = identity)
};

struct DitStemWeights {
    std::vector<float> t0_wt, t0_b;          // [time_freq, width]
    std::vector<float> t2_wt, t2_b;          // [width, width]
    std::vector<float> ada_wt, ada_b;        // [width, 6 * width]
    std::vector<float> in_wt, in_b;          // [latent, io]
    std::vector<float> out_wt, out_b;        // [io, latent]
    IoBlockWeights input[2], output[2];
};

struct DitBlockWeights {
    std::vector<float> modulation;           // [6 * width]
    std::vector<float> norm2_w, norm2_b;     // [width]
    std::vector<float> qkv_wt, qkv_b;        // [width, 3 * width] (q | k | v)
    std::vector<float> q_gamma, k_gamma;     // [width] = [heads, 96]
    std::vector<float> self_out_wt, self_out_b;
    std::vector<float> cq_wt, cq_b;          // [width, width]
    std::vector<float> ckv_wt, ckv_b;        // [cond_dim, 2 * width] (k | v)
    std::vector<float> cross_out_wt, cross_out_b;
    std::vector<float> mlp0_wt, mlp0_b;      // [width, mlp]
    std::vector<float> mlp2_wt, mlp2_b;      // [mlp, width]
};

class DitWeights {
public:
    using BlockLoader = std::function<bool(int layer, DitBlockWeights* out, std::string* error)>;
    // transformer_512/model.safetensors or transformer_1024/model.safetensors.
    static bool FromFile(const std::filesystem::path& file, DitWeights* out, std::string* error);
    // Deterministic pseudo-random weights for tests (any shape; norms 1/0).
    static DitWeights Random(const DitShape& shape, std::uint32_t seed, float scale = 0.05f);

    DitShape shape;
    DitStemWeights stem;
    BlockLoader load_block;
};

// Timestep embedding t_embedder(t) (no SiLU after mlp.2) and the shared modulation
// adaLN_modulation(t_emb) = Linear(SiLU(t_emb)); t is the model time (1000 * sigma).
std::vector<float> dit_time_embedding(const DitWeights& w, float t);
std::vector<float> dit_modulation(const DitWeights& w, const std::vector<float>& t_emb);

// One transformer block in place on hidden [n, width] (coarse coordinates for RoPE).
bool dit_block_cpu(const DitShape& s, const DitBlockWeights& b, float* hidden, const std::vector<Coord>& coords,
                   const float* mod, const float* cond, int cond_tokens, std::string* error);

// RoPE frequency table for the given largest coordinate (adjusted when >= 64).
std::vector<float> rope_frequencies(int freq_dim, int max_coord);

struct DitTrace {
    std::vector<Coord> coarse_coords;   // after the downsampling block
    std::vector<float> block0_in;       // [coarse, width] input of blocks.0
    std::vector<float> mod;             // [6 * width]
    std::vector<float> block0_out;      // only with layer_limit >= 1
};

struct DitForwardOptions {
    int layer_limit = -1;          // >= 0: run only this many blocks (0 = stop after the input path)
    bool stop_after_blocks = false;  // with layer_limit: skip the out path, v stays empty
};

// One velocity prediction. x: [n, 32] at `coords` (full structure resolution); cond:
// [cond_tokens, cond_dim]; t: model time. v: [n, 32].
bool dit_forward_cpu(const DitWeights& w, const float* x, const std::vector<Coord>& coords, const float* cond,
                     int cond_tokens, float t, std::vector<float>* v, DitTrace* trace, std::string* error,
                     const DitForwardOptions& options = {});

#if GUFO_HI3D_HIP
// GPU path (dit_hip.hip): all weights resident (blocks and IO convs F16 as in the file,
// stem F32), the image condition's cross-attention K/V cached per block, the all-zero
// negative condition handled exactly (keys and values are the to_kv bias, so the
// attention output is the value bias and the branch adds to_out(v_bias) to every token).
class DitHip {
public:
    ~DitHip();
    static std::unique_ptr<DitHip> Create(const std::filesystem::path& file, std::string* error);
    // Caches K/V of `cond` [tokens, cond_dim] for every block.
    bool SetCondition(const float* cond, int tokens, std::string* error);
    bool Forward(const float* x, const std::vector<Coord>& coords, float t, bool negative, std::vector<float>* v,
                 DitTrace* trace, std::string* error, const DitForwardOptions& options = {});
    std::size_t device_bytes() const;
    const DitShape& shape() const;

private:
    struct Impl;
    explicit DitHip(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace gufo::hi3d
