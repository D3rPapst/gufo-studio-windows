// Hi3D v1.0 (hi3d-official/Hi3Dv1.0, formerly Sparc3D; Hi3D Open License 1.0):
// architecture and sampler constants as published in the HF snapshot
// (transformer_*/config.json, vae/config.json, scheduler/scheduler_config.json)
// and read off the official `sparc3d` package (models/transformers,
// models/autoencoders, schedulers, pipelines). Cross-checked against the
// safetensors headers on 2026-11-29. Nothing here executes upstream code.
// Hi3D refines a coarse mesh with an image: voxelize the mesh, flow-sample a
// 32-channel latent per voxel (Heun, 25 steps), decode with a PTv3 decoder to
// per-corner SDF + deformation, FlexiCubes, fill holes; up to three passes
// 64^3 -> 512^3, 128^3 -> 1024^3, 192^3 -> 1536^3.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <cstddef>
#include <cstdint>

namespace gufo::hi3d {

// --- Flow transformer (Sparc3DTransformer; transformer_512 and transformer_1024 share it) ---
struct DitConfig {
    static constexpr int width = 2112;          // model_channels
    static constexpr int heads = 22;
    static constexpr int head_dim = width / heads;  // 96
    static constexpr int layers = 24;
    static constexpr int mlp = 8448;            // int(2112 * 4.0), GELU(tanh)
    static constexpr int cond_dim = 2048;       // DINOv2-L (1024) | CLIP-L pooled (1024)
    static constexpr int cond_tokens = 2917;    // 1 + 54 * 54 DINOv2 tokens at 756 px
    static constexpr int time_freq = 256;       // sinusoid [cos | sin], max period 10000
    static constexpr int latent_channels = 32;  // in_channels = out_channels
    static constexpr int io_channels = 256;     // io_block_channels[0]
    static constexpr int io_res_blocks = 2;     // num_io_res_blocks
    static constexpr float block_norm_eps = 1e-6f;  // LayerNorm32 (blocks and IO ResBlocks)
    static constexpr float final_norm_eps = 1e-5f;  // F.layer_norm before out_layer
    static constexpr int modulation = 6 * width;    // shift/scale/gate msa, shift/scale/gate mlp
    // Self-attention only: 3-D RoPE on q/k BEFORE the per-head RMS norm
    // (F.normalize * gamma[head] * sqrt(96)); cross-attention has neither.
    // freq_dim = 96 / 3 / 2 = 16 angles per axis, pairs (x[2p], x[2p+1]), p / 16 = axis.
    static constexpr int rope_freqs_per_axis = head_dim / 3 / 2;  // 16
    static constexpr float rope_base = 10000.f;
    // Frequency adjustment (RotaryPositionEmbedder._update_freqs) when the largest token
    // coordinate is >= 64: train length 64, infer length (64 + max) / 2, threshold 24.
    static constexpr int rope_train_length = 64;
    static constexpr float rope_threshold = 24.f;
};

// IO ResBlocks (SparseResBlock3d): channels -> hidden = out / 2 -> out.
//   input_blocks.0  256 -> 256   (full resolution)
//   input_blocks.1  256 -> 2112  with SparseDownsample(2) first (mean over the 2^3 children)
//   out_blocks.0    4224 -> 256  (concat with skip 1) with SparseUpsample(2) first
//   out_blocks.1    512 -> 256   (concat with skip 0)
struct IoBlockShape {
    int channels;
    int out_channels;
    bool downsample;
    bool upsample;
    int hidden() const { return out_channels / 2; }
};
constexpr IoBlockShape kInputBlocks[2] = {{256, 256, false, false}, {256, 2112, true, false}};
constexpr IoBlockShape kOutBlocks[2] = {{4224, 256, false, true}, {512, 256, false, false}};

// SparseDownsample uses torch.scatter_reduce(zeros, ..., "mean") with the default
// include_self = True: the zero row counts as one more element, mean = sum / (n + 1).
constexpr bool kDownsampleMeanIncludesZero = true;

// Latent normalisation of both transformers (config.json latent_mean / latent_std):
// the decoder receives z * std + mean.
constexpr float kLatentMean[32] = {
    -0.00155994f, 0.03314649f, -0.00307796f, 0.00630751f, -0.00835457f, -0.03860179f, 0.02528263f, 0.0374062f,
    -0.06209833f, -0.00539356f, -0.02110271f, 0.05126001f, 0.00753371f, 0.02866821f, 0.02772475f, -0.02131735f,
    -0.02799912f, 0.01084617f, 0.03433723f, -0.009031f, -0.00121899f, -0.01944244f, 0.01641873f, -0.01063657f,
    -0.01990618f, 0.04856062f, 0.01747232f, -0.02387775f, 0.03216169f, -0.03732105f, -0.03730354f, -0.01948937f};
constexpr float kLatentStd[32] = {
    0.61686146f, 0.8011532f, 0.854892f, 0.96384716f, 0.7700591f, 0.6285985f, 0.61541015f, 0.7436831f,
    0.6276261f, 1.0184228f, 0.77113867f, 0.6262799f, 0.68749195f, 0.62698966f, 0.7549124f, 0.615774f,
    0.6378066f, 0.80406f, 0.83846325f, 0.6912039f, 0.6922758f, 0.79321617f, 0.6347593f, 0.638483f,
    0.67194235f, 0.7351938f, 0.84781533f, 0.9301291f, 0.6269144f, 0.6790608f, 0.6519877f, 0.7769204f};

// --- Sampler (FlowMatchHeunScheduler + FlowMatchSchedule, schedulers/schedule.py) ---
struct SamplerConfig {
    static constexpr int steps = 25;
    static constexpr float sigma_min = 0.002f;
    static constexpr float time_rescale = 2.0f;
    // token warp w = clamp((19 n - 20000) / (3 n + 60000), 1, 5), n = voxels of the pass
    static constexpr float gamma_high = 0.04f;   // while warped t > 0.985
    static constexpr float gamma_low = 0.002f;
    static constexpr float gamma_switch = 0.985f;
    // Guidance against the all-zero condition: scale 4 at t >= 1, 10 t^2 on [0.7, 1),
    // none below 0.7 (no negative pass there). pred = neg + s * (pos - neg).
    static constexpr float guidance_first = 4.f;
    static constexpr float guidance_from = 0.7f;
    static constexpr float guidance_quadratic = 10.f;
};

// --- Pipeline ladder (pipelines/sparc3d_pipeline.py) ---
struct PipelineConfig {
    static constexpr int structure_res[3] = {64, 128, 192};
    static constexpr int output_res[3] = {512, 1024, 1536};
    static constexpr int voxel_budget[3] = {80000, 90000, 110000};
    static constexpr int target_faces[3] = {1000000, 1000000, 2000000};
    static constexpr std::size_t decode_ceiling = 12000000;  // decoded points before another pass
    static constexpr float component_face_ratio = 0.005f;   // smaller parts are dropped
    // Voxelizer (ops/voxelize.py MeshVoxelizer + adaptive_vox): centre of the eps-expanded
    // bbox -> res/2, scale (res - 2 pad - 2 eps) / longest side; shrink by 0.95 while the
    // voxel count exceeds the budget.
    static constexpr int vox_pad = 3;
    static constexpr float vox_eps = 1e-6f;
    static constexpr double vox_shrink = 0.95;  // Python float
    static constexpr int fill_hole_max_loop = 10000;
};

// --- VAE decoder (SparconvVAE / PTv3MeshDecoder, 94 M parameters, F32) ---
struct DecoderConfig {
    static constexpr int z_channels = 32;
    static constexpr int stages = 4;
    static constexpr int channels[stages] = {128, 256, 512, 512};
    static constexpr int depth = 2;              // ResBlocks per stage
    static constexpr int mid_heads = 32;         // 512 / 32 = head 16
    static constexpr int mid_depth = 2;          // attention blocks: order "z", then "z-trans"
    static constexpr int patch = 48;             // points per attention window
    static constexpr int mlp_ratio = 4;          // GELU (erf)
    static constexpr int out_channels = 40;      // 8 sign logits + 8 sdf + 24 deform
    static constexpr int group_norm_groups = 32; // PointGroupNorm, >= 4 channels per group
    static constexpr float group_norm_eps = 1e-6f;   // also added to the element count
    static constexpr float layer_norm_eps = 1e-5f;   // LayerNormFP32 (cpe, norm1, norm2)
    static constexpr std::size_t resnet_skip_points = 12000000;  // ResBlock is a no-op above
    // Unpooling child k sits at 2 p + (k >> 2, (k >> 1) & 1, k & 1) (x is the HIGH bit,
    // unlike TRELLIS.2's channel2spatial); children follow parent order, k ascending.
    // Activations (Point.ALL_LAYOUTS): sdf = tanh (8, denorm x1), deform = tanh * 0.5 (8 x 3).
};

}  // namespace gufo::hi3d
