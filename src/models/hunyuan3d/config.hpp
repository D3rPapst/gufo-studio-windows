// Hunyuan3D-2.1 shape (tencent/Hunyuan3D-2.1, hunyuan3d-dit-v2-1; Tencent Hunyuan 3D 2.1
// Community License): architecture constants from config.yaml and hy3dshape (read
// 2026-12-03). The model shares TripoSG's layout (src/models/triposg), so the DiT, VAE
// decoder and DINOv2 code there runs it with the shapes below.
//   * conditioning: DINOv2-L at 518 px, 1370 tokens (CLS + 37x37), zero tokens as negative
//   * DiT: 21 blocks, width 2048, 16 heads, timestep token in front, U-Net skips, LayerNorm
//     eps 1e-6, MoE FFN (8 experts, top 2, shared expert) in blocks 15..20, 4096 latent tokens
//   * flow matching: sigma = linspace(0, 1, steps), then 1; t = sigma (in [0, 1]);
//     x <- x + (sigma_{i+1} - sigma_i) * v, CFG 5.0
//   * VAE decoder: latents / scale_factor, 16 self-attention blocks (16 heads x 64, per-head
//     q/k LayerNorm), cross-attention query block, value ~ +1 inside / -1 outside, level 0
//   * volume: cube [-1.01, 1.01]^3; the reference decodes a dense (res+1)^3 grid
// AI-assisted (Claude Code), 2026-12-03.
#pragma once

#include <vector>

#include "src/models/triposg/dit.hpp"
#include "src/models/triposg/vae.hpp"

namespace gufo::hunyuan3d {

struct Config {
    static constexpr int image_size = 518;            // DINOv2 input (Resize 518 + CenterCrop 518)
    static constexpr int dino_grid = 37;              // 518 / 14
    static constexpr int cond_tokens = 1 + dino_grid * dino_grid;  // 1370
    static constexpr int processor_size = 512;        // ImageProcessorV2 size
    static constexpr float border_ratio = 0.15f;      // recenter margin
    static constexpr int latent_tokens = 4096;
    static constexpr int latent_channels = 64;
    static constexpr float scale_factor = 1.0039506158752403f;
    static constexpr int train_timesteps = 1000;
    static constexpr int default_steps = 50;
    static constexpr float default_guidance = 5.f;
    static constexpr float bounds = 1.01f;
    static constexpr float floater_ratio = 0.005f;    // FloaterRemover: components < 0.5 % of the largest
};

// Grid levels of the VAE decode for `resolution` (samples per axis at the end): halve down
// to the first level below 2 x 128, i.e. a dense coarse grid of 128..255 per axis, then
// only the band (unsaturated values or a sign change, dilated by one coarse voxel) at each
// finer level - the cascade of the reference HierarchicalVolumeDecoding / TripoSG. Until
// 2.2.22 the coarse grid was 256 dense (16.8 M of the 19.7 M points of a 512 run). The
// coarse spacing stays <= 2.02 / 127 = 0.016, below the ~0.02 depth of the decoder's
// unsaturated shell on each side of the surface, so every surface still leaves a mark on
// the coarse grid (see sdf_grid_test SaturatedCascadeTest).
inline std::vector<int> grid_levels(int resolution) {
    std::vector<int> levels{resolution};
    while (levels.front() % 2 == 0 && levels.front() / 2 >= 128) levels.insert(levels.begin(), levels.front() / 2);
    return levels;
}

// Whole-job progress for /v1/3d/generations (the runner sets whole_job_progress): estimated
// seconds per stage on the .198 GPU. GPU run 03.12.2026 at 512: encode 0.7 s, 50 steps
// with CFG 130 s (2.65 s per step), mesh 4.8 s; decode with the 128 -> 256 -> 512 cascade
// estimated from ~6 M points at the measured 5.3 us per point (the old dense-256 grid took
// 104.8 s for 19.7 M points).
struct ProgressWeights {
    enum Stage { kEncode = 0, kDenoise, kDecode, kMesh, kExport };
    double seconds[5] = {};

    ProgressWeights(int steps, bool cfg, int resolution, bool preview) {
        const double r = resolution >= 512 ? 1.0 : resolution >= 384 ? 0.5625 : 0.25;  // (res / 512)^2
        seconds[kEncode] = 1.5;
        seconds[kDenoise] = (steps > 1 ? steps - 1 : 1) * (cfg ? 2.65 : 1.35);
        seconds[kDecode] = resolution >= 512 ? 35 : resolution >= 384 ? 47 : 15;  // 384: 192^3 dense
        seconds[kMesh] = 5 * r;
        seconds[kExport] = preview ? 2 : 0.5;
    }
    // Per mille of the whole job when `stage` is `fraction` done.
    int PerMille(Stage stage, double fraction) const {
        double total = 0, done = 0;
        for (int i = 0; i < 5; ++i) {
            total += seconds[i];
            if (i < stage) done += seconds[i];
        }
        done += seconds[stage] * (fraction < 0 ? 0 : fraction > 1 ? 1 : fraction);
        return static_cast<int>(1000.0 * done / total);
    }
};

inline triposg::DitShape dit_shape() {
    triposg::DitShape s;  // width 2048, 16 heads, 21 layers, mlp 8192, cross 1024, in 64 (as TripoSG)
    s.norm_eps = 1e-6f;
    s.qk_norm_eps = 1e-6f;
    s.out_norm_eps = 1e-6f;
    s.moe_layers = 6;
    s.experts = 8;
    s.moe_top_k = 2;
    return s;
}

inline triposg::VaeShape vae_shape() {
    triposg::VaeShape s;  // width 1024, 16 layers, mlp 4096, latent 64, 8 freqs (as TripoSG)
    s.heads = 16;         // head_dim 64
    s.norm_eps = 1e-6f;
    s.cross_norm_eps = 1e-6f;
    s.out_norm_eps = 1e-5f;  // geo_decoder.ln_post = nn.LayerNorm(width)
    s.qk_norm = true;
    s.qk_norm_eps = 1e-6f;
    s.negate_output = false;  // positive inside
    s.pad_heads_128 = true;   // HIP: fused attention kernel for the grid queries
    return s;
}

}  // namespace gufo::hunyuan3d
