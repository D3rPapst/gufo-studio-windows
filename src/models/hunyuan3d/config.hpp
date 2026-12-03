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
