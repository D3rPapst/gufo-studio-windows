// Hi3D: image conditioning (models/conditioners/image.py + utils/image.py), FP32 CPU
// reference.
//   prepare   alpha bounding box (alpha > 0), square crop centred on it (overhang is
//             transparent), composite over white with PIL's paste rounding, pad to a
//             square 1.2 x larger, subject centred
//   DINOv2-L  facebook/dinov2-large (HF Dinov2Model) at 756 px: the prepared image /255,
//             bilinear (align_corners = False, no antialias) to 756, ImageNet mean/std,
//             position table 37 x 37 -> 54 x 54 bicubic (A = -0.75, size 54, i.e. scale
//             37 / 54 as in transformers 4.46), last_hidden_state (final LayerNorm) -> 2917 x 1024
//   CLIP-L    openai/clip-vit-large-patch14 vision tower at 224 px: PIL LANCZOS resize,
//             CLIP mean/std, pre_layrnorm, 24 layers (quick_gelu), pooler = post_layernorm
//             of the class token -> 1024
//   condition [L2(dino tokens) | L2(clip pooled) on every token] -> [2917, 2048]
// The snapshots are read straight from encoder/dinov2-large and
// encoder/clip-vit-large-patch14 (HF names, F32). The TripoSG DINOv2 port is the same
// network at 224 px from a converted file; this one takes the HF names and any size.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace gufo::hi3d {

struct EncoderConfig {
    static constexpr int width = 1024;
    static constexpr int heads = 16;
    static constexpr int layers = 24;
    static constexpr int mlp = 4096;
    static constexpr int patch = 14;
    static constexpr int dino_size = 756;            // 54 x 54 patches
    static constexpr int clip_size = 224;            // 16 x 16 patches
    static constexpr int dino_trained_grid = 37;     // 1369 + 1 positions (518 px)
    static constexpr float dino_eps = 1e-6f;
    static constexpr float clip_eps = 1e-5f;
    static constexpr float subject_padding = 1.2f;
    static constexpr float dino_mean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float dino_std[3] = {0.229f, 0.224f, 0.225f};
    static constexpr float clip_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static constexpr float clip_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};
};

// One pre-LN ViT (DINOv2 or the CLIP vision tower). Matrices transposed ([in, out]).
struct VitWeights {
    bool clip = false;                    // quick_gelu, pre/post LayerNorm, no LayerScale
    float eps = EncoderConfig::dino_eps;
    int grid = 0;                         // patches per side of `pos`
    std::vector<float> patch_wt, patch_b; // [3 * 14 * 14, W], [W] (CLIP: no bias -> zeros)
    std::vector<float> cls;               // [W]
    std::vector<float> pos;               // [1 + grid^2, W] for the encoder input size
    std::vector<float> pre_w, pre_b;      // CLIP pre_layrnorm
    std::vector<float> final_w, final_b;  // DINOv2 layernorm / CLIP post_layernorm
    struct Layer {
        std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
        std::vector<float> qkv_wt, qkv_b;     // [W, 3W] (q | k | v)
        std::vector<float> out_wt, out_b;
        std::vector<float> ls1, ls2;          // DINOv2 LayerScale (empty for CLIP)
        std::vector<float> fc1_wt, fc1_b, fc2_wt, fc2_b;
    };
    std::vector<Layer> layers;
};

// dinov2-large/model.safetensors, position table interpolated to 54 x 54.
bool load_dinov2(const std::filesystem::path& dir, VitWeights* out, std::string* error, int image = EncoderConfig::dino_size);
// clip-vit-large-patch14/model.safetensors (vision tower only).
bool load_clip_vision(const std::filesystem::path& dir, VitWeights* out, std::string* error);

// HF Dinov2 interpolate_pos_encoding: [1 + n^2, W] -> [1 + m^2, W] (torch bicubic,
// size = m, i.e. scale n / m, align_corners = False; transformers 4.46).
std::vector<float> interpolate_positions(const std::vector<float>& table, int n, int m, int width);

// utils/image.py prepare_image on packed RGBA8 -> square RGB8 of side *side.
std::vector<std::uint8_t> prepare_image(const std::uint8_t* rgba, int width, int height, int* side);
// [3, size, size] network inputs from the prepared square.
std::vector<float> dino_pixels(const std::vector<std::uint8_t>& rgb, int side, int size = EncoderConfig::dino_size);
std::vector<float> clip_pixels(const std::vector<std::uint8_t>& rgb, int side, int size = EncoderConfig::clip_size);

// Tokens [1 + (size/14)^2, W]: DINOv2 last_hidden_state; CLIP: all tokens after the last
// layer with the pooled vector (post_layernorm of token 0) in *pooled.
bool vit_forward_cpu(const VitWeights& w, const float* pixels, int size, std::vector<float>* tokens,
                     std::vector<float>* pooled, std::string* error);

// [dino_tokens, 2048] from the L2-normalised DINOv2 tokens and CLIP pooled vector.
std::vector<float> build_condition(const std::vector<float>& dino_tokens, int tokens, const std::vector<float>& clip_pooled);

#if GUFO_HI3D_HIP
// GPU path (encoder_hip.hip): both towers in F32 like the original conditioner; the host
// copies are freed after the upload.
class EncoderHip {
public:
    ~EncoderHip();
    // `encoder_dir` = <snapshot>/encoder (dinov2-large, clip-vit-large-patch14).
    static std::unique_ptr<EncoderHip> Create(const std::filesystem::path& encoder_dir, std::string* error);
    // Packed RGBA8 -> [tokens, 2048] condition (prepare_image + both towers + build_condition).
    bool Encode(const std::uint8_t* rgba, int width, int height, std::vector<float>* cond, int* tokens,
                std::string* error);
    std::size_t device_bytes() const;

private:
    struct Impl;
    explicit EncoderHip(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace gufo::hi3d
