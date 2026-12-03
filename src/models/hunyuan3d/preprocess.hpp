// Hunyuan3D-2.1: image preprocessing after hy3dshape ImageProcessorV2 (size 512, border 0.15)
// and DinoImageEncoder's transform:
//   1. recenter: alpha bounding box (numpy nonzero, exclusive max like the reference slice),
//      scale the crop to int(size * 0.85) on the longer side with cv2 INTER_AREA (RGBA),
//      centre it on a transparent square of the longer input side, composite on white in
//      float32 and truncate to uint8;
//   2. cv2 INTER_CUBIC resize to 512 x 512 (OpenCV's fixed-point uint8 path);
//   3. x/255*2-1, then (x+1)/2, torchvision Resize(518, bilinear, antialias) + CenterCrop(518),
//      ImageNet mean/std -> float [3, 518, 518].
// Images without transparency are taken whole (the reference treats them as fully opaque).
// AI-assisted (Claude Code), 2026-12-03.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gufo::hunyuan3d {

struct Preprocessed {
    std::vector<float> pixels;          // [3, 518, 518] normalised (CHW)
    std::vector<std::uint8_t> recentered;  // RGB8 square (side = max(width, height)) after step 1
    int recentered_size = 0;
    std::vector<std::uint8_t> rgb512;   // RGB8 512 x 512 after step 2
    int bbox[4] = {0, 0, 0, 0};         // x, y, w, h of the alpha > 0 region (exclusive max)
};

// rgba: packed RGBA8, row-major. False (with *error) for an empty alpha plane.
bool preprocess_rgba(const std::uint8_t* rgba, int width, int height, Preprocessed* out, std::string* error);

// cv2.resize(..., INTER_AREA) for uint8 images with `channels` interleaved channels.
std::vector<std::uint8_t> resize_area_u8(const std::uint8_t* src, int width, int height, int channels, int out_width,
                                         int out_height);
// cv2.resize(..., INTER_CUBIC) for uint8 images (fixed-point coefficients, replicated border).
std::vector<std::uint8_t> resize_cubic_u8(const std::uint8_t* src, int width, int height, int channels,
                                          int out_width, int out_height);
// torch interpolate(mode="bilinear", antialias=True, align_corners=False) on CHW float planes.
std::vector<float> resize_bilinear_aa(const float* src, int channels, int height, int width, int out_height,
                                      int out_width);

}  // namespace gufo::hunyuan3d
