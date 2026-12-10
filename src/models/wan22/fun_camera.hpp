#ifndef GUFO_MODELS_WAN22_FUN_CAMERA_HPP_
#define GUFO_MODELS_WAN22_FUN_CAMERA_HPP_

// Written with AI assistance (Claude Code).
// Host-side parts of Wan 2.2 Fun 5B Control Camera (alibaba-pai, Apache-2.0;
// reference: aigc-apps/VideoX-Fun pipeline_wan2_2_fun_control.py,
// wan_camera_adapter.py, data/utils.py process_pose_file / ray_condition):
// camera frames and Plücker rays, the packing of the per-pixel-frame
// embedding into 24 channels per latent frame, the 52 start-image
// conditioning channels and the original-Wan -> Diffusers tensor names.
// No device code; unit-tested in tests/models/wan22/fun_camera_test.cpp.

#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/wan22/camera_path.hpp"

#if defined(__HIPCC__)
#define GUFO_FUNCAM_HD __host__ __device__
#else
#define GUFO_FUNCAM_HD
#endif

namespace gufo::models::wan22 {

/// Scene depth (in the pose units of the training trajectories) that the
/// gufo camera moves' depth-relative amounts are scaled with: the default
/// truck_left (0.2 depths) then moves 1.5 units, like VideoX-Fun's
/// asset/Pan_Left.txt (1.48 at frame 80) and ComfyUI's WanCameraEmbedding
/// "Pan Left" at speed 1 (base_T_norm 1.5).
inline constexpr double kFunCameraSceneDepth = 7.5;

/// Default pan (yaw) for Fun Camera in degrees: the model barely follows the
/// generic 15 degrees, 40 degrees gives a clearly visible pan (measured
/// 2026-12-09). Uni3C keeps the generic default.
inline constexpr double kFunCameraPanDegrees = 40.0;

/// Normalized focal lengths of VideoX-Fun's pose assets (asset/*.txt,
/// fx / width and fy / height of a 1280x720 RealEstate10K-style camera).
inline constexpr double kFunCameraFx = 0.532139961;
inline constexpr double kFunCameraFy = 0.946026558;

/// Channels of the camera embedding per latent frame (6 Plücker channels x
/// 4 pixel frames) and the adapter's pixel-unshuffle factor.
inline constexpr int kFunCameraChannels = 24;
inline constexpr int kFunCameraDownscale = 16;
/// Columns of the adapter's first convolution as a GEMM: 24 channels x a
/// 32x32 pixel patch (pixel unshuffle 16, then a 2x2 stride-2 convolution).
inline constexpr int kFunCameraPatchColumns =
    kFunCameraChannels * kFunCameraDownscale * kFunCameraDownscale * 4;
/// Conditioning channels behind the 48 noisy latent channels of the 100-
/// channel model input: 4 mask channels and 48 masked-video latent channels.
inline constexpr int kFunCameraConditionChannels = 52;
inline constexpr int kFunCameraInputChannels = 100;

/// One pixel frame's camera: intrinsics in pixels and the camera-to-world
/// matrix [R | t] (row-major 3x4) relative to the first frame (OpenCV axes:
/// x right, y down, z forward), as VideoX-Fun's get_relative_pose gives it.
struct FunCameraFrame {
  float fx{1}, fy{1}, cx{0}, cy{0};
  float c2w[12]{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
};

/// Intrinsics in pixels for a width x height video from normalized
/// fx / fy (of a 1280x720 pose source) as process_pose_file corrects them
/// for the aspect ratio; cx, cy at the centre.
void FunCameraIntrinsics(int width, int height, double fx_normalized,
                         double fy_normalized, FunCameraFrame* frame);

/// Camera frames for a gufo camera move over `frames` pixel frames
/// (BuildCameraPath with kFunCameraSceneDepth; the zoom multiplies the
/// focal lengths).
bool BuildFunCameraFrames(const CameraSpec& spec, int frames, int width,
                          int height, std::vector<FunCameraFrame>* out,
                          std::string* error);

/// The 6 Plücker values [o x d, d] of the ray through pixel (x, y) (pixel
/// centres at +0.5) of `frame`, as CameraCtrl's ray_condition.
GUFO_FUNCAM_HD inline void FunCameraPlucker(const FunCameraFrame& frame,
                                            int x, int y, float out[6]) {
  const float xs = (static_cast<float>(x) + 0.5F - frame.cx) / frame.fx;
  const float ys = (static_cast<float>(y) + 0.5F - frame.cy) / frame.fy;
  const float norm = sqrtf(xs * xs + ys * ys + 1.0F);
  const float dir[3] = {xs / norm, ys / norm, 1.0F / norm};
  float d[3];
  for (int r = 0; r < 3; ++r)
    d[r] = frame.c2w[r * 4] * dir[0] + frame.c2w[r * 4 + 1] * dir[1] +
           frame.c2w[r * 4 + 2] * dir[2];
  const float o[3] = {frame.c2w[3], frame.c2w[7], frame.c2w[11]};
  out[0] = o[1] * d[2] - o[2] * d[1];
  out[1] = o[2] * d[0] - o[0] * d[2];
  out[2] = o[0] * d[1] - o[1] * d[0];
  out[3] = d[0];
  out[4] = d[1];
  out[5] = d[2];
}

/// The pixel frame behind channel group `k` (0..3) of latent frame `g`: the
/// first frame is repeated four times, then frames go in groups of four.
GUFO_FUNCAM_HD inline int FunCameraPixelFrame(int g, int k) {
  const int p = 4 * g + k - 3;
  return p < 0 ? 0 : p;
}

/// One input of the adapter's first convolution as a GEMM row: token
/// (th, tw) of latent frame g, column ((c24 * 256 + i * 16 + j) * 2 + kh) * 2
/// + kw with c24 = plucker_channel * 4 + k. Returns the embedding value.
GUFO_FUNCAM_HD inline float FunCameraAdapterInput(const FunCameraFrame* frames,
                                                  int g, int th, int tw,
                                                  int column) {
  const int kw = column % 2, kh = (column / 2) % 2;
  const int unshuffled = column / 4;
  const int c24 = unshuffled / 256;
  const int i = (unshuffled / 16) % 16, j = unshuffled % 16;
  const int channel = c24 / 4, k = c24 % 4;
  const int y = (2 * th + kh) * 16 + i, x = (2 * tw + kw) * 16 + j;
  float values[6];
  FunCameraPlucker(frames[FunCameraPixelFrame(g, k)], x, y, values);
  return values[channel];
}

/// The 52 conditioning channels [52, latent_frames, h, w]: 4 mask channels
/// (1 on latent frame 0, the start image; 0 elsewhere) and the masked-video
/// latents, `image` [48, h, w] on frame 0 and `grey` [48, h, w] (the
/// normalized latent of a mid-grey frame) on every later frame. Empty on a
/// size mismatch.
[[nodiscard]] std::vector<float> FunCameraConditionChannels(
    std::span<const float> image, std::span<const float> grey,
    int latent_frames, int height, int width);

/// The Diffusers name of a tensor of an original-layout Wan 2.2 checkpoint
/// (VideoX-Fun / Wan-Video WanModel: self_attn.q -> attn1.to_q, norm3 ->
/// norm2, ffn.0 -> ffn.net.0.proj, head.head -> proj_out, ...). The
/// control_adapter.* tensors keep their names. nullopt: an unknown name.
[[nodiscard]] std::optional<std::string> DiffusersTensorName(
    std::string_view original);

/// The VideoX-Fun example's negative prompt (predict_v2v_control_camera_5b),
/// the default of wan2.2-fun-camera-5b.
extern const char* const kFunCameraNegativePrompt;

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_FUN_CAMERA_HPP_
