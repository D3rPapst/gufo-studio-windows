// Written with AI assistance (Claude Code).
#include "src/models/wan22/fun_camera.hpp"

#include <algorithm>
#include <utility>

namespace gufo::models::wan22 {

const char* const kFunCameraNegativePrompt =
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

void FunCameraIntrinsics(int width, int height, double fx, double fy,
                         FunCameraFrame* frame) {
  // process_pose_file(original_pose_width=1280, original_pose_height=720).
  const double pose_ratio = 1280.0 / 720.0;
  const double sample_ratio = static_cast<double>(width) / height;
  if (pose_ratio > sample_ratio)
    fx = height * pose_ratio * fx / width;
  else
    fy = width / pose_ratio * fy / height;
  frame->fx = static_cast<float>(fx * width);
  frame->fy = static_cast<float>(fy * height);
  frame->cx = static_cast<float>(0.5 * width);
  frame->cy = static_cast<float>(0.5 * height);
}

bool BuildFunCameraFrames(const CameraSpec& spec, int frames, int width,
                          int height, std::vector<FunCameraFrame>* out,
                          std::string* error) {
  std::vector<CameraPose> poses;
  CameraSpec fun_spec = spec;
  if (fun_spec.amount < 0 &&
      (fun_spec.type == "pan_left" || fun_spec.type == "pan_right"))
    fun_spec.amount = kFunCameraPanDegrees;
  if (width < 1 || height < 1 ||
      !BuildCameraPath(fun_spec, frames, kFunCameraSceneDepth, &poses, error))
    return false;
  FunCameraFrame base;
  FunCameraIntrinsics(width, height, kFunCameraFx, kFunCameraFy, &base);
  out->assign(poses.size(), base);
  for (std::size_t f = 0; f < poses.size(); ++f) {
    FunCameraFrame& frame = (*out)[f];
    const CameraPose& pose = poses[f];
    frame.fx = static_cast<float>(base.fx * pose.zoom);
    frame.fy = static_cast<float>(base.fy * pose.zoom);
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c)
        frame.c2w[r * 4 + c] = static_cast<float>(pose.rotation[r * 3 + c]);
      frame.c2w[r * 4 + 3] = static_cast<float>(pose.centre[r]);
    }
  }
  return true;
}

std::vector<float> FunCameraConditionChannels(std::span<const float> image,
                                              std::span<const float> grey,
                                              int latent_frames, int height,
                                              int width) {
  const std::size_t plane = static_cast<std::size_t>(height) * width;
  if (latent_frames < 1 || height < 1 || width < 1 ||
      image.size() != 48 * plane || grey.size() != 48 * plane)
    return {};
  const std::size_t channel = static_cast<std::size_t>(latent_frames) * plane;
  std::vector<float> out(kFunCameraConditionChannels * channel, 0.0F);
  for (int m = 0; m < 4; ++m)
    std::fill_n(out.begin() + m * channel, plane, 1.0F);
  for (int c = 0; c < 48; ++c) {
    float* base = out.data() + (4 + c) * channel;
    std::copy_n(image.begin() + c * plane, plane, base);
    for (int f = 1; f < latent_frames; ++f)
      std::copy_n(grey.begin() + c * plane, plane, base + f * plane);
  }
  return out;
}

std::optional<std::string> DiffusersTensorName(std::string_view name) {
  static constexpr std::pair<std::string_view, std::string_view> kTop[] = {
      {"patch_embedding.", "patch_embedding."},
      {"text_embedding.0.", "condition_embedder.text_embedder.linear_1."},
      {"text_embedding.2.", "condition_embedder.text_embedder.linear_2."},
      {"time_embedding.0.", "condition_embedder.time_embedder.linear_1."},
      {"time_embedding.2.", "condition_embedder.time_embedder.linear_2."},
      {"time_projection.1.", "condition_embedder.time_proj."},
      {"head.head.", "proj_out."},
      {"control_adapter.", "control_adapter."},
  };
  if (name == "head.modulation")
    return std::string("scale_shift_table");
  for (const auto& [from, to] : kTop)
    if (name.starts_with(from))
      return std::string(to) + std::string(name.substr(from.size()));
  if (!name.starts_with("blocks."))
    return std::nullopt;
  const std::size_t dot = name.find('.', 7);
  if (dot == std::string_view::npos || dot == 7)
    return std::nullopt;
  for (char c : name.substr(7, dot - 7))
    if (c < '0' || c > '9')
      return std::nullopt;
  const std::string prefix(name.substr(0, dot + 1));
  const std::string_view rest = name.substr(dot + 1);
  if (rest == "modulation")
    return prefix + "scale_shift_table";
  static constexpr std::pair<std::string_view, std::string_view> kBlock[] = {
      {"self_attn.q.", "attn1.to_q."},
      {"self_attn.k.", "attn1.to_k."},
      {"self_attn.v.", "attn1.to_v."},
      {"self_attn.o.", "attn1.to_out.0."},
      {"self_attn.norm_q.", "attn1.norm_q."},
      {"self_attn.norm_k.", "attn1.norm_k."},
      {"cross_attn.q.", "attn2.to_q."},
      {"cross_attn.k.", "attn2.to_k."},
      {"cross_attn.v.", "attn2.to_v."},
      {"cross_attn.o.", "attn2.to_out.0."},
      {"cross_attn.norm_q.", "attn2.norm_q."},
      {"cross_attn.norm_k.", "attn2.norm_k."},
      {"norm3.", "norm2."},
      {"ffn.0.", "ffn.net.0.proj."},
      {"ffn.2.", "ffn.net.2."},
  };
  for (const auto& [from, to] : kBlock)
    if (rest.starts_with(from))
      return prefix + std::string(to) + std::string(rest.substr(from.size()));
  return std::nullopt;
}

}  // namespace gufo::models::wan22
