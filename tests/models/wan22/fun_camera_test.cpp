// Written with AI assistance (Claude Code).
// Host-side Wan 2.2 Fun 5B Control Camera parts against the VideoX-Fun
// formulas (data/utils.py process_pose_file / ray_condition, the
// pipeline's 4-frame packing and conditioning, the original-Wan tensor
// names): camera frames, Plücker rays, the adapter's GEMM input, the 52
// conditioning channels and DiffusersTensorName.
#include "src/models/wan22/fun_camera.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace wan22 = gufo::models::wan22;

namespace {

int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL wan22_fun_camera_test: " << message << '\n';
    ++failures;
  }
}

bool Near(double a, double b, double tolerance = 1e-4) {
  return std::fabs(a - b) <= tolerance;
}

void TestNames() {
  const std::pair<const char*, const char*> cases[] = {
      {"patch_embedding.weight", "patch_embedding.weight"},
      {"text_embedding.0.weight",
       "condition_embedder.text_embedder.linear_1.weight"},
      {"text_embedding.2.bias", "condition_embedder.text_embedder.linear_2.bias"},
      {"time_embedding.0.weight",
       "condition_embedder.time_embedder.linear_1.weight"},
      {"time_embedding.2.bias", "condition_embedder.time_embedder.linear_2.bias"},
      {"time_projection.1.weight", "condition_embedder.time_proj.weight"},
      {"head.head.weight", "proj_out.weight"},
      {"head.modulation", "scale_shift_table"},
      {"blocks.0.self_attn.q.weight", "blocks.0.attn1.to_q.weight"},
      {"blocks.12.self_attn.o.bias", "blocks.12.attn1.to_out.0.bias"},
      {"blocks.3.self_attn.norm_k.weight", "blocks.3.attn1.norm_k.weight"},
      {"blocks.29.cross_attn.v.weight", "blocks.29.attn2.to_v.weight"},
      {"blocks.7.cross_attn.norm_q.weight", "blocks.7.attn2.norm_q.weight"},
      {"blocks.5.norm3.weight", "blocks.5.norm2.weight"},
      {"blocks.5.norm3.bias", "blocks.5.norm2.bias"},
      {"blocks.1.ffn.0.weight", "blocks.1.ffn.net.0.proj.weight"},
      {"blocks.1.ffn.2.bias", "blocks.1.ffn.net.2.bias"},
      {"blocks.9.modulation", "blocks.9.scale_shift_table"},
      {"control_adapter.conv.weight", "control_adapter.conv.weight"},
      {"control_adapter.residual_blocks.0.conv2.bias",
       "control_adapter.residual_blocks.0.conv2.bias"},
  };
  for (const auto& [from, to] : cases) {
    const auto mapped = wan22::DiffusersTensorName(from);
    Expect(mapped && *mapped == to, std::string("name ") + from);
  }
  for (const char* unknown :
       {"img_emb.proj.0.weight", "blocks.x.norm3.weight", "blocks.1.norm9.w",
        "ref_conv.weight", "blocks..ffn.0.weight"})
    Expect(!wan22::DiffusersTensorName(unknown),
           std::string("unknown name ") + unknown);
}

void TestIntrinsics() {
  // 1280x704 is wider than the 16:9 pose source: fy is corrected.
  wan22::FunCameraFrame wide;
  wan22::FunCameraIntrinsics(1280, 704, wan22::kFunCameraFx,
                             wan22::kFunCameraFy, &wide);
  Expect(Near(wide.fx, 0.532139961 * 1280, 1e-2), "1280x704 fx");
  Expect(Near(wide.fy, 0.946026558 * 720, 1e-2), "1280x704 fy");
  Expect(Near(wide.cx, 640) && Near(wide.cy, 352), "1280x704 centre");
  // 832x480 is narrower: fx is corrected; both near 454 px (square pixels).
  wan22::FunCameraFrame narrow;
  wan22::FunCameraIntrinsics(832, 480, wan22::kFunCameraFx,
                             wan22::kFunCameraFy, &narrow);
  Expect(Near(narrow.fx, 480 * 1280.0 / 720.0 * 0.532139961, 1e-2),
         "832x480 fx");
  Expect(Near(narrow.fy, 0.946026558 * 480, 1e-2), "832x480 fy");
}

void TestPlucker() {
  wan22::FunCameraFrame frame;
  frame.fx = frame.fy = 1;
  frame.cx = frame.cy = 0.5F;
  frame.c2w[3] = 1;  // camera at x = 1
  float v[6];
  wan22::FunCameraPlucker(frame, 0, 0, v);  // the centre ray (0, 0, 1)
  Expect(Near(v[3], 0) && Near(v[4], 0) && Near(v[5], 1), "centre ray");
  // moment o x d = (1, 0, 0) x (0, 0, 1) = (0, -1, 0)
  Expect(Near(v[0], 0) && Near(v[1], -1) && Near(v[2], 0), "moment");
  // Off-centre pixel: normalized direction.
  wan22::FunCameraPlucker(frame, 1, 0, v);
  const double n = std::sqrt(2.0);
  Expect(Near(v[3], 1 / n) && Near(v[4], 0) && Near(v[5], 1 / n),
         "off-centre ray");
  // Camera turned 90 degrees right (yaw): the centre ray points along +x.
  wan22::CameraSpec spec;
  spec.type = "pan_right";
  spec.amount = 90;
  std::vector<wan22::FunCameraFrame> frames;
  std::string error;
  Expect(wan22::BuildFunCameraFrames(spec, 5, 64, 64, &frames, &error),
         "pan path " + error);
  wan22::FunCameraFrame turned = frames.back();
  turned.cx = turned.cy = 0.5F;
  wan22::FunCameraPlucker(turned, 0, 0, v);
  Expect(Near(v[3], 1) && Near(v[4], 0) && Near(v[5], 0, 1e-4),
         "turned ray");
}

void TestPacking() {
  Expect(wan22::FunCameraPixelFrame(0, 0) == 0 &&
             wan22::FunCameraPixelFrame(0, 3) == 0,
         "latent frame 0 repeats pixel frame 0");
  Expect(wan22::FunCameraPixelFrame(1, 0) == 1 &&
             wan22::FunCameraPixelFrame(1, 3) == 4 &&
             wan22::FunCameraPixelFrame(2, 0) == 5 &&
             wan22::FunCameraPixelFrame(30, 3) == 120,
         "groups of four");
  // 9 pixel frames (3 latent frames); frame f sits at x = f.
  std::vector<wan22::FunCameraFrame> frames(9);
  for (int f = 0; f < 9; ++f) {
    frames[f].fx = frames[f].fy = 100;
    frames[f].cx = 40;
    frames[f].cy = 20;
    frames[f].c2w[3] = static_cast<float>(f);
  }
  // Token (1, 2) of latent frame 2; column of Plücker channel 4 (d_y), group
  // k = 2, unshuffle offset i = 5, j = 11, conv tap kh = 1, kw = 0.
  const int g = 2, th = 1, tw = 2, channel = 4, k = 2, i = 5, j = 11, kh = 1,
            kw = 0;
  const int c24 = channel * 4 + k;
  const int column = ((c24 * 256 + i * 16 + j) * 2 + kh) * 2 + kw;
  Expect(column < wan22::kFunCameraPatchColumns, "column range");
  float expected[6];
  wan22::FunCameraPlucker(frames[wan22::FunCameraPixelFrame(g, k)],
                          (2 * tw + kw) * 16 + j, (2 * th + kh) * 16 + i,
                          expected);
  Expect(Near(wan22::FunCameraAdapterInput(frames.data(), g, th, tw, column),
              expected[channel]),
         "adapter input value");
  // Moment channel 2 (o x d)_z = o_x d_y: identifies pixel frame 4*2+2-3 = 7.
  const int moment = ((((2 * 4 + k) * 256 + i * 16 + j) * 2 + kh) * 2 + kw);
  Expect(Near(wan22::FunCameraAdapterInput(frames.data(), g, th, tw, moment),
              7.0F * expected[4]),
         "adapter input frame");
  Expect(wan22::kFunCameraPatchColumns == 24576, "24 x 32 x 32 columns");
}

void TestMoves() {
  std::vector<wan22::FunCameraFrame> frames;
  std::string error;
  wan22::CameraSpec truck;
  truck.type = "truck_left";
  Expect(wan22::BuildFunCameraFrames(truck, 121, 1280, 704, &frames, &error),
         "truck path");
  Expect(frames.size() == 121, "one camera per frame");
  Expect(Near(frames[0].c2w[3], 0) && Near(frames[0].c2w[0], 1),
         "first frame is the start camera");
  // Default 0.2 depths x 7.5 = 1.5 to the left (VideoX-Fun Pan_Left).
  Expect(Near(frames.back().c2w[3], -1.5), "truck_left reaches -1.5");
  wan22::CameraSpec zoom;
  zoom.type = "zoom_in";
  Expect(wan22::BuildFunCameraFrames(zoom, 9, 1280, 704, &frames, &error),
         "zoom path");
  Expect(Near(frames.back().fx, 1.4 * frames[0].fx, 1e-2) &&
             Near(frames.back().c2w[11], 0),
         "zoom_in scales the focal length");
  wan22::CameraSpec dolly;
  dolly.type = "dolly_in";
  Expect(wan22::BuildFunCameraFrames(dolly, 9, 1280, 704, &frames, &error) &&
             Near(frames.back().c2w[11], 0.3 * 7.5),
         "dolly_in moves forward");
  wan22::CameraSpec pan;
  pan.type = "pan_left";
  // Fun Camera's own pan default: 40 degrees (generic default 15).
  Expect(wan22::BuildFunCameraFrames(pan, 9, 1280, 704, &frames, &error) &&
             Near(frames.back().c2w[0], std::cos(40.0 * 3.14159265358979 / 180),
                  1e-4),
         "pan_left defaults to 40 degrees");
  pan.amount = 15;
  Expect(wan22::BuildFunCameraFrames(pan, 9, 1280, 704, &frames, &error) &&
             Near(frames.back().c2w[0], std::cos(15.0 * 3.14159265358979 / 180),
                  1e-4),
         "explicit pan amount kept");
  wan22::CameraSpec bad;
  bad.type = "spin";
  Expect(!wan22::BuildFunCameraFrames(bad, 9, 1280, 704, &frames, &error),
         "unknown move refused");
}

void TestCondition() {
  constexpr int kF = 3, kH = 2, kW = 2, kPlane = kH * kW;
  std::vector<float> image(48 * kPlane), grey(48 * kPlane);
  for (std::size_t n = 0; n < image.size(); ++n) {
    image[n] = static_cast<float>(n);
    grey[n] = -static_cast<float>(n) - 1;
  }
  const auto out =
      wan22::FunCameraConditionChannels(image, grey, kF, kH, kW);
  Expect(out.size() == 52u * kF * kPlane, "52 channels");
  const auto at = [&](int c, int f, int p) {
    return out[(static_cast<std::size_t>(c) * kF + f) * kPlane + p];
  };
  Expect(at(0, 0, 0) == 1 && at(3, 0, 3) == 1 && at(0, 1, 0) == 0 &&
             at(3, 2, 3) == 0,
         "mask: 1 on the start frame only");
  Expect(at(4, 0, 1) == image[1] && at(51, 0, 3) == image[47 * kPlane + 3],
         "start image latent on frame 0");
  Expect(at(4, 1, 1) == grey[1] && at(51, 2, 3) == grey[47 * kPlane + 3],
         "grey latent on later frames");
  Expect(wan22::FunCameraConditionChannels(image, grey, kF, kH, 3).empty(),
         "size mismatch refused");
  Expect(std::strlen(wan22::kFunCameraNegativePrompt) > 100,
         "VideoX-Fun negative prompt");
}

}  // namespace

int main() {
  TestNames();
  TestIntrinsics();
  TestPlucker();
  TestPacking();
  TestMoves();
  TestCondition();
  if (failures == 0)
    std::cout << "wan22_fun_camera_test: ok\n";
  return failures == 0 ? 0 : 1;
}
