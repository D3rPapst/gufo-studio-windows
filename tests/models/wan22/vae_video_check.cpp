// Written with AI assistance (Claude Code).
// GPU check of the Wan VAE video encoder against a reference: encodes a
// start frame followed by mid-grey frames (the Fun Camera masked video) and
// writes the normalized latents [z, F, h, w] as raw float32.
//
//   wan22_vae_video_check <vae dir> <start frame .f32 [H, W, 3] in [-1, 1]>
//       <frames> <height> <width> <out .f32>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "src/models/wan22/vae.hpp"

int main(int argc, char** argv) {
  if (argc != 7) {
    std::fprintf(stderr,
                 "usage: %s <vae dir> <start.f32> <frames> <height> <width> "
                 "<out.f32>\n",
                 argv[0]);
    return 2;
  }
  const int frames = std::atoi(argv[3]);
  const int height = std::atoi(argv[4]);
  const int width = std::atoi(argv[5]);
  std::vector<float> first(static_cast<std::size_t>(height) * width * 3);
  std::ifstream in(argv[2], std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(first.data()),
               static_cast<std::streamsize>(first.size() * 4))) {
    std::fprintf(stderr, "cannot read %s\n", argv[2]);
    return 1;
  }
  std::string error;
  auto encoder =
      gufo::models::wan22::VaeEncoder::LoadForVideo(argv[1], &error);
  if (!encoder) {
    std::fprintf(stderr, "load: %s\n", error.c_str());
    return 1;
  }
  std::vector<float> latent;
  if (!encoder->EncodeStartFrameVideo(first, frames, height, width, true,
                                      &latent, &error)) {
    std::fprintf(stderr, "encode: %s\n", error.c_str());
    return 1;
  }
  std::ofstream out(argv[6], std::ios::binary);
  out.write(reinterpret_cast<const char*>(latent.data()),
            static_cast<std::streamsize>(latent.size() * 4));
  std::printf("wrote %zu values\n", latent.size());
  return out ? 0 : 1;
}
