// Written with AI assistance (Claude Code).
// GPU check of the Wan VAE video encoder against a reference: encodes a
// start frame followed by mid-grey frames (the Fun Camera masked video) and
// writes the normalized latents [z, F, h, w] as raw float32.
//
//   wan22_vae_video_check <vae dir> <start frame .f32 [H, W, 3] in [-1, 1]>
//       <frames> <height> <width> <out .f32>
// Second mode, the TAEW2.2-Super decoder against TAEHV (writes the decoded
// frames [F, H, W, 3] in [-1, 1] as raw float32):
//   wan22_vae_video_check tae <taew2_2_super.safetensors>
//       <latents .f32 [48, F, h, w]> <F> <h> <w> <out .f32>
// Third mode, the LightVAE decoder against the Wan 2.1 VAE decoder on the
// same normalized latents: decodes with both (one after the other), prints
// the decode times and the PSNR of LightVAE against the VAE (whole video and
// worst frame, peak-to-peak 2 for [-1, 1]); writes <prefix>.vae.f32 and
// <prefix>.light.f32 ([F, H, W, 3] in [-1, 1]):
//   wan22_vae_video_check light <Wan 2.1 vae dir> <lightvae.safetensors>
//       <latents .f32 [16, F, h, w]> <F> <h> <w> <prefix>
// Fourth mode, normalized Wan 2.1 latents of a video (input for "light"):
//   wan22_vae_video_check encode21 <Wan 2.1 vae dir>
//       <frames .f32 [F, H, W, 3] in [-1, 1]> <F> <H> <W> <out .f32>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "src/models/wan22/vae.hpp"

int TaeCheck(char** argv) {
  const int frames = std::atoi(argv[4]);
  const int height = std::atoi(argv[5]);
  const int width = std::atoi(argv[6]);
  std::vector<float> latent(static_cast<std::size_t>(48) * frames * height *
                            width);
  std::ifstream in(argv[3], std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(latent.data()),
               static_cast<std::streamsize>(latent.size() * 4))) {
    std::fprintf(stderr, "cannot read %s\n", argv[3]);
    return 1;
  }
  std::string error;
  auto decoder = gufo::models::wan22::TaeDecoder::Load(argv[2], &error);
  if (!decoder) {
    std::fprintf(stderr, "load: %s\n", error.c_str());
    return 1;
  }
  gufo::models::wan22::DecodedVideo video;
  if (!decoder->Decode(latent, frames, height, width, true, false, &video,
                       nullptr, nullptr, &error)) {
    std::fprintf(stderr, "decode: %s\n", error.c_str());
    return 1;
  }
  std::ofstream out(argv[7], std::ios::binary);
  out.write(reinterpret_cast<const char*>(video.rgb.data()),
            static_cast<std::streamsize>(video.rgb.size() * 4));
  std::printf("decoded %d frames %dx%d\n", video.frames, video.width,
              video.height);
  return out ? 0 : 1;
}

bool ReadFloats(const char* path, std::vector<float>* values) {
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(values->data()),
               static_cast<std::streamsize>(values->size() * 4))) {
    std::fprintf(stderr, "cannot read %s (%zu floats expected)\n", path,
                 values->size());
    return false;
  }
  return true;
}

bool WriteFloats(const std::string& path, const std::vector<float>& values) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * 4));
  return static_cast<bool>(out);
}

double Psnr(const float* a, const float* b, std::size_t count) {
  double sum = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    sum += d * d;
  }
  const double mse = sum / static_cast<double>(count);
  return mse <= 0 ? 99.0 : 10.0 * std::log10(4.0 / mse);
}

int LightCheck(char** argv) {
  namespace wan22 = gufo::models::wan22;
  const int frames = std::atoi(argv[5]);
  const int height = std::atoi(argv[6]);
  const int width = std::atoi(argv[7]);
  const std::string prefix = argv[8];
  std::vector<float> latent(static_cast<std::size_t>(16) * frames * height *
                            width);
  if (!ReadFloats(argv[4], &latent))
    return 1;
  wan22::DecodedVideo videos[2];
  for (int which = 0; which < 2; ++which) {
    std::string error;
    const auto load_start = std::chrono::steady_clock::now();
    auto decoder = which == 0 ? wan22::VaeDecoder::Load(argv[2], &error)
                              : wan22::VaeDecoder::LoadLight(argv[3], &error);
    if (!decoder) {
      std::fprintf(stderr, "load %s: %s\n", which == 0 ? "vae" : "light",
                   error.c_str());
      return 1;
    }
    const double load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      load_start)
            .count();
    // Two decodes: the first tunes the GEMM shapes, the second is timed.
    double seconds = 0;
    for (int run = 0; run < 2; ++run) {
      const auto start = std::chrono::steady_clock::now();
      if (!decoder->Decode(latent, frames, height, width, true, false,
                           &videos[which], nullptr, nullptr, &error)) {
        std::fprintf(stderr, "decode %s: %s\n", which == 0 ? "vae" : "light",
                     error.c_str());
        return 1;
      }
      seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    }
    std::printf(
        "%-5s load %.2f s, decode %.3f s, weights %.1f MiB, activations "
        "%.1f MiB, %d frames %dx%d\n",
        which == 0 ? "vae" : "light", load_seconds, seconds,
        static_cast<double>(decoder->weight_bytes()) / (1 << 20),
        static_cast<double>(decoder->activation_bytes()) / (1 << 20),
        videos[which].frames, videos[which].width, videos[which].height);
    if (!WriteFloats(prefix + (which == 0 ? ".vae.f32" : ".light.f32"),
                     videos[which].rgb))
      return 1;
  }
  const auto& a = videos[0].rgb;
  const auto& b = videos[1].rgb;
  if (a.size() != b.size() || a.empty()) {
    std::fprintf(stderr, "output sizes differ\n");
    return 1;
  }
  const std::size_t per_frame = a.size() / videos[0].frames;
  double worst = 99.0;
  int worst_frame = 0;
  for (int f = 0; f < videos[0].frames; ++f) {
    const double p = Psnr(a.data() + f * per_frame, b.data() + f * per_frame,
                          per_frame);
    if (p < worst) {
      worst = p;
      worst_frame = f;
    }
  }
  std::printf("PSNR light vs vae: %.2f dB (worst frame %d: %.2f dB)\n",
              Psnr(a.data(), b.data(), a.size()), worst_frame, worst);
  return 0;
}

int Encode21(char** argv) {
  namespace wan22 = gufo::models::wan22;
  const int frames = std::atoi(argv[4]);
  const int height = std::atoi(argv[5]);
  const int width = std::atoi(argv[6]);
  std::vector<float> rgb(static_cast<std::size_t>(frames) * height * width *
                         3);
  if (!ReadFloats(argv[3], &rgb))
    return 1;
  std::string error;
  auto encoder = wan22::VaeEncoder::Load(argv[2], &error);
  if (!encoder) {
    std::fprintf(stderr, "load: %s\n", error.c_str());
    return 1;
  }
  std::vector<float> latent;
  if (!encoder->EncodeVideo(rgb, frames, height, width, true, &latent,
                            &error)) {
    std::fprintf(stderr, "encode: %s\n", error.c_str());
    return 1;
  }
  std::printf("latents [16, %d, %d, %d]\n", 1 + (frames - 1) / 4,
              height / 8, width / 8);
  return WriteFloats(argv[7], latent) ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc == 8 && std::string(argv[1]) == "tae")
    return TaeCheck(argv);
  if (argc == 9 && std::string(argv[1]) == "light")
    return LightCheck(argv);
  if (argc == 8 && std::string(argv[1]) == "encode21")
    return Encode21(argv);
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
