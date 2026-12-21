// Kandinsky-ImageSR-2.0 GPU check (HIP builds; run by hand in a GPU pause):
//
//   kandinsky_sr_check compare BUNDLE [LATENT_SIDE]
//       VAE encode of a deterministic (8 * LATENT_SIDE)^2 image, the DiT at
//       t = 0.244 on that latent and the decode of x0, each on the GPU and
//       with the FP32 CPU forward on the same input (default side 16: the
//       CPU DiT takes about two minutes). Relative RMS per stage; fails above
//       3e-2 (BF16 operands).
//   kandinsky_sr_check upscale BUNDLE IN.(png|jpg|webp) OUT.ppm [FACTOR]
//       [CREATIVITY] [REPEAT]
//       the whole tiled pipeline with per-stage timings (the first run
//       includes the hipBLAS warm-up; REPEAT > 1 reports every run).
//
// Written with AI assistance (Claude Code).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/kandinsky_sr/model.hpp"
#include "src/models/kandinsky_sr/session.hpp"

namespace ksr = gufo::models::kandinsky_sr;

namespace {

double RelativeRms(const std::vector<float>& a, const std::vector<float>& b,
                   double* max_abs) {
  double num = 0, den = 0;
  *max_abs = 0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    const double d = double(a[i]) - b[i];
    num += d * d;
    den += double(b[i]) * b[i];
    *max_abs = std::max(*max_abs, std::abs(d));
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

bool Report(const char* stage, const std::vector<float>& gpu,
            const std::vector<float>& cpu, double gpu_s, double cpu_s) {
  double max_abs = 0;
  const double rel = RelativeRms(gpu, cpu, &max_abs);
  const bool ok = gpu.size() == cpu.size() && rel <= 3e-2;
  std::printf("%-7s values %zu  relative RMS %.3e  max abs %.3e  GPU %.3f s  "
              "CPU %.1f s  %s\n",
              stage, gpu.size(), rel, max_abs, gpu_s, cpu_s,
              ok ? "ok" : "FAILED");
  return ok;
}

double Since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

int Compare(const ksr::Bundle& bundle, int side) {
  std::string error;
  auto t0 = std::chrono::steady_clock::now();
  auto session = ksr::Session::Load(bundle, &error);
  if (!session) {
    std::cerr << error << '\n';
    return 1;
  }
  std::printf("loaded %.1f GB in %.1f s\n",
              session->telemetry().weight_bytes / 1e9, Since(t0));
  auto dit_file = ksr::SafetensorsFile::Open(bundle.transformer, &error);
  auto vae_file = ksr::SafetensorsFile::Open(bundle.vae, &error);
  if (!dit_file || !vae_file) {
    std::cerr << error << '\n';
    return 1;
  }
  const int px = side * 8;
  std::vector<float> rgb(static_cast<std::size_t>(3) * px * px);
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < px; ++y)
      for (int x = 0; x < px; ++x)
        rgb[(static_cast<std::size_t>(c) * px + y) * px + x] = static_cast<float>(
            0.5 + 0.35 * std::sin(0.11 * x * (c + 1) + 0.07 * y) *
                      std::cos(0.05 * (x - y) + c));
  bool ok = true;
  std::vector<float> z_gpu, z_cpu, v_gpu, v_cpu, r_gpu, r_cpu;
  t0 = std::chrono::steady_clock::now();
  ok &= session->Encode(rgb, px, px, &z_gpu, &error);
  const double eg = Since(t0);
  t0 = std::chrono::steady_clock::now();
  ok &= ksr::VaeEncodeReference(bundle.vae_config, ksr::FileSource(*vae_file),
                                rgb, px, px, &z_cpu, &error);
  if (!ok) {
    std::cerr << error << '\n';
    return 1;
  }
  ok &= Report("encode", z_gpu, z_cpu, eg, Since(t0));
  const int t_index = ksr::TimestepIndex(bundle.dit, 0.244F);
  t0 = std::chrono::steady_clock::now();
  ok &= session->Dit(z_cpu, side, side, t_index, &v_gpu, &error);
  const double dg = Since(t0);
  t0 = std::chrono::steady_clock::now();
  ok &= ksr::DitReference(bundle.dit, ksr::FileSource(*dit_file), z_cpu, side,
                          side, t_index, &v_cpu, &error);
  if (!error.empty())
    std::cerr << error << '\n';
  ok &= Report("dit", v_gpu, v_cpu, dg, Since(t0));
  std::vector<float> x0(z_cpu.size());
  for (std::size_t i = 0; i < x0.size(); ++i)
    x0[i] = z_cpu[i] - 0.244F * v_cpu[i];
  t0 = std::chrono::steady_clock::now();
  ok &= session->Decode(x0, side, side, &r_gpu, &error);
  const double rg = Since(t0);
  t0 = std::chrono::steady_clock::now();
  ok &= ksr::VaeDecodeReference(bundle.vae_config, ksr::FileSource(*vae_file),
                                x0, side, side, &r_cpu, &error);
  ok &= Report("decode", r_gpu, r_cpu, rg, Since(t0));
  if (!error.empty())
    std::cerr << error << '\n';
  std::puts(ok ? "compare passed" : "compare FAILED");
  return ok ? 0 : 1;
}

bool WritePpm(const std::string& path, const std::vector<std::uint8_t>& rgb,
              int w, int h) {
  std::ofstream out(path, std::ios::binary);
  out << "P6\n" << w << ' ' << h << "\n255\n";
  out.write(reinterpret_cast<const char*>(rgb.data()),
            static_cast<std::streamsize>(rgb.size()));
  return static_cast<bool>(out);
}

int Upscale(const ksr::Bundle& bundle, const std::string& input,
            const std::string& output, int factor, int creativity, int repeat) {
  std::string error;
  gufo::core::Image image;
  try {
    image = gufo::core::DecodeImage(gufo::core::ReadImageFile(input));
  } catch (const std::exception& e) {
    std::cerr << input << ": " << e.what() << '\n';
    return 1;
  }
  const int w = static_cast<int>(image.width), h = static_cast<int>(image.height);
  auto t0 = std::chrono::steady_clock::now();
  auto session = ksr::Session::Load(bundle, &error);
  if (!session) {
    std::cerr << error << '\n';
    return 1;
  }
  std::printf("loaded %.1f GB in %.1f s\n",
              session->telemetry().weight_bytes / 1e9, Since(t0));
  const ksr::TilePlan plan =
      ksr::PlanTiles(w, h, factor, bundle.tile_size, bundle.overlap);
  std::printf("%dx%d x%d -> %dx%d, %zu tiles\n", w, h, factor, w * factor,
              h * factor, plan.tops.size() * plan.lefts.size());
  std::vector<std::uint8_t> out;
  for (int run = 0; run < repeat; ++run) {
    session->ResetTimes();
    t0 = std::chrono::steady_clock::now();
    if (!session->Upscale(image.pixels.data(), w, h, factor, creativity, &out,
                          &error)) {
      std::cerr << error << '\n';
      return 1;
    }
    const ksr::SessionTelemetry& t = session->telemetry();
    std::printf("run %d: %.2f s total (prepare %.2f, encode %.2f, dit %.2f, "
                "decode %.2f, blend %.2f) for %d tiles\n",
                run + 1, Since(t0), t.prepare_seconds, t.encode_seconds,
                t.dit_seconds, t.decode_seconds, t.blend_seconds, t.tiles);
  }
  if (!WritePpm(output, out, w * factor, h * factor)) {
    std::cerr << "cannot write " << output << '\n';
    return 1;
  }
  std::printf("wrote %s\n", output.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: kandinsky_sr_check compare BUNDLE [LATENT_SIDE]\n"
                 "       kandinsky_sr_check upscale BUNDLE IN OUT.ppm [FACTOR] "
                 "[CREATIVITY] [REPEAT]\n";
    return 2;
  }
  std::string error;
  const auto bundle = ksr::OpenBundle(argv[2], &error);
  if (!bundle || !ksr::CheckBundleWeights(*bundle, &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  const std::string command = argv[1];
  if (command == "compare")
    return Compare(*bundle, argc > 3 ? std::atoi(argv[3]) : 16);
  if (command == "upscale" && argc >= 5)
    return Upscale(*bundle, argv[3], argv[4], argc > 5 ? std::atoi(argv[5]) : 4,
                   argc > 6 ? std::atoi(argv[6]) : -1,
                   argc > 7 ? std::max(1, std::atoi(argv[7])) : 1);
  std::cerr << "unknown command\n";
  return 2;
}
