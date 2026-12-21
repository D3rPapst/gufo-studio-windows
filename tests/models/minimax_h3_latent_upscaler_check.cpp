// Manual check of the MiniMax H3 latent upscaler with the released weights.
//
// Two builds of this file:
//   minimax_h3_latent_upscaler_reference (CPU): the FP32 host forward only,
//     to compare with tools/h3/latent_upscaler_reference.py on the same .npy.
//   minimax_h3_latent_upscaler_check (HIP, GUFO_LATENT_UPSCALER_CHECK_HIP):
//     the GPU forward, its error against the host forward (small shapes) and
//     its time (any shape, e.g. the 5 s 1344x768 film shape).
//
//   <tool> --weights W.safetensors [--input in.npy | --frames T --height H
//          --width W] (--target-height H2 --target-width W2 | --scale S)
//          [--tier N] [--output out.npy] [--no-reference] [--repeats N]
// Synthetic input: value = 1.5 * sin(0.37 * i + 0.11) over [24][T][H][W].
// Exit status: 0 ok, 1 error above tolerance, 2 usage / load / HIP error.
//
// Written with AI assistance (Claude Code).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/minimax_h3/latent_upscaler.hpp"

namespace {

namespace h3 = gufo::minimax_h3;

bool ReadNpy(const std::string& path, std::vector<float>* values,
             std::vector<int>* shape) {
  std::ifstream input(path, std::ios::binary);
  char magic[8] = {};
  input.read(magic, 8);
  if (!input || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
    return false;
  }
  std::uint32_t header_length = 0;
  if (magic[6] == 1) {
    unsigned char bytes[2] = {};
    input.read(reinterpret_cast<char*>(bytes), 2);
    header_length = bytes[0] | (bytes[1] << 8U);
  } else {
    unsigned char bytes[4] = {};
    input.read(reinterpret_cast<char*>(bytes), 4);
    header_length = bytes[0] | (bytes[1] << 8U) | (bytes[2] << 16U) |
                    (static_cast<std::uint32_t>(bytes[3]) << 24U);
  }
  std::string header(header_length, '\0');
  input.read(header.data(), header_length);
  if (header.find("'<f4'") == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos) {
    return false;
  }
  const std::size_t open = header.find('(', header.find("'shape'"));
  const std::size_t close = header.find(')', open);
  shape->clear();
  std::size_t count = 1;
  for (std::size_t at = open + 1; at < close;) {
    const int value = std::atoi(header.c_str() + at);
    shape->push_back(value);
    count *= static_cast<std::size_t>(value);
    at = header.find(',', at);
    if (at == std::string::npos || at > close) {
      break;
    }
    ++at;
    while (at < close && header[at] == ' ') {
      ++at;
    }
  }
  values->resize(count);
  input.read(reinterpret_cast<char*>(values->data()),
             static_cast<std::streamsize>(count * 4));
  return static_cast<std::size_t>(input.gcount()) == count * 4;
}

bool WriteNpy(const std::string& path, const std::vector<float>& values,
              const std::vector<int>& shape) {
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
  for (const int d : shape) {
    header += std::to_string(d) + ", ";
  }
  header += "), }";
  while ((10 + header.size() + 1) % 64 != 0) {
    header += ' ';
  }
  header += '\n';
  std::ofstream output(path, std::ios::binary);
  output.write("\x93NUMPY\x01\x00", 8);
  const std::uint16_t length = static_cast<std::uint16_t>(header.size());
  const unsigned char bytes[2] = {static_cast<unsigned char>(length & 0xFF),
                                  static_cast<unsigned char>(length >> 8U)};
  output.write(reinterpret_cast<const char*>(bytes), 2);
  output.write(header.data(), static_cast<std::streamsize>(header.size()));
  output.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * 4));
  return static_cast<bool>(output);
}

struct Options {
  std::string weights;
  std::string input;
  std::string output;
  int frames{3};
  int height{6};
  int width{8};
  int target_height{0};
  int target_width{0};
  double scale{2.0};
  int tier{1};
  int repeats{1};
  bool reference{true};
};

bool Parse(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&]() -> const char* {
      return i + 1 < argc ? argv[++i] : nullptr;
    };
    const char* value = nullptr;
    if (arg == "--no-reference") {
      options->reference = false;
      continue;
    }
    if ((value = next()) == nullptr) {
      return false;
    }
    if (arg == "--weights") options->weights = value;
    else if (arg == "--input") options->input = value;
    else if (arg == "--output") options->output = value;
    else if (arg == "--frames") options->frames = std::atoi(value);
    else if (arg == "--height") options->height = std::atoi(value);
    else if (arg == "--width") options->width = std::atoi(value);
    else if (arg == "--target-height") options->target_height = std::atoi(value);
    else if (arg == "--target-width") options->target_width = std::atoi(value);
    else if (arg == "--scale") options->scale = std::atof(value);
    else if (arg == "--tier") options->tier = std::atoi(value);
    else if (arg == "--repeats") options->repeats = std::max(1, std::atoi(value));
    else return false;
  }
  return !options->weights.empty();
}

double Seconds(std::chrono::steady_clock::time_point begin) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                       begin)
      .count();
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!Parse(argc, argv, &options)) {
    std::cerr << "usage: " << argv[0]
              << " --weights W.safetensors [--input in.npy | --frames T "
                 "--height H --width W] [--target-height H2 --target-width W2 "
                 "| --scale S] [--tier N] [--output out.npy] [--no-reference] "
                 "[--repeats N]\n";
    return 2;
  }
  std::vector<float> latent;
  if (!options.input.empty()) {
    std::vector<int> shape;
    if (!ReadNpy(options.input, &latent, &shape) || shape.size() != 4 ||
        shape[0] != 24) {
      std::cerr << "input must be a float32 C-order .npy of [24, T, H, W]\n";
      return 2;
    }
    options.frames = shape[1];
    options.height = shape[2];
    options.width = shape[3];
  } else {
    latent.resize(static_cast<std::size_t>(24) * options.frames *
                  options.height * options.width);
    for (std::size_t i = 0; i < latent.size(); ++i) {
      latent[i] =
          static_cast<float>(1.5 * std::sin(0.37 * static_cast<double>(i) + 0.11));
    }
  }
  if (options.target_height == 0 || options.target_width == 0) {
    // The node's "scale by multiplier": 32-px alignment, VAE factor 16.
    const auto side = [&](int n) {
      const double aligned = std::round(n * 16 * options.scale / 32.0) * 32.0;
      return std::max(1, static_cast<int>(std::lround(aligned / 16.0)));
    };
    options.target_height = side(options.height);
    options.target_width = side(options.width);
  }
  auto begin = std::chrono::steady_clock::now();
  std::string error;
  const auto weights = h3::LoadLatentUpscalerWeights(options.weights, &error);
  if (!weights.has_value()) {
    std::cerr << error << '\n';
    return 2;
  }
  std::printf("weights: %d channels, %d + %d blocks, loaded in %.2f s\n",
              weights->config.channels, weights->config.in_blocks,
              weights->config.out_blocks, Seconds(begin));
  std::printf("shape: [24, %d, %d, %d] -> [24, %d, %d, %d], tier %d\n",
              options.frames, options.height, options.width, options.frames,
              options.target_height, options.target_width, options.tier);
  const std::vector<int> out_shape = {24, options.frames,
                                      options.target_height,
                                      options.target_width};
  std::vector<float> reference;
  if (options.reference) {
    begin = std::chrono::steady_clock::now();
    if (!h3::UpscaleLatentReference(*weights, latent, options.frames,
                                    options.height, options.width,
                                    options.target_height, options.target_width,
                                    options.tier, &reference, &error)) {
      std::cerr << error << '\n';
      return 2;
    }
    std::printf("CPU reference: %.2f s\n", Seconds(begin));
  }
#if defined(GUFO_LATENT_UPSCALER_CHECK_HIP)
  h3::LatentUpscalerTelemetry telemetry;
  auto session = h3::LatentUpscalerSession::Create(*weights, &telemetry, &error);
  if (session == nullptr) {
    std::cerr << error << '\n';
    return 2;
  }
  std::printf("GPU weights: %.1f MiB, upload %.1f ms; activations need %.1f "
              "MiB\n",
              telemetry.weight_bytes / 1048576.0, telemetry.upload_ms,
              h3::LatentUpscalerSession::ActivationBytes(
                  weights->config, options.frames, options.height,
                  options.width, options.target_height, options.target_width) /
                  1048576.0);
  std::vector<float> gpu;
  for (int r = 0; r < options.repeats; ++r) {
    if (!session->Upscale(latent, options.frames, options.height,
                          options.width, options.target_height,
                          options.target_width, options.tier, &gpu, &telemetry,
                          &error)) {
      std::cerr << error << '\n';
      return 2;
    }
    std::printf("GPU forward %d: %.1f ms\n", r + 1, telemetry.forward_ms);
  }
  for (const float v : gpu) {
    if (!std::isfinite(v)) {
      std::cerr << "GPU output has non-finite values\n";
      return 1;
    }
  }
  if (!options.output.empty() && !WriteNpy(options.output, gpu, out_shape)) {
    std::cerr << "cannot write " << options.output << '\n';
    return 2;
  }
  if (!reference.empty()) {
    double max_abs = 0.0, diff2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < gpu.size(); ++i) {
      const double d = static_cast<double>(gpu[i]) - reference[i];
      max_abs = std::max(max_abs, std::abs(d));
      diff2 += d * d;
      ref2 += static_cast<double>(reference[i]) * reference[i];
    }
    const double rel = std::sqrt(diff2 / std::max(ref2, 1e-30));
    std::printf("GPU vs CPU: max abs %.4g, relative RMS %.4g\n", max_abs, rel);
    // FP16 operands over 24 blocks: a relative RMS around 1e-3 is expected.
    if (rel > 1e-2) {
      std::printf("FAIL: relative RMS above 1e-2\n");
      return 1;
    }
  }
  std::printf("ok\n");
#else
  if (!options.output.empty() &&
      !WriteNpy(options.output, reference, out_shape)) {
    std::cerr << "cannot write " << options.output << '\n';
    return 2;
  }
  std::printf("ok\n");
#endif
  return 0;
}
