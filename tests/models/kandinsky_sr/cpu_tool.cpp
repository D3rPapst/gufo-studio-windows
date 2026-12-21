// Kandinsky-ImageSR-2.0 FP32 CPU forward on the released weights, for the
// comparison with tools/kandinsky_sr/reference.py (same raw .f32 files):
//   kandinsky_sr_cpu_tool dit    BUNDLE in.f32 16 H W T_INDEX out.f32
//   kandinsky_sr_cpu_tool encode BUNDLE in.f32 3 H W out.f32
//   kandinsky_sr_cpu_tool decode BUNDLE in.f32 16 H W out.f32
// Weights are read tensor by tensor (one DiT block at a time).
// Written with AI assistance (Claude Code).

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/kandinsky_sr/model.hpp"

namespace ksr = gufo::models::kandinsky_sr;

namespace {

bool ReadF32(const std::string& path, std::size_t count,
             std::vector<float>* out) {
  std::ifstream in(path, std::ios::binary);
  out->resize(count);
  in.read(reinterpret_cast<char*>(out->data()),
          static_cast<std::streamsize>(count * sizeof(float)));
  return in && static_cast<std::size_t>(in.gcount()) == count * sizeof(float);
}

bool WriteF32(const std::string& path, const std::vector<float>& values) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
  return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::cerr << "usage: kandinsky_sr_cpu_tool dit|encode|decode BUNDLE in.f32 "
                 "C H W [T_INDEX] out.f32\n";
    return 2;
  }
  const std::string command = argv[1];
  std::string error;
  const auto bundle = ksr::OpenBundle(argv[2], &error);
  if (!bundle) {
    std::cerr << error << '\n';
    return 1;
  }
  const int c = std::atoi(argv[4]), h = std::atoi(argv[5]), w = std::atoi(argv[6]);
  const bool dit = command == "dit";
  if ((dit && argc != 9) || (!dit && argc != 8)) {
    std::cerr << "wrong argument count\n";
    return 2;
  }
  const std::string output = argv[argc - 1];
  std::vector<float> input, result;
  if (!ReadF32(argv[3], static_cast<std::size_t>(c) * h * w, &input)) {
    std::cerr << "cannot read " << argv[3] << '\n';
    return 1;
  }
  const auto start = std::chrono::steady_clock::now();
  bool ok = false;
  if (dit) {
    auto file = ksr::SafetensorsFile::Open(bundle->transformer, &error);
    ok = file != nullptr &&
         ksr::DitReference(bundle->dit, ksr::FileSource(*file), input, h, w,
                           std::atoi(argv[7]), &result, &error);
  } else {
    auto file = ksr::SafetensorsFile::Open(bundle->vae, &error);
    ok = file != nullptr &&
         (command == "encode"
              ? ksr::VaeEncodeReference(bundle->vae_config,
                                        ksr::FileSource(*file), input, h, w,
                                        &result, &error)
              : ksr::VaeDecodeReference(bundle->vae_config,
                                        ksr::FileSource(*file), input, h, w,
                                        &result, &error));
  }
  if (!ok) {
    std::cerr << error << '\n';
    return 1;
  }
  const double seconds = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start)
                             .count();
  if (!WriteF32(output, result)) {
    std::cerr << "cannot write " << output << '\n';
    return 1;
  }
  std::cout << command << ": " << result.size() << " values in " << seconds
            << " s\n";
  return 0;
}
