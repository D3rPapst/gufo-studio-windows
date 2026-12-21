// Written with AI assistance (Claude Code).
// LightVAE Wan 2.1 decoder, CPU part (src/models/wan22/lightvae.hpp):
// checkpoint metadata of lightvae-lite-wan21-decoder (kept blocks and TLR
// ranks as published), the Wan 2.1 geometry check, and the folded streaming
// TLR convolution against the dense causal 3D convolution it stands for, fed
// in the chunk sizes of the decoder (1, 2 and 4 frames). With
// GUFO_LIGHTVAE_FILE set, the header of that checkpoint is checked as well.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/wan22/lightvae.hpp"

namespace {

namespace wan22 = gufo::models::wan22;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL wan22_lightvae_test: " << message << '\n';
    std::exit(1);
  }
}

struct Rank {
  const char* path;
  int rank;
};

// lightvae-lite-wan21-decoder(.safetensors, _v2, -comfy): kept 0 2 5 8 11.
constexpr Rank kLiteRanks[] = {
    {"conv1", 59},
    {"middle.0.residual.2", 147},
    {"middle.0.residual.6", 133},
    {"upsamples.0.residual.2", 162},
    {"upsamples.0.residual.6", 164},
    {"upsamples.3.time_conv", 163},
    {"upsamples.4.residual.2", 139},
    {"upsamples.4.residual.6", 166},
    {"upsamples.7.time_conv", 188},
    {"upsamples.8.residual.2", 0},
    {"upsamples.8.residual.6", 0},
    {"upsamples.12.residual.2", 0},
    {"upsamples.12.residual.6", 0},
    {"head.2", 2},
};

std::string Escape(const std::string& text) {
  std::string out;
  for (const char c : text) {
    if (c == '"' || c == '\\')
      out += '\\';
    out += c;
  }
  return out;
}

// A safetensors header with the lite metadata; `mutate` edits the records.
std::string LiteHeader(bool folded, int bad_rank_index = -1,
                       bool drop_last = false) {
  const std::vector<int> kept{0, 2, 5, 8, 11};
  const auto geometry = wan22::Wan21TemporalConvs(kept);
  std::string records;
  const std::size_t count = geometry.size() - (drop_last ? 1 : 0);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& g = geometry[i];
    int rank = -1;
    for (const auto& r : kLiteRanks)
      if (g.path == r.path)
        rank = r.rank;
    if (static_cast<int>(i) == bad_rank_index)
      rank = 100000;
    if (!records.empty())
      records += ", ";
    records += "{\"path\": \"" + g.path + "\", \"shape\": [" +
               std::to_string(g.co) + ", " + std::to_string(g.ci) + ", " +
               std::to_string(g.kt) + ", " + std::to_string(g.kh) + ", " +
               std::to_string(g.kw) + "], \"padding\": " +
               std::to_string(g.padding) + ", \"rank\": " +
               std::to_string(rank) + ", \"bias\": true}";
  }
  const std::string metadata = "{\"format_version\": 1, \"family\": \"wan21\", "
                               "\"kept\": [0, 2, 5, 8, 11], "
                               "\"packed_records\": [" +
                               records + "]}";
  std::string header = "{\"__metadata__\": {\"checkpoint_metadata\": \"" +
                       Escape(metadata) + "\"}, ";
  header += std::string("\"decoder.conv1.") +
            (folded ? "packed_bias" : "bias") +
            "\": {\"dtype\": \"F32\", \"shape\": [502], \"data_offsets\": [0, "
            "2008]}}";
  return header;
}

void TestGeometry() {
  Check(wan22::Wan21ResidualBlockPath(0) == "middle.0", "block 0 path");
  Check(wan22::Wan21ResidualBlockPath(1) == "middle.2", "block 1 path");
  Check(wan22::Wan21ResidualBlockPath(5) == "upsamples.4", "block 5 path");
  Check(wan22::Wan21ResidualBlockPath(13) == "upsamples.14", "block 13 path");
  Check(wan22::Wan21ResidualBlockPath(14).empty(), "block 14 is out of range");
  int cin = 0, cout = 0;
  wan22::Wan21ResidualBlockChannels(5, &cin, &cout);
  Check(cin == 192 && cout == 384, "block 5 widens 192 -> 384");
  wan22::Wan21ResidualBlockChannels(11, &cin, &cout);
  Check(cin == 96 && cout == 96, "block 11 is 96 -> 96");
  std::vector<int> all;
  for (int i = 0; i < wan22::kWan21ResidualBlocks; ++i)
    all.push_back(i);
  // lightvae-pro-wan21: every block kept, 32 temporal convolutions.
  Check(wan22::Wan21TemporalConvs(all).size() == 32, "Pro has 32 records");
  Check(wan22::Wan21TemporalConvs({0, 2, 5, 8, 11}).size() == 14,
        "Lite has 14 records");
}

void TestHeader() {
  wan22::LightVaeArchitecture architecture;
  std::string error;
  Check(wan22::ParseLightVaeHeader(LiteHeader(false), &architecture, &error),
        "lite header parses: " + error);
  Check(!architecture.folded, "unfolded checkpoint");
  Check(architecture.kept == std::vector<int>({0, 2, 5, 8, 11}), "kept");
  Check(architecture.Kept(5) && !architecture.Kept(1), "Kept()");
  Check(wan22::CheckWan21LightVae(architecture, &error),
        "lite geometry: " + error);
  const auto* head = architecture.Find("head.2");
  Check(head != nullptr && head->rank == 2 && head->co == 3, "head.2 rank 2");
  Check(wan22::ParseLightVaeHeader(LiteHeader(true), &architecture, &error) &&
            architecture.folded,
        "packed_bias means folded");
  Check(wan22::ParseLightVaeHeader(LiteHeader(false, 3), &architecture,
                                   &error) &&
            !wan22::CheckWan21LightVae(architecture, &error),
        "rank out of range is rejected");
  Check(wan22::ParseLightVaeHeader(LiteHeader(false, -1, true), &architecture,
                                   &error) &&
            !wan22::CheckWan21LightVae(architecture, &error),
        "missing record is rejected");
  Check(!wan22::ParseLightVaeHeader("{\"a\": 1}", &architecture, &error),
        "plain safetensors header is rejected");
  Check(!wan22::ParseLightVaeHeader(
            "{\"__metadata__\": {\"checkpoint_metadata\": \"{\\\"family\\\": "
            "\\\"wan22\\\", \\\"kept\\\": [], \\\"packed_records\\\": []}\"}}",
            &architecture, &error),
        "wan22 family is rejected");
}

// Dense causal 3D convolution (zero frames before the stream) of
// in [frames, H, W, ci] with weight [co, ci, 3, k, k], tap 2 = current frame.
std::vector<float> DenseCausal(const std::vector<float>& in, int frames,
                               int height, int width, int ci,
                               const std::vector<float>& weight,
                               const std::vector<float>& bias, int co,
                               int kernel) {
  const int half = kernel / 2;
  const std::size_t pixels = static_cast<std::size_t>(height) * width;
  std::vector<float> out(frames * pixels * co);
  for (int f = 0; f < frames; ++f)
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        for (int o = 0; o < co; ++o) {
          double sum = bias[o];
          for (int dt = 0; dt < 3; ++dt) {
            const int t = f + dt - 2;
            if (t < 0)
              continue;
            for (int dy = 0; dy < kernel; ++dy)
              for (int dx = 0; dx < kernel; ++dx) {
                const int yy = y + dy - half, xx = x + dx - half;
                if (yy < 0 || yy >= height || xx < 0 || xx >= width)
                  continue;
                for (int c = 0; c < ci; ++c)
                  sum += static_cast<double>(
                             weight[(((static_cast<std::size_t>(o) * ci + c) *
                                          3 +
                                      dt) *
                                         kernel +
                                     dy) *
                                        kernel +
                                    dx]) *
                         in[((t * pixels) + yy * width + xx) * ci + c];
              }
          }
          out[((f * pixels) + y * width + x) * co + o] =
              static_cast<float>(sum);
        }
  return out;
}

void TestTlrStreaming(int rank, int kernel) {
  constexpr int kCo = 6, kCi = 5, kHeight = 4, kWidth = 3;
  std::mt19937 random(1234 + rank * 7 + kernel);
  std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
  const int rows = kCo + 2 * rank;
  const std::size_t plane = static_cast<std::size_t>(kCi) * kernel * kernel;
  // Unfolded TLR parameters: down [co + 2r, ci, k, k], up [co, r], bias [co].
  std::vector<float> down(rows * plane), up(kCo * rank), bias(kCo);
  for (auto& v : down)
    v = uniform(random);
  for (auto& v : up)
    v = uniform(random);
  for (auto& v : bias)
    v = uniform(random);
  // The dense kernel it stands for: tap 2 = A - U (B1 + B2), tap 1 = U B1,
  // tap 0 = U B2.
  std::vector<float> dense(static_cast<std::size_t>(kCo) * kCi * 3 * kernel *
                           kernel);
  for (int o = 0; o < kCo; ++o)
    for (int c = 0; c < kCi; ++c)
      for (int s = 0; s < kernel * kernel; ++s) {
        const std::size_t k = static_cast<std::size_t>(c) * kernel * kernel + s;
        double b1 = 0, b2 = 0;
        for (int r = 0; r < rank; ++r) {
          b1 += static_cast<double>(up[o * rank + r]) * down[(kCo + r) * plane + k];
          b2 += static_cast<double>(up[o * rank + r]) *
                down[(kCo + rank + r) * plane + k];
        }
        const auto at = [&](int dt) {
          return ((static_cast<std::size_t>(o) * kCi + c) * 3 + dt) * kernel *
                     kernel +
                 s;
        };
        dense[at(2)] = static_cast<float>(down[o * plane + k] - b1 - b2);
        dense[at(1)] = static_cast<float>(b1);
        dense[at(0)] = static_cast<float>(b2);
      }
  // Fold, then stream the video in decoder chunks.
  std::vector<float> folded = down;
  wan22::FoldTlr(folded, up, kCo, kCi, kernel, kernel, rank);
  std::vector<float> packed_bias(rows, 0.0F);
  for (int o = 0; o < kCo; ++o)
    packed_bias[o] = bias[o];
  const int chunks[] = {1, 2, 4, 4, 1};
  int total = 0;
  for (const int c : chunks)
    total += c;
  const std::size_t pixels = static_cast<std::size_t>(kHeight) * kWidth;
  std::vector<float> video(total * pixels * kCi);
  for (auto& v : video)
    v = uniform(random);
  const auto expected =
      DenseCausal(video, total, kHeight, kWidth, kCi, dense, bias, kCo, kernel);
  std::vector<float> history, out;
  int start = 0;
  double worst = 0;
  for (const int frames : chunks) {
    const std::vector<float> chunk(
        video.begin() + static_cast<std::ptrdiff_t>(start * pixels * kCi),
        video.begin() +
            static_cast<std::ptrdiff_t>((start + frames) * pixels * kCi));
    wan22::TlrReference(chunk, frames, kHeight, kWidth, kCi, folded,
                        packed_bias, up, kCo, rank, kernel, &history, &out);
    for (std::size_t i = 0; i < out.size(); ++i)
      worst = std::max(
          worst, static_cast<double>(std::fabs(
                     out[i] - expected[start * pixels * kCo + i])));
    start += frames;
  }
  Check(worst < 1e-3, "TLR rank " + std::to_string(rank) + " kernel " +
                          std::to_string(kernel) +
                          " matches the dense causal convolution (max error " +
                          std::to_string(worst) + ")");
}

// Rank 0 is the spatial convolution of the current frame only.
void TestRankZero() {
  constexpr int kCo = 4, kCi = 3, kHeight = 3, kWidth = 3, kKernel = 3;
  std::mt19937 random(77);
  std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
  std::vector<float> down(kCo * kCi * kKernel * kKernel), bias(kCo);
  for (auto& v : down)
    v = uniform(random);
  for (auto& v : bias)
    v = uniform(random);
  std::vector<float> dense(static_cast<std::size_t>(kCo) * kCi * 3 * kKernel *
                               kKernel,
                           0.0F);
  for (int o = 0; o < kCo; ++o)
    for (int c = 0; c < kCi; ++c)
      for (int s = 0; s < kKernel * kKernel; ++s)
        dense[((static_cast<std::size_t>(o) * kCi + c) * 3 + 2) * kKernel *
                  kKernel +
              s] = down[(static_cast<std::size_t>(o) * kCi + c) * kKernel *
                            kKernel +
                        s];
  const int frames = 4;
  const std::size_t pixels = static_cast<std::size_t>(kHeight) * kWidth;
  std::vector<float> video(frames * pixels * kCi);
  for (auto& v : video)
    v = uniform(random);
  const auto expected =
      DenseCausal(video, frames, kHeight, kWidth, kCi, dense, bias, kCo, kKernel);
  std::vector<float> history, out;
  wan22::TlrReference(video, frames, kHeight, kWidth, kCi, down, bias, {}, kCo,
                      0, kKernel, &history, &out);
  double worst = 0;
  for (std::size_t i = 0; i < out.size(); ++i)
    worst = std::max(worst,
                     static_cast<double>(std::fabs(out[i] - expected[i])));
  Check(worst < 1e-4, "rank 0 is the current-frame convolution");
  Check(history.empty(), "rank 0 keeps no history");
}

void TestRealFile() {
  const char* path = std::getenv("GUFO_LIGHTVAE_FILE");
  if (path == nullptr || *path == '\0')
    return;
  wan22::LightVaeArchitecture architecture;
  std::string error;
  Check(wan22::ReadLightVaeArchitecture(path, &architecture, &error),
        std::string("read ") + path + ": " + error);
  Check(wan22::CheckWan21LightVae(architecture, &error),
        std::string("geometry of ") + path + ": " + error);
  std::cout << "checked " << path << " (kept " << architecture.kept.size()
            << " blocks, " << architecture.convs.size() << " TLR layers, "
            << (architecture.folded ? "folded" : "unfolded") << ")\n";
}

}  // namespace

int main() {
  TestGeometry();
  TestHeader();
  for (const int rank : {1, 3, 6})
    for (const int kernel : {1, 3})
      TestTlrStreaming(rank, kernel);
  TestRankZero();
  TestRealFile();
  std::cout << "PASS wan22_lightvae_test\n";
  return 0;
}
