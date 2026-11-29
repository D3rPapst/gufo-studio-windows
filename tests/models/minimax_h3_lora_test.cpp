// MiniMax H3 LoRA / pi-H3 adapter loader (CPU): diffusers name mapping, the
// SwiGLU fc1 half swap, the rank-8 AdaLN math and, when the published
// adapters are on disk (GUFO_PI_H3_DIR, default
// D:/llm-modelle/gufo/modelle/Lakonik/pi-H3), every tensor name and shape of
// pi_h3_{2,4}step_adapter plus reference values computed with numpy.
// Written with AI assistance (Claude Code).

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/minimax_h3/lora.hpp"
#include "src/models/minimax_h3/request.hpp"

namespace {

namespace h3 = gufo::minimax_h3;

int failures = 0;

#define CHECK(condition)                                          \
  do {                                                            \
    if (!(condition)) {                                           \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " \
                << #condition << '\n';                            \
      ++failures;                                                 \
    }                                                             \
  } while (false)

float Bf16(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

bool Near(std::uint16_t actual, std::uint16_t expected) {
  // One BF16 ulp: the numpy reference accumulates through float64.
  return actual == expected || actual + 1U == expected ||
         actual == expected + 1U;
}

void TestNameMapping() {
  bool swap = true;
  CHECK(h3::MapDiffusersLoraModule("transformer_blocks.7.attn.to_out.0",
                                   &swap) == "blocks.7.attn.out_proj" &&
        !swap);
  CHECK(h3::MapDiffusersLoraModule("transformer_blocks.49.ff.net.0.proj",
                                   &swap) == "blocks.49.mlp.fc1" &&
        swap);
  CHECK(h3::MapDiffusersLoraModule("transformer_blocks.0.ff.net.2", &swap) ==
            "blocks.0.mlp.fc2" &&
        !swap);
  // Unknown or out-of-range names stay as they are.
  CHECK(h3::MapDiffusersLoraModule("transformer_blocks.50.ff.net.2", &swap) ==
            "transformer_blocks.50.ff.net.2" &&
        !swap);
  CHECK(h3::MapDiffusersLoraModule("blocks.3.mlp.fc1", &swap) ==
            "blocks.3.mlp.fc1" &&
        !swap);
  CHECK(h3::MapPiFlowFullTensor(
            "transformer_blocks.12.adaln_proj.linear.weight") ==
        "blocks.12.adaln_proj.rank8.weight");
  CHECK(h3::MapPiFlowFullTensor("norm_out.linear.weight") ==
        "final_layer.adaln_proj.rank8.weight");
  CHECK(h3::MapPiFlowFullTensor("norm_out.linear.bias") ==
        "final_layer.adaln_proj.rank8.bias");
  CHECK(h3::MapPiFlowFullTensor("norm_out.norm.weight") ==
        "final_layer.norm.weight");
  CHECK(h3::MapPiFlowFullTensor("proj_out.weight") ==
        "final_layer.video_out.weight");
  CHECK(h3::MapPiFlowFullTensor("proj_out.bias") ==
        "final_layer.video_out.bias");
  CHECK(h3::MapPiFlowFullTensor("audio_proj_out.weight") ==
        "final_layer.audio_out.weight");
  CHECK(h3::MapPiFlowFullTensor("audio_proj_out.bias") ==
        "final_layer.audio_out.bias");
  // DWD parts are stage B.
  CHECK(h3::MapPiFlowFullTensor("dwd_norm_out.linear.weight").empty());
  CHECK(h3::MapPiFlowFullTensor("transformer_blocks.46.ff.net.2.weight")
            .empty());
}

void TestSwapRowHalves() {
  // lora_B of ff.net.0.proj, 4 outputs x rank 2, diffusers order [up | gate]:
  // rows 0-1 are "up", rows 2-3 "gate". Our fc1 is [gate | up].
  std::vector<float> up = {1, 2, 3, 4, 5, 6, 7, 8};
  h3::SwapRowHalves(&up, 4, 2);
  const std::vector<float> expected = {5, 6, 7, 8, 1, 2, 3, 4};
  CHECK(up == expected);
}

void TestModulationMath() {
  // A 3-row table: t = 0.25 sits halfway between rows 0 and 1, t = 1 on row
  // 2, t > 1 clamps. Values are exact in BF16.
  std::vector<float> table(3 * 8, 0.0F);
  for (int rank = 0; rank < 8; ++rank) {
    table[static_cast<std::size_t>(rank)] = 1.0F;
    table[static_cast<std::size_t>(8 + rank)] = 2.0F;
    table[static_cast<std::size_t>(16 + rank)] = 4.0F;
  }
  const std::vector<float> times = {0.25F, 1.0F, 2.0F, 0.0F};
  std::vector<float> coordinates;
  h3::PiFlowTimeCoordinates(table, times, &coordinates);
  CHECK(coordinates.size() == 4U * 8U);
  CHECK(coordinates[0] == 1.5F && coordinates[7] == 1.5F);
  CHECK(coordinates[8] == 4.0F && coordinates[16] == 4.0F);
  CHECK(coordinates[24] == 1.0F);
  // width 2: column 0 sums the 8 coordinates, column 1 takes rank 0 times
  // 0.5; bias 0.25 / -1.
  std::vector<float> weight(2 * 8, 0.0F);
  for (int rank = 0; rank < 8; ++rank) {
    weight[static_cast<std::size_t>(rank)] = 1.0F;
  }
  weight[8] = 0.5F;
  const std::vector<float> bias = {0.25F, -1.0F};
  std::vector<std::uint16_t> output;
  h3::PiFlowModulationRows(weight, bias, coordinates, 2, &output);
  CHECK(output.size() == 4U * 2U);
  CHECK(Bf16(output[0]) == 12.25F && Bf16(output[1]) == -0.25F);
  CHECK(Bf16(output[2]) == 32.25F && Bf16(output[3]) == 1.0F);
  CHECK(Bf16(output[6]) == 8.25F && Bf16(output[7]) == -0.5F);
  CHECK(h3::RoundToBf16(1.0F) == 0x3F80U);
  CHECK(h3::RoundToBf16(1.00390625F) == 0x3F80U);  // ties to even
  CHECK(h3::RoundToBf16(1.01171875F) == 0x3F82U);
}

void TestPlainLora() {
  // A ComfyUI-layout LoRA (rank 2, alpha 1, F32) still loads unchanged:
  // no pi-H3 mapping, no swap, scale = strength * alpha / rank.
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "gufo_h3_plain_lora_test.safetensors";
  const std::string header =
      R"({"diffusion_model.blocks.0.mlp.fc1.lora_A.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
      R"("diffusion_model.blocks.0.mlp.fc1.lora_B.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[24,56]},)"
      R"("diffusion_model.blocks.0.mlp.fc1.alpha":{"dtype":"F32","shape":[],"data_offsets":[56,60]}})";
  {
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t length = header.size();
    out.write(reinterpret_cast<const char*>(&length), 8);
    out << header;
    for (int index = 0; index < 14; ++index) {
      const float value = static_cast<float>(index + 1);
      out.write(reinterpret_cast<const char*>(&value), 4);
    }
    const float alpha = 1.0F;
    out.write(reinterpret_cast<const char*>(&alpha), 4);
  }
  CHECK(!h3::LoraAdapter::IsPiFlowFile(path));
  std::string error;
  const auto adapter = h3::LoraAdapter::Open(path, 0.5F, &error);
  CHECK(adapter != nullptr);
  if (adapter != nullptr) {
    CHECK(!adapter->pi_flow() && adapter->modules() == 1U &&
          adapter->tensors() == 0U);
    const h3::LoraFactor* factor = adapter->Find("blocks.0.mlp.fc1");
    CHECK(factor != nullptr && factor->rank == 2 && factor->input == 3 &&
          factor->output == 4 && !factor->swap_up_halves &&
          !factor->round_bf16 && factor->scale == 0.25F);
    if (factor != nullptr) {
      std::vector<float> down;
      std::vector<float> up;
      CHECK(adapter->Read(*factor, &down, &up, &error));
      CHECK(down == std::vector<float>({1, 2, 3, 4, 5, 6}));
      CHECK(up == std::vector<float>({7, 8, 9, 10, 11, 12, 13, 14}));
    }
  }
  std::error_code ignored;
  std::filesystem::remove(path, ignored);
}

void TestPublishedAdapters() {
  const char* override_dir = std::getenv("GUFO_PI_H3_DIR");
  const std::filesystem::path dir =
      override_dir != nullptr ? override_dir
                              : "D:/llm-modelle/gufo/modelle/Lakonik/pi-H3";
  const auto four = dir / "pi_h3_4step_adapter" /
                    "diffusion_pytorch_model.safetensors";
  const auto two = dir / "pi_h3_2step_adapter" /
                   "diffusion_pytorch_model.safetensors";
  std::error_code ignored;
  if (!std::filesystem::is_regular_file(four, ignored) ||
      !std::filesystem::is_regular_file(two, ignored) ||
      !std::filesystem::is_regular_file(dir / "pi-h3-base.safetensors",
                                        ignored)) {
    std::cout << "SKIP published pi-H3 adapters (not in " << dir.string()
              << ")\n";
    return;
  }
  CHECK(h3::LoraAdapter::IsPiFlowFile(four));
  std::string error;
  const auto adapter = h3::LoraAdapter::Open(four, 1.0F, &error);
  CHECK(adapter != nullptr);
  if (adapter == nullptr) {
    std::cerr << error << '\n';
    return;
  }
  // 357 tensors: 3 x 50 LoRA pairs, 50 rank-8 AdaLN weights, final norm
  // (weight, bias, RMSNorm weight) and two heads (weight, bias); plus the
  // base file's table and 50 folded biases.
  CHECK(adapter->pi_flow());
  CHECK(adapter->modules() == 150U);
  CHECK(adapter->tensors() == 50U + 7U + 1U + 50U);
  CHECK(adapter->pi_flow_max_raw_t() == 0.96F);
  CHECK(adapter->base_path() == dir / "pi-h3-base.safetensors");
  for (const char* module :
       {"blocks.0.attn.out_proj", "blocks.49.mlp.fc1", "blocks.25.mlp.fc2"}) {
    CHECK(adapter->Find(module) != nullptr);
  }
  const h3::LoraFactor* out = adapter->Find("blocks.0.attn.out_proj");
  const h3::LoraFactor* fc1 = adapter->Find("blocks.3.mlp.fc1");
  const h3::LoraFactor* fc2 = adapter->Find("blocks.3.mlp.fc2");
  CHECK(out != nullptr && out->rank == 64 && out->input == 7168 &&
        out->output == 5376 && !out->swap_up_halves && out->scale == 1.0F);
  CHECK(fc1 != nullptr && fc1->rank == 64 && fc1->input == 5376 &&
        fc1->output == 28672 && fc1->swap_up_halves && fc1->round_bf16);
  CHECK(fc2 != nullptr && fc2->rank == 64 && fc2->input == 14336 &&
        fc2->output == 5376 && !fc2->swap_up_halves);
  CHECK(adapter->Find("blocks.3.attn.qkv_proj") == nullptr);
  if (fc1 != nullptr) {
    std::vector<float> down;
    std::vector<float> up;
    CHECK(adapter->Read(*fc1, &down, &up, &error));
    CHECK(down.size() == 64U * 5376U && up.size() == 28672U * 64U);
    // Our fc1 row 0 (gate) is diffusers row 14336 (numpy: BF16 bits 48034,
    // 48032), our row 14336 (up) is diffusers row 0 (47880, 47928).
    if (up.size() == 28672U * 64U) {
      CHECK(h3::RoundToBf16(up[0]) == 48034U &&
            h3::RoundToBf16(up[1]) == 48032U);
      CHECK(h3::RoundToBf16(up[14336U * 64U]) == 47880U &&
            h3::RoundToBf16(up[14336U * 64U + 1U]) == 47928U);
    }
  }
  for (const auto& [name, elements] :
       std::vector<std::pair<std::string, std::uint64_t>>{
           {"blocks.0.adaln_proj.rank8.weight", 96768U * 8U},
           {"blocks.0.adaln_proj.folded_bias", 96768U},
           {"final_layer.adaln_proj.rank8.weight", 10752U * 8U},
           {"final_layer.adaln_proj.rank8.bias", 10752U},
           {"final_layer.norm.weight", 5376U},
           {"final_layer.video_out.weight", 96U * 5376U},
           {"final_layer.video_out.bias", 96U},
           {"final_layer.audio_out.weight", 32U * 5376U},
           {"final_layer.audio_out.bias", 32U},
           {"time_embedder.table", 1025U * 8U}}) {
    std::vector<float> values;
    CHECK(adapter->ReadTensor(name, elements, &values, &error) &&
          values.size() == elements);
  }
  // Rank-8 modulation (numpy reference, ref_mod.py): video and audio time
  // of step 0 of the 4-step grid and the keyframe time 0.999.
  const std::vector<float> times = {1.0F - 0.9965397715568542F,
                                    1.0F - 0.9863013029098511F, 0.999F};
  std::vector<std::uint16_t> block0;
  CHECK(h3::PiFlowModulation(*adapter, 0, times, &block0, &error));
  const std::uint16_t expected_block0[3][4] = {{15951, 15904, 48981, 15657},
                                               {15954, 15905, 48982, 15657},
                                               {15980, 15845, 48999, 15707}};
  if (block0.size() == 3U * 96768U) {
    for (std::size_t row = 0; row < 3; ++row) {
      const std::size_t base = row * 96768U;
      CHECK(Near(block0[base], expected_block0[row][0]));
      CHECK(Near(block0[base + 1], expected_block0[row][1]));
      CHECK(Near(block0[base + 5376], expected_block0[row][2]));
      CHECK(Near(block0[base + 96767], expected_block0[row][3]));
    }
  } else {
    CHECK(false);
  }
  std::vector<std::uint16_t> final_rows;
  CHECK(h3::PiFlowModulation(*adapter, 50, times, &final_rows, &error));
  const std::uint16_t expected_final[3][4] = {{47293, 47948, 49009, 48997},
                                              {14326, 47886, 49011, 48998},
                                              {14799, 47764, 49009, 48986}};
  if (final_rows.size() == 3U * 10752U) {
    for (std::size_t row = 0; row < 3; ++row) {
      const std::size_t base = row * 10752U;
      CHECK(Near(final_rows[base], expected_final[row][0]));
      CHECK(Near(final_rows[base + 1], expected_final[row][1]));
      CHECK(Near(final_rows[base + 5376], expected_final[row][2]));
      CHECK(Near(final_rows[base + 10751], expected_final[row][3]));
    }
  } else {
    CHECK(false);
  }
  CHECK(!h3::PiFlowModulation(*adapter, 51, times, &final_rows, &error));

  // 2-step adapter: same names and shapes, max_raw_t 0.93.
  const auto adapter2 =
      h3::LoraAdapter::Open(two, 1.0F, &error,
                            {.base_path = {},
                             .max_raw_t = 0.0F,
                             .adapter_steps = 2});
  CHECK(adapter2 != nullptr && adapter2->pi_flow() &&
        adapter2->modules() == 150U &&
        adapter2->pi_flow_max_raw_t() == 0.93F);
  // Strength must be 1; the base file must exist.
  CHECK(h3::LoraAdapter::Open(four, 0.5F, &error) == nullptr);
  CHECK(h3::LoraAdapter::Open(four, 1.0F, &error,
                              {.base_path = dir / "missing.safetensors"}) ==
        nullptr);

  // --lora registration: detected as pi-H3, steps and max_t by default.
  h3::ProviderOptions options;
  CHECK(h3::ParseProviderOptions(
      {{"lora", "pi4=" + four.string()}, {"lora", "pi2=" + two.string()}},
      &options, &error));
  if (options.loras.size() == 2) {
    const auto& pi4 = options.loras.at("pi4");
    const auto& pi2 = options.loras.at("pi2");
    CHECK(pi4.pi_flow && pi4.steps == 4 && pi4.max_raw_t == 0.96F);
    CHECK(pi2.pi_flow && pi2.steps == 2 && pi2.max_raw_t == 0.93F);
  } else {
    CHECK(false);
  }
  h3::ProviderOptions rejected;
  CHECK(!h3::ParseProviderOptions(
      {{"lora", "pi4=" + four.string() + ",strength=0.5"}}, &rejected,
      &error));
  CHECK(!h3::ParseProviderOptions(
      {{"lora", "pi4=" + four.string() + ",steps=40"}}, &rejected, &error));
}

}  // namespace

int main() {
  TestNameMapping();
  TestSwapRowHalves();
  TestModulationMath();
  TestPlainLora();
  TestPublishedAdapters();
  if (failures != 0) {
    std::cerr << failures << " MiniMax H3 LoRA checks failed\n";
    return 1;
  }
  std::cout << "minimax_h3_lora_test passed\n";
  return 0;
}
