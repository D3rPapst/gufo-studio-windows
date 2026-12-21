// MiniMax H3 LoRA / pi-H3 adapter loader (CPU): diffusers name mapping, the
// SwiGLU fc1 half swap, the rank-8 AdaLN math and, when the published
// adapters are on disk (GUFO_PI_H3_DIR, default
// D:/llm-modelle/gufo/modelle/Lakonik/pi-H3), every tensor name and shape of
// pi_h3_{2,4}step_adapter plus reference values computed with numpy.
// Plain adapters: kohya / PEFT-default module names, the transformer
// coverage check, adapter stacks and the image-server LoRA options and
// request member of the H3 image model. GUFO_H3_LORA_CHECK_FILES (paths
// separated by ';') prints the coverage of local adapter files.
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

#include <stdexcept>
#include <utility>

#include "src/models/minimax_h3/image_lora.hpp"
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

// A safetensors file of F32 zeros: (name, shape) in order.
struct FakeTensor {
  std::string name;
  std::vector<std::uint64_t> shape;
};

std::filesystem::path WriteFakeAdapter(const std::string& file,
                                       const std::vector<FakeTensor>& tensors,
                                       float alpha = 0.0F) {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / file;
  std::string header = "{";
  std::uint64_t offset = 0;
  for (const FakeTensor& tensor : tensors) {
    std::uint64_t elements = 1;
    std::string shape = "[";
    for (std::size_t index = 0; index < tensor.shape.size(); ++index) {
      elements *= tensor.shape[index];
      shape += (index == 0 ? "" : ",") + std::to_string(tensor.shape[index]);
    }
    shape += "]";
    if (header.size() > 1) {
      header += ",";
    }
    header += "\"" + tensor.name + "\":{\"dtype\":\"F32\",\"shape\":" + shape +
              ",\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + elements * 4U) + "]}";
    offset += elements * 4U;
  }
  header += "}";
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t length = header.size();
  out.write(reinterpret_cast<const char*>(&length), 8);
  out << header;
  // Zeros, except that every scalar (an alpha) holds `alpha`.
  for (const FakeTensor& tensor : tensors) {
    std::uint64_t elements = 1;
    for (const std::uint64_t dimension : tensor.shape) {
      elements *= dimension;
    }
    const float value = tensor.shape.empty() ? alpha : 0.0F;
    for (std::uint64_t index = 0; index < elements; ++index) {
      out.write(reinterpret_cast<const char*>(&value), 4);
    }
  }
  return path;
}

void RemoveFile(const std::filesystem::path& path) {
  std::error_code ignored;
  std::filesystem::remove(path, ignored);
}

constexpr std::uint64_t kHidden = 5376;
constexpr std::uint64_t kAttention = 7168;
constexpr std::uint64_t kFeedForward = 14336;

void TestKohyaNames() {
  CHECK(h3::MapKohyaLoraModule("lora_unet_blocks_7_attn_qkv_proj") ==
        "blocks.7.attn.qkv_proj");
  CHECK(h3::MapKohyaLoraModule("lora_unet_blocks_49_attn_out_proj") ==
        "blocks.49.attn.out_proj");
  CHECK(h3::MapKohyaLoraModule("lora_unet_blocks_0_mlp_fc1") ==
        "blocks.0.mlp.fc1");
  CHECK(h3::MapKohyaLoraModule("lora_unet_blocks_12_mlp_fc2") ==
        "blocks.12.mlp.fc2");
  CHECK(h3::MapKohyaLoraModule("lora_unet_token_refiner_blocks_1_mlp_fc2") ==
        "token_refiner.blocks.1.mlp.fc2");
  // Unknown projections and malformed names stay as they are.
  CHECK(h3::MapKohyaLoraModule("lora_unet_blocks_3_attn_q_norm") ==
        "lora_unet_blocks_3_attn_q_norm");
  CHECK(h3::MapKohyaLoraModule("lora_unet_blocks_x_mlp_fc1") ==
        "lora_unet_blocks_x_mlp_fc1");
  CHECK(h3::MapKohyaLoraModule("lora_unet_audio_patch_proj") ==
        "lora_unet_audio_patch_proj");
  CHECK(h3::MapKohyaLoraModule("blocks.3.mlp.fc1") == "blocks.3.mlp.fc1");
  CHECK(h3::MapKohyaLoraModule("lora_te_blocks_0_mlp_fc1") ==
        "lora_te_blocks_0_mlp_fc1");
}

void TestTargets() {
  const auto qkv = h3::FindLoraTarget("blocks.0.attn.qkv_proj");
  CHECK(qkv.has_value() && qkv->output == kAttention * 3U &&
        qkv->input == kHidden);
  const auto out = h3::FindLoraTarget("blocks.49.attn.out_proj");
  CHECK(out.has_value() && out->output == kHidden &&
        out->input == kAttention);
  const auto fc1 = h3::FindLoraTarget("token_refiner.blocks.1.mlp.fc1");
  CHECK(fc1.has_value() && fc1->output == kFeedForward * 2U &&
        fc1->input == kHidden);
  const auto fc2 = h3::FindLoraTarget("blocks.7.mlp.fc2");
  CHECK(fc2.has_value() && fc2->output == kHidden &&
        fc2->input == kFeedForward);
  CHECK(!h3::FindLoraTarget("blocks.50.mlp.fc2").has_value());
  CHECK(!h3::FindLoraTarget("token_refiner.blocks.2.mlp.fc2").has_value());
  CHECK(!h3::FindLoraTarget("blocks.3.attn.q_norm").has_value());
  CHECK(!h3::FindLoraTarget("audio_patch_proj").has_value());
  CHECK(!h3::FindLoraTarget("final_layer.audio_out").has_value());
  CHECK(!h3::FindLoraTarget("control_blocks.0.mlp.fc1").has_value());
  // AdaLN projections (turbo 8-step v1.2): 50 DiT blocks and the final
  // layer, not the token refiner or the control blocks.
  const auto adaln = h3::FindLoraTarget("blocks.49.adaln_proj.linear");
  CHECK(adaln.has_value() && adaln->output == 18U * 5376U &&
        adaln->input == 2688U);
  const auto final_adaln =
      h3::FindLoraTarget("final_layer.adaln_proj.linear");
  CHECK(final_adaln.has_value() && final_adaln->output == 2U * 5376U &&
        final_adaln->input == 2688U);
  CHECK(!h3::FindLoraTarget("blocks.50.adaln_proj.linear").has_value());
  CHECK(!h3::FindLoraTarget("token_refiner.blocks.0.adaln_proj.linear")
             .has_value());
  CHECK(!h3::FindLoraTarget("control_blocks.0.adaln_proj.linear")
             .has_value());
}

void TestKohyaAdapter() {
  // kohya names with alpha, a DiT block and a token-refiner block, rank 2.
  const auto path = WriteFakeAdapter(
      "gufo_h3_kohya_lora_test.safetensors",
      {{"lora_unet_blocks_3_attn_qkv_proj.lora_down.weight", {2, kHidden}},
       {"lora_unet_blocks_3_attn_qkv_proj.lora_up.weight",
        {kAttention * 3U, 2}},
       {"lora_unet_blocks_3_attn_qkv_proj.alpha", {}},
       {"lora_unet_token_refiner_blocks_1_mlp_fc2.lora_down.weight",
        {2, kFeedForward}},
       {"lora_unet_token_refiner_blocks_1_mlp_fc2.lora_up.weight",
        {kHidden, 2}},
       {"lora_unet_token_refiner_blocks_1_mlp_fc2.alpha", {}}},
      1.0F);
  std::string error;
  const auto adapter = h3::LoraAdapter::Open(path, 0.5F, &error);
  CHECK(adapter != nullptr);
  if (adapter != nullptr) {
    CHECK(adapter->format() == "kohya+alpha");
    CHECK(adapter->modules() == 2U);
    const h3::LoraFactor* qkv = adapter->Find("blocks.3.attn.qkv_proj");
    CHECK(qkv != nullptr && qkv->rank == 2 && qkv->scale == 0.25F);
    CHECK(adapter->Find("token_refiner.blocks.1.mlp.fc2") != nullptr);
    const h3::LoraCoverage coverage = h3::CheckLoraCoverage(*adapter);
    CHECK(coverage.merged == 2U && coverage.unmatched.empty() &&
          coverage.misshaped.empty());
    std::string warning = "stale";
    CHECK(h3::CheckLoraTargets(*adapter, &warning, &error) &&
          warning.empty());
  } else {
    std::cerr << error << '\n';
  }
  // Startup check of the image provider: format, targets and ranks.
  const h3::ImageLoraInfo info = h3::InspectImageLora("k", path);
  CHECK(info.format == "kohya+alpha" && info.targets == 2U &&
        info.unmatched == 0U && info.min_rank == 2U && info.max_rank == 2U &&
        info.warning.empty());
  RemoveFile(path);
}

void TestPeftDefaultAdapter() {
  // DiffSynth / PEFT ".default" factors, plus one module the transformer
  // has no projection for: merged with a warning.
  const auto path = WriteFakeAdapter(
      "gufo_h3_peft_default_lora_test.safetensors",
      {{"blocks.25.mlp.fc1.lora_A.default.weight", {1, kHidden}},
       {"blocks.25.mlp.fc1.lora_B.default.weight", {kFeedForward * 2U, 1}},
       {"audio_patch_proj.lora_A.default.weight", {1, 64}},
       {"audio_patch_proj.lora_B.default.weight", {kHidden, 1}}});
  std::string error;
  const auto adapter = h3::LoraAdapter::Open(path, 1.0F, &error);
  CHECK(adapter != nullptr);
  if (adapter != nullptr) {
    CHECK(adapter->format() == "peft-default");
    CHECK(adapter->modules() == 2U);
    const h3::LoraCoverage coverage = h3::CheckLoraCoverage(*adapter);
    CHECK(coverage.merged == 1U && coverage.unmatched.size() == 1U &&
          coverage.unmatched.front() == "audio_patch_proj");
    std::string warning;
    CHECK(h3::CheckLoraTargets(*adapter, &warning, &error));
    CHECK(warning.find("1 of 2") != std::string::npos &&
          warning.find("audio_patch_proj") != std::string::npos);
  }
  const h3::ImageLoraInfo info = h3::InspectImageLora("p", path);
  CHECK(info.targets == 1U && info.unmatched == 1U && !info.warning.empty());
  RemoveFile(path);
}

void TestAdaLnAdapter() {
  // ComfyUI layout of lightx2v's turbo 8-step v1.2: projection factors plus
  // block and final-layer AdaLN factors, all merged, and the AdaLN stage
  // cache sees the adapter.
  const auto path = WriteFakeAdapter(
      "gufo_h3_adaln_lora_test.safetensors",
      {{"diffusion_model.blocks.4.mlp.fc2.lora_A.weight", {1, kFeedForward}},
       {"diffusion_model.blocks.4.mlp.fc2.lora_B.weight", {kHidden, 1}},
       {"diffusion_model.blocks.4.adaln_proj.linear.lora_A.weight",
        {1, 2688}},
       {"diffusion_model.blocks.4.adaln_proj.linear.lora_B.weight",
        {18U * kHidden, 1}},
       {"diffusion_model.blocks.4.adaln_proj.linear.alpha", {}},
       {"diffusion_model.final_layer.adaln_proj.linear.lora_A.weight",
        {1, 2688}},
       {"diffusion_model.final_layer.adaln_proj.linear.lora_B.weight",
        {2U * kHidden, 1}}},
      16.0F);
  std::string error;
  const auto adapter = h3::LoraAdapter::Open(path, 1.0F, &error);
  CHECK(adapter != nullptr);
  if (adapter != nullptr) {
    CHECK(adapter->modules() == 3U);
    CHECK(adapter->Find("blocks.4.adaln_proj.linear") != nullptr);
    CHECK(adapter->Find("final_layer.adaln_proj.linear") != nullptr);
    const h3::LoraCoverage coverage = h3::CheckLoraCoverage(*adapter);
    CHECK(coverage.merged == 3U && coverage.unmatched.empty() &&
          coverage.misshaped.empty());
    std::string warning = "stale";
    CHECK(h3::CheckLoraTargets(*adapter, &warning, &error) &&
          warning.empty());
    CHECK(h3::LoraPatchesAdaLn(adapter.get()));
    // A stack with the AdaLN adapter as its second part still counts.
    const auto plain = WriteFakeAdapter(
        "gufo_h3_adaln_plain_lora_test.safetensors",
        {{"blocks.1.mlp.fc1.lora_A.weight", {1, kHidden}},
         {"blocks.1.mlp.fc1.lora_B.weight", {kFeedForward * 2U, 1}}});
    const auto plain_adapter = h3::LoraAdapter::Open(plain, 1.0F, &error);
    CHECK(plain_adapter != nullptr);
    if (plain_adapter != nullptr) {
      CHECK(!h3::LoraPatchesAdaLn(plain_adapter.get()));
      const auto stack =
          h3::LoraAdapter::Stack({plain_adapter, adapter}, &error);
      CHECK(stack != nullptr && h3::LoraPatchesAdaLn(stack.get()));
    }
    RemoveFile(plain);
  } else {
    std::cerr << error << '\n';
  }
  CHECK(!h3::LoraPatchesAdaLn(nullptr));
  RemoveFile(path);
}

void TestCoverageErrors() {
  std::string error;
  std::string warning;
  // Nothing matches: an error, at registration as well.
  const auto none = WriteFakeAdapter(
      "gufo_h3_unmatched_lora_test.safetensors",
      {{"diffusion_model.final_layer.audio_out.lora_A.weight", {1, kHidden}},
       {"diffusion_model.final_layer.audio_out.lora_B.weight", {32, 1}}});
  const auto unmatched = h3::LoraAdapter::Open(none, 1.0F, &error);
  CHECK(unmatched != nullptr);
  if (unmatched != nullptr) {
    error.clear();
    CHECK(!h3::CheckLoraTargets(*unmatched, &warning, &error));
    CHECK(error.find("none of its 1 module") != std::string::npos);
  }
  bool thrown = false;
  try {
    (void)h3::InspectImageLora("none", none);
  } catch (const std::invalid_argument& exception) {
    thrown = std::string(exception.what()).find("--lora 'none'") !=
             std::string::npos;
  }
  CHECK(thrown);
  RemoveFile(none);

  // A matching name with the wrong shape: an error.
  const auto wrong = WriteFakeAdapter(
      "gufo_h3_misshaped_lora_test.safetensors",
      {{"blocks.0.mlp.fc2.lora_A.weight", {1, kHidden}},
       {"blocks.0.mlp.fc2.lora_B.weight", {kHidden, 1}}});
  const auto misshaped = h3::LoraAdapter::Open(wrong, 1.0F, &error);
  CHECK(misshaped != nullptr);
  if (misshaped != nullptr) {
    error.clear();
    CHECK(!h3::CheckLoraTargets(*misshaped, &warning, &error));
    CHECK(error.find("blocks.0.mlp.fc2") != std::string::npos);
  }
  RemoveFile(wrong);

  // The same module under two spellings is ambiguous.
  const auto twice = WriteFakeAdapter(
      "gufo_h3_twice_lora_test.safetensors",
      {{"diffusion_model.blocks.0.mlp.fc2.lora_A.weight", {1, kFeedForward}},
       {"diffusion_model.blocks.0.mlp.fc2.lora_B.weight", {kHidden, 1}},
       {"blocks.0.mlp.fc2.lora_A.weight", {1, kFeedForward}},
       {"blocks.0.mlp.fc2.lora_B.weight", {kHidden, 1}}});
  CHECK(h3::LoraAdapter::Open(twice, 1.0F, &error) == nullptr);
  RemoveFile(twice);

  // A missing file stops the image provider's startup.
  thrown = false;
  try {
    (void)h3::InspectImageLora(
        "gone", std::filesystem::temp_directory_path() /
                    "gufo_h3_missing_lora_test.safetensors");
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  CHECK(thrown);
}

void TestStack() {
  const auto first = WriteFakeAdapter(
      "gufo_h3_stack_a_lora_test.safetensors",
      {{"blocks.1.attn.out_proj.lora_A.weight", {1, kAttention}},
       {"blocks.1.attn.out_proj.lora_B.weight", {kHidden, 1}}});
  const auto second = WriteFakeAdapter(
      "gufo_h3_stack_b_lora_test.safetensors",
      {{"blocks.1.attn.out_proj.lora_A.weight", {2, kAttention}},
       {"blocks.1.attn.out_proj.lora_B.weight", {kHidden, 2}},
       {"blocks.2.mlp.fc2.lora_A.weight", {2, kFeedForward}},
       {"blocks.2.mlp.fc2.lora_B.weight", {kHidden, 2}}});
  std::string error;
  const auto a = h3::LoraAdapter::Open(first, 1.0F, &error);
  const auto b = h3::LoraAdapter::Open(second, 0.5F, &error);
  CHECK(a != nullptr && b != nullptr);
  if (a != nullptr && b != nullptr) {
    CHECK(h3::LoraAdapter::Stack({a}, &error) == a);
    CHECK(h3::LoraAdapter::Stack({}, &error) == nullptr);
    CHECK(h3::LoraAdapter::Stack({a, nullptr}, &error) == nullptr);
    const auto stack = h3::LoraAdapter::Stack({a, b}, &error);
    CHECK(stack != nullptr);
    if (stack != nullptr) {
      CHECK(stack->parts().size() == 2U && stack->parts()[0] == a &&
            stack->parts()[1] == b);
      CHECK(stack->modules() == 3U && stack->format() == "stack");
      CHECK(stack->Find("blocks.1.attn.out_proj") == nullptr);
      const h3::LoraCoverage coverage = h3::CheckLoraCoverage(*stack);
      CHECK(coverage.merged == 3U && coverage.unmatched.empty());
      std::string warning;
      CHECK(h3::CheckLoraTargets(*stack, &warning, &error) &&
            warning.empty());
      // A module no part carries is left alone; one a part carries reaches
      // the merge (which needs HIP in a CPU build).
      CHECK(h3::MergeLoraModule(stack.get(), "blocks.9.mlp.fc1", nullptr,
                                kFeedForward * 2U, kHidden, nullptr, &error));
#if !defined(ENGINE_ENABLE_HIP)
      error.clear();
      CHECK(!h3::MergeLoraModule(stack.get(), "blocks.2.mlp.fc2", nullptr,
                                 kHidden, kFeedForward, nullptr, &error) &&
            error.find("ENGINE_ENABLE_HIP") != std::string::npos);
#endif
    }
    // No adapter: nothing to merge, the weight stays untouched.
    CHECK(h3::MergeLoraModule(nullptr, "blocks.1.attn.out_proj", nullptr,
                              kHidden, kAttention, nullptr, &error));
  }
  // The image path: scale 0 skips an entry, nothing selected is no adapter.
  const auto none = h3::OpenImageLoras({{first, 0.0F}}, &error);
  CHECK(none == nullptr && error.empty());
  const auto single = h3::OpenImageLoras({{first, 0.0F}, {second, 0.8F}},
                                         &error);
  CHECK(single != nullptr && single->parts().empty() &&
        single->strength() == 0.8F);
  const auto both = h3::OpenImageLoras({{first, 1.0F}, {second, -1.0F}},
                                       &error);
  CHECK(both != nullptr && both->parts().size() == 2U &&
        both->parts()[1]->strength() == -1.0F);
  RemoveFile(first);
  RemoveFile(second);
}

template <typename Function>
bool Throws(Function function) {
  try {
    function();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void TestImageLoraOptions() {
  const h3::ImageLoraOptions options =
      h3::ParseImageLoraOptions("a=C:/x/a.safetensors;b.v2=/y/b.safetensors;",
                                "b.v2:0.8;a:-1");
  CHECK(options.loras.size() == 2U && options.loras[0].first == "a" &&
        options.loras[0].second == std::filesystem::path("C:/x/a.safetensors") &&
        options.loras[1].first == "b.v2");
  CHECK(options.defaults ==
        std::vector<h3::ImageLora>({{"b.v2", 0.8F}, {"a", -1.0F}}));
  CHECK(h3::ParseImageLoraOptions("", "").loras.empty());
  CHECK(Throws([] { (void)h3::ParseImageLoraOptions("a", ""); }));
  CHECK(Throws([] { (void)h3::ParseImageLoraOptions("=p", ""); }));
  CHECK(Throws([] { (void)h3::ParseImageLoraOptions("a b=p", ""); }));
  CHECK(Throws([] { (void)h3::ParseImageLoraOptions("a=p;a=q", ""); }));
  CHECK(Throws([] { (void)h3::ParseImageLoraOptions("a=p", "c:1"); }));
  CHECK(Throws([] { (void)h3::ParseImageLoraOptions("a=p", "a:x"); }));
  CHECK(Throws([] { (void)h3::ParseImageLoraOptions("a=p", "a:11"); }));
  CHECK(Throws([] { (void)h3::ParseImageLoraOptions("a=p", "a:1;a:2"); }));

  const std::vector<std::string> known = {"a", "b"};
  const std::vector<h3::ImageLora> defaults = {{"a", 0.5F}};
  CHECK(h3::RequestImageLoras("", known, defaults) == defaults);
  CHECK(h3::RequestImageLoras(R"({"gufo":{"min_generation_area":1}})", known,
                              defaults) == defaults);
  CHECK(h3::RequestImageLoras(R"({"loras":[]})", known, defaults).empty());
  CHECK(h3::RequestImageLoras(
            R"({"loras":[{"name":"b","scale":0.25},{"name":"a"}]})", known,
            defaults) ==
        std::vector<h3::ImageLora>({{"b", 0.25F}, {"a", 1.0F}}));
  CHECK(h3::RequestImageLoras(R"({"loras":[{"name":"a","scale":0}]})", known,
                              defaults) ==
        std::vector<h3::ImageLora>({{"a", 0.0F}}));
  CHECK(Throws([&] {
    (void)h3::RequestImageLoras(R"({"loras":[{"name":"c"}]})", known, {});
  }));
  CHECK(Throws([&] {
    (void)h3::RequestImageLoras(R"({"loras":[{"name":"a"}]})", {}, {});
  }));
  CHECK(Throws([&] {
    (void)h3::RequestImageLoras(R"({"loras":[{"name":"a"},{"name":"a"}]})",
                                known, {});
  }));
  CHECK(Throws([&] {
    (void)h3::RequestImageLoras(R"({"loras":[{"name":"a","scale":10.5}]})",
                                known, {});
  }));
  CHECK(Throws([&] {
    (void)h3::RequestImageLoras(R"({"loras":[{"name":"a","scale":"1"}]})",
                                known, {});
  }));
  CHECK(Throws([&] {
    (void)h3::RequestImageLoras(
        R"({"loras":[{"name":"a","path":"C:/x.safetensors"}]})", known, {});
  }));
  CHECK(Throws([&] {
    (void)h3::RequestImageLoras(R"({"loras":{"name":"a"}})", known, {});
  }));
  {
    std::vector<std::string> many;
    std::string list = R"({"loras":[)";
    for (int index = 0; index < 17; ++index) {
      many.push_back("n" + std::to_string(index));
      list += (index == 0 ? "" : ",") + std::string(R"({"name":"n)") +
              std::to_string(index) + "\"}";
    }
    list += "]}";
    CHECK(Throws([&] { (void)h3::RequestImageLoras(list, many, {}); }));
  }

  const std::string json = h3::ImageLorasJson(
      {{"a", "C:/x/style.safetensors"}, {"b", "C:/y/style.safetensors"}},
      {{.format = "peft", .targets = 200, .min_rank = 16, .max_rank = 32}},
      {{"a", 0.8F}}, {{"b", 1.0F}});
  CHECK(json.find(R"("name":"a")") != std::string::npos);
  CHECK(json.find(R"("path":"a/style.safetensors")") != std::string::npos);
  CHECK(json.find(R"("rank":"16-32")") != std::string::npos);
  CHECK(json.find(R"("default_scale":0.8)") != std::string::npos);
  CHECK(json.find(R"("active_scale":1)") != std::string::npos);
  CHECK(h3::ImageLoraList({{"a", 0.0F}}) == "none");
  CHECK(h3::ImageLoraList({{"a", 0.5F}, {"b", 0.0F}, {"c", 1.0F}}) ==
        "a:0.5,c:1");
}

// Coverage of local adapter files (GUFO_H3_LORA_CHECK_FILES, ';'-separated):
// prints what the image provider's startup check reports.
void CheckLocalFiles() {
  const char* files = std::getenv("GUFO_H3_LORA_CHECK_FILES");
  if (files == nullptr) {
    return;
  }
  std::string_view rest = files;
  while (!rest.empty()) {
    const std::size_t end = rest.find(';');
    const std::filesystem::path path(std::string(rest.substr(0, end)));
    rest = end == std::string_view::npos ? std::string_view()
                                         : rest.substr(end + 1);
    if (path.empty()) {
      continue;
    }
    std::string error;
    const auto adapter = h3::LoraAdapter::Open(path, 1.0F, &error);
    if (adapter == nullptr) {
      std::cout << "LOCAL " << path.string() << ": open failed: " << error
                << '\n';
      ++failures;
      continue;
    }
    const h3::LoraCoverage coverage = h3::CheckLoraCoverage(*adapter);
    std::string warning;
    const bool ok = h3::CheckLoraTargets(*adapter, &warning, &error);
    std::cout << "LOCAL " << path.filename().string()
              << ": format=" << adapter->format()
              << " modules=" << adapter->modules()
              << " merged=" << coverage.merged
              << " unmatched=" << coverage.unmatched.size()
              << " misshaped=" << coverage.misshaped.size()
              << (ok ? "" : " ERROR " + error)
              << (warning.empty() ? "" : " WARNING " + warning) << '\n';
    if (!ok) {
      ++failures;
    }
  }
}

}  // namespace

int main() {
  TestNameMapping();
  TestSwapRowHalves();
  TestModulationMath();
  TestPlainLora();
  TestPublishedAdapters();
  TestKohyaNames();
  TestTargets();
  TestKohyaAdapter();
  TestPeftDefaultAdapter();
  TestAdaLnAdapter();
  TestCoverageErrors();
  TestStack();
  TestImageLoraOptions();
  CheckLocalFiles();
  if (failures != 0) {
    std::cerr << failures << " MiniMax H3 LoRA checks failed\n";
    return 1;
  }
  std::cout << "minimax_h3_lora_test passed\n";
  return 0;
}
