// Written with AI assistance (Claude Code).
// Registered LoRAs of Wan 2.2 I2V A14B (src/models/wan22/user_lora.hpp):
// the --lora syntax (one router preset line, ';' between entries, a file
// per expert), the key mapping of the common LoRA layouts onto the Wan
// checkpoint names, the coverage check against the transformer on
// synthetic safetensors headers, and the per-request resolution. With
// GUFO_WAN_LORA_DIR set, every *.safetensors in that folder must map
// completely (no unmatched or misshaped module).
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "src/models/wan22/user_lora.hpp"

namespace {

namespace wan22 = gufo::models::wan22;

int g_failures = 0;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL wan22_user_lora_test: " << message << '\n';
    ++g_failures;
  }
}

// A safetensors file with only a header (the checks read nothing else).
struct Tensor {
  std::string name;
  std::vector<std::uint64_t> shape;
  std::string dtype{"BF16"};
};

void WriteHeader(const std::filesystem::path& path,
                 const std::vector<Tensor>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  for (const Tensor& tensor : tensors) {
    std::uint64_t elements = 1;
    std::string shape;
    for (const std::uint64_t dimension : tensor.shape) {
      shape += (shape.empty() ? "" : ",") + std::to_string(dimension);
      elements *= dimension;
    }
    const std::uint64_t bytes = elements * (tensor.dtype == "F32" ? 4 : 2);
    header += (header.size() > 1 ? "," : "") + std::string("\"") +
              tensor.name + "\":{\"dtype\":\"" + tensor.dtype +
              "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
              std::to_string(offset) + "," + std::to_string(offset + bytes) +
              "]}";
    offset += bytes;
  }
  header += "}";
  std::ofstream output(path, std::ios::binary);
  std::uint64_t length = header.size();
  for (int index = 0; index < 8; ++index) {
    output.put(static_cast<char>(length & 0xFFU));
    length >>= 8U;
  }
  output << header;
}

// up / down of a rank-4 factor for a rows x columns weight, PEFT names.
std::vector<Tensor> Peft(const std::string& module, std::uint64_t rows,
                         std::uint64_t columns) {
  return {{"diffusion_model." + module + ".lora_A.weight", {4, columns}},
          {"diffusion_model." + module + ".lora_B.weight", {rows, 4}}};
}

void Append(std::vector<Tensor>* to, const std::vector<Tensor>& from) {
  to->insert(to->end(), from.begin(), from.end());
}

void TestKeyMapping() {
  const std::vector<std::pair<std::string, std::string>> cases = {
      // lightx2v / Kijai (original names, lora_down / lora_up)
      {"diffusion_model.blocks.0.self_attn.q.lora_up.weight",
       "blocks.0.self_attn.q.lora_up.weight"},
      {"diffusion_model.blocks.39.ffn.2.lora_down.weight",
       "blocks.39.ffn.2.lora_down.weight"},
      {"diffusion_model.blocks.5.self_attn.o.alpha",
       "blocks.5.self_attn.o.alpha"},
      // PEFT, PEFT "default" adapters, nested prefixes
      {"diffusion_model.blocks.3.cross_attn.k.lora_A.weight",
       "blocks.3.cross_attn.k.lora_down.weight"},
      {"base_model.model.blocks.3.ffn.0.lora_B.default.weight",
       "blocks.3.ffn.0.lora_up.weight"},
      {"base_model.model.diffusion_model.blocks.1.cross_attn.o.lora_A."
       "default.weight",
       "blocks.1.cross_attn.o.lora_down.weight"},
      {"model.diffusion_model.text_embedding.0.lora_B.weight",
       "text_embedding.0.lora_up.weight"},
      // kohya
      {"lora_unet_blocks_7_cross_attn_k.lora_down.weight",
       "blocks.7.cross_attn.k.lora_down.weight"},
      {"lora_unet_blocks_7_cross_attn_k.alpha", "blocks.7.cross_attn.k.alpha"},
      {"lora_unet_blocks_12_ffn_0.lora_up.weight",
       "blocks.12.ffn.0.lora_up.weight"},
      {"lora_unet_blocks_0_cross_attn_k_img.lora_up.weight",
       "blocks.0.cross_attn.k_img.lora_up.weight"},
      {"lora_unet_time_projection_1.lora_down.weight",
       "time_projection.1.lora_down.weight"},
      {"lora_unet_blocks_7_attn2_to_k.lora_up.weight",
       "blocks.7.cross_attn.k.lora_up.weight"},
      // diffusers module names
      {"transformer.blocks.2.attn1.to_out.0.lora_A.weight",
       "blocks.2.self_attn.o.lora_down.weight"},
      {"transformer.blocks.2.ffn.net.0.proj.lora_B.weight",
       "blocks.2.ffn.0.lora_up.weight"},
      {"transformer.blocks.2.attn2.add_v_proj.lora_B.weight",
       "blocks.2.cross_attn.v_img.lora_up.weight"},
      {"transformer.blocks.2.norm2.diff", "blocks.2.norm3.diff"},
      {"transformer.condition_embedder.time_proj.lora_A.weight",
       "time_projection.1.lora_down.weight"},
      {"transformer.condition_embedder.text_embedder.linear_2.lora_A.weight",
       "text_embedding.2.lora_down.weight"},
      {"transformer.proj_out.lora_B.weight", "head.head.lora_up.weight"},
      // full differences
      {"diffusion_model.blocks.0.norm3.diff", "blocks.0.norm3.diff"},
      {"diffusion_model.blocks.0.self_attn.q.diff_b",
       "blocks.0.self_attn.q.diff_b"},
      {"diffusion_model.head.head.diff_b", "head.head.diff_b"},
      // not LoRA tensors of a known module
      {"diffusion_model.blocks.0.self_attn.q.weight", ""},
      {"foo.lora_up.weight", ""},
      {"diffusion_model.blocks.0.self_attn.x.lora_up.weight", ""},
      {"diffusion_model.blocks.1234.self_attn.q.lora_up.weight", ""},
      {"lora_unet_blocks_x_self_attn_q.lora_up.weight", ""},
      {"lora_te_text_model_encoder_layers_0_mlp_fc1.lora_up.weight", ""},
  };
  for (const auto& [key, expected] : cases) {
    const std::string mapped = wan22::MapWanLoraKey(key);
    Check(mapped == expected,
          "MapWanLoraKey(" + key + ") = '" + mapped + "', expected '" +
              expected + "'");
  }
}

void TestPresetSyntax() {
  wan22::UserLoraOptions parsed;
  std::string error;
  // One preset line, Windows paths with drive letters.
  Check(wan22::ParseUserLoraOptions(
            {{"lora",
              "style=high:D:\\loras\\H.safetensors|low:D:\\loras\\L."
              "safetensors"}},
            &parsed, &error, false),
        "high/low pair parses: " + error);
  Check(parsed.loras.size() == 1 && parsed.loras.contains("style") &&
            parsed.loras.at("style").high ==
                std::filesystem::path("D:\\loras\\H.safetensors") &&
            parsed.loras.at("style").low ==
                std::filesystem::path("D:\\loras\\L.safetensors") &&
            parsed.loras.at("style").high_strength == 1.0F &&
            parsed.loras.at("style").low_strength == 1.0F,
        "high/low pair: both files, strength 1");

  Check(wan22::ParseUserLoraOptions(
            {{"lora",
              "a=low:L.safetensors|high:H.safetensors,strength=0.5;b=B."
              "safetensors,low_strength=-1;c=low:C.safetensors"}},
            &parsed, &error, false),
        "several entries in one line parse: " + error);
  Check(parsed.loras.size() == 3, "three entries");
  if (parsed.loras.size() == 3) {
    const wan22::UserLora& a = parsed.loras.at("a");
    const wan22::UserLora& b = parsed.loras.at("b");
    const wan22::UserLora& c = parsed.loras.at("c");
    Check(a.high == "H.safetensors" && a.low == "L.safetensors" &&
              a.high_strength == 0.5F && a.low_strength == 0.5F,
          "order of high/low free, strength for both");
    Check(b.high == "B.safetensors" && b.low == "B.safetensors" &&
              b.high_strength == 1.0F && b.low_strength == -1.0F,
          "a plain path applies to both experts, low_strength alone");
    Check(c.high.empty() && c.low == "C.safetensors",
          "one expert only (low)");
  }
  Check(wan22::ParseUserLoraOptions(
            {{"lora", "a=A.safetensors"}, {"lora", "b=high:B.safetensors"}},
            &parsed, &error, false) &&
            parsed.loras.size() == 2,
        "repeated --lora options add up: " + error);
  Check(wan22::ParseUserLoraOptions(
            {{"lora", "a=A.safetensors,high_strength=2,low_strength=0.25"}},
            &parsed, &error, false) &&
            parsed.loras.at("a").high_strength == 2.0F &&
            parsed.loras.at("a").low_strength == 0.25F,
        "per-expert strengths");

  for (const std::string& bad :
       {std::string("=A.safetensors"), std::string("a"), std::string("a="),
        std::string("a=high:|low:L"), std::string("a=high:H|high:I"),
        std::string("a=H|L"), std::string("a=H,steps=4"),
        std::string("a=H,strength=9"), std::string("a=H,strength=x"),
        std::string("a=H;a=I"), std::string(";"),
        std::string("a=high:H|mid:M")}) {
    error.clear();
    Check(!wan22::ParseUserLoraOptions({{"lora", bad}}, &parsed, &error,
                                       false) &&
              !error.empty(),
          "bad --lora '" + bad + "' fails with a message");
  }
  Check(!wan22::ParseUserLoraOptions({{"h3-sparse", "on"}}, &parsed, &error,
                                     false),
        "other provider options fail");
}

void TestCoverage(const std::filesystem::path& folder) {
  const std::uint64_t w = 5120, f = 13824;
  std::string warning, error;
  std::size_t merged = 0;

  // Every block linear in PEFT names, alphas, bias and norm differences.
  std::vector<Tensor> full;
  for (int block = 0; block < 40; ++block) {
    const std::string p = "blocks." + std::to_string(block) + ".";
    for (const char* linear :
         {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
          "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"})
      Append(&full, Peft(p + linear, w, w));
    Append(&full, Peft(p + "ffn.0", f, w));
    Append(&full, Peft(p + "ffn.2", w, f));
  }
  full.push_back({"diffusion_model.blocks.0.self_attn.q.alpha", {}, "F32"});
  full.push_back({"diffusion_model.blocks.0.norm3.diff", {w}, "F32"});
  full.push_back({"diffusion_model.blocks.0.ffn.0.diff_b", {f}, "F32"});
  Append(&full, Peft("time_projection.1", 6 * w, w));
  Append(&full, Peft("head.head", 64, w));
  const auto full_path = folder / "full.safetensors";
  WriteHeader(full_path, full);
  Check(wan22::CheckWanLoraTargets(full_path, &warning, &error, &merged) &&
            warning.empty() && merged == 40 * 10 + 2 + 2,
        "complete PEFT LoRA merges everything: merged=" +
            std::to_string(merged) + " " + warning + error);
  wan22::WanLoraCoverage coverage;
  Check(wan22::ReadWanLoraCoverage(full_path, &coverage, &error) &&
            coverage.format == "peft+alpha+diff",
        "format of the PEFT LoRA: " + coverage.format);

  // kohya names with image cross-attention (Wan 2.1 I2V): warned, rest kept.
  const auto kohya_path = folder / "kohya.safetensors";
  WriteHeader(kohya_path,
              {{"lora_unet_blocks_0_cross_attn_k.lora_down.weight", {8, w}},
               {"lora_unet_blocks_0_cross_attn_k.lora_up.weight", {w, 8}},
               {"lora_unet_blocks_0_cross_attn_k.alpha", {}},
               {"lora_unet_blocks_0_cross_attn_k_img.lora_down.weight", {8, w}},
               {"lora_unet_blocks_0_cross_attn_k_img.lora_up.weight", {w, 8}},
               {"lora_unet_blocks_0_self_attn_q.diff", {w, w}},
               {"lora_te_layers_0.lora_up.weight", {8, 8}}});
  Check(wan22::CheckWanLoraTargets(kohya_path, &warning, &error, &merged) &&
            merged == 1 && warning.find("3 of 4") != std::string::npos &&
            warning.find("blocks.0.cross_attn.k_img") != std::string::npos,
        "partly covered kohya LoRA warns: " + warning + error);
  Check(wan22::ReadWanLoraCoverage(kohya_path, &coverage, &error) &&
            coverage.format.starts_with("kohya") &&
            coverage.unmatched.size() == 3,
        "unmatched: k_img, a .diff of an FP8 linear, an unknown key");

  // Wrong shape (a Wan 2.2 TI2V-5B LoRA, dim 3072): error.
  const auto small_path = folder / "small.safetensors";
  WriteHeader(small_path, Peft("blocks.0.self_attn.q", 3072, 3072));
  error.clear();
  Check(!wan22::CheckWanLoraTargets(small_path, &warning, &error) &&
            error.find("shape") != std::string::npos,
        "misshaped LoRA fails: " + error);

  // Nothing that matches: error.
  const auto none_path = folder / "none.safetensors";
  WriteHeader(none_path, {{"lora_te_x.lora_up.weight", {8, 8}},
                          {"lora_te_x.lora_down.weight", {8, 8}}});
  error.clear();
  Check(!wan22::CheckWanLoraTargets(none_path, &warning, &error) &&
            error.find("none of its") != std::string::npos,
        "LoRA without any match fails: " + error);

  // A module named twice (two layouts) and a lone factor: error.
  const auto twice_path = folder / "twice.safetensors";
  std::vector<Tensor> twice = Peft("blocks.0.self_attn.q", w, w);
  twice.push_back({"lora_unet_blocks_0_self_attn_q.lora_up.weight", {w, 4}});
  WriteHeader(twice_path, twice);
  error.clear();
  Check(!wan22::CheckWanLoraTargets(twice_path, &warning, &error) &&
            error.find("twice") != std::string::npos,
        "module named twice fails: " + error);
  const auto lone_path = folder / "lone.safetensors";
  WriteHeader(lone_path,
              {{"diffusion_model.blocks.0.self_attn.q.lora_A.weight", {4, w}}});
  error.clear();
  Check(!wan22::CheckWanLoraTargets(lone_path, &warning, &error) &&
            error.find("one of its two factors") != std::string::npos,
        "lone factor fails: " + error);

  // The provider option checks the files at startup.
  wan22::UserLoraOptions parsed;
  error.clear();
  Check(wan22::ParseUserLoraOptions(
            {{"lora", "style=high:" + full_path.string() +
                          "|low:" + kohya_path.string()}},
            &parsed, &error) &&
            parsed.loras.at("style").warning.find("k_img") !=
                std::string::npos,
        "startup check keeps the warning of the low file: " + error);
  error.clear();
  Check(!wan22::ParseUserLoraOptions(
            {{"lora", "style=high:" + full_path.string() +
                          "|low:" + small_path.string()}},
            &parsed, &error) &&
            error.find("style") != std::string::npos,
        "startup check fails a misshaped file: " + error);
  error.clear();
  Check(!wan22::ParseUserLoraOptions(
            {{"lora", "style=" + (folder / "missing.safetensors").string()}},
            &parsed, &error) &&
            error.find("not found") != std::string::npos,
        "missing file fails: " + error);
}

void TestResolve() {
  wan22::UserLoraOptions options;
  options.loras["style"] = {.high = "H.safetensors",
                            .low = "L.safetensors",
                            .high_strength = 0.75F,
                            .low_strength = 1.0F,
                            .warning = {}};
  wan22::ResolvedUserLora resolved;
  std::string error;
  Check(wan22::ResolveUserLora(options, "{}", &resolved, &error) &&
            resolved.name.empty() && resolved.high.empty() &&
            resolved.low.empty(),
        "no gufo.lora: nothing resolved");
  Check(wan22::ResolveUserLora(options, R"({"lora":false})", &resolved,
                               &error) &&
            resolved.high.empty(),
        "the step-distill flag is not a registered LoRA");
  Check(wan22::ResolveUserLora(options, R"({"user_lora":"style"})", &resolved,
                               &error) &&
            resolved.name == "style" && resolved.high == "H.safetensors" &&
            resolved.low == "L.safetensors" &&
            resolved.high_strength == 0.75F && resolved.low_strength == 1.0F,
        "registered strengths by default");
  Check(wan22::ResolveUserLora(
            options,
            R"({"user_lora":"style","user_lora_high_strength":0.5,"user_lora_low_strength":-1})",
            &resolved, &error) &&
            resolved.high_strength == 0.5F && resolved.low_strength == -1.0F,
        "request strengths override");
  options.loras["half"] = {.high = "H.safetensors",
                           .low = {},
                           .high_strength = 1.0F,
                           .low_strength = 1.0F,
                           .warning = {}};
  Check(wan22::ResolveUserLora(
            options,
            R"({"user_lora":"half","user_lora_high_strength":0.5,"user_lora_low_strength":0.5})",
            &resolved, &error) &&
            resolved.low.empty() && resolved.low_strength == 1.0F &&
            resolved.high_strength == 0.5F,
        "an expert without a file keeps strength 1");
  Check(!wan22::ResolveUserLora(options, R"({"user_lora":"other"})",
                                &resolved, &error) &&
            error.find("unknown LoRA 'other'") != std::string::npos,
        "unknown name fails in the runner: " + error);

  wan22::SetActiveUserLoras(options);
  Check(wan22::ActiveUserLoras().loras.contains("style"),
        "active options are kept for PrepareRequest");
  wan22::SetActiveUserLoras({});
}

void TestRealHeaders() {
  const char* folder = std::getenv("GUFO_WAN_LORA_DIR");
  if (folder == nullptr || *folder == '\0') {
    std::cout << "wan22_user_lora_test: GUFO_WAN_LORA_DIR not set, real "
                 "headers skipped\n";
    return;
  }
  int files = 0;
  std::error_code ignored;
  for (const auto& entry :
       std::filesystem::directory_iterator(folder, ignored)) {
    if (entry.path().extension() != ".safetensors")
      continue;
    ++files;
    wan22::WanLoraCoverage coverage;
    std::string error, warning;
    std::size_t merged = 0;
    const bool read =
        wan22::ReadWanLoraCoverage(entry.path(), &coverage, &error);
    const bool ok =
        read && wan22::CheckWanLoraTargets(entry.path(), &warning, &error,
                                           &merged);
    std::cout << "wan22_user_lora_test: " << entry.path().filename().string()
              << " format=" << coverage.format << " merged=" << merged
              << " unmatched=" << coverage.unmatched.size()
              << " misshaped=" << coverage.misshaped.size() << '\n';
    Check(ok && warning.empty() && coverage.unmatched.empty(),
          "real LoRA " + entry.path().string() +
              " maps completely: " + warning + error);
  }
  Check(files > 0, std::string("no *.safetensors in ") + folder);
}

}  // namespace

int main() {
  const std::filesystem::path folder =
      std::filesystem::temp_directory_path() / "gufo_wan22_user_lora_test";
  std::error_code ignored;
  std::filesystem::remove_all(folder, ignored);
  std::filesystem::create_directories(folder);
  TestKeyMapping();
  TestPresetSyntax();
  TestCoverage(folder);
  TestResolve();
  TestRealHeaders();
  std::filesystem::remove_all(folder, ignored);
  if (g_failures != 0) {
    std::cerr << g_failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "wan22_user_lora_test: OK\n";
  return 0;
}
