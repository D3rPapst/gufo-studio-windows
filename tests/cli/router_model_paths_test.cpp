// Startup model path check (2.2.28, src/cli/serve/router/model_paths.hpp):
// a temp preset whose sections and gufo-*.json bundle name good and missing
// files, absolute and relative with "..".

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/cli/serve/router/model_paths.hpp"
#include "src/cli/serve/router/preset.hpp"

namespace fs = std::filesystem;
using gufo::router::CheckPresetPaths;
using gufo::router::LoadPreset;
using gufo::router::PathCheckResult;
using gufo::router::PathProblem;
using gufo::router::PresetModel;

namespace {

void WriteFile(const fs::path& path, const std::string& contents) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << contents;
}

std::string G(const fs::path& path) { return path.generic_string(); }

bool Has(const std::vector<PathProblem>& problems, const std::string& source,
         const fs::path& path, const std::string& reason) {
  for (const PathProblem& problem : problems) {
    if (problem.source == source && problem.reason == reason &&
        fs::path(problem.path) == path.lexically_normal())
      return true;
  }
  return false;
}

void Dump(const PathCheckResult& result) {
  for (const auto& [id, problems] : result.by_model) {
    for (const PathProblem& problem : problems)
      std::cerr << id << ": " << problem.source << " " << problem.path << " "
                << problem.reason << "\n";
  }
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / "gufo_router_model_paths";
  std::error_code ec;
  fs::remove_all(root, ec);
  const fs::path models = root / "modelle";
  const fs::path command = root / "fake-worker.exe";
  WriteFile(command, "x");
  WriteFile(models / "rife.safetensors", "x");
  WriteFile(models / "x.gguf", "x");
  WriteFile(models / "dit.safetensors", "x");
  fs::create_directories(models / "wan21-camera" / "Wan2.1-I2V");
  // The bundle: t5 relative with ".." (the folder moved away), lora
  // absolute and missing; wan21 relative and dit absolute exist. A
  // description, a URL, a sampler name and numbers are no paths.
  WriteFile(models / "wan21-talk" / "gufo-talk.json",
            "{\n"
            "  \"_class_name\": \"GufoWan21InfiniteTalk\",\n"
            "  \"wan21\": \"../wan21-camera/Wan2.1-I2V\",\n"
            "  \"t5\": \"../Wan-AI/Wan2.2-TI2V-5B-Diffusers\",\n"
            "  \"dit\": \"" +
                G(models / "dit.safetensors") +
                "\",\n"
                "  \"lora\": \"" +
                G(models / "gone" / "lora.safetensors") +
                "\",\n"
                "  \"lora_strength\": 1.0,\n"
                "  \"sampler\": \"lcm\",\n"
                "  \"source\": \"Org/Name (Apache-2.0); text encoder\",\n"
                "  \"homepage\": \"https://huggingface.co/Org/Name\"\n"
                "}\n");
  // Backups and copies beside the bundle, other gufo-*.json names and
  // bundles in subfolders are not read: no worker loads them (2.2.29: the
  // .56 reported 8 problems from gufo-i2v22.vom_198.json copies).
  const std::string elsewhere = "{\"t5\": \"../nirgends/t5\"}\n";
  WriteFile(models / "wan21-talk" / "gufo-talk.json.bak-alt", elsewhere);
  WriteFile(models / "wan21-talk" / "gufo-talk.vom_198.json", elsewhere);
  WriteFile(models / "wan21-talk" / "gufo-talk.bak-2026-12-01.json",
            elsewhere);
  WriteFile(models / "wan21-talk" / "gufo-talk.alt.json", elsewhere);
  WriteFile(models / "wan21-talk" / "gufo-x.json", elsewhere);
  WriteFile(models / "wan21-talk" / "alt" / "gufo-talk.json", elsewhere);
  WriteFile(models / "kaputt" / "gufo-vace.json", "{ not json");
  WriteFile(models / "kaputt" / "gufo-x.json", "{ not json either");
  // The .56 case: the used gufo-i2v22.json is fine, its .vom_198 copy names
  // the .198's folders.
  WriteFile(models / "i2v22" / "dit_high.safetensors", "x");
  WriteFile(models / "i2v22" / "gufo-i2v22.json",
            "{\"_class_name\": \"GufoWan22I2V\", \"dit_high\": "
            "\"dit_high.safetensors\"}\n");
  WriteFile(models / "i2v22" / "gufo-i2v22.vom_198.json",
            "{\"_class_name\": \"GufoWan22I2V\", \"dit_high\": "
            "\"D:/nur-auf-198/dit_high.safetensors\", \"t5\": "
            "\"../nur-198/t5\", \"vae\": \"../nur-198/vae.safetensors\"}\n");
  // A t5 folder is checked for its tokenizer/tokenizer.json (the file the
  // Wan pipelines open).
  WriteFile(models / "t5-ok" / "tokenizer" / "tokenizer.json", "{}");
  fs::create_directories(models / "t5-leer");
  WriteFile(models / "cam-leer" / "gufo-camera.json",
            "{\"t5\": \"../t5-leer\"}\n");
  WriteFile(models / "cam-gut" / "gufo-camera.json",
            "{\"t5\": \"../t5-ok\"}\n");

  const fs::path preset = root / "preset.ini";
  WriteFile(preset,
            "[external/talk]\n"
            "command = " + G(command) + "\n"
            "args = serve video\n"
            "model = " + G(models / "wan21-talk") + "\n"
            "root = " + G(root / "video-jobs-not-there") + "\n"
            "rife-model = " + G(models / "rife.safetensors") + "\n"
            "lora = turbo=" + G(models / "lora-missing.safetensors") +
            ",steps=8;ok=" + G(models / "rife.safetensors") + "\n"
            "voice-lang = erzaehler=german\n"
            "\n"
            "[external/llm]\n"
            "command = " + G(command) + "\n"
            "args = serve llm\n"
            "model = " + G(models / "x.gguf") + "\n"
            "mmproj = " + G(models / "mmproj-missing.gguf") + "\n"
            "cache-disk = " + G(root / "cache-not-there") + "\n"
            "expert-profile = " + G(root / "not-there.prof") + "\n"
            "reasoning-effort = medium\n"
            "\n"
            "[external/hf]\n"
            "command = " + G(command) + "\n"
            "args = serve tts\n"
            "model = Org/Name\n"
            "\n"
            "[external/bad]\n"
            "command = " + G(command) + "\n"
            "args = serve video\n"
            "model = " + G(models / "kaputt") + "\n"
            "\n"
            "[external/cam-leer]\n"
            "command = " + G(command) + "\n"
            "args = serve video\n"
            "model = " + G(models / "cam-leer") + "\n"
            "\n"
            "[external/cam-gut]\n"
            "command = " + G(command) + "\n"
            "args = serve video\n"
            "model = " + G(models / "cam-gut") + "\n"
            "\n"
            "[external/i2v22]\n"
            "command = " + G(command) + "\n"
            "args = serve video\n"
            "model = " + G(models / "i2v22") + "\n"
            // Expert pair: each path checked alone (the high one exists).
            "lora = style=high:" + G(models / "rife.safetensors") +
            "|low:" + G(models / "low-missing.safetensors") +
            ",strength=0.8\n");

  std::vector<PresetModel> presets;
  std::string error;
  if (!LoadPreset(preset, "", &presets, &error)) {
    std::cerr << error << "\n";
    return 1;
  }
  assert(presets.size() == 7);
  // A [remote/<id>] section alone has no local paths.
  PresetModel remote_only;
  remote_only.modality = "remote";
  remote_only.id = "remote-only";
  remote_only.argv = {"--model", G(root / "nowhere.gguf")};
  remote_only.remote.emplace();
  presets.push_back(remote_only);

  const PathCheckResult result = CheckPresetPaths(presets, root);
  Dump(result);
  assert(result.done);
  assert(result.models_checked == 7);
  assert(result.paths_checked >= 9);
  assert(result.problems == 7);
  assert(result.by_model.size() == 5);

  const auto& talk = result.by_model.at("talk");
  assert(talk.size() == 3);
  assert(Has(talk, "gufo-talk.json t5",
             models / "Wan-AI" / "Wan2.2-TI2V-5B-Diffusers", "missing"));
  assert(Has(talk, "gufo-talk.json lora", models / "gone" / "lora.safetensors",
             "missing"));
  assert(Has(talk, "--lora", models / "lora-missing.safetensors", "missing"));

  const auto& llm = result.by_model.at("llm");
  assert(llm.size() == 1);
  assert(Has(llm, "--mmproj", models / "mmproj-missing.gguf", "missing"));

  const auto& bad = result.by_model.at("bad");
  assert(bad.size() == 1 && bad[0].reason == "invalid_json" &&
         bad[0].source == "gufo-vace.json");
  // The used bundle is fine; its .vom_198 copy is not read. Only the
  // missing low-noise LoRA of the expert pair is a problem.
  const auto& i2v22 = result.by_model.at("i2v22");
  assert(i2v22.size() == 1);
  assert(Has(i2v22, "--lora", models / "low-missing.safetensors", "missing"));

  const auto& cam = result.by_model.at("cam-leer");
  assert(cam.size() == 1);
  assert(Has(cam, "gufo-camera.json t5",
             models / "t5-leer" / "tokenizer" / "tokenizer.json", "missing"));
  assert(result.by_model.count("cam-gut") == 0);

  // `Org/Name` that is not a local folder: a repo id, no alarm.
  assert(result.by_model.count("hf") == 0);
  assert(result.by_model.count("remote-only") == 0);

  // The JSON forms of /router/status.
  const auto summary = gufo::router::PathCheckSummaryJson(result);
  assert(summary.find("problems") != nullptr &&
         summary.find("problems")->as_double() == 7);
  const auto list = gufo::router::PathProblemsJson(llm);
  assert(list.is_array() && list.size() == 1 &&
         list.items()[0].member_str("source") == "--mmproj");

  // Everything present: nothing reported.
  WriteFile(models / "mmproj-missing.gguf", "x");
  std::size_t checked = 0;
  assert(gufo::router::CheckModelPaths(presets[1], root, &checked).empty());
  assert(checked >= 2);

  fs::remove_all(root, ec);
  std::cout << "router_model_paths_test ok\n";
  return 0;
}
