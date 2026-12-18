#include "src/cli/serve/router/model_paths.hpp"

#include <array>
#include <cctype>
#include <chrono>
#include <exception>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <utility>
#include <string_view>
#include <system_error>

namespace gufo::router {
namespace {

// Options whose value the worker creates or may leave absent: job and
// output folders, prompt caches, the Flash-Next routing profile ("kept
// across restarts", written by the worker).
bool SkippedKey(std::string_view key) {
  return key == "root" || key == "cache-disk" || key == "expert-profile" ||
         key == "served-model-name";
}

// Keys of the Wan bundle files the workers resolve as paths (runners.cpp
// Part): a value without a separator (`"wan21": "Wan2.1-I2V-..."`) is a
// path there too.
bool BundlePathKey(std::string_view key) {
  static constexpr std::array<std::string_view, 12> kKeys = {
      "base", "wan21", "t5",   "vae",   "clip",     "dit",
      "lora", "vace",  "talk", "uni3c", "wav2vec2", "moge"};
  for (const std::string_view known : kKeys) {
    if (key == known)
      return true;
  }
  return key.starts_with("dit_") || key.starts_with("lora_") ||
         key.starts_with("vace_") || key.starts_with("talk_") ||
         key == "relight_lora";
}

bool HasModelExtension(std::string_view value) {
  static constexpr std::array<std::string_view, 15> kExtensions = {
      ".gguf", ".safetensors", ".bin",  ".pt",   ".pth",
      ".onnx", ".ckpt",        ".json", ".wav",  ".flac",
      ".mp3",  ".npz",         ".npy",  ".model", ".tiktoken"};
  const auto dot = value.find_last_of('.');
  if (dot == std::string_view::npos)
    return false;
  const auto slash = value.find_last_of("/\\");
  if (slash != std::string_view::npos && slash > dot)
    return false;
  std::string ext(value.substr(dot));
  for (char& c : ext)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  for (const std::string_view known : kExtensions) {
    if (ext == known)
      return true;
  }
  return false;
}

bool AbsoluteLike(std::string_view value) {
  if (std::filesystem::path(value).is_absolute())
    return true;
  if (value.size() >= 3 && std::isalpha(static_cast<unsigned char>(value[0])) &&
      value[1] == ':' && (value[2] == '\\' || value[2] == '/'))
    return true;
  return !value.empty() && (value[0] == '/' || value[0] == '\\');
}

bool LooksLikePath(std::string_view value) {
  if (value.empty() || value.find("://") != std::string_view::npos)
    return false;
  return AbsoluteLike(value) ||
         value.find_first_of("/\\") != std::string_view::npos ||
         HasModelExtension(value);
}

// `Org/Name` (one slash, no backslash, no extension, not ./ or ../): what
// a Hugging Face repo id looks like.
bool LooksLikeRepoId(std::string_view value) {
  if (AbsoluteLike(value) || value.starts_with('.') ||
      value.find('\\') != std::string_view::npos || HasModelExtension(value))
    return false;
  const auto slash = value.find('/');
  return slash != std::string_view::npos && slash > 0 &&
         slash + 1 < value.size() &&
         value.find('/', slash + 1) == std::string_view::npos;
}

std::string_view Trim(std::string_view text) {
  const auto begin = text.find_first_not_of(" \t");
  if (begin == std::string_view::npos)
    return {};
  const auto end = text.find_last_not_of(" \t");
  return text.substr(begin, end - begin + 1);
}

// The NAME of a `NAME=PATH` value, as preset.cpp NamedValuePrefix: letters,
// digits, '.', '_' and '-' before the first '='.
std::string_view StripName(std::string_view value) {
  const auto eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 >= value.size())
    return value;
  for (const char c : value.substr(0, eq)) {
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '_' &&
        c != '-')
      return value;
  }
  return value.substr(eq + 1);
}

// The paths of one option value: `a;b` lists, `NAME=PATH` entries and the
// `,steps=8` suffix of a LoRA entry (`lora = turbo=D:\x.safetensors,steps=8`).
std::vector<std::string> ValueParts(std::string_view value) {
  std::vector<std::string> parts;
  std::size_t begin = 0;
  while (begin <= value.size()) {
    const auto end = value.find(';', begin);
    std::string_view part = Trim(value.substr(
        begin, end == std::string_view::npos ? std::string_view::npos
                                             : end - begin));
    part = StripName(part);
    if (const auto comma = part.find(',');
        comma != std::string_view::npos &&
        part.find('=', comma) != std::string_view::npos)
      part = Trim(part.substr(0, comma));
    // A Wan I2V expert pair `high:PATH|low:PATH` (models/wan22/user_lora):
    // one path per expert.
    if (part.starts_with("high:") || part.starts_with("low:")) {
      std::size_t from = 0;
      while (from <= part.size()) {
        const auto bar = part.find('|', from);
        std::string_view expert = Trim(part.substr(
            from, bar == std::string_view::npos ? std::string_view::npos
                                                : bar - from));
        for (std::string_view tag : {"high:", "low:"}) {
          if (expert.starts_with(tag)) {
            expert = Trim(expert.substr(tag.size()));
            break;
          }
        }
        if (!expert.empty())
          parts.emplace_back(expert);
        if (bar == std::string_view::npos)
          break;
        from = bar + 1;
      }
      part = {};
    }
    if (!part.empty())
      parts.emplace_back(part);
    if (end == std::string_view::npos)
      break;
    begin = end + 1;
  }
  return parts;
}

enum class Found { kYes, kMissing, kUnreadable };

Found Stat(const std::filesystem::path& path, bool* directory) {
  std::error_code ec;
  const std::filesystem::file_status st = std::filesystem::status(path, ec);
  if (st.type() == std::filesystem::file_type::not_found)
    return Found::kMissing;
  if (ec || st.type() == std::filesystem::file_type::none)
    return Found::kUnreadable;
  if (directory != nullptr)
    *directory = st.type() == std::filesystem::file_type::directory;
  return Found::kYes;
}

class Checker {
public:
  Checker(const std::filesystem::path& cwd, std::size_t* paths_checked)
      : cwd_(cwd), paths_checked_(paths_checked) {}

  void PresetValue(const std::string& key, const std::string& value) {
    if (SkippedKey(key))
      return;
    for (const std::string& part : ValueParts(value)) {
      if (!LooksLikePath(part))
        continue;
      const std::filesystem::path raw(part);
      const std::filesystem::path full =
          (raw.is_absolute() || AbsoluteLike(part) ? raw : cwd_ / raw)
              .lexically_normal();
      bool directory = false;
      const Found found = Look(full, &directory);
      if (found == Found::kMissing && LooksLikeRepoId(part))
        continue;  // a Hugging Face repo id, resolved by the worker
      if (found != Found::kYes) {
        Report("--" + key, full, found);
        continue;
      }
      if (directory)
        Bundles(full);
    }
  }

  std::vector<PathProblem> Take() { return std::move(problems_); }

private:
  // Every path is looked up once per model (a folder named by the preset
  // and again by a bundle counts once); each source naming a missing one
  // is still reported.
  Found Look(const std::filesystem::path& path, bool* directory) {
    const std::string key = path.string();
    auto it = seen_.find(key);
    if (it == seen_.end()) {
      if (paths_checked_ != nullptr)
        ++*paths_checked_;
      bool is_directory = false;
      const Found found = Stat(path, &is_directory);
      it = seen_.emplace(key, std::make_pair(found, is_directory)).first;
    }
    if (directory != nullptr)
      *directory = it->second.second;
    return it->second.first;
  }

  void Report(std::string source, const std::filesystem::path& path,
              Found found) {
    problems_.push_back(
        {std::move(source), path.string(),
         found == Found::kMissing ? "missing" : "unreadable"});
  }

  // The Wan bundle files a worker loads from a model folder: fixed names,
  // one per kind (models/wan22/request.cpp Is*Directory, runners.cpp
  // ReadManifest). Only these are read: copies beside them
  // (gufo-i2v22.vom_198.json, gufo-talk.bak-1.json, gufo-vace22.alt.json)
  // and anything in subfolders are never loaded, so their paths are no
  // problem of this model (2.2.29: 8 false alarms on the .56).
  void Bundles(const std::filesystem::path& folder) {
    static constexpr std::array<std::string_view, 7> kWorkerBundles = {
        "gufo-camera.json", "gufo-vace.json",    "gufo-talk.json",
        "gufo-vace22.json", "gufo-animate.json", "gufo-i2v22.json",
        "gufo-funcam.json"};
    if (!bundle_dirs_.insert(folder.string()).second)
      return;
    for (const std::string_view name : kWorkerBundles) {
      const std::filesystem::path file = folder / std::string(name);
      std::error_code type_ec;
      if (!std::filesystem::is_regular_file(file, type_ec))
        continue;
      Bundle(file);
    }
  }

  void Bundle(const std::filesystem::path& file) {
    const std::string name = file.filename().string();
    std::ifstream input(file, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
    json::Value bundle;
    try {
      bundle = json::parse(text);
    } catch (const std::exception&) {
      problems_.push_back({name, file.string(), "invalid_json"});
      return;
    }
    if (!bundle.is_object())
      return;
    const std::filesystem::path folder = file.parent_path();
    for (const auto& [key, value] : bundle.members()) {
      if (key.starts_with('_') || !value.is_string())
        continue;
      const std::string& text_value = value.str();
      if (text_value.empty() || text_value.find("://") != std::string::npos ||
          text_value.find_first_of("\r\n") != std::string::npos)
        continue;  // URLs
      // A known path key, an absolute path (spaces allowed), or a relative
      // one without spaces; descriptions ("source": "Org/Name (Apache-2.0);
      // ...") are no paths.
      const bool spaced = text_value.find_first_of(" \t") != std::string::npos;
      if (!BundlePathKey(key) && !AbsoluteLike(text_value) &&
          (spaced || !LooksLikePath(text_value)))
        continue;
      const std::filesystem::path raw(text_value);
      const std::filesystem::path full =
          (raw.is_absolute() ? raw : folder / raw).lexically_normal();
      bool directory = false;
      const Found found = Look(full, &directory);
      if (found != Found::kYes) {
        Report(name + " " + key, full, found);
        continue;
      }
      // The text encoder folder: the Wan pipelines read its
      // tokenizer/tokenizer.json (pipeline21.cpp, talk21.cpp, ...; the
      // 6 Dec failure was `cannot stat <t5>\tokenizer\tokenizer.json`).
      if (directory && (key == "t5" || key == "base")) {
        const std::filesystem::path tokenizer =
            (full / "tokenizer" / "tokenizer.json").lexically_normal();
        const Found tokenizer_found = Look(tokenizer, nullptr);
        if (tokenizer_found != Found::kYes)
          Report(name + " " + key, tokenizer, tokenizer_found);
      }
    }
  }

  std::filesystem::path cwd_;
  std::size_t* paths_checked_;
  std::map<std::string, std::pair<Found, bool>> seen_;
  std::set<std::string> bundle_dirs_;
  std::vector<PathProblem> problems_;
};

}  // namespace

std::vector<PathProblem> CheckModelPaths(const PresetModel& model,
                                         const std::filesystem::path& cwd,
                                         std::size_t* paths_checked) {
  Checker checker(cwd, paths_checked);
  const std::vector<std::string>& argv = model.argv;
  for (std::size_t i = 0; i < argv.size(); ++i) {
    if (!argv[i].starts_with("--") || argv[i].size() <= 2)
      continue;
    if (i + 1 >= argv.size() || argv[i + 1].starts_with("--"))
      continue;  // a bare flag
    checker.PresetValue(argv[i].substr(2), argv[i + 1]);
    ++i;
  }
  return checker.Take();
}

PathCheckResult CheckPresetPaths(const std::vector<PresetModel>& models,
                                 const std::filesystem::path& cwd) {
  const auto start = std::chrono::steady_clock::now();
  PathCheckResult result;
  for (const PresetModel& model : models) {
    // A [remote/<id>] section alone runs elsewhere; a switchable twin keeps
    // its local argv.
    if (model.remote.has_value() && !model.switchable)
      continue;
    ++result.models_checked;
    std::vector<PathProblem> problems =
        CheckModelPaths(model, cwd, &result.paths_checked);
    if (!problems.empty()) {
      result.problems += problems.size();
      result.by_model[model.id] = std::move(problems);
    }
  }
  result.ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - start)
                  .count();
  result.done = true;
  return result;
}

json::Value PathProblemsJson(const std::vector<PathProblem>& problems) {
  json::Value out = json::Value::array();
  for (const PathProblem& problem : problems) {
    json::Value entry = json::Value::object();
    entry["source"] = problem.source;
    entry["path"] = problem.path;
    entry["reason"] = problem.reason;
    out.push_back(std::move(entry));
  }
  return out;
}

json::Value PathCheckSummaryJson(const PathCheckResult& result) {
  json::Value out = json::Value::object();
  out["done"] = result.done;
  out["models_checked"] = static_cast<long long>(result.models_checked);
  out["paths_checked"] = static_cast<long long>(result.paths_checked);
  out["problems"] = static_cast<long long>(result.problems);
  out["ms"] = static_cast<long long>(result.ms + 0.5);
  return out;
}

}  // namespace gufo::router
