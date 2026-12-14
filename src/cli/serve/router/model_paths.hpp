#ifndef GUFO_CLI_SERVE_ROUTER_MODEL_PATHS_HPP_
#define GUFO_CLI_SERVE_ROUTER_MODEL_PATHS_HPP_

// Startup check of the model paths a preset names (2.2.28): every local
// file or folder a model section refers to, in its options and in the
// Wan bundle files a worker loads from its model folder (gufo-talk.json,
// gufo-i2v22.json, ...: t5, vae, dit, lora, ...), is looked up once with a
// stat. Missing ones are reported (log line, GET /router/status, GET
// /router/placement); a model is never refused for it. See docs/internal/server.md "Model path check".

#include <cstddef>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "src/cli/serve/router/preset.hpp"
#include "src/core/json.hpp"

namespace gufo::router {

/// One path a model refers to that does not exist (or cannot be read).
struct PathProblem {
  /// Where the path comes from: `--mmproj` for a preset option,
  /// `gufo-talk.json t5` for a key of a bundle file in the model folder.
  std::string source;
  /// The path as the worker would open it (lexically normalised).
  std::string path;
  /// "missing" (does not exist), "unreadable" (stat failed otherwise) or
  /// "invalid_json" (a worker bundle file that does not parse).
  std::string reason;
};

struct PathCheckResult {
  bool done{false};
  std::size_t models_checked{0};
  std::size_t paths_checked{0};
  std::size_t problems{0};
  double ms{0.0};
  /// Model id -> its problems; models without problems are not listed.
  std::map<std::string, std::vector<PathProblem>> by_model;
};

/// The paths of one local model section: its argv options (`--key value`
/// pairs; `NAME=PATH` and `a;b` lists split, a `,steps=8` suffix dropped)
/// and the Wan bundle files a worker loads (fixed names such as
/// gufo-i2v22.json; copies like gufo-i2v22.vom_198.json are skipped) of every
/// folder among them. Relative
/// preset values are taken as the router passes them (LoadPreset already
/// joined `--models-dir` for path keys) and resolve against `cwd`, the
/// working directory the worker inherits; relative bundle values resolve
/// against the bundle's folder, as the Wan workers do (runners.cpp Part).
/// Output folders and caches the worker creates itself (`root`,
/// `cache-disk`, `expert-profile`) and URLs are not checked; a relative
/// `Org/Name` value without an extension that does not exist is taken for
/// a Hugging Face repo id, not a missing path. Adds the number of paths
/// looked up to `*paths_checked`.
std::vector<PathProblem> CheckModelPaths(const PresetModel& model,
                                         const std::filesystem::path& cwd,
                                         std::size_t* paths_checked);

/// CheckModelPaths over every preset section that starts a local worker
/// (`[remote/<id>]`-only sections are skipped; a switchable model's local
/// section is checked). Stat only, no hashing.
PathCheckResult CheckPresetPaths(const std::vector<PresetModel>& models,
                                 const std::filesystem::path& cwd);

/// `[{"source", "path", "reason"}, ...]`.
json::Value PathProblemsJson(const std::vector<PathProblem>& problems);

/// `{"done", "models_checked", "paths_checked", "problems", "ms"}`.
json::Value PathCheckSummaryJson(const PathCheckResult& result);

}  // namespace gufo::router

#endif  // GUFO_CLI_SERVE_ROUTER_MODEL_PATHS_HPP_
