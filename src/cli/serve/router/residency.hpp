#ifndef GUFO_CLI_SERVE_ROUTER_RESIDENCY_HPP_
#define GUFO_CLI_SERVE_ROUTER_RESIDENCY_HPP_

// Glue between the router state and the memory module: samples worker and
// system memory, keeps learned peaks, turns registry residents into planner
// input, records decisions for GET /router/status.

#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/router/memory.hpp"
#include "src/cli/serve/router/preset.hpp"
#include "src/cli/serve/router/registry.hpp"
#include "src/core/json.hpp"

namespace gufo::router {

struct ResidencyOptions {
  bool enabled{false};
  MemoryPolicy policy;
  std::filesystem::path memory_file;  // learned peaks; empty = not persisted
  std::chrono::seconds idle_default{0};
};

/// Thread-safe; never calls back into the router, so it may be used with
/// the router mutex held or free.
class Residency {
public:
  using Clock = std::chrono::steady_clock;
  using WorkerPids = std::vector<std::pair<std::string, std::uint32_t>>;

  Residency(ResidencyOptions options, std::unique_ptr<MemoryProbe> probe,
            const std::vector<PresetModel>& presets);

  [[nodiscard]] bool enabled() const { return options_.enabled; }
  [[nodiscard]] const MemoryPolicy& policy() const { return options_.policy; }
  /// Reads the memory file and applies the preset estimates on top.
  bool Init(std::string* error);

  /// Fresh sample, then the admission plan for `id`.
  AdmissionPlan PlanFor(std::string_view id,
                        const std::vector<Registry::ResidentEntry>& residents,
                        const WorkerPids& pids);

  /// 2.2.33: why `id` (not loaded) could not load now even with every
  /// worker of this router gone (the plan would wait for memory held
  /// outside the router), or empty. Judged on the last sample, without a
  /// new one and without side effects: the router reports it to its pool
  /// partner (GET /v1/models "activity"), which then does not send a cold
  /// load here. Empty while a stopped worker still returns its memory,
  /// before the first sample and with the memory guard off.
  [[nodiscard]] std::string LoadBlockedOutside(
      std::string_view id,
      const std::vector<Registry::ResidentEntry>& residents) const;

  /// Call before stopping a worker: admissions wait until most of its
  /// measured memory shows up as free again (at most 30 s).
  void NoteStopping(std::string_view id);

  /// Samples system + worker memory and updates learned peaks (saved to the
  /// memory file at most every 30 s while growing). Call without the router
  /// mutex.
  void Sample(const WorkerPids& pids);
  /// Watchdog on the last sample.
  WatchdogAction Watchdog(
      const std::vector<Registry::ResidentEntry>& residents);

  void OnSpawn(std::string_view id);
  /// Worker gone: saves learned peaks, drops the cached usage. `complete`:
  /// it had finished loading and was stopped normally (idle unload,
  /// eviction), so its measured peak now replaces the estimate.
  void OnUnloaded(std::string_view id, bool complete);
  /// The watchdog killed this load: remember it so the waiting request fails
  /// instead of respawning, and raise the learned peak.
  void OnAborted(std::string_view id);
  /// True when `id` was aborted after `since`.
  [[nodiscard]] bool AbortedSince(std::string_view id,
                                  Clock::time_point since) const;

  void Event(std::string text);

  /// Records the admission plan of a cold load of `id` (2.2.4,
  /// LoadWaitBook): a busy wait names the models it waits for.
  void NoteLoadWait(std::string_view id, const AdmissionPlan& plan);
  /// The load of `id` stopped waiting (gave up for another reason).
  void ClearLoadWait(std::string_view id);
  /// A cold load that waits for `model` to become idle (recently), or
  /// empty. Relayed pool requests of `model` make way for it.
  [[nodiscard]] std::string LoadWaitingFor(std::string_view model) const;
  /// Since when a cold load has waited for `model` without a break, or
  /// nullopt (2.2.9, load fairness).
  [[nodiscard]] std::optional<Clock::time_point> LoadWaitingSince(
      std::string_view model) const;

  [[nodiscard]] json::Value Status(
      const std::vector<Registry::ResidentEntry>& residents,
      const std::set<std::string>& stopping,
      Clock::time_point registry_now) const;

private:
  [[nodiscard]] std::vector<ResidentView> ViewsLocked(
      const std::vector<Registry::ResidentEntry>& residents) const;
  void SampleLocked(const WorkerPids& pids);
  /// No worker runs: the system commit in use now is the baseline the
  /// workers' commit is bounded with (BoundWorkerCommit). While a stopped
  /// worker may still return memory the baseline only goes down.
  void NoteIdleCommitLocked();
  void SaveLocked(bool force);
  /// Drops settled releases; ids still being released, comma separated.
  std::string PendingReleaseLocked();

  struct Release {
    std::string id;
    std::int64_t gpu_free_before{0};
    std::int64_t host_free_before{0};
    std::int64_t gpu_expected{0};
    std::int64_t host_expected{0};
    Clock::time_point until{};
  };
  std::vector<Release> releases_;

  ResidencyOptions options_;
  std::unique_ptr<MemoryProbe> probe_;
  MemoryBook book_;
  std::vector<std::pair<std::string, PresetHints>> hints_;
  mutable std::mutex mutex_;
  SystemMemory system_;
  std::map<std::string, ProcessMemory, std::less<>> current_;
  std::map<std::string, Clock::time_point, std::less<>> spawned_;
  std::map<std::string, Clock::time_point, std::less<>> aborted_;
  std::deque<std::pair<std::string, std::string>> events_;  // time, text
  LoadWaitBook load_waits_;
  Clock::time_point last_save_{};
  bool learned_pending_{false};
  /// System commit in use without any worker; -1 = not sampled yet.
  std::int64_t idle_commit_used_{-1};
  /// The last sample saw no worker process.
  bool no_workers_{false};
  Clock::time_point last_worker_gone_{};
};

}  // namespace gufo::router

#endif  // GUFO_CLI_SERVE_ROUTER_RESIDENCY_HPP_
