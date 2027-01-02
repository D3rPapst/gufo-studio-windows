#include "src/cli/serve/router/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iterator>
#include <sstream>
#include <system_error>
#include <utility>

#include "src/core/json.hpp"

namespace gufo::router {
namespace {

namespace json = gufo::json;

constexpr std::int64_t kUnbounded = std::int64_t{1} << 60;
constexpr std::int64_t kLearnStep = 256LL * 1024 * 1024;
/// A peak with spilled shared memory is taken to fit a larger dedicated size
/// only with this much room left.
constexpr std::int64_t kLayoutSlack = 2LL * 1024 * 1024 * 1024;

int LayoutGb(std::int64_t dedicated_total) {
  return static_cast<int>((dedicated_total + 512LL * 1024 * 1024) >> 30);
}

/// The peak learned with a smaller dedicated size, applied to `layout_gb`: a
/// shared part that now fits into dedicated memory was host RAM only because
/// dedicated was short, so it leaves the host need.
MemoryNeed ForLayout(const MemoryNeed& learned, int layout_gb) {
  MemoryNeed need = learned;
  if (layout_gb > 0 && learned.shared > 0 &&
      learned.gpu + kLayoutSlack <= (std::int64_t{layout_gb} << 30)) {
    need.host = std::max<std::int64_t>(0, learned.host - learned.shared);
    need.shared = 0;
  }
  need.dedicated = 0;
  return need;
}

/// Free bytes still available to a new worker.
struct Room {
  std::int64_t dedicated{0};
  std::int64_t shared{0};
  std::int64_t host{0};
  std::int64_t commit{0};
};

/// Commit a measured worker holds: its private bytes (CPU side) plus, with
/// gpu_in_commit (Windows), its GPU "Total Committed" (WDDM commit of its
/// GPU allocations, not in the private bytes). Dedicated GPU memory as such
/// is not commit: dwm held 4.8 GB dedicated with 0.3 GB GPU committed.
/// Without a private-bytes reading its GPU and host use (rather too much).
std::int64_t HeldCommit(const ProcessMemory& current,
                        const MemoryPolicy& policy) {
  if (current.commit <= 0) {
    return current.Gpu() + current.host_working_set;
  }
  return current.commit + (policy.gpu_in_commit ? current.gpu_committed : 0);
}

/// Commit a load needs. Always its host need and what spills into shared
/// (host RAM); with gpu_in_commit at least its learned commit peak
/// (need.commit: private bytes + GPU committed, measured), which on this
/// UMA machine can be most of its GPU memory (inkling-2-mini) or almost
/// none of it (qwen-image-2.1, the 27B).
std::int64_t LoadCommit(const MemoryNeed& need, std::int64_t spill,
                        const MemoryPolicy& policy) {
  const std::int64_t host = need.host + spill;
  return policy.gpu_in_commit ? std::max(host, need.commit) : host;
}

/// Commit a resident may still take up to its need. A learned commit peak
/// is that need; without one (first load) a loading worker may take up to
/// its whole GPU + host need, as before 2.2.29.
std::int64_t ResidentCommit(const ResidentView& view,
                            const MemoryPolicy& policy) {
  if (policy.gpu_in_commit && view.need.commit > 0) {
    return std::max(view.need.commit, view.need.host);
  }
  return CommitNeed(view.need);
}

/// Live free memory, plus what evicted residents give back, minus what the
/// kept residents still owe (need not yet reached by their measured usage).
Room Project(const SystemMemory& system,
             const std::vector<const ResidentView*>& kept,
             const std::vector<const ResidentView*>& evicted,
             const MemoryPolicy& policy) {
  Room room;
  room.dedicated = system.gpu_valid ? system.DedicatedFree() : kUnbounded;
  room.shared = system.gpu_valid ? system.SharedFree() : kUnbounded;
  room.host = system.host_valid ? system.host_available : kUnbounded;
  room.commit = system.commit_valid ? system.commit_available : kUnbounded;
  for (const ResidentView* view : evicted) {
    if (!view->current.valid) {
      continue;
    }
    room.dedicated += view->current.gpu_dedicated;
    room.shared += view->current.gpu_shared;
    // Its private bytes (and, on Windows, its GPU committed bytes) come back.
    room.commit += HeldCommit(view->current, policy);
    // A worker's own shared buffers (pinned host memory) are part of its
    // working set: measured on the 27B, host free dropped by the working set
    // alone. Count them once.
    room.host += view->current.host_working_set;
  }
  for (const ResidentView* view : kept) {
    const bool measured = view->current.valid;
    const std::int64_t need_dedicated = view->need.gpu - view->need.shared;
    const std::int64_t owed_dedicated = std::max<std::int64_t>(
        0, need_dedicated - (measured ? view->current.gpu_dedicated : 0));
    const std::int64_t owed_shared = std::max<std::int64_t>(
        0, view->need.shared - (measured ? view->current.gpu_shared : 0));
    const std::int64_t owed_host = std::max<std::int64_t>(
        0, view->need.host - (measured ? view->current.host_working_set : 0));
    const std::int64_t from_dedicated =
        std::min(owed_dedicated, std::max<std::int64_t>(0, room.dedicated));
    const std::int64_t spill = owed_dedicated - from_dedicated;
    room.dedicated -= from_dedicated;
    room.shared -= spill + owed_shared;
    room.host -= spill + owed_host;
    // Commit still owed: the need minus what it already holds.
    const std::int64_t held =
        measured ? HeldCommit(view->current, policy) : 0;
    room.commit -=
        std::max<std::int64_t>(0, ResidentCommit(*view, policy) - held);
  }
  return room;
}

bool Fits(const Room& room, const MemoryNeed& need, const MemoryPolicy& policy,
          bool check_commit = true) {
  // The GPU reserve guards dedicated + shared together: a full dedicated
  // segment is no failure (the driver places the rest in shared), but every
  // byte that spills into shared comes out of host RAM.
  const std::int64_t dedicated_part = std::max<std::int64_t>(0, room.dedicated);
  if (dedicated_part + room.shared - policy.reserve_gpu < need.gpu) {
    return false;
  }
  // Only what the model wants in dedicated but does not find there spills;
  // its own shared buffers are already in need.host. For a complete measured
  // peak that is the measured dedicated part: scaling it by the safety factor
  // as well would charge the same headroom twice on this UMA machine (once as
  // need.host x factor, once as spill), which kept the 27B (28.9 GB measured
  // dedicated, 30.0 GB free) waiting forever at 14.6 GB free host RAM although
  // a real load leaves 6.5 GB free.
  const std::int64_t wants_dedicated =
      need.dedicated > 0 ? need.dedicated : need.gpu - need.shared;
  const std::int64_t spill =
      std::max<std::int64_t>(0, wants_dedicated - dedicated_part);
  if (room.host - policy.reserve_host - spill < need.host) {
    return false;
  }
  // A load that fits RAM but not the commit limit fails with bad_alloc, or
  // the watchdog stops it at abort_commit (memory_abort). On Windows (WDDM)
  // GPU allocations a worker commits are charged to the system commit: its
  // GPU "Total Committed" (2.2.29: inkling-2-mini with 8 sessions x 32768
  // took ~44 GB; checking only its 2.3 GB host need, the router said "fits"
  // at 43.3 GB free commit and the load was aborted midway). How much of a
  // model's GPU memory is committed differs per model (qwen-image-2.1 with
  // a 48.6 GB gpu need and the 27B load at ~43 GB free commit), so the
  // learned commit peak is checked, never the GPU need as such: counting
  // that kept qwen-image-2.1 waiting for 10 minutes at 49 GB free (03.11.)
  // and would refuse the 27B on an empty host A.
  return !check_commit || room.commit - policy.reserve_commit >=
                              LoadCommit(need, spill, policy);
}

/// True when even an empty machine could not give `need` (estimate larger
/// than the hardware): waiting would never end, so such a model may start
/// alone and the watchdog guards it.
bool NeverFits(const SystemMemory& system, const MemoryNeed& need,
               const MemoryPolicy& policy) {
  if (system.gpu_valid && system.gpu_dedicated_total + system.gpu_shared_total -
                                  policy.reserve_gpu <
                              need.gpu) {
    return true;
  }
  if (system.commit_valid) {
    const std::int64_t spill = std::max<std::int64_t>(
        0, need.gpu - need.shared -
               (system.gpu_valid ? system.gpu_dedicated_total : 0));
    if (system.commit_limit - policy.reserve_commit <
        LoadCommit(need, spill, policy)) {
      return true;
    }
  }
  return system.host_valid &&
         system.host_total - policy.reserve_host < need.host;
}

/// True when `need` would start alone because of its commit (the learned
/// peak exceeds the commit limit less the reserve) while the free commit
/// does not even cover the measured peak above the watchdog threshold. Such
/// a load is stopped by the watchdog as soon as it has grown (22.12.2026,
/// host A: the 27B was spawned alone 22 times at 34-36 GB free commit and
/// stopped 21 times, 5 of them within 105 s). A model that starts alone for
/// its GPU estimate only (the Wan A14B workers, which adapt to the free
/// commit themselves) is not held back.
bool AloneCommitShort(const SystemMemory& system, const Room& room,
                      const MemoryNeed& need, const MemoryPolicy& policy) {
  if (!system.commit_valid || !policy.gpu_in_commit ||
      need.commit_measured <= 0) {
    return false;
  }
  if (system.commit_limit - policy.reserve_commit >= need.commit) {
    return false;
  }
  return room.commit - policy.abort_commit < need.commit_measured;
}

std::string Gb(std::int64_t bytes) {
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out.precision(1);
  out << ToGb(bytes);
  return out.str();
}

std::string RoomText(const Room& room) {
  const auto part = [](std::int64_t value) {
    return value >= kUnbounded / 2 ? std::string("n/a") : Gb(value);
  };
  return "free gpu " + part(room.dedicated) + "+" + part(room.shared) +
         " GB, host " + part(room.host) + " GB" +
         (room.commit >= kUnbounded / 2
              ? std::string()
              : ", commit " + part(room.commit) + " GB");
}

/// "need 49.4 GB gpu + 2.3 GB host" and, when the commit check counts GPU
/// bytes, the commit that is checked.
std::string NeedText(const MemoryNeed& need, const SystemMemory& system,
                     const MemoryPolicy& policy) {
  return "need " + Gb(need.gpu) + " GB gpu + " + Gb(need.host) + " GB host" +
         (system.commit_valid && policy.gpu_in_commit && need.commit > 0
              ? " (commit " + Gb(need.commit) + " GB)"
              : std::string());
}

/// What `need` lacks in `room`, by the checks of Fits: "short: host 0.7 GB"
/// (gpu, host and commit, each only when it is short, comma separated).
/// Empty when everything fits. 23.12.: a 27B load waited beside an idle
/// model with "free gpu 46.8+7.7 GB, host 7.2 GB, commit 39.3 GB" and gave
/// up with 507; the message did not say that only the host RAM was short
/// (5.2 GB needed above the 2 GB reserve), so it read like a refusal to
/// evict the idle model.
std::string ShortText(const Room& room, const MemoryNeed& need,
                      const MemoryPolicy& policy) {
  const std::int64_t dedicated_part = std::max<std::int64_t>(0, room.dedicated);
  const std::int64_t wants_dedicated =
      need.dedicated > 0 ? need.dedicated : need.gpu - need.shared;
  const std::int64_t spill =
      std::max<std::int64_t>(0, wants_dedicated - dedicated_part);
  const std::int64_t gpu =
      need.gpu - (dedicated_part + room.shared - policy.reserve_gpu);
  const std::int64_t host =
      need.host - (room.host - policy.reserve_host - spill);
  const std::int64_t commit = LoadCommit(need, spill, policy) -
                              (room.commit - policy.reserve_commit);
  std::string text;
  const auto add = [&text](const char* what, std::int64_t missing) {
    if (missing > 0) {
      text += std::string(text.empty() ? "short: " : ", ") + what + " " +
              Gb(missing) + " GB";
    }
  };
  add("gpu", gpu);
  add("host", host);
  add("commit", commit);
  return text;
}

/// "; short: host 0.7 GB" for the end of a wait reason, or nothing.
std::string ShortSuffix(const Room& room, const MemoryNeed& need,
                        const MemoryPolicy& policy) {
  const std::string text = ShortText(room, need, policy);
  return text.empty() ? std::string() : "; " + text;
}

std::string NowText() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
#ifdef _WIN32
  localtime_s(&local, &now);
#else
  localtime_r(&now, &local);
#endif
  char text[32];
  std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%S", &local);
  return text;
}

/// "a (busy), b (loading)" for the residents a load waits for.
std::string BlockerList(const std::vector<const ResidentView*>& views) {
  std::string text;
  for (const ResidentView* view : views) {
    text += (text.empty() ? "" : ", ") + view->id +
            (view->loading ? " (loading)" : " (busy)");
  }
  return text;
}

std::vector<std::string> BlockerIds(
    const std::vector<const ResidentView*>& views) {
  std::vector<std::string> ids;
  ids.reserve(views.size());
  for (const ResidentView* view : views) {
    ids.push_back(view->id);
  }
  return ids;
}

/// Turns `plan` into the eviction of the idle residents in `evict` that
/// have no memory sample (Project credits them nothing). False when every
/// one of them was measured.
bool EvictUnmeasured(const std::vector<const ResidentView*>& evict,
                     const Room& room, AdmissionPlan* plan) {
  std::vector<std::string> ids;
  for (const ResidentView* view : evict) {
    if (!view->current.valid) {
      ids.push_back(view->id);
    }
  }
  if (ids.empty()) {
    return false;
  }
  plan->action = AdmissionPlan::Action::kEvict;
  std::string names;
  for (const auto& id : ids) {
    names += (names.empty() ? "" : ", ") + id;
  }
  plan->evict = std::move(ids);
  plan->reason = "evicting idle " + names +
                 " (no memory sample, what it frees is unknown); " +
                 RoomText(room);
  return true;
}

/// Turns `plan` into the eviction of the idle residents in `evict` when only
/// the commit check fails. A worker's private bytes miss most of what it
/// holds in commit: GPU memory on this UMA machine is charged to the system
/// commit but not to the process. 20.11.: Fun-VACE with resident experts
/// showed a few GB of private bytes, the 27B load then saw 4.5 GB of commit
/// after crediting its eviction (48 GB once it was gone) and gave up with
/// 507 while the idle worker kept running. Evicted, the next plan sees the
/// real numbers. False when nothing idle is left or more than commit is
/// missing.
bool EvictForCommit(const std::vector<const ResidentView*>& evict,
                    const Room& room, const MemoryNeed& need,
                    const MemoryPolicy& policy, AdmissionPlan* plan) {
  if (evict.empty() || !Fits(room, need, policy, /*check_commit=*/false)) {
    return false;
  }
  plan->action = AdmissionPlan::Action::kEvict;
  std::string names;
  for (const ResidentView* view : evict) {
    plan->evict.push_back(view->id);
    names += (names.empty() ? "" : ", ") + view->id;
  }
  plan->reason = "evicting idle " + names +
                 " (commit short; its GPU memory is charged to commit, not "
                 "to its private bytes); need " +
                 Gb(need.gpu) + " GB gpu + " + Gb(need.host) + " GB host; " +
                 RoomText(room);
  return true;
}

}  // namespace

MemoryWaitVerdict MemoryWaitClock::Next(const AdmissionPlan& plan,
                                        Clock::time_point now,
                                        const MemoryWaitLimits& limits) {
  using Wait = AdmissionPlan::Wait;
  const Wait wait = plan.action == AdmissionPlan::Action::kWait
                        ? plan.wait
                        : Wait::kNone;
  if (wait == Wait::kRelease) {
    return MemoryWaitVerdict::kContinue;
  }
  if (wait != Wait::kBusy) {
    busy_since_.reset();
  }
  if (wait != Wait::kOutside) {
    outside_since_.reset();
  }
  const auto expired = [now](std::optional<Clock::time_point>& since,
                             std::chrono::seconds limit) {
    if (!since) {
      since = now;
    }
    return limit > std::chrono::seconds(0) && now - *since >= limit;
  };
  if (wait == Wait::kBusy && expired(busy_since_, limits.busy)) {
    return MemoryWaitVerdict::kGiveUpBusy;
  }
  if (wait == Wait::kOutside && expired(outside_since_, limits.outside)) {
    return MemoryWaitVerdict::kGiveUpOutside;
  }
  return MemoryWaitVerdict::kContinue;
}

void LoadWaitBook::Note(std::string_view id, const AdmissionPlan& plan,
                        Clock::time_point now) {
  if (plan.action == AdmissionPlan::Action::kSpawn) {
    Clear(id);
    return;
  }
  if (plan.action != AdmissionPlan::Action::kWait ||
      plan.wait != AdmissionPlan::Wait::kBusy || plan.blocker_ids.empty()) {
    // Evicting or waiting for released memory: still loading (2.2.9).
    if (const auto it = waits_.find(id); it != waits_.end()) {
      it->second.noted = now;
    }
    return;
  }
  auto it = waits_.find(id);
  if (it == waits_.end()) {
    it = waits_.emplace(std::string(id), Entry{}).first;
    it->second.since = now;
  } else if (now >= it->second.until) {
    it->second.since = now;  // lingered out: a new wait
  }
  it->second.blockers = plan.blocker_ids;
  it->second.until = now + kLinger;
  it->second.noted = now;
}

void LoadWaitBook::Clear(std::string_view id) {
  const auto it = waits_.find(id);
  if (it != waits_.end()) {
    waits_.erase(it);
  }
}

std::string LoadWaitBook::WaitingFor(std::string_view model,
                                     Clock::time_point now) const {
  for (const auto& [id, entry] : waits_) {
    if (now >= entry.until || id == model) {
      continue;
    }
    if (std::find(entry.blockers.begin(), entry.blockers.end(), model) !=
        entry.blockers.end()) {
      return id;
    }
  }
  return {};
}

std::optional<LoadWaitBook::Clock::time_point> LoadWaitBook::WaitingSince(
    std::string_view model, Clock::time_point now) const {
  std::optional<Clock::time_point> earliest;
  for (const auto& [id, entry] : waits_) {
    if (now >= entry.until || now - entry.noted >= kActive || id == model) {
      continue;
    }
    if (std::find(entry.blockers.begin(), entry.blockers.end(), model) !=
            entry.blockers.end() &&
        (!earliest || entry.since < *earliest)) {
      earliest = entry.since;
    }
  }
  return earliest;
}

std::int64_t SystemMemory::DedicatedFree() const {
  return std::max<std::int64_t>(0, gpu_dedicated_total - gpu_dedicated_used);
}

std::int64_t SystemMemory::SharedFree() const {
  return std::max<std::int64_t>(0, gpu_shared_total - gpu_shared_used);
}

std::int64_t CommitNeed(const MemoryNeed& need) {
  return need.gpu + need.host - std::min(need.shared, need.host);
}

void BoundWorkerCommit(std::map<std::uint32_t, ProcessMemory>* usage,
                       std::int64_t budget) {
  if (usage == nullptr || budget < 0) {
    return;
  }
  std::int64_t total = 0;
  std::vector<ProcessMemory*> committed;
  for (auto& [pid, memory] : *usage) {
    if (!memory.valid || memory.commit <= 0) {
      continue;
    }
    total += memory.commit + memory.gpu_committed;
    if (memory.gpu_committed > 0) {
      committed.push_back(&memory);
    }
  }
  std::int64_t excess = total - budget;
  if (excess <= 0) {
    return;
  }
  std::stable_sort(committed.begin(), committed.end(),
                   [](const ProcessMemory* a, const ProcessMemory* b) {
                     return a->gpu_committed > b->gpu_committed;
                   });
  for (ProcessMemory* memory : committed) {
    if (excess <= 0) {
      break;
    }
    const std::int64_t cut = std::min(memory->gpu_committed, excess);
    memory->gpu_committed -= cut;
    excess -= cut;
  }
}

double ToGb(std::int64_t bytes) {
  return static_cast<double>(bytes) / static_cast<double>(kGiB);
}

std::int64_t FromGb(double gb) {
  return static_cast<std::int64_t>(
      std::llround(gb * static_cast<double>(kGiB)));
}

AdmissionPlan PlanAdmission(const SystemMemory& system,
                            const std::vector<ResidentView>& residents,
                            std::string_view id, const MemoryNeed& need,
                            bool exclusive, const MemoryPolicy& policy) {
  AdmissionPlan plan;
  std::vector<const ResidentView*> others;
  for (const auto& view : residents) {
    if (view.id != id) {
      others.push_back(&view);
    }
  }
  const auto evictable = [](const ResidentView* view) {
    return !view->loading && !view->busy;
  };
  std::vector<const ResidentView*> blockers;
  std::vector<const ResidentView*> evict;
  if (exclusive) {
    for (const ResidentView* view : others) {
      (evictable(view) ? evict : blockers).push_back(view);
    }
    if (!blockers.empty()) {
      plan.action = AdmissionPlan::Action::kWait;
      plan.wait = AdmissionPlan::Wait::kBusy;
      plan.blocked_by = BlockerList(blockers);
      plan.blocker_ids = BlockerIds(blockers);
      plan.reason = "exclusive, waiting for " + plan.blocked_by;
      return plan;
    }
    // Free memory once every other worker is gone.
    const Room room = Project(system, {}, evict, policy);
    const bool fits = Fits(room, need, policy);
    if (!fits && !NeverFits(system, need, policy)) {
      if (EvictUnmeasured(evict, room, &plan) ||
          EvictForCommit(evict, room, need, policy, &plan)) {
        return plan;
      }
      plan.action = AdmissionPlan::Action::kWait;
      plan.wait = AdmissionPlan::Wait::kOutside;
      plan.reason =
          "exclusive, not enough free memory yet (held outside "
          "the router or still being released); " +
          RoomText(room) + ShortSuffix(room, need, policy);
      return plan;
    }
    if (!evict.empty()) {
      plan.action = AdmissionPlan::Action::kEvict;
      for (const ResidentView* view : evict) {
        plan.evict.push_back(view->id);
      }
      plan.reason = "exclusive; after eviction " + RoomText(room);
      return plan;
    }
    if (!fits && AloneCommitShort(system, room, need, policy)) {
      plan.action = AdmissionPlan::Action::kWait;
      plan.wait = AdmissionPlan::Wait::kOutside;
      plan.reason =
          "exclusive, measured commit peak does not fit the free commit "
          "(the watchdog would stop it); " +
          NeedText(need, system, policy) + "; " + RoomText(room);
      return plan;
    }
    plan.action = AdmissionPlan::Action::kSpawn;
    plan.alone = !fits;
    plan.reason = std::string(fits ? "exclusive, fits; "
                                   : "exclusive, alone (estimate exceeds the "
                                     "machine); ") +
                  RoomText(room);
    return plan;
  }

  std::vector<const ResidentView*> kept;
  for (const ResidentView* view : others) {
    if (view->exclusive) {
      if (!evictable(view)) {
        plan.action = AdmissionPlan::Action::kWait;
        plan.wait = AdmissionPlan::Wait::kBusy;
        plan.blocked_by = BlockerList({view});
        plan.blocker_ids = {view->id};
        plan.reason = "waiting for exclusive " + plan.blocked_by;
        return plan;
      }
      evict.push_back(view);
    } else {
      kept.push_back(view);
    }
  }
  Room room = Project(system, kept, evict, policy);
  std::vector<const ResidentView*> candidates;
  for (const ResidentView* view : kept) {
    if (evictable(view)) {
      candidates.push_back(view);
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const ResidentView* a, const ResidentView* b) {
                     return a->last_active < b->last_active;
                   });
  std::size_t next = 0;
  while (!Fits(room, need, policy) && next < candidates.size()) {
    const ResidentView* victim = candidates[next++];
    evict.push_back(victim);
    kept.erase(std::find(kept.begin(), kept.end(), victim));
    room = Project(system, kept, evict, policy);
  }
  const bool fits = Fits(room, need, policy);
  if (!fits && !kept.empty()) {
    // Only busy or loading residents are left: evicting the idle ones would
    // not make room yet, so keep them and wait for the busy ones.
    plan.action = AdmissionPlan::Action::kWait;
    plan.wait = AdmissionPlan::Wait::kBusy;
    plan.blocked_by = BlockerList(kept);
    plan.blocker_ids = BlockerIds(kept);
    plan.reason = "waiting for " + plan.blocked_by + "; need " +
                  Gb(need.gpu) + " GB gpu, " + RoomText(room);
    return plan;
  }
  if (!fits && !NeverFits(system, need, policy)) {
    // An idle resident without a sample was credited nothing: its memory
    // may be what is missing, so it goes first and the next plan sees the
    // real numbers.
    if (EvictUnmeasured(evict, room, &plan) ||
        EvictForCommit(evict, room, need, policy, &plan)) {
      return plan;
    }
    // Even with every worker of ours gone it would not fit: the memory is
    // held by other processes or a stopped worker has not returned it yet.
    // Evict nothing (that would only cost the residents) and wait; the
    // router bounds this wait (MemoryWaitLimits::outside).
    plan.action = AdmissionPlan::Action::kWait;
    plan.wait = AdmissionPlan::Wait::kOutside;
    plan.reason =
        "not enough free memory yet (held outside the router or "
        "still being released); " +
        NeedText(need, system, policy) + "; " + RoomText(room) +
        ShortSuffix(room, need, policy);
    return plan;
  }
  if (!evict.empty()) {
    plan.action = AdmissionPlan::Action::kEvict;
    for (const ResidentView* view : evict) {
      plan.evict.push_back(view->id);
    }
    plan.reason = NeedText(need, system, policy) + "; after eviction " +
                  RoomText(room);
    return plan;
  }
  if (!fits && AloneCommitShort(system, room, need, policy)) {
    // Nothing of ours is left to evict, and its measured commit peak is not
    // free: no start alone, the router answers 507 after the outside wait
    // (a pool request then goes to the partner).
    plan.action = AdmissionPlan::Action::kWait;
    plan.wait = AdmissionPlan::Wait::kOutside;
    plan.reason =
        "measured commit peak does not fit the free commit (the watchdog "
        "would stop it); " +
        NeedText(need, system, policy) + "; " + RoomText(room);
    return plan;
  }
  plan.action = AdmissionPlan::Action::kSpawn;
  plan.alone = !fits;
  plan.reason = std::string(fits ? "fits"
                                 : "alone (estimate exceeds the "
                                   "machine)") +
                "; " + NeedText(need, system, policy) + "; " + RoomText(room);
  return plan;
}

WatchdogAction PlanWatchdog(const SystemMemory& system,
                            const std::vector<ResidentView>& residents,
                            const std::vector<std::string>& loading_order,
                            const MemoryPolicy& policy) {
  WatchdogAction action;
  const bool host_low =
      system.host_valid && system.host_available < policy.abort_host;
  const bool gpu_low =
      system.gpu_valid &&
      system.DedicatedFree() + system.SharedFree() < policy.abort_gpu;
  const bool commit_low =
      system.commit_valid && system.commit_available < policy.abort_commit;
  if (!host_low && !gpu_low && !commit_low) {
    // First step, before anything is critical: the commit runs low while a
    // worker loads or is busy. An idle resident is of no use to that work;
    // stopping the one that holds the most commit now may spare the working
    // one at abort_commit.
    if (system.commit_valid &&
        system.commit_available < policy.relieve_commit) {
      const auto held = [&policy](const ResidentView& view) {
        return view.current.valid ? HeldCommit(view.current, policy)
                                  : ResidentCommit(view, policy);
      };
      bool working = false;
      const ResidentView* idle = nullptr;
      for (const auto& view : residents) {
        if (view.loading || view.busy) {
          working = true;
        } else if (idle == nullptr || held(view) > held(*idle)) {
          idle = &view;
        }
      }
      if (working && idle != nullptr) {
        action.evict = idle->id;
        action.reason = "commit memory low: commit free " +
                        Gb(system.commit_available) + " of " +
                        Gb(system.commit_limit) + " GB, idle " + idle->id +
                        " makes room for the working model";
      }
    }
    return action;
  }
  action.reason = std::string(host_low   ? "host"
                              : gpu_low  ? "gpu"
                                         : "commit") +
                  " memory critical: host free " + Gb(system.host_available) +
                  " GB, gpu free " + Gb(system.DedicatedFree()) + "+" +
                  Gb(system.SharedFree()) + " GB" +
                  (system.commit_valid
                       ? ", commit free " + Gb(system.commit_available) +
                             " of " + Gb(system.commit_limit) + " GB"
                       : std::string());
  if (!loading_order.empty()) {
    action.abort_load = loading_order.back();
    return action;
  }
  const ResidentView* oldest = nullptr;
  for (const auto& view : residents) {
    if (view.loading || view.busy) {
      continue;
    }
    if (oldest == nullptr || view.last_active < oldest->last_active) {
      oldest = &view;
    }
  }
  if (oldest != nullptr) {
    action.evict = oldest->id;
    return action;
  }
  if (commit_low) {
    const ResidentView* biggest = nullptr;
    const auto held = [](const ResidentView& view) {
      return view.current.valid
                 ? std::max(view.current.Gpu(), view.current.commit)
                 : view.need.gpu + view.need.host;
    };
    for (const auto& view : residents) {
      if (view.busy && (biggest == nullptr || held(view) > held(*biggest)))
        biggest = &view;
    }
    if (biggest != nullptr)
      action.abort_busy = biggest->id;
  }
  return action;
}

MemoryBook::MemoryBook(std::filesystem::path file) : file_(std::move(file)) {}

bool MemoryBook::Load(std::string* error) {
  const std::lock_guard<std::mutex> lock(mutex_);
  std::error_code exists_error;
  if (file_.empty() || !std::filesystem::exists(file_, exists_error)) {
    return true;
  }
  std::ifstream in(file_, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  json::Value root;
  try {
    root = json::parse(text);
  } catch (const std::exception& e) {
    *error = "memory file '" + file_.string() + "': " + e.what();
    return false;
  }
  const json::Value* models = root.find("models");
  if (models == nullptr || !models->is_object()) {
    return true;
  }
  for (const auto& [id, entry] : models->members()) {
    Record& record = records_[id];
    if (const auto* gpu = entry.find("estimate_gpu_gb");
        gpu != nullptr && gpu->is_number() && !record.has_estimate) {
      record.has_estimate = true;
      record.estimate.gpu = FromGb(gpu->as_double());
      record.estimate.host = FromGb(entry.member_double("estimate_host_gb"));
    }
    if (const auto* flag = entry.find("exclusive");
        flag != nullptr && flag->is_bool()) {
      record.exclusive = flag->as_bool();
    }
    if (const auto* gpu = entry.find("learned_gpu_gb");
        gpu != nullptr && gpu->is_number()) {
      record.has_learned = true;
      record.learned.gpu = FromGb(gpu->as_double());
      record.learned.host = FromGb(entry.member_double("learned_host_gb"));
      record.learned.shared = FromGb(entry.member_double("learned_shared_gb"));
      record.learned.commit = FromGb(entry.member_double("learned_commit_gb"));
      record.learned_at = entry.member_str("learned_at");
      if (const auto* complete = entry.find("learned_complete");
          complete != nullptr && complete->is_bool()) {
        record.learned_complete = complete->as_bool();
      }
      if (const auto* layout = entry.find("learned_layout_gb");
          layout != nullptr && layout->is_number()) {
        record.learned_layout_gb = static_cast<int>(layout->as_double());
      }
    }
    if (const auto* layouts = entry.find("learned_layouts");
        layouts != nullptr && layouts->is_object()) {
      for (const auto& [key, value] : layouts->members()) {
        Learned learned;
        learned.need.gpu = FromGb(value.member_double("gpu_gb"));
        learned.need.host = FromGb(value.member_double("host_gb"));
        learned.need.shared = FromGb(value.member_double("shared_gb"));
        learned.need.commit = FromGb(value.member_double("commit_gb"));
        learned.at = value.member_str("at");
        if (const auto* complete = value.find("complete");
            complete != nullptr && complete->is_bool()) {
          learned.complete = complete->as_bool();
        }
        record.other_layouts[std::atoi(key.c_str())] = std::move(learned);
      }
    }
  }
  return true;
}

bool MemoryBook::Save(std::string* error) {
  json::Value root = json::Value::object();
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (file_.empty() || !dirty_) {
      return true;
    }
    root["version"] = 1;
    json::Value models = json::Value::object();
    const auto round = [](std::int64_t bytes) {
      return std::round(ToGb(bytes) * 100.0) / 100.0;
    };
    for (const auto& [id, record] : records_) {
      json::Value entry = json::Value::object();
      if (record.has_estimate) {
        entry["estimate_gpu_gb"] = round(record.estimate.gpu);
        entry["estimate_host_gb"] = round(record.estimate.host);
      }
      if (record.exclusive) {
        entry["exclusive"] = true;
      }
      if (record.has_learned) {
        entry["learned_gpu_gb"] = round(record.learned.gpu);
        entry["learned_host_gb"] = round(record.learned.host);
        entry["learned_shared_gb"] = round(record.learned.shared);
        if (record.learned.commit > 0) {
          entry["learned_commit_gb"] = round(record.learned.commit);
        }
        entry["learned_at"] = record.learned_at;
        entry["learned_complete"] = record.learned_complete;
        if (record.learned_layout_gb > 0) {
          entry["learned_layout_gb"] = record.learned_layout_gb;
        }
      }
      if (!record.other_layouts.empty()) {
        json::Value layouts = json::Value::object();
        for (const auto& [layout, learned] : record.other_layouts) {
          json::Value item = json::Value::object();
          item["gpu_gb"] = round(learned.need.gpu);
          item["host_gb"] = round(learned.need.host);
          item["shared_gb"] = round(learned.need.shared);
          if (learned.need.commit > 0) {
            item["commit_gb"] = round(learned.need.commit);
          }
          item["at"] = learned.at;
          item["complete"] = learned.complete;
          layouts[std::to_string(layout)] = std::move(item);
        }
        entry["learned_layouts"] = std::move(layouts);
      }
      models[id] = std::move(entry);
    }
    root["models"] = std::move(models);
    dirty_ = false;
  }
  std::filesystem::path temp = file_;
  temp += ".tmp";
  {
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    out << root.dump() << "\n";
    if (!out) {
      *error = "cannot write '" + temp.string() + "'";
      return false;
    }
  }
  std::error_code rename_error;
  std::filesystem::rename(temp, file_, rename_error);
  if (rename_error) {
    *error =
        "cannot replace '" + file_.string() + "': " + rename_error.message();
    return false;
  }
  return true;
}

void MemoryBook::SetEstimate(std::string_view id, const MemoryNeed& estimate) {
  const std::lock_guard<std::mutex> lock(mutex_);
  Record& record = records_[std::string(id)];
  record.has_estimate = true;
  record.estimate = estimate;
}

std::optional<MemoryNeed> BuiltInFloor(std::string_view id) {
  if (id == "wan2.2-fun-vace-a14b") {
    return MemoryNeed{.gpu = FromGb(46.0), .host = FromGb(2.0)};
  }
  if (id == "wan2.2-i2v-a14b") {
    return MemoryNeed{.gpu = FromGb(44.0), .host = FromGb(2.0)};
  }
  return std::nullopt;
}

void MemoryBook::SetFloor(std::string_view id, const MemoryNeed& floor) {
  const std::lock_guard<std::mutex> lock(mutex_);
  Record& record = records_[std::string(id)];
  record.has_floor = true;
  record.floor = floor;
}

void MemoryBook::SetExclusive(std::string_view id, bool exclusive) {
  const std::lock_guard<std::mutex> lock(mutex_);
  records_[std::string(id)].exclusive = exclusive;
}

bool MemoryBook::Observe(std::string_view id, const ProcessMemory& usage) {
  if (!usage.valid) {
    return false;
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  Record& record = records_[std::string(id)];
  const std::int64_t host =
      std::max(usage.host_working_set, usage.host_peak_working_set);
  const std::int64_t gpu = usage.Gpu();
  // Windows commit it holds: private bytes + GPU committed (2.2.29).
  const std::int64_t commit =
      usage.commit > 0 ? usage.commit + usage.gpu_committed : 0;
  if (!record.has_learned) {
    record.has_learned = true;
    record.learned = {gpu, host, usage.gpu_shared};
    record.learned.commit = commit;
    record.learned_at = NowText();
    record.learned_layout_gb = layout_gb_;
    dirty_ = true;
    return true;
  }
  bool grew = false;
  if (gpu > record.learned.gpu) {
    grew = grew || gpu - record.learned.gpu > kLearnStep;
    record.learned.gpu = gpu;
  }
  record.learned.shared = std::max(record.learned.shared, usage.gpu_shared);
  if (commit > record.learned.commit) {
    grew = grew || commit - record.learned.commit > kLearnStep;
    record.learned.commit = commit;
  }
  if (host > record.learned.host) {
    grew = grew || host - record.learned.host > kLearnStep;
    record.learned.host = host;
  }
  if (grew) {
    record.learned_at = NowText();
    dirty_ = true;
  }
  return grew;
}

void MemoryBook::RaiseLearned(std::string_view id, const MemoryNeed& need) {
  const std::lock_guard<std::mutex> lock(mutex_);
  Record& record = records_[std::string(id)];
  if (!record.has_learned) {
    record.learned_layout_gb = layout_gb_;
  }
  record.has_learned = true;
  record.learned.gpu = std::max(record.learned.gpu, need.gpu);
  record.learned.host = std::max(record.learned.host, need.host);
  record.learned.commit = std::max(record.learned.commit, need.commit);
  record.learned_at = NowText();
  dirty_ = true;
}

int MemoryBook::RepairCommit(std::int64_t commit_limit) {
  if (commit_limit <= 0) {
    return 0;
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  int repaired = 0;
  for (auto& [id, record] : records_) {
    if (!record.has_learned || record.learned.commit <= commit_limit) {
      continue;
    }
    record.learned.commit =
        std::min(CommitNeed(record.learned), commit_limit);
    dirty_ = true;
    ++repaired;
  }
  return repaired;
}

void MemoryBook::MarkComplete(std::string_view id) {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto it = records_.find(id);
  if (it == records_.end() || !it->second.has_learned ||
      it->second.learned_complete) {
    return;
  }
  it->second.learned_complete = true;
  dirty_ = true;
}

void MemoryBook::SetLayout(std::int64_t gpu_dedicated_total) {
  const int layout = LayoutGb(gpu_dedicated_total);
  const std::lock_guard<std::mutex> lock(mutex_);
  if (layout <= 0 || layout == layout_gb_) {
    return;
  }
  layout_gb_ = layout;
  for (auto& [id, record] : records_) {
    AdoptLayoutLocked(record);
  }
}

void MemoryBook::AdoptLayoutLocked(Record& record) {
  if (record.has_learned && record.learned_layout_gb == layout_gb_) {
    return;
  }
  if (record.has_learned && record.learned_layout_gb == 0) {
    // Learned before layouts were recorded. A peak that spilled into shared
    // memory but fits this dedicated size came from a smaller one; anything
    // else is taken to be from this layout.
    if (ForLayout(record.learned, layout_gb_).host == record.learned.host) {
      record.learned_layout_gb = layout_gb_;
      dirty_ = true;
      return;
    }
  }
  if (record.has_learned) {
    record.other_layouts[record.learned_layout_gb] = {
        record.learned, record.learned_at, record.learned_complete};
    record.has_learned = false;
    record.learned = {};
    record.learned_at.clear();
    record.learned_complete = false;
    record.learned_layout_gb = 0;
    dirty_ = true;
  }
  if (const auto it = record.other_layouts.find(layout_gb_);
      it != record.other_layouts.end()) {
    record.has_learned = true;
    record.learned = it->second.need;
    record.learned_at = it->second.at;
    record.learned_complete = it->second.complete;
    record.learned_layout_gb = layout_gb_;
    record.other_layouts.erase(it);
    dirty_ = true;
  }
}

MemoryNeed MemoryBook::Need(std::string_view id, double factor,
                            double learned_factor, bool* exclusive) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto it = records_.find(id);
  if (it == records_.end() ||
      (!it->second.has_estimate && !it->second.has_learned &&
       it->second.other_layouts.empty() && !it->second.has_floor)) {
    *exclusive = true;
    return {};
  }
  const Record& record = it->second;
  *exclusive = record.exclusive;
  const auto floored = [&record](MemoryNeed need) {
    if (record.has_floor && need.gpu < record.floor.gpu) {
      need.gpu = record.floor.gpu;
      need.dedicated = 0;  // the measured split no longer holds
    }
    if (record.has_floor) {
      need.host = std::max(need.host, record.floor.host);
    }
    return need;
  };
  const auto scale = [](std::int64_t bytes, double by) {
    return static_cast<std::int64_t>(static_cast<double>(bytes) * by);
  };
  MemoryNeed need;
  const bool complete = record.has_learned && record.learned_complete;
  if (!complete && !record.other_layouts.empty()) {
    // Until this layout has a complete peak, one measured with another
    // layout beats the estimate: the largest layout not above this one (else
    // the smallest above it). A partial peak of this layout only raises it.
    auto prior = record.other_layouts.upper_bound(layout_gb_);
    if (prior != record.other_layouts.begin()) {
      --prior;
    }
    const MemoryNeed derived = ForLayout(prior->second.need, layout_gb_);
    need.gpu = scale(derived.gpu, learned_factor);
    need.host = scale(derived.host, learned_factor);
    need.shared = std::min(scale(derived.shared, learned_factor), need.gpu);
    need.commit = scale(derived.commit, learned_factor);
    need.commit_measured = derived.commit;
    if (!record.has_learned) {
      return floored(need);
    }
  } else if (record.has_estimate && !complete) {
    need.gpu = scale(record.estimate.gpu, factor);
    need.host = scale(record.estimate.host, factor);
  }
  if (record.has_learned) {
    need.shared = std::max(need.shared,
                           std::min(scale(record.learned.shared, learned_factor),
                                    scale(record.learned.gpu, learned_factor)));
    need.gpu = std::max(need.gpu, scale(record.learned.gpu, learned_factor));
    need.host = std::max(need.host, scale(record.learned.host, learned_factor));
    // A complete commit peak counts as measured: reserve_commit is its
    // headroom. With the factor on top a model that had just run was
    // refused (22.12.2026: LongCat held 35.7 GB at 37.5 GB free commit; the
    // next load asked for 35.7 x 1.10 + 3 = 42.2 GB). An incomplete peak
    // (still loading, or raised by an abort) keeps the factor.
    need.commit = std::max(need.commit,
                           record.learned_complete
                               ? record.learned.commit
                               : scale(record.learned.commit, learned_factor));
    need.commit_measured =
        std::max(need.commit_measured, record.learned.commit);
    if (record.learned_complete) {
      need.dedicated = std::max<std::int64_t>(
          0, record.learned.gpu - record.learned.shared);
    }
  }
  return floored(need);
}

MemoryBook::Record MemoryBook::Get(std::string_view id) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto it = records_.find(id);
  return it == records_.end() ? Record{} : it->second;
}

}  // namespace gufo::router
