// Admission, eviction and watchdog rules of the memory-aware router with a
// fake memory picture; MemoryBook persistence; router-* preset keys; the
// per-model idle override.

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "src/cli/serve/router/comfy_adapter.hpp"
#include "src/cli/serve/router/memory.hpp"
#include "src/cli/serve/router/pool.hpp"
#include "src/cli/serve/router/preset.hpp"
#include "src/cli/serve/router/registry.hpp"
#include "src/cli/serve/router/residency.hpp"

namespace {

using gufo::router::AdmissionPlan;
using gufo::router::kGiB;
using gufo::router::LoadWaitBook;
using gufo::router::MemoryBook;
using gufo::router::MemoryNeed;
using gufo::router::MemoryPolicy;
using gufo::router::MemoryWaitClock;
using gufo::router::MemoryWaitLimits;
using gufo::router::MemoryWaitVerdict;
using gufo::router::PlanAdmission;
using gufo::router::PlanWatchdog;
using gufo::router::ProcessMemory;
using gufo::router::ResidentView;
using gufo::router::SystemMemory;
using Action = AdmissionPlan::Action;
using Clock = std::chrono::steady_clock;

int failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond \
                << "\n";                                                   \
      ++failures;                                                          \
    }                                                                      \
  } while (0)

std::int64_t Gb(double gb) {
  return static_cast<std::int64_t>(gb * static_cast<double>(kGiB));
}

/// 32 GB dedicated, 15.5 GB shared, 31.6 GB host; `ded_used` etc. in GB.
SystemMemory Machine(double ded_used, double shared_used, double host_free) {
  SystemMemory memory;
  memory.gpu_valid = true;
  memory.host_valid = true;
  memory.gpu_dedicated_total = Gb(32);
  memory.gpu_dedicated_used = Gb(ded_used);
  memory.gpu_shared_total = Gb(15.5);
  memory.gpu_shared_used = Gb(shared_used);
  memory.host_total = Gb(31.6);
  memory.host_available = Gb(host_free);
  return memory;
}

ResidentView Resident(const std::string& id, double need_gpu, double cur_gpu,
                      int last_active_s, bool busy = false,
                      bool loading = false) {
  ResidentView view;
  view.id = id;
  view.busy = busy;
  view.loading = loading;
  view.need = {Gb(need_gpu), Gb(2)};
  view.current.valid = true;
  view.current.gpu_dedicated = Gb(cur_gpu);
  view.current.host_working_set = Gb(2);
  view.last_active = Clock::time_point{} + std::chrono::seconds(last_active_s);
  return view;
}

MemoryNeed Need(double gpu, double host = 1) {
  return {Gb(gpu), Gb(host)};
}

void TestEmptyFits() {
  const auto plan = PlanAdmission(Machine(2, 1, 25), {}, "a", Need(20), false,
                                  MemoryPolicy{});
  CHECK(plan.action == Action::kSpawn);
  CHECK(!plan.alone);
}

void TestCoResidency() {
  // 27B holds 20 GB (desktop 2 GB): a 5 GB TTS still fits beside it.
  const std::vector<ResidentView> residents = {Resident("27b", 20, 20, 10)};
  const auto plan = PlanAdmission(Machine(22, 1, 20), residents, "tts", Need(5),
                                  false, MemoryPolicy{});
  CHECK(plan.action == Action::kSpawn);
  CHECK(plan.evict.empty());
}

void TestEvictsForLargeModel() {
  const std::vector<ResidentView> residents = {Resident("27b", 20, 20, 10)};
  const auto plan = PlanAdmission(Machine(22, 1, 20), residents, "image",
                                  Need(34.5, 2), false, MemoryPolicy{});
  CHECK(plan.action == Action::kEvict);
  CHECK(plan.evict.size() == 1 && plan.evict[0] == "27b");
}

void TestLruOrder() {
  // Two idle residents; one eviction is enough, the older one goes.
  const std::vector<ResidentView> residents = {Resident("new", 8, 8, 50),
                                               Resident("old", 8, 8, 5)};
  const auto plan = PlanAdmission(Machine(18, 15, 20), residents, "c", Need(12),
                                  false, MemoryPolicy{});
  CHECK(plan.action == Action::kEvict);
  CHECK(plan.evict.size() == 1 && plan.evict[0] == "old");
}

void TestBusyNeverEvicted() {
  const std::vector<ResidentView> residents = {
      Resident("27b", 20, 20, 10, /*busy=*/true)};
  const auto plan = PlanAdmission(Machine(22, 1, 20), residents, "image",
                                  Need(34.5), false, MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
  CHECK(plan.evict.empty());
}

void TestIdleKeptWhileBusyBlocks() {
  // Even after evicting the idle one it does not fit because of the busy
  // one: keep the idle one and wait.
  const std::vector<ResidentView> residents = {
      Resident("busy", 20, 20, 10, true), Resident("idle", 5, 5, 1)};
  const auto plan = PlanAdmission(Machine(27, 10, 20), residents, "big",
                                  Need(20), false, MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
  CHECK(plan.evict.empty());
}

void TestLoadingOwesMemory() {
  // A loading worker has 2 of its 20 GB so far: the 18 GB it still needs
  // are not free for a second load.
  const std::vector<ResidentView> residents = {
      Resident("loading", 20, 2, 10, false, /*loading=*/true)};
  const auto plan = PlanAdmission(Machine(4, 15, 25), residents, "tts", Need(8),
                                  false, MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
  const auto small = PlanAdmission(Machine(4, 15, 25), residents, "tiny",
                                   Need(1), false, MemoryPolicy{});
  CHECK(small.action == Action::kSpawn);
}

void TestUnmeasuredResidentCountsFullNeed() {
  ResidentView unknown = Resident("x", 20, 0, 10);
  unknown.current.valid = false;
  // Live numbers already show the 20 GB, but without a sample the planner
  // counts the full need again: conservative.
  const auto plan = PlanAdmission(Machine(22, 1, 20), {unknown}, "tts", Need(5),
                                  false, MemoryPolicy{});
  CHECK(plan.action == Action::kEvict);
}

void TestExclusiveCandidate() {
  const MemoryPolicy policy;
  const std::vector<ResidentView> idle = {Resident("a", 5, 5, 1),
                                          Resident("b", 5, 5, 2)};
  auto plan =
      PlanAdmission(Machine(12, 1, 20), idle, "h3", Need(45), true, policy);
  CHECK(plan.action == Action::kEvict);
  CHECK(plan.evict.size() == 2);
  const std::vector<ResidentView> one_busy = {Resident("a", 5, 5, 1),
                                              Resident("b", 5, 5, 2, true)};
  plan =
      PlanAdmission(Machine(12, 1, 20), one_busy, "h3", Need(45), true, policy);
  CHECK(plan.action == Action::kWait);
  plan = PlanAdmission(Machine(2, 1, 25), {}, "h3", Need(45), true, policy);
  CHECK(plan.action == Action::kSpawn);
  CHECK(plan.alone);
}

void TestExclusiveResident() {
  ResidentView h3 = Resident("h3", 45, 30, 1);
  h3.exclusive = true;
  auto plan = PlanAdmission(Machine(32, 13, 10), {h3}, "tts", Need(1), false,
                            MemoryPolicy{});
  CHECK(plan.action == Action::kEvict);
  CHECK(plan.evict.size() == 1 && plan.evict[0] == "h3");
  h3.busy = true;
  plan = PlanAdmission(Machine(32, 13, 10), {h3}, "tts", Need(1), false,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
}

void TestWaitWhenMemoryHeldOutside() {
  // Another process (or a stopped worker that has not returned its memory
  // yet) holds a lot and nothing of ours is resident: wait, do not
  // over-commit.
  auto plan = PlanAdmission(Machine(20, 10, 10), {}, "image", Need(30), false,
                            MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
  plan = PlanAdmission(Machine(20, 10, 10), {}, "h3", Need(30), true,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
  // A need larger than the whole machine would wait forever: start alone.
  plan = PlanAdmission(Machine(20, 10, 10), {}, "huge", Need(50), false,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kSpawn);
  CHECK(plan.alone);
}

void TestHostLimit() {
  // GPU has room but host RAM does not: evict the idle resident.
  ResidentView r = Resident("r", 4, 4, 1);
  r.current.host_working_set = Gb(6);
  r.need.host = Gb(6);
  const auto plan = PlanAdmission(Machine(6, 1, 8), {r}, "c", Need(4, 5), false,
                                  MemoryPolicy{});
  CHECK(plan.action == Action::kEvict);
}

void TestSpillCountsAgainstHost() {
  // Dedicated is nearly full; the 10 GB that spill into shared also come out
  // of host RAM, which then is too small.
  const auto plan = PlanAdmission(Machine(29, 0, 11), {}, "big", Need(10, 1),
                                  false, MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
  const auto fits = PlanAdmission(Machine(29, 0, 20), {}, "big", Need(10, 1),
                                  false, MemoryPolicy{});
  CHECK(fits.action == Action::kSpawn);
  CHECK(!fits.alone);
}

void TestOwnSharedIsNoSpill() {
  // Measured 27B: 31.6 GB dedicated + 3.5 GB shared (pinned prompt cache,
  // part of its 6.5 GB working set). Only the dedicated part that does not
  // find room spills into host RAM.
  MemoryNeed need = Need(38.6, 7.1);
  need.shared = Gb(3.85);
  auto plan = PlanAdmission(Machine(1, 0.5, 18), {}, "27b", need, false,
                            MemoryPolicy{});
  CHECK(plan.action == Action::kSpawn && !plan.alone);
  // Without the split the whole excess would count as spill and not fit.
  need.shared = 0;
  plan = PlanAdmission(Machine(1, 0.5, 18), {}, "27b", need, false,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
}

void TestReload27bAfterIdleUnload() {
  // 30.10.: the 27B (complete learned peak 35.12 GB gpu, 6.22 GB of it shared,
  // 8.29 GB host) was idle-unloaded; the reload saw 30.0 GB dedicated + 15.1
  // GB shared and 14.6 GB host free and waited forever, because the factored
  // dedicated part (31.8 GB) "spilled" 1.8 GB on top of host x 1.1. A real
  // load at that free memory left 6.5 GB host free.
  MemoryBook book({});
  ProcessMemory usage;
  usage.valid = true;
  usage.gpu_dedicated = Gb(35.12 - 6.22);
  usage.gpu_shared = Gb(6.22);
  usage.host_working_set = Gb(8.29);
  book.Observe("qwen3.8-27b", usage);
  bool exclusive = false;
  const MemoryPolicy policy;
  // Before a complete run the factored split stays (no measured dedicated).
  CHECK(book.Need("qwen3.8-27b", policy.factor, policy.learned_factor,
                  &exclusive)
            .dedicated == 0);
  book.MarkComplete("qwen3.8-27b");
  const MemoryNeed need = book.Need("qwen3.8-27b", policy.factor,
                                    policy.learned_factor, &exclusive);
  CHECK(need.dedicated == Gb(35.12 - 6.22));
  const SystemMemory reload = Machine(2.0, 0.4, 14.6);
  auto plan = PlanAdmission(reload, {}, "qwen3.8-27b", need, false, policy);
  CHECK(plan.action == Action::kSpawn && !plan.alone);
  // The old rule (factored dedicated part spills) waits here.
  MemoryNeed old = need;
  old.dedicated = 0;
  plan = PlanAdmission(reload, {}, "qwen3.8-27b", old, false, policy);
  CHECK(plan.action == Action::kWait);
  // Still safe: too little host RAM (12 GB - 4 reserve < 9.1) waits ...
  plan = PlanAdmission(Machine(2.0, 0.4, 12), {}, "qwen3.8-27b", need, false,
                       policy);
  CHECK(plan.action == Action::kWait);
  // ... and when dedicated really is short (28 GB free), the measured part
  // that does not fit (0.9 GB) still counts as host spill: 13.5 GB host
  // would do without it, with it the load waits.
  plan = PlanAdmission(Machine(4.0, 0.4, 13.5), {}, "qwen3.8-27b", need, false,
                       policy);
  CHECK(plan.action == Action::kWait);
  plan = PlanAdmission(Machine(4.0, 0.4, 14.6), {}, "qwen3.8-27b", need, false,
                       policy);
  CHECK(plan.action == Action::kSpawn && !plan.alone);
}

void TestWatchdog() {
  const MemoryPolicy policy;
  const std::vector<ResidentView> residents = {
      Resident("idle", 5, 5, 1), Resident("l1", 5, 5, 2, false, true),
      Resident("l2", 5, 5, 3, false, true)};
  auto action =
      PlanWatchdog(Machine(10, 1, 1.0), residents, {"l1", "l2"}, policy);
  CHECK(action.abort_load == "l2");
  action = PlanWatchdog(Machine(10, 1, 1.0), {Resident("idle", 5, 5, 1)}, {},
                        policy);
  CHECK(action.abort_load.empty() && action.evict == "idle");
  action = PlanWatchdog(Machine(10, 1, 1.0), {Resident("busy", 5, 5, 1, true)},
                        {}, policy);
  CHECK(action.evict.empty() && action.abort_load.empty() &&
        !action.reason.empty());
  action = PlanWatchdog(Machine(31.8, 15.3, 8), residents, {"l1"}, policy);
  CHECK(action.abort_load == "l1");
  action = PlanWatchdog(Machine(10, 1, 8), residents, {"l1"}, policy);
  CHECK(action.reason.empty() && action.abort_load.empty());
}

/// Machine() with a Windows commit reading: `commit_free` of a 75.6 GB limit.
SystemMemory WithCommit(SystemMemory memory, double commit_free) {
  memory.commit_valid = true;
  memory.commit_limit = Gb(75.6);
  memory.commit_available = Gb(commit_free);
  return memory;
}

/// The commit rule before 2.2.29: only host bytes + spill, private bytes
/// held (gpu_in_commit off). With gpu_in_commit but no learned commit and
/// no GPU committed reading the planner decides the same.
MemoryPolicy HostOnlyCommit() {
  MemoryPolicy policy;
  policy.gpu_in_commit = false;
  return policy;
}

void TestCommitLimit() {
  const MemoryPolicy policy = HostOnlyCommit();
  // Host-only rule: own host/shared buffers + what spills from dedicated.
  // RAM and GPU fit, but the 12 GB host need exceeds free commit minus the
  // 3 GB reserve.
  auto plan = PlanAdmission(WithCommit(Machine(2, 0.2, 20), 14), {}, "m",
                            Need(10, 12), false, policy);
  CHECK(plan.action == Action::kWait);
  CHECK(plan.reason.find("commit") != std::string::npos);
  // 14 GB free less the 3 GB reserve is 1 GB short of the 12 GB.
  CHECK(plan.reason.ends_with("; short: commit 1.0 GB"));
  plan = PlanAdmission(WithCommit(Machine(2, 0.2, 20), 16), {}, "m",
                       Need(10, 12), false, policy);
  CHECK(plan.action == Action::kSpawn && !plan.alone);
  // Host-only rule: dedicated GPU bytes alone never wait for commit.
  plan = PlanAdmission(WithCommit(Machine(2, 0.2, 20), 8), {}, "m",
                       Need(28, 2), false, policy);
  CHECK(plan.action == Action::kSpawn);
  // What spills from dedicated into shared is host RAM and is committed.
  plan = PlanAdmission(WithCommit(Machine(28, 0.2, 20), 10), {}, "m",
                       Need(10, 2), false, policy);
  CHECK(plan.action == Action::kWait);  // 6 GB spill + 2 GB host > 10 - 3
  // The model's own shared buffers are in its GPU and host need: counted once.
  MemoryNeed with_shared = Need(20, 4);
  with_shared.shared = Gb(3);
  CHECK(gufo::router::CommitNeed(with_shared) == Gb(21));
  plan = PlanAdmission(WithCommit(Machine(2, 0.2, 20), 24.5), {}, "m",
                       with_shared, false, policy);
  CHECK(plan.action == Action::kSpawn);
  // An idle resident's private bytes come back when it is evicted.
  ResidentView idle = Resident("idle", 10, 10, 1);
  idle.current.commit = Gb(12);
  plan = PlanAdmission(WithCommit(Machine(12, 0.2, 18), 15), {idle}, "m",
                       Need(10, 14), false, policy);
  CHECK(plan.action == Action::kEvict && plan.evict.size() == 1 &&
        plan.evict[0] == "idle");
  // A loading resident still owes commit up to its need (10 + 2 GB, holds 5).
  ResidentView loading = Resident("l", 10, 3, 1, false, true);
  loading.current.commit = Gb(5);
  plan = PlanAdmission(WithCommit(Machine(3, 0.2, 25), 19.5), {loading}, "m",
                       Need(8, 10), false, policy);
  CHECK(plan.action == Action::kWait);  // 19.5 - 7 owed - 3 < 10 host
  plan = PlanAdmission(WithCommit(Machine(3, 0.2, 25), 21), {loading}, "m",
                       Need(8, 10), false, policy);
  CHECK(plan.action == Action::kSpawn);
  // A custom reserve.
  MemoryPolicy loose = policy;
  loose.reserve_commit = Gb(0.5);
  plan = PlanAdmission(WithCommit(Machine(2, 0.2, 20), 25), {}, "m",
                       Need(20, 4), false, loose);
  CHECK(plan.action == Action::kSpawn);
  // More than the whole commit limit: starts alone, the watchdog guards it.
  plan = PlanAdmission(WithCommit(Machine(2, 0.2, 30), 70), {}, "m",
                       Need(47, 30), false, policy);
  CHECK(plan.action == Action::kSpawn && plan.alone);
  // Without a commit reading (POSIX) nothing changes.
  plan = PlanAdmission(Machine(2, 0.2, 20), {}, "m", Need(20, 4), false,
                       policy);
  CHECK(plan.action == Action::kSpawn);
}

/// Need with a learned Windows commit peak (private + GPU committed).
MemoryNeed CommitNeedOf(double gpu, double host, double commit) {
  MemoryNeed need = Need(gpu, host);
  need.commit = Gb(commit);
  return need;
}

void TestGpuChargedToCommit() {
  // 2.2.29: on Windows (WDDM) GPU allocations a worker commits are charged
  // to the system commit, apart from its private bytes. inkling-2-mini with
  // 8 sessions x 32768 committed ~44 GB; the router logged "need 49.4 GB
  // gpu + 2.3 GB host; ... commit 43.3 GB", said "fits" (only the host need
  // was checked) and the load was aborted midway (memory_abort).
  using Wait = AdmissionPlan::Wait;
  MemoryPolicy policy;
  policy.gpu_in_commit = true;  // the Windows default, set for POSIX runs
  // .198: 48 GB dedicated, 7.8 GB shared, 15.6 GB RAM, 61.6 GB commit limit.
  SystemMemory machine;
  machine.gpu_valid = machine.host_valid = machine.commit_valid = true;
  machine.gpu_dedicated_total = Gb(48);
  machine.gpu_dedicated_used = Gb(0.5);
  machine.gpu_shared_total = Gb(7.8);
  machine.gpu_shared_used = Gb(0.1);
  machine.host_total = Gb(15.6);
  machine.host_available = Gb(9);
  machine.commit_limit = Gb(61.6);
  machine.commit_available = Gb(42.6);
  const MemoryNeed eight_sessions = CommitNeedOf(49.4, 2.3, 44);
  auto plan = PlanAdmission(machine, {}, "inkling-2-mini", eight_sessions,
                            false, policy);
  CHECK(plan.action == Action::kWait && plan.wait == Wait::kOutside);
  CHECK(plan.reason.find("(commit 44.0 GB)") != std::string::npos);
  // Before 2.2.29 (host-only rule) the same numbers said "fits".
  plan = PlanAdmission(machine, {}, "inkling-2-mini", eight_sessions, false,
                       HostOnlyCommit());
  CHECK(plan.action == Action::kSpawn && !plan.alone);
  // 4 sessions: ~34.5 GB of commit, fits under 42.6 - 3 GB reserve.
  const MemoryNeed four_sessions = CommitNeedOf(43, 1.5, 34.5);
  plan = PlanAdmission(machine, {}, "inkling-2-mini", four_sessions, false,
                       policy);
  CHECK(plan.action == Action::kSpawn && !plan.alone);
  // The GPU need as such is no commit need: qwen-image-2.1 (48.6 GB gpu
  // need) and the 27B (37.9 GB) loaded at ~43 GB free commit on 14.12.;
  // they commit little of it. Without a learned commit only host + spill
  // count, as before.
  plan = PlanAdmission(machine, {}, "qwen-image-2.1", Need(48.6, 1.4), false,
                       policy);
  CHECK(plan.action == Action::kSpawn && !plan.alone);
  plan = PlanAdmission(machine, {}, "qwen-image-2.1",
                       CommitNeedOf(48.6, 1.4, 3.5), false, policy);
  CHECK(plan.action == Action::kSpawn && !plan.alone);
  // Host + spill still count when they are more than the learned commit.
  machine.commit_available = Gb(7);
  plan = PlanAdmission(machine, {}, "m", CommitNeedOf(10, 5, 2), false,
                       policy);
  CHECK(plan.action == Action::kWait);  // 7 - 3 < 5 host (RAM fits: 9 - 4)
  // An idle resident gives back its private bytes and its GPU committed
  // bytes: evicting the 8-session inkling makes room for a 4-session one.
  machine.commit_available = Gb(4);
  machine.gpu_dedicated_used = Gb(40);
  ResidentView ink = Resident("ink8", 49.4, 39.5, 1);
  ink.need.commit = Gb(44);
  ink.current.commit = Gb(0.6);
  ink.current.gpu_committed = Gb(38);
  plan = PlanAdmission(machine, {ink}, "inkling-4", four_sessions, false,
                       policy);
  CHECK(plan.action == Action::kEvict && plan.evict.size() == 1 &&
        plan.evict[0] == "ink8");
  // A loaded resident already holds its commit: it owes only the rest of
  // its learned peak, so a small model still fits beside it (before, its
  // whole GPU need was owed again: 37.9 + 4.4 GB minus its private bytes).
  ResidentView loaded = Resident("27b", 37.9, 31.6, 1);
  loaded.need.host = Gb(4.4);
  loaded.need.commit = Gb(6);
  loaded.current.commit = Gb(5);
  loaded.current.gpu_committed = Gb(0.5);
  machine.gpu_dedicated_used = Gb(32);
  machine.commit_available = Gb(9);
  plan = PlanAdmission(machine, {loaded}, "tts", CommitNeedOf(2, 0.5, 1.5),
                       false, policy);
  CHECK(plan.action == Action::kSpawn && plan.evict.empty());
  // A loading resident without a learned commit may still take its whole
  // GPU + host need (unknown how much it commits): 20 + 2 GB, holds 1 GB.
  ResidentView loading = Resident("l", 20, 8, 1, false, true);
  loading.current.commit = Gb(1);
  machine.gpu_dedicated_used = Gb(8.5);
  machine.commit_available = Gb(25);
  plan = PlanAdmission(machine, {loading}, "m", CommitNeedOf(8, 1, 2), false,
                       policy);
  CHECK(plan.action == Action::kWait);  // 25 - 21 owed - 3 < 2
  // With a learned commit of 6 GB it owes 5.
  loading.need.commit = Gb(6);
  plan = PlanAdmission(machine, {loading}, "m", CommitNeedOf(8, 1, 2), false,
                       policy);
  CHECK(plan.action == Action::kSpawn);
  // A learned commit above the whole commit limit: starts alone (the
  // watchdog guards it), it does not wait forever.
  machine.commit_available = Gb(55);
  machine.gpu_dedicated_used = Gb(0.5);
  plan = PlanAdmission(machine, {}, "m", CommitNeedOf(40, 4, 60), false,
                       policy);
  CHECK(plan.action == Action::kSpawn && plan.alone);
  // A 128 GB machine (96 GB dedicated, larger commit limit): checked
  // against its free commit, not refused for its size.
  SystemMemory big_machine = machine;
  big_machine.gpu_dedicated_total = Gb(96);
  big_machine.gpu_shared_total = Gb(16);
  big_machine.host_total = Gb(31.6);
  big_machine.host_available = Gb(25);
  big_machine.commit_limit = Gb(60);
  big_machine.commit_available = Gb(40);
  plan = PlanAdmission(big_machine, {}, "m", CommitNeedOf(60, 4, 6), false,
                       policy);
  CHECK(plan.action == Action::kSpawn && !plan.alone);
  // Without a commit reading (POSIX) nothing changes.
  machine.commit_valid = false;
  machine.commit_available = Gb(1);
  plan = PlanAdmission(machine, {}, "inkling-2-mini", eight_sessions, false,
                       policy);
  CHECK(plan.action == Action::kSpawn && !plan.alone);
}

void TestCommitLearned() {
  // Observe learns private bytes + GPU committed; Need() returns it times
  // the learned factor; it survives Save/Load; an abort raises it.
  const auto file =
      std::filesystem::temp_directory_path() /
      ("router_memory_commit_" + std::to_string(std::rand()) + ".json");
  {
    MemoryBook book(file);
    book.SetLayout(Gb(48));
    ProcessMemory usage;
    usage.valid = true;
    usage.gpu_dedicated = Gb(40);
    usage.host_working_set = Gb(1);
    usage.commit = Gb(1);
    usage.gpu_committed = Gb(30);
    CHECK(book.Observe("ink", usage));
    usage.gpu_committed = Gb(39);
    CHECK(book.Observe("ink", usage));  // +9 GB commit counts as growth
    bool exclusive = false;
    MemoryNeed need = book.Need("ink", 1.15, 1.10, &exclusive);
    CHECK(need.commit == static_cast<std::int64_t>(
                             static_cast<double>(Gb(40)) * 1.10));
    // Without a private-bytes reading nothing is learned for commit.
    ProcessMemory blind;
    blind.valid = true;
    blind.gpu_dedicated = Gb(5);
    book.Observe("blind", blind);
    CHECK(book.Need("blind", 1.15, 1.10, &exclusive).commit == 0);
    MemoryNeed raised;
    raised.commit = Gb(45);
    book.RaiseLearned("ink", raised);
    std::string error;
    CHECK(book.Save(&error));
  }
  {
    MemoryBook book(file);
    std::string error;
    CHECK(book.Load(&error));
    book.SetLayout(Gb(48));
    bool exclusive = false;
    const MemoryNeed need = book.Need("ink", 1.15, 1.10, &exclusive);
    CHECK(need.commit > Gb(49) && need.commit < Gb(50));  // 45 x 1.10
  }
  std::error_code ec;
  std::filesystem::remove(file, ec);
}

void TestIdleWorkerEvictedForCommit() {
  // 20.11.: Fun-VACE (exclusive, experts resident) idle after three jobs; its
  // private bytes showed a few GB while the system commit was nearly used up
  // by its GPU memory. Crediting only the private bytes left the 27B load
  // short of commit: it waited "outside" and gave up with 507 although
  // stopping the idle worker gave back 43 GB. GPU and RAM fit after the
  // eviction, only commit does not: evict it, the next plan sees the truth.
  // Host-only rule here; with gpu_in_commit and a GPU committed reading the
  // eviction credits those bytes too (TestGpuChargedToCommit), without one
  // it decides the same (checked at the end).
  using Wait = AdmissionPlan::Wait;
  const MemoryPolicy policy = HostOnlyCommit();
  ResidentView vace = Resident("vace", 46, 30, 1);
  vace.exclusive = true;
  vace.current.commit = Gb(2);
  auto plan = PlanAdmission(WithCommit(Machine(30, 10, 8), 1.5), {vace},
                            "27b", Need(20, 4.4), false, policy);
  CHECK(plan.action == Action::kEvict);
  CHECK(plan.evict.size() == 1 && plan.evict[0] == "vace");
  CHECK(plan.reason.find("commit short") != std::string::npos);
  // The same for a non-exclusive idle resident.
  vace.exclusive = false;
  plan = PlanAdmission(WithCommit(Machine(30, 10, 8), 1.5), {vace}, "27b",
                       Need(20, 4.4), false, policy);
  CHECK(plan.action == Action::kEvict && plan.evict.size() == 1 &&
        plan.evict[0] == "vace");
  // And for an exclusive candidate.
  plan = PlanAdmission(WithCommit(Machine(30, 10, 8), 1.5), {vace}, "h3",
                       Need(20, 4.4), true, policy);
  CHECK(plan.action == Action::kEvict && plan.evict.size() == 1 &&
        plan.evict[0] == "vace");
  // Busy, it is never stopped: wait for it.
  vace.busy = true;
  plan = PlanAdmission(WithCommit(Machine(30, 10, 8), 1.5), {vace}, "27b",
                       Need(20, 4.4), false, policy);
  CHECK(plan.action == Action::kWait && plan.wait == Wait::kBusy);
  // When the GPU would be short as well, evicting does not help: the memory
  // is held outside the router, the idle resident stays.
  ResidentView small = Resident("small", 5, 5, 1);
  small.current.commit = Gb(1);
  plan = PlanAdmission(WithCommit(Machine(30, 10, 8), 1.5), {small}, "27b",
                       Need(20, 4.4), false, policy);
  CHECK(plan.action == Action::kWait && plan.wait == Wait::kOutside &&
        plan.evict.empty());
  // Nothing of ours resident: commit short stays an outside wait.
  plan = PlanAdmission(WithCommit(Machine(2, 0.2, 20), 5), {}, "27b",
                       Need(20, 4.4), false, policy);
  CHECK(plan.action == Action::kWait && plan.wait == Wait::kOutside);
  // With gpu_in_commit but no GPU committed reading: the same eviction for
  // commit.
  MemoryPolicy gpu_policy;
  gpu_policy.gpu_in_commit = true;
  vace.busy = false;
  plan = PlanAdmission(WithCommit(Machine(30, 10, 8), 1.5), {vace}, "27b",
                       Need(20, 4.4), false, gpu_policy);
  CHECK(plan.action == Action::kEvict && plan.evict.size() == 1 &&
        plan.evict[0] == "vace");
}

/// The .198 on 22.12.2026: 48 GB dedicated, 7.6 GB shared, 15.6 GB host,
/// commit limit 53.6 GB; desktop and other programs hold 1.6 GB dedicated.
SystemMemory Machine198(double host_free, double commit_free) {
  SystemMemory memory;
  memory.gpu_valid = true;
  memory.host_valid = true;
  memory.gpu_dedicated_total = Gb(48);
  memory.gpu_dedicated_used = Gb(1.6);
  memory.gpu_shared_total = Gb(7.6);
  memory.gpu_shared_used = 0;
  memory.host_total = Gb(15.6);
  memory.host_available = Gb(host_free);
  memory.commit_valid = true;
  memory.commit_limit = Gb(53.6);
  memory.commit_available = Gb(commit_free);
  return memory;
}

void TestBoundWorkerCommit() {
  using gufo::router::BoundWorkerCommit;
  // Private bytes and GPU committed counted the same memory twice: the sum
  // is cut down to what the system has charged, off the GPU committed part.
  std::map<std::uint32_t, ProcessMemory> usage;
  usage[7].valid = true;
  usage[7].commit = Gb(33);
  usage[7].gpu_committed = Gb(30);
  BoundWorkerCommit(&usage, Gb(35.4));
  CHECK(usage[7].commit == Gb(33));
  CHECK(usage[7].commit + usage[7].gpu_committed == Gb(35.4));
  // Within the budget nothing changes (ACE Music: 0.3 + 15.4 GB).
  usage.clear();
  usage[8].valid = true;
  usage[8].commit = Gb(0.3);
  usage[8].gpu_committed = Gb(15.4);
  BoundWorkerCommit(&usage, Gb(16.5));
  CHECK(usage[8].gpu_committed == Gb(15.4));
  // Two workers: the excess comes off the larger GPU committed part first.
  usage[9].valid = true;
  usage[9].commit = Gb(30);
  usage[9].gpu_committed = Gb(28);
  BoundWorkerCommit(&usage, Gb(50));
  CHECK(usage[8].gpu_committed == Gb(15.4));
  CHECK(usage[9].commit == Gb(30));
  CHECK(usage[9].gpu_committed > Gb(4.2) && usage[9].gpu_committed < Gb(4.4));
  // Private bytes are never cut, a worker without that reading is skipped,
  // and a negative budget means no bound.
  usage.clear();
  usage[1].valid = true;
  usage[1].commit = Gb(10);
  usage[1].gpu_committed = Gb(2);
  usage[2].valid = true;
  usage[2].gpu_committed = Gb(5);
  BoundWorkerCommit(&usage, Gb(4));
  CHECK(usage[1].commit == Gb(10) && usage[1].gpu_committed == 0);
  CHECK(usage[2].gpu_committed == Gb(5));
  usage[1].gpu_committed = Gb(2);
  BoundWorkerCommit(&usage, -1);
  CHECK(usage[1].gpu_committed == Gb(2));
}

void TestRepairCommit() {
  // A learned commit above the commit limit was never held: it becomes the
  // learned GPU + host peak. Peaks under the limit stay.
  MemoryBook book({});
  book.SetLayout(Gb(48));
  MemoryNeed raised;
  raised.gpu = Gb(34.49);
  raised.host = Gb(4.03);
  raised.commit = Gb(63.18);
  book.RaiseLearned("27b", raised);
  raised.gpu = Gb(44.15);
  raised.host = Gb(3);
  raised.commit = Gb(43.88);
  book.RaiseLearned("image", raised);
  CHECK(book.RepairCommit(Gb(53.6)) == 1);
  bool exclusive = false;
  MemoryNeed need = book.Need("27b", 1.15, 1.10, &exclusive);
  CHECK(need.commit_measured > Gb(38.5) && need.commit_measured < Gb(38.6));
  need = book.Need("image", 1.15, 1.10, &exclusive);
  CHECK(need.commit_measured == Gb(43.88));
  CHECK(book.RepairCommit(Gb(53.6)) == 0);
  CHECK(book.RepairCommit(0) == 0);
}

void TestAloneNeedsMeasuredCommit() {
  using Wait = AdmissionPlan::Wait;
  MemoryPolicy policy;
  policy.gpu_in_commit = true;
  // 22.12.2026, .198: the 27B (37.9 GB gpu, 4.4 GB host) with a learned
  // commit above the commit limit was spawned alone at 35 GB free commit and
  // stopped by the watchdog every time. Now it waits (507, then the pool).
  MemoryNeed need = Need(37.9, 4.4);
  need.shared = Gb(1.9);
  need.dedicated = Gb(32.8);
  need.commit = Gb(52.8);  // 48 x 1.10
  need.commit_measured = Gb(48);
  auto plan =
      PlanAdmission(Machine198(10, 35.4), {}, "big", need, false, policy);
  CHECK(plan.action == Action::kWait && plan.wait == Wait::kOutside);
  CHECK(plan.reason.find("measured commit peak") != std::string::npos);
  // With that much commit free it still starts alone (limit - reserve is
  // below its factored peak).
  plan = PlanAdmission(Machine198(10, 49.5), {}, "big", need, false, policy);
  CHECK(plan.action == Action::kSpawn && plan.alone);
  // Exclusive candidates follow the same rule.
  plan = PlanAdmission(Machine198(10, 35.4), {}, "big", need, true, policy);
  CHECK(plan.action == Action::kWait && plan.wait == Wait::kOutside);
  // Alone because of its GPU estimate only (Wan 2.2 I2V A14B: 54.8 GB gpu,
  // commit 44.3 GB under the limit): starts alone as before, the worker
  // adapts to the free commit itself.
  MemoryNeed wan = Need(54.8, 2.2);
  wan.commit = Gb(44.3);
  wan.commit_measured = Gb(40.25);
  plan = PlanAdmission(Machine198(10, 34.6), {}, "wan", wan, false, policy);
  CHECK(plan.action == Action::kSpawn && plan.alone);
  // An idle resident is evicted first; the next plan then decides.
  ResidentView idle = Resident("idle", 5, 5, 1);
  idle.current.commit = Gb(1);
  idle.current.gpu_committed = Gb(5);
  SystemMemory beside = Machine198(10, 29.4);
  beside.gpu_dedicated_used = Gb(6.6);
  plan = PlanAdmission(beside, {idle}, "big", need, false, policy);
  CHECK(plan.action == Action::kEvict && plan.evict.size() == 1);
  // No commit reading (POSIX): unchanged, alone.
  SystemMemory posix = Machine198(10, 35.4);
  posix.commit_valid = false;
  MemoryNeed huge = Need(60, 2);
  huge.commit = Gb(52.8);
  huge.commit_measured = Gb(48);
  plan = PlanAdmission(posix, {}, "huge", huge, false, policy);
  CHECK(plan.action == Action::kSpawn && plan.alone);
}

void TestCompleteCommitWithoutFactor() {
  // A commit peak in the making keeps the learned factor; a complete one
  // is taken as measured (reserve_commit is the headroom). GPU and host
  // keep their factor.
  MemoryBook book({});
  book.SetLayout(Gb(48));
  ProcessMemory usage;
  usage.valid = true;
  usage.gpu_dedicated = Gb(30);
  usage.host_working_set = Gb(1);
  usage.commit = Gb(1);
  usage.gpu_committed = Gb(35);
  book.Observe("longcat", usage);
  bool exclusive = false;
  MemoryNeed need = book.Need("longcat", 1.15, 1.10, &exclusive);
  CHECK(need.commit ==
        static_cast<std::int64_t>(static_cast<double>(Gb(36)) * 1.10));
  CHECK(need.commit_measured == Gb(36));
  book.MarkComplete("longcat");
  need = book.Need("longcat", 1.15, 1.10, &exclusive);
  CHECK(need.commit == Gb(36) && need.commit_measured == Gb(36));
  CHECK(need.gpu ==
        static_cast<std::int64_t>(static_cast<double>(Gb(30)) * 1.10));
  // The .198 with 39.5 GB free commit takes it again (36 + 3 GB reserve);
  // with 37.5 GB it waits, as the reserve asks.
  MemoryPolicy policy;
  policy.gpu_in_commit = true;
  auto plan =
      PlanAdmission(Machine198(7, 39.5), {}, "longcat", need, false, policy);
  CHECK(plan.action == Action::kSpawn && !plan.alone);
  plan = PlanAdmission(Machine198(7, 37.5), {}, "longcat", need, false, policy);
  CHECK(plan.action == Action::kWait &&
        plan.wait == AdmissionPlan::Wait::kOutside);
}

class ScriptedProbe : public gufo::router::MemoryProbe {
public:
  SystemMemory System() override { return system; }
  std::map<std::uint32_t, ProcessMemory> Processes(
      const std::vector<std::uint32_t>& pids) override {
    std::map<std::uint32_t, ProcessMemory> result;
    for (const std::uint32_t pid : pids) {
      if (const auto it = processes.find(pid); it != processes.end()) {
        result.emplace(pid, it->second);
      }
    }
    return result;
  }
  SystemMemory system;
  std::map<std::uint32_t, ProcessMemory> processes;
};

void TestResidencyBoundsLearnedCommit() {
  // The commit a worker is learned with is bounded by what the system has
  // charged since no worker ran (baseline 18 GB in use).
  const auto file =
      std::filesystem::temp_directory_path() /
      ("router_memory_bound_" + std::to_string(std::rand()) + ".json");
  {
    gufo::router::ResidencyOptions options;
    options.enabled = true;
    options.memory_file = file;
    auto owned = std::make_unique<ScriptedProbe>();
    ScriptedProbe* probe = owned.get();
    gufo::router::Residency residency(options, std::move(owned), {});
    std::string error;
    CHECK(residency.Init(&error));
    probe->system = Machine198(7, 35.6);
    residency.Sample({});
    residency.OnSpawn("27b");
    probe->system = Machine198(3, 1.2);
    probe->system.gpu_dedicated_used = Gb(33.6);
    ProcessMemory worker;
    worker.valid = true;
    worker.gpu_dedicated = Gb(32);
    worker.host_working_set = Gb(4);
    worker.commit = Gb(33);
    worker.gpu_committed = Gb(30);
    probe->processes[7] = worker;
    residency.Sample({{"27b", 7}});
    residency.OnUnloaded("27b", true);
  }
  {
    MemoryBook book(file);
    std::string error;
    CHECK(book.Load(&error));
    book.SetLayout(Gb(48));
    bool exclusive = false;
    const MemoryNeed need = book.Need("27b", 1.15, 1.10, &exclusive);
    // 53.6 - 1.2 - 18 = 34.4 GB charged, + 1 GB slack; not 63 GB.
    CHECK(need.commit_measured > Gb(35.3) && need.commit_measured < Gb(35.5));
  }
  std::error_code ec;
  std::filesystem::remove(file, ec);
}

/// 2.2.33: what the router reports to its pool partner as "load_blocked":
/// the plan on the last sample would wait for memory held outside the
/// router. No new sample, no side effects.
void TestLoadBlockedOutside() {
  const auto file =
      std::filesystem::temp_directory_path() /
      ("router_memory_blocked_" + std::to_string(std::rand()) + ".json");
  {
    gufo::router::ResidencyOptions options;
    options.enabled = true;
    options.memory_file = file;
    auto owned = std::make_unique<ScriptedProbe>();
    ScriptedProbe* probe = owned.get();
    gufo::router::Residency residency(options, std::move(owned), {});
    std::string error;
    CHECK(residency.Init(&error));
    // Before the first sample nothing is known: not blocked.
    CHECK(residency.LoadBlockedOutside("27b", {}).empty());
    // Learn the 27B as in TestResidencyBoundsLearnedCommit (32 GB GPU).
    probe->system = Machine198(7, 35.6);
    residency.Sample({});
    residency.OnSpawn("27b");
    probe->system = Machine198(3, 1.2);
    probe->system.gpu_dedicated_used = Gb(33.6);
    ProcessMemory worker;
    worker.valid = true;
    worker.gpu_dedicated = Gb(32);
    worker.host_working_set = Gb(4);
    worker.commit = Gb(33);
    worker.gpu_committed = Gb(30);
    probe->processes[7] = worker;
    residency.Sample({{"27b", 7}});
    residency.OnUnloaded("27b", true);
    // An empty machine with room: it can load.
    probe->processes.clear();
    probe->system = Machine198(12, 45);
    residency.Sample({});
    CHECK(residency.LoadBlockedOutside("27b", {}).empty());
    if (const std::string why = residency.LoadBlockedOutside("27b", {});
        !why.empty())
      std::cerr << "unexpected: " << why << "\n";
    // Another program holds the commit: even with no worker of ours it
    // does not fit, the admission would wait and answer 507.
    probe->system = Machine198(12, 20);
    // Not sampled yet: still the old numbers.
    CHECK(residency.LoadBlockedOutside("27b", {}).empty());
    residency.Sample({});
    const std::string blocked = residency.LoadBlockedOutside("27b", {});
    CHECK(!blocked.empty());
    CHECK(blocked == residency.PlanFor("27b", {}, {}).reason);
    // A model nothing is known about needs nothing: not blocked.
    CHECK(residency.LoadBlockedOutside("unknown", {}).empty());
  }
  {
    // Without --memory-guard the router plans nothing.
    gufo::router::ResidencyOptions options;
    options.enabled = false;
    options.memory_file = file;
    auto owned = std::make_unique<ScriptedProbe>();
    ScriptedProbe* probe = owned.get();
    gufo::router::Residency residency(options, std::move(owned), {});
    std::string error;
    CHECK(residency.Init(&error));
    probe->system = Machine198(12, 20);
    residency.Sample({});
    CHECK(residency.LoadBlockedOutside("27b", {}).empty());
  }
  std::error_code ec;
  std::filesystem::remove(file, ec);
}

/// 2.2.34: a wait for memory held outside the router says what is short and
/// by how much. 23.12.: the 27B (estimate 37 + 4.5 GB, x 1.15) did not load
/// beside an idle model on a machine with 5.5-7.2 GB free host RAM; the
/// message listed the room after the eviction and read like a refusal to
/// evict, while only the host RAM was short (5.2 GB above the 2 GB reserve).
void TestWaitSaysWhatIsShort() {
  MemoryPolicy policy;
  policy.reserve_host = Gb(2);
  const MemoryNeed need = Need(42.5, 5.175);
  // The idle model is credited (21 GB GPU, 2 GB working set): GPU and
  // commit fit, 3.6 + 2 - 2 GB host do not hold 5.175 GB. Nothing is
  // evicted, since that would not make the load fit.
  SystemMemory beside = Machine198(3.6, 12);
  beside.gpu_dedicated_used = Gb(22.6);
  auto plan = PlanAdmission(beside, {Resident("idle", 21, 21, 1)}, "27b", need,
                            false, policy);
  CHECK(plan.action == Action::kWait &&
        plan.wait == AdmissionPlan::Wait::kOutside);
  CHECK(plan.evict.empty());
  CHECK(plan.reason.ends_with("; short: host 1.6 GB"));
  if (!plan.reason.ends_with("; short: host 1.6 GB"))
    std::cerr << "reason: " << plan.reason << "\n";
  // The same on the empty machine (12:59, the idle model already gone).
  plan = PlanAdmission(Machine198(5.6, 33), {}, "27b", need, false, policy);
  CHECK(plan.action == Action::kWait &&
        plan.wait == AdmissionPlan::Wait::kOutside);
  CHECK(plan.reason.ends_with("; short: host 1.6 GB"));
  CHECK(plan.reason.find("short: gpu") == std::string::npos &&
        plan.reason.find("commit 3") != std::string::npos);

  // The texts other code recognises stay: the reason, and the router's 507
  // "cannot load '<m>': <reason>" (the ComfyUI adapter's retry, the pool's
  // PartnerLoadRefused).
  CHECK(plan.reason.starts_with("not enough free memory yet (held outside "
                                "the router or still being released); "));
  const std::string message = "cannot load '27b': " + plan.reason;
  CHECK(gufo::router::comfy::IsMemoryNotFreeYet(507, "insufficient_memory",
                                                message));
  gufo::json::Value error = gufo::json::Value::object();
  error["message"] = message;
  error["type"] = "server_error";
  error["code"] = "insufficient_memory";
  gufo::json::Value body = gufo::json::Value::object();
  body["error"] = std::move(error);
  CHECK(gufo::router::PartnerLoadRefused(507, body.dump()));

  // GPU short: 12 + 5.5 GB free less the 3 GB reserve against 20 GB.
  plan = PlanAdmission(Machine(20, 10, 20), {}, "m", Need(20), false,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kWait &&
        plan.wait == AdmissionPlan::Wait::kOutside);
  CHECK(plan.reason.ends_with("; short: gpu 5.5 GB"));
  // Two at once, in the order gpu, host, commit.
  plan = PlanAdmission(Machine(20, 10, 4.5), {}, "m", Need(20), false,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
  CHECK(plan.reason.ends_with("; short: gpu 5.5 GB, host 8.5 GB"));
  if (!plan.reason.ends_with("; short: gpu 5.5 GB, host 8.5 GB"))
    std::cerr << "reason: " << plan.reason << "\n";
  // An exclusive model's wait says it as well.
  plan = PlanAdmission(Machine(20, 10, 20), {}, "m", Need(20), true,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kWait);
  CHECK(plan.reason.starts_with("exclusive, not enough free memory yet"));
  CHECK(plan.reason.ends_with("; short: gpu 5.5 GB"));
  // A load that fits says nothing about a shortage.
  plan = PlanAdmission(Machine(2, 1, 25), {}, "a", Need(20), false,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kSpawn);
  CHECK(plan.reason.find("short:") == std::string::npos);
}

void TestCommitWatchdog() {
  const MemoryPolicy policy;
  const std::vector<ResidentView> residents = {
      Resident("idle", 5, 5, 1), Resident("l1", 5, 5, 2, false, true)};
  auto action = PlanWatchdog(WithCommit(Machine(10, 1, 8), 0.8), residents,
                             {"l1"}, policy);
  CHECK(action.abort_load == "l1");
  CHECK(action.reason.find("commit memory critical") != std::string::npos);
  action = PlanWatchdog(WithCommit(Machine(10, 1, 8), 0.8),
                        {Resident("idle", 5, 5, 1)}, {}, policy);
  CHECK(action.evict == "idle");
  action = PlanWatchdog(WithCommit(Machine(10, 1, 8), 2.5), residents,
                        {"l1"}, policy);
  CHECK(action.reason.empty() && action.abort_load.empty());
  // 2.2.33: below relieve_commit (2 GB) the idle resident goes first, while
  // the load goes on; with nothing loading or busy nobody is stopped, and a
  // busy worker alone is left in peace until abort_commit.
  action = PlanWatchdog(WithCommit(Machine(10, 1, 8), 1.5), residents,
                        {"l1"}, policy);
  CHECK(action.evict == "idle" && action.abort_load.empty() &&
        action.abort_busy.empty());
  CHECK(action.reason.find("commit memory low") != std::string::npos);
  action = PlanWatchdog(WithCommit(Machine(10, 1, 8), 1.5),
                        {Resident("idle", 5, 5, 1)}, {}, policy);
  CHECK(action.reason.empty() && action.evict.empty());
  action = PlanWatchdog(WithCommit(Machine(10, 1, 8), 1.5),
                        {Resident("busy", 5, 5, 1, true)}, {}, policy);
  CHECK(action.reason.empty() && action.evict.empty() &&
        action.abort_busy.empty());
  // Of several idle residents the one holding the most commit goes.
  action = PlanWatchdog(WithCommit(Machine(30, 1, 8), 1.5),
                        {Resident("small", 5, 5, 1), Resident("big", 20, 20, 9),
                         Resident("busy", 5, 5, 5, true)},
                        {}, policy);
  CHECK(action.evict == "big");
  // Commit critical, only busy workers: the biggest one is stopped
  // (10.12.2026: H3 192 frames froze the machine with nothing else to stop).
  action = PlanWatchdog(WithCommit(Machine(10, 1, 8), 0.8),
                        {Resident("small", 5, 5, 1, true),
                         Resident("h3", 40, 40, 2, true)},
                        {}, policy);
  CHECK(action.abort_busy == "h3" && action.evict.empty() &&
        action.abort_load.empty());
  // GPU or host low alone never stops a busy worker.
  action = PlanWatchdog(Machine(10, 1, 1.0), {Resident("busy", 5, 5, 1, true)},
                        {}, policy);
  CHECK(action.abort_busy.empty());
}

void TestFactors() {
  // Estimates get the large factor, measured peaks the small one.
  MemoryBook book({});
  book.SetEstimate("a", {Gb(20), Gb(2)});
  ProcessMemory usage;
  usage.valid = true;
  usage.gpu_dedicated = Gb(30);
  usage.host_working_set = Gb(1);
  book.Observe("a", usage);
  bool exclusive = false;
  const MemoryNeed need = book.Need("a", 1.15, 1.05, &exclusive);
  CHECK(need.gpu ==
        static_cast<std::int64_t>(static_cast<double>(Gb(30)) * 1.05));
  CHECK(need.host ==
        static_cast<std::int64_t>(static_cast<double>(Gb(2)) * 1.15));
  // After a complete run the measured peak replaces the estimate.
  book.MarkComplete("a");
  const MemoryNeed learned = book.Need("a", 1.15, 1.05, &exclusive);
  CHECK(learned.host ==
        static_cast<std::int64_t>(static_cast<double>(Gb(1)) * 1.05));
}

void TestBuiltInFloor() {
  // wan2.2-fun-vace-a14b keeps both experts resident: a smaller peak
  // learned with one expert at a time (or nothing learned) never plans it
  // below gufo's floor.
  const auto floor = gufo::router::BuiltInFloor("wan2.2-fun-vace-a14b");
  CHECK(floor.has_value() && floor->gpu >= Gb(44));
  CHECK(!gufo::router::BuiltInFloor("wan2.1-vace-14b").has_value());
  // wan2.2-i2v-a14b keeps both I2V experts (2 x 15 GB FP8) resident too.
  const auto i2v_floor = gufo::router::BuiltInFloor("wan2.2-i2v-a14b");
  CHECK(i2v_floor.has_value() && i2v_floor->gpu >= Gb(40) &&
        i2v_floor->gpu < floor->gpu);
  MemoryBook book({});
  book.SetFloor("wan2.2-fun-vace-a14b", *floor);
  bool exclusive = true;
  MemoryNeed need = book.Need("wan2.2-fun-vace-a14b", 1.15, 1.05, &exclusive);
  CHECK(!exclusive);  // a floor is a known need, not "unknown -> alone"
  CHECK(need.gpu == floor->gpu && need.host == floor->host);
  ProcessMemory usage;
  usage.valid = true;
  usage.gpu_dedicated = Gb(25);
  usage.host_working_set = Gb(1);
  book.Observe("wan2.2-fun-vace-a14b", usage);
  book.MarkComplete("wan2.2-fun-vace-a14b");
  need = book.Need("wan2.2-fun-vace-a14b", 1.15, 1.05, &exclusive);
  CHECK(need.gpu == floor->gpu);
  CHECK(need.dedicated == 0);  // the old split no longer holds
  // A larger measured peak wins over the floor.
  usage.gpu_dedicated = Gb(50);
  book.Observe("wan2.2-fun-vace-a14b", usage);
  need = book.Need("wan2.2-fun-vace-a14b", 1.0, 1.0, &exclusive);
  CHECK(need.gpu == Gb(50));
}

void TestMemoryBook() {
  const auto file =
      std::filesystem::temp_directory_path() /
      ("router_memory_test_" + std::to_string(std::rand()) + ".json");
  {
    MemoryBook book(file);
    std::string error;
    CHECK(book.Load(&error));
    bool exclusive = false;
    book.Need("unknown", 1.15, 1.05, &exclusive);
    CHECK(exclusive);
    book.SetEstimate("a", {Gb(10), Gb(2)});
    MemoryNeed need = book.Need("a", 1.0, 1.0, &exclusive);
    CHECK(!exclusive && need.gpu == Gb(10));
    ProcessMemory usage;
    usage.valid = true;
    usage.gpu_dedicated = Gb(12);
    usage.gpu_shared = Gb(1);
    usage.host_working_set = Gb(1);
    usage.host_peak_working_set = Gb(3);
    CHECK(book.Observe("a", usage));
    need = book.Need("a", 1.0, 1.0, &exclusive);
    CHECK(need.gpu == Gb(13) && need.host == Gb(3));
    usage.gpu_dedicated = Gb(12.1);
    CHECK(!book.Observe("a", usage));  // below the 256 MiB step
    book.SetExclusive("h3", true);
    book.SetEstimate("h3", {Gb(45), Gb(13)});
    CHECK(book.Save(&error));
  }
  {
    MemoryBook book(file);
    std::string error;
    CHECK(book.Load(&error));
    bool exclusive = false;
    const MemoryNeed need = book.Need("a", 1.0, 1.0, &exclusive);
    CHECK(need.gpu > Gb(13.05) && need.gpu < Gb(13.15));
    book.Need("h3", 1.0, 1.0, &exclusive);
    CHECK(exclusive);
  }
  std::error_code ignored;
  std::filesystem::remove(file, ignored);
}

// A BIOS split change (32 -> 48 GiB dedicated): the peak learned with 32 GiB,
// whose shared spill now fits into dedicated memory, stops counting that
// spill as host RAM; the old peak stays in the file and returns with 32 GiB.
void TestLayoutChange() {
  const auto file =
      std::filesystem::temp_directory_path() /
      ("router_memory_layout_" + std::to_string(std::rand()) + ".json");
  {
    // A file from before layouts were recorded (the 27B on 31.10.).
    std::ofstream(file)
        << R"({"version":1,"models":{"llm":{"estimate_gpu_gb":35.5,)"
           R"("estimate_host_gb":6.5,"learned_gpu_gb":36,"learned_host_gb":8.3,)"
           R"("learned_shared_gb":6.2,"learned_at":"x","learned_complete":true},)"
           R"("small":{"learned_gpu_gb":4,"learned_host_gb":1,)"
           R"("learned_shared_gb":0,"learned_at":"y","learned_complete":true}}})";
  }
  bool exclusive = false;
  {
    MemoryBook book(file);
    std::string error;
    CHECK(book.Load(&error));
    book.SetLayout(Gb(48));
    MemoryNeed need = book.Need("llm", 1.15, 1.0, &exclusive);
    CHECK(need.gpu == Gb(36));
    CHECK(need.host > Gb(2.05) && need.host < Gb(2.15));  // 8.3 - 6.2
    CHECK(need.shared == 0);
    // No spill: the peak counts as learned with 48 GiB, unchanged.
    need = book.Need("small", 1.0, 1.0, &exclusive);
    CHECK(need.gpu == Gb(4) && need.host == Gb(1));
    CHECK(book.Get("small").learned_layout_gb == 48);
    // Learning with 48 GiB starts afresh and does not keep the old host peak.
    ProcessMemory usage;
    usage.valid = true;
    usage.gpu_dedicated = Gb(1);
    usage.host_working_set = Gb(0.5);
    CHECK(book.Observe("llm", usage));
    // A partial peak of the new layout keeps the derived need, not the
    // (larger) estimate.
    need = book.Need("llm", 1.15, 1.0, &exclusive);
    CHECK(need.gpu == Gb(36));
    CHECK(need.host > Gb(2.05) && need.host < Gb(2.15));
    usage.gpu_dedicated = Gb(36);
    usage.host_working_set = Gb(2.5);
    CHECK(book.Observe("llm", usage));
    book.MarkComplete("llm");
    need = book.Need("llm", 1.0, 1.0, &exclusive);
    CHECK(need.host == Gb(2.5));
    CHECK(book.Save(&error));
  }
  {
    MemoryBook book(file);
    std::string error;
    CHECK(book.Load(&error));
    const MemoryBook::Record record = book.Get("llm");
    CHECK(record.learned_layout_gb == 48);
    CHECK(record.other_layouts.count(0) == 1);
    CHECK(record.other_layouts.count(0) == 1 &&
          record.other_layouts.at(0).need.host > Gb(8.25));
    // Back to 32 GiB: the 48 GiB peak is kept, the unknown-layout one is
    // used (largest layout not above 32).
    book.SetLayout(Gb(32));
    const MemoryNeed need = book.Need("llm", 1.0, 1.0, &exclusive);
    CHECK(need.host > Gb(8.25));
    CHECK(book.Get("llm").other_layouts.count(48) == 1);
  }
  std::error_code ignored;
  std::filesystem::remove(file, ignored);
}

void TestPresetHintsAndIdleOverride() {
  const auto dir = std::filesystem::temp_directory_path();
  const auto file = dir / "router_memory_test_preset.ini";
  const auto exe = dir / "router_memory_test_fake.exe";
  {
    std::ofstream(exe) << "x";
  }
  {
    std::ofstream out(file);
    out << "[external/a]\ncommand = " << exe.string()
        << "\nmodel = m\nrouter-gpu-gb = 19.5\nrouter-host-gb = 3\n"
           "router-exclusive = true\nrouter-idle-seconds = 60\n"
           "router-load-fair-seconds = 300\n";
  }
  std::vector<gufo::router::PresetModel> models;
  std::string error;
  CHECK(gufo::router::LoadPreset(file, {}, &models, &error));
  CHECK(models.size() == 1);
  if (models.size() == 1) {
    const auto& model = models[0];
    CHECK(model.hints.gpu_gb == 19.5 && model.hints.host_gb == 3.0);
    CHECK(model.hints.exclusive == 1 && model.hints.idle_seconds == 60);
    CHECK(model.hints.load_fair_seconds == 300);
    for (const auto& arg : model.argv) {
      CHECK(arg.find("router") == std::string::npos);
    }
    // Idle override: 60 s for this model although the router default is 300.
    auto now = std::make_shared<Clock::time_point>();
    gufo::router::RegistryOptions options;
    options.max_active = 0;
    options.idle_timeout = std::chrono::seconds(300);
    gufo::router::Registry registry(models, options, [now] { return *now; });
    registry.MarkReady("a");
    *now += std::chrono::seconds(59);
    CHECK(registry.DueIdleUnloads().empty());
    *now += std::chrono::seconds(2);
    CHECK(registry.DueIdleUnloads().size() == 1);
    const auto residents = registry.Residents();
    CHECK(residents.size() == 1 &&
          residents[0].idle_timeout == std::chrono::seconds(60));
  }
  {
    std::ofstream out(file);
    out << "[external/a]\ncommand = " << exe.string() << "\nrouter-bogus = 1\n";
  }
  CHECK(!gufo::router::LoadPreset(file, {}, &models, &error));
  CHECK(error.find("router-bogus") != std::string::npos);
  {
    std::ofstream out(file);
    out << "[external/a]\ncommand = " << exe.string()
        << "\nrouter-load-fair-seconds = -5\n";
  }
  CHECK(!gufo::router::LoadPreset(file, {}, &models, &error));
  CHECK(error.find("router-load-fair-seconds") != std::string::npos);
  {
    std::ofstream out(file);
    out << "[external/a]\ncommand = " << exe.string() << "\nmodel = m\n";
  }
  CHECK(gufo::router::LoadPreset(file, {}, &models, &error));
  CHECK(models.size() == 1 && models[0].hints.load_fair_seconds == -1);
  std::error_code ignored;
  std::filesystem::remove(file, ignored);
  std::filesystem::remove(exe, ignored);
}

}  // namespace

void TestWaitKinds() {
  // 2.2.3: every wait names its kind; busy and loading blockers by name.
  using Wait = AdmissionPlan::Wait;
  const std::vector<ResidentView> busy = {
      Resident("27b", 20, 20, 10, /*busy=*/true)};
  auto plan = PlanAdmission(Machine(22, 1, 20), busy, "image", Need(34.5),
                            false, MemoryPolicy{});
  CHECK(plan.action == Action::kWait && plan.wait == Wait::kBusy);
  CHECK(plan.blocked_by == "27b (busy)");
  CHECK(plan.reason.find("27b (busy)") != std::string::npos);
  // Busy and loading together: both named, the idle one is kept.
  const std::vector<ResidentView> mixed = {
      Resident("chat", 10, 10, 10, true), Resident("idle", 5, 5, 1),
      Resident("tts", 10, 4, 5, false, /*loading=*/true)};
  plan = PlanAdmission(Machine(26, 5, 20), mixed, "big", Need(30), false,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kWait && plan.wait == Wait::kBusy);
  CHECK(plan.blocked_by.find("chat (busy)") != std::string::npos);
  CHECK(plan.blocked_by.find("tts (loading)") != std::string::npos);
  CHECK(plan.blocked_by.find("idle") == std::string::npos);
  CHECK(plan.evict.empty());
  // Idle blocker: evicted as before, no wait.
  plan = PlanAdmission(Machine(22, 1, 20), {Resident("27b", 20, 20, 10)},
                       "image", Need(34.5), false, MemoryPolicy{});
  CHECK(plan.action == Action::kEvict && plan.wait == Wait::kNone);
  // Exclusive candidate behind a busy model, and a busy exclusive resident.
  plan = PlanAdmission(Machine(12, 1, 20),
                       {Resident("a", 5, 5, 1), Resident("b", 5, 5, 2, true)},
                       "h3", Need(45), true, MemoryPolicy{});
  CHECK(plan.wait == Wait::kBusy && plan.blocked_by == "b (busy)");
  ResidentView h3 = Resident("h3", 45, 30, 1, true);
  h3.exclusive = true;
  plan = PlanAdmission(Machine(32, 13, 10), {h3}, "tts", Need(1), false,
                       MemoryPolicy{});
  CHECK(plan.wait == Wait::kBusy && plan.blocked_by == "h3 (busy)");
  // Memory held outside the router, also for an exclusive candidate.
  plan = PlanAdmission(Machine(20, 10, 10), {}, "image", Need(30), false,
                       MemoryPolicy{});
  CHECK(plan.wait == Wait::kOutside && plan.blocked_by.empty());
  plan = PlanAdmission(Machine(20, 10, 10), {}, "h3", Need(30), true,
                       MemoryPolicy{});
  CHECK(plan.wait == Wait::kOutside);
}

void TestUnmeasuredIdleEvictedInsteadOfOutsideWait() {
  // An idle resident without a sample is credited nothing: before 2.2.3 the
  // load waited for "memory held outside the router" (507 after 45 s)
  // while our own idle worker held it. Now it is evicted first.
  ResidentView unknown = Resident("old", 20, 0, 10);
  unknown.current.valid = false;
  auto plan = PlanAdmission(Machine(30, 10, 10), {unknown}, "image", Need(30),
                            false, MemoryPolicy{});
  CHECK(plan.action == Action::kEvict);
  CHECK(plan.evict.size() == 1 && plan.evict[0] == "old");
  CHECK(plan.reason.find("no memory sample") != std::string::npos);
  plan = PlanAdmission(Machine(30, 10, 10), {unknown}, "h3", Need(30), true,
                       MemoryPolicy{});
  CHECK(plan.action == Action::kEvict && plan.evict[0] == "old");
  // A measured idle resident whose memory would not be enough stays.
  plan = PlanAdmission(Machine(30, 10, 10), {Resident("small", 2, 2, 10)},
                       "image", Need(30), false, MemoryPolicy{});
  CHECK(plan.action == Action::kWait &&
        plan.wait == AdmissionPlan::Wait::kOutside && plan.evict.empty());
}

void TestMemoryWaitClock() {
  using Wait = AdmissionPlan::Wait;
  const auto t0 = Clock::time_point{} + std::chrono::hours(1);
  const auto at = [t0](int s) { return t0 + std::chrono::seconds(s); };
  AdmissionPlan busy;
  busy.action = Action::kWait;
  busy.wait = Wait::kBusy;
  busy.blocked_by = "27b (busy)";
  AdmissionPlan outside = busy;
  outside.wait = Wait::kOutside;
  outside.blocked_by.clear();
  AdmissionPlan release = busy;
  release.wait = Wait::kRelease;
  AdmissionPlan evict;
  evict.action = Action::kEvict;
  const MemoryWaitLimits limits;  // busy 60 s, outside 45 s
  {
    MemoryWaitClock clock;
    CHECK(clock.Next(busy, at(0), limits) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(busy, at(59), limits) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(busy, at(60), limits) == MemoryWaitVerdict::kGiveUpBusy);
  }
  {
    // Progress (an eviction) restarts the busy bound; a release wait
    // neither counts nor resets.
    MemoryWaitClock clock;
    CHECK(clock.Next(busy, at(0), limits) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(evict, at(50), limits) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(busy, at(55), limits) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(release, at(100), limits) ==
          MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(busy, at(114), limits) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(busy, at(115), limits) == MemoryWaitVerdict::kGiveUpBusy);
  }
  {
    // Outside memory keeps its own (45 s) bound and 507.
    MemoryWaitClock clock;
    CHECK(clock.Next(outside, at(0), limits) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(busy, at(10), limits) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(outside, at(20), limits) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(outside, at(65), limits) ==
          MemoryWaitVerdict::kGiveUpOutside);
  }
  {
    // --memory-wait-seconds 0: busy waits only end at the load timeout.
    MemoryWaitLimits unbounded;
    unbounded.busy = std::chrono::seconds(0);
    MemoryWaitClock clock;
    CHECK(clock.Next(busy, at(0), unbounded) == MemoryWaitVerdict::kContinue);
    CHECK(clock.Next(busy, at(3600), unbounded) ==
          MemoryWaitVerdict::kContinue);
  }
}

void TestLoadWaitBook() {
  // 2.2.4 (18.11. 17:48): wan2.1-vace-14b waits for the busy 27B; relayed
  // pool requests of the 27B make way until the load starts or the wait
  // lingered out.
  const auto at = [](int s) {
    return Clock::time_point{} + std::chrono::seconds(s);
  };
  ResidentView h3 = Resident("27b", 20, 20, 10, /*busy=*/true);
  const AdmissionPlan busy = PlanAdmission(
      Machine(22, 1, 20), {h3}, "vace", Need(40), /*exclusive=*/true,
      MemoryPolicy{});
  CHECK(busy.wait == AdmissionPlan::Wait::kBusy);
  CHECK(busy.blocker_ids == std::vector<std::string>{"27b"});
  LoadWaitBook book;
  CHECK(book.WaitingFor("27b", at(0)).empty());
  book.Note("vace", busy, at(0));
  CHECK(book.WaitingFor("27b", at(1)) == "vace");
  CHECK(book.WaitingFor("other", at(1)).empty());
  CHECK(book.WaitingFor("vace", at(1)).empty());
  // Evict or release plans keep the wait; it refreshes on each busy plan.
  AdmissionPlan evict;
  evict.action = Action::kEvict;
  evict.evict = {"27b"};
  book.Note("vace", evict, at(100));
  CHECK(book.WaitingFor("27b", at(110)) == "vace");
  CHECK(book.WaitingFor("27b", at(120)).empty());  // lingered out
  book.Note("vace", busy, at(200));
  CHECK(book.WaitingFor("27b", at(200 + 119)) == "vace");
  // The load starts: the 27B takes partner work again.
  AdmissionPlan spawn;
  spawn.action = Action::kSpawn;
  book.Note("vace", spawn, at(201));
  CHECK(book.WaitingFor("27b", at(202)).empty());
  // Several blockers (non-exclusive load behind a busy and a loading one);
  // Clear ends the wait (gave up for memory held outside).
  const AdmissionPlan mixed = PlanAdmission(
      Machine(26, 5, 20),
      {Resident("chat", 10, 10, 10, true), Resident("idle", 5, 5, 1),
       Resident("tts", 10, 4, 5, false, /*loading=*/true)},
      "big", Need(30), false, MemoryPolicy{});
  CHECK(mixed.wait == AdmissionPlan::Wait::kBusy);
  book.Note("big", mixed, at(300));
  CHECK(book.WaitingFor("chat", at(301)) == "big");
  CHECK(book.WaitingFor("tts", at(301)) == "big");
  CHECK(book.WaitingFor("idle", at(301)).empty());
  book.Clear("big");
  CHECK(book.WaitingFor("chat", at(302)).empty());
  // Outside waits name no blocker and record nothing.
  const AdmissionPlan outside = PlanAdmission(
      Machine(20, 10, 10), {}, "image", Need(30), false, MemoryPolicy{});
  CHECK(outside.wait == AdmissionPlan::Wait::kOutside);
  CHECK(outside.blocker_ids.empty());
  book.Note("image", outside, at(400));
  CHECK(book.WaitingFor("chat", at(401)).empty());
}

void TestLoadFairness() {
  // 2.2.9 (Regie 19.11. 09:57): minimax-h3 waits for the busy 27B; with
  // router-load-fair-seconds = W the 27B takes no new requests for W, then
  // W normally again, and so on, counted from the start of the wait.
  using gufo::router::LoadFairHold;
  const auto at = [](int s) {
    return Clock::time_point{} + std::chrono::seconds(s);
  };
  const std::chrono::seconds w(300);
  CHECK(LoadFairHold(at(0), at(0), w));
  CHECK(LoadFairHold(at(0), at(299), w));
  CHECK(!LoadFairHold(at(0), at(300), w));  // the 27B's turn
  CHECK(!LoadFairHold(at(0), at(599), w));
  CHECK(LoadFairHold(at(0), at(600), w));  // the load's turn again
  CHECK(!LoadFairHold(at(0), at(900), w));
  CHECK(!LoadFairHold(at(0), at(10), std::chrono::seconds(0)));  // off
  CHECK(!LoadFairHold(at(0), at(10), std::chrono::seconds(-1)));
  CHECK(!LoadFairHold(at(20), at(10), w));  // clock before the wait

  ResidentView chat = Resident("27b", 20, 20, 10, /*busy=*/true);
  const AdmissionPlan busy = PlanAdmission(
      Machine(22, 1, 20), {chat}, "h3", Need(40), /*exclusive=*/true,
      MemoryPolicy{});
  CHECK(busy.wait == AdmissionPlan::Wait::kBusy);
  LoadWaitBook book;
  CHECK(!book.WaitingSince("27b", at(0)).has_value());
  book.Note("h3", busy, at(10));
  CHECK(book.WaitingSince("27b", at(11)) == at(10));
  CHECK(!book.WaitingSince("other", at(11)).has_value());
  CHECK(!book.WaitingSince("h3", at(11)).has_value());
  // The admission plans every 500 ms: the start stays, the wait is active.
  for (int s = 11; s <= 70; ++s)
    book.Note("h3", busy, at(s));
  CHECK(book.WaitingSince("27b", at(71)) == at(10));
  // Gave up (503 memory_busy) and waits for the job's retry: nothing
  // would take the memory, so the 27B is not held (relayed partner work
  // still makes way, WaitingFor, as in 2.2.4).
  CHECK(!book.WaitingSince("27b", at(75)).has_value());
  CHECK(book.WaitingFor("27b", at(75)) == "h3");
  // The retry within the linger keeps the start: the phases go on.
  book.Note("h3", busy, at(160));
  CHECK(book.WaitingSince("27b", at(161)) == at(10));
  // The 27B became idle: the admission evicts it and waits for the
  // release; still loading, still active.
  AdmissionPlan evict;
  evict.action = Action::kEvict;
  evict.evict = {"27b"};
  book.Note("h3", evict, at(164));
  CHECK(book.WaitingSince("27b", at(168)) == at(10));
  // The load starts: no hold any more.
  AdmissionPlan spawn;
  spawn.action = Action::kSpawn;
  book.Note("h3", spawn, at(170));
  CHECK(!book.WaitingSince("27b", at(171)).has_value());
  // A new wait after the linger starts its own phases.
  book.Note("h3", busy, at(1000));
  book.Note("h3", busy, at(1200));  // until was 1120: lingered out
  CHECK(book.WaitingSince("27b", at(1201)) == at(1200));
  // Two loads wait for the 27B: the earlier start counts.
  book.Note("vace", busy, at(1201));
  CHECK(book.WaitingSince("27b", at(1203)) == at(1200));
  book.Clear("h3");
  CHECK(book.WaitingSince("27b", at(1203)) == at(1201));
}

int main() {
  TestEmptyFits();
  TestBuiltInFloor();
  TestCoResidency();
  TestEvictsForLargeModel();
  TestLruOrder();
  TestBusyNeverEvicted();
  TestIdleKeptWhileBusyBlocks();
  TestLoadingOwesMemory();
  TestUnmeasuredResidentCountsFullNeed();
  TestExclusiveCandidate();
  TestExclusiveResident();
  TestWaitWhenMemoryHeldOutside();
  TestHostLimit();
  TestSpillCountsAgainstHost();
  TestOwnSharedIsNoSpill();
  TestReload27bAfterIdleUnload();
  TestWatchdog();
  TestCommitLimit();
  TestGpuChargedToCommit();
  TestCommitLearned();
  TestIdleWorkerEvictedForCommit();
  TestCommitWatchdog();
  TestBoundWorkerCommit();
  TestRepairCommit();
  TestAloneNeedsMeasuredCommit();
  TestCompleteCommitWithoutFactor();
  TestResidencyBoundsLearnedCommit();
  TestLoadBlockedOutside();
  TestWaitSaysWhatIsShort();
  TestFactors();
  TestMemoryBook();
  TestLayoutChange();
  TestPresetHintsAndIdleOverride();
  TestWaitKinds();
  TestUnmeasuredIdleEvictedInsteadOfOutsideWait();
  TestMemoryWaitClock();
  TestLoadWaitBook();
  TestLoadFairness();
  if (failures != 0) {
    std::cerr << failures << " router memory checks failed.\n";
    return 1;
  }
  std::cout << "All router memory tests passed.\n";
  return 0;
}
