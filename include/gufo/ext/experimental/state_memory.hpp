#pragma once

// gufo-studio-windows: eager stand-in for upstream's demand-mapped state memory
// (gufo/ext/experimental/state_memory.hpp: mem::SessionState, mem::Region,
// mem::StateAccount, mem::DemandMapped, mem::ScratchArena, mem::PagePark,
// mem::RestorePlan, mem::MemGetInfo, mem::FitSessions). This fork has no
// demand-mapped state (upstream #1251/#1308/#1333, #952 transient pass
// scratch, shared state pages), so:
//   - every declared buffer is allocated whole and zeroed when the session is
//     created, and the region calls an engine makes before writes and restores
//     have nothing to do (a session takes its full context of K/V at once, so
//     presets must keep a bounded `context`);
//   - there is no scratch arena (Reserve() is null): engines then run every
//     pass at their narrow width, as upstream does without demand mapping;
//   - there is no page park: restores load every row, nothing is shared.
// Shared by the upstream engines the fork carries (inkling2, the qwen4exp
// engine of Qwen4-35B-A3B), so they agree on one definition of these types.
// KI-unterstuetzt (Claude Code).

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <gufo/ext/platform/os_info.hpp>
#include <gufo/ext/state.hpp>

namespace gufo::mem {

/// Upstream's state page size (2 MiB).
inline constexpr std::size_t kPageBytes = std::size_t{2} << 20;

/// Never demand-mapped in this fork.
[[nodiscard]] inline bool DemandMapped() noexcept { return false; }

/// hipMemGetInfo. Upstream subtracts state promised to sessions but not
/// mapped yet; here every session maps its whole state when it is created.
[[nodiscard]] inline hipError_t MemGetInfo(std::size_t* free_bytes,
                                           std::size_t* total_bytes) {
  return hipMemGetInfo(free_bytes, total_bytes);
}

/// Host memory a new allocation can take (the OS's available memory).
[[nodiscard]] inline std::uint64_t HostAvailableBytes() {
  return gufo::platform::AvailableMemoryBytes();
}

/// Upstream keeps this much host memory free for the rest of the system
/// (configurable host reserve). Only demand-mapped paths read it, which this
/// fork does not take; 2 GiB matches the fork's build/serve floor.
[[nodiscard]] inline std::uint64_t HostFreeFloorBytes() {
  return std::uint64_t{2} << 30;
}

/// How `sessions` sessions of `session_bytes` each fit in `capacity` (upstream
/// src/runtime/mem/account.cpp). Without demand mapping `demand_bytes` is 0,
/// so the answer is kFits or kRefused.
struct SessionFit {
  enum class Kind {
    kFits,
    kShared,
    kRefused,
  };
  Kind kind{Kind::kFits};
  std::size_t full_sessions{0};
  std::size_t cap_bytes{0};
};

[[nodiscard]] inline SessionFit FitSessions(std::size_t sessions,
                                            std::size_t session_bytes,
                                            std::size_t demand_bytes,
                                            std::size_t capacity) noexcept {
  SessionFit fit;
  if (session_bytes == 0 || sessions == 0)
    return fit;
  fit.full_sessions = capacity / session_bytes;
  if (sessions <= fit.full_sessions)
    return fit;
  fit.kind = SessionFit::Kind::kRefused;
  demand_bytes = demand_bytes < session_bytes ? demand_bytes : session_bytes;
  const std::size_t fixed = session_bytes - demand_bytes;
  if (demand_bytes == 0 || fit.full_sessions == 0 ||
      (fixed != 0 && sessions > capacity / fixed))
    return fit;
  const std::size_t held = fit.full_sessions * session_bytes;
  const std::size_t fixed_all = sessions * fixed;
  if (held < fixed_all || held - fixed_all < demand_bytes)
    return fit;
  fit.kind = SessionFit::Kind::kShared;
  fit.cap_bytes = held - fixed_all;
  return fit;
}

/// Upstream charges demand-mapped pages to a session's account; with whole
/// allocations there is nothing to charge, so sessions have none (null).
class StateAccount {};

class SharedPage;

/// A buffer allocated whole: every row is backed from the start, nothing is
/// shared with checkpoints, so writes and restores need no preparation.
class Region {
public:
  Region() = default;
  explicit Region(const RegionShape& shape) : shape_(shape) {}

  [[nodiscard]] const RegionShape& shape() const noexcept { return shape_; }
  [[nodiscard]] bool demand_mapped() const noexcept { return false; }
  [[nodiscard]] bool Ensure(std::size_t, std::string* = nullptr) {
    return true;
  }
  [[nodiscard]] bool EnsureAhead(std::size_t) { return true; }
  /// Upstream backs rows ahead of the frontier on the page pool's thread.
  void MapAhead(std::size_t) noexcept {}
  [[nodiscard]] bool PrepareWrite(std::size_t, std::size_t, std::size_t,
                                  std::string* = nullptr) {
    return true;
  }
  [[nodiscard]] std::vector<bool> Restore(
      std::span<const std::shared_ptr<SharedPage>>, std::size_t) {
    return {};
  }
  [[nodiscard]] bool SettleRemaps(std::string* = nullptr) { return true; }
  [[nodiscard]] std::size_t shared_pages() const { return 0; }

private:
  RegionShape shape_{};
};

/// Upstream parks the pages a checkpoint shares; this fork shares none.
class PagePark {
public:
  [[nodiscard]] static std::shared_ptr<PagePark> ForDevice(int) {
    return nullptr;
  }
};

/// Upstream maps a checkpoint's complete pages into a region on restore;
/// here regions are never demand-mapped, so nothing is ever adopted and the
/// caller loads every row.
class RestorePlan {
public:
  RestorePlan(Region&, PagePark*) {}
  void Add(std::size_t, std::span<const std::byte>) {}
  [[nodiscard]] std::vector<bool> Apply(std::size_t) { return {}; }
};

/// Upstream's wide-pass scratch whose transient pages are mapped only while a
/// wide pass runs (#952). Reserve() is null here, as upstream's is where
/// device memory is not demand-mapped: callers then keep every pass narrow.
class ScratchArena {
public:
  [[nodiscard]] static std::unique_ptr<ScratchArena> Reserve(std::size_t,
                                                             std::string*) {
    return nullptr;
  }
  [[nodiscard]] void* Take(std::size_t, std::size_t, std::string* error) {
    if (error)
      *error = "no scratch arena in this build";
    return nullptr;
  }
  [[nodiscard]] bool MapResident(const void*, std::size_t, std::string*) {
    return false;
  }
  /// Upstream #1928 carves transient sets per pass width; with no arena
  /// there is only set 0.
  std::size_t StartSet() { return 0; }
  [[nodiscard]] std::size_t transient_bytes(std::size_t) const noexcept {
    return 0;
  }
  [[nodiscard]] std::size_t transient_bytes() const noexcept { return 0; }
  [[nodiscard]] std::size_t resident_bytes() const noexcept { return 0; }
  [[nodiscard]] bool transient_mapped() const noexcept { return false; }
  [[nodiscard]] std::size_t mapped_set() const noexcept { return 0; }
  [[nodiscard]] bool MapTransient(std::string* error, std::size_t = 0) {
    if (error)
      *error = "no scratch arena in this build";
    return false;
  }
  void ReleaseTransient() noexcept {}
  void FinishRelease() noexcept {}

  static constexpr std::size_t kPage = kPageBytes;

private:
  ScratchArena() = default;
};

class SessionState {
public:
  [[nodiscard]] static std::unique_ptr<SessionState> Create(
      const StateDeclaration& declaration, std::string* error,
      bool /*charged*/ = true) {
    std::unique_ptr<SessionState> s(new SessionState());
    const auto& buffers = declaration.buffers();
    s->data_.assign(buffers.size(), nullptr);
    s->regions_.assign(buffers.size(), nullptr);
    for (StateBufferId id = 0; id < buffers.size(); ++id) {
      const std::size_t bytes = declaration.Bytes(id, StateBytes::kSize);
      void* p = nullptr;
      hipError_t e = hipMalloc(&p, bytes);
      if (e == hipErrorOutOfMemory) {
        (void)hipGetLastError();
        std::fprintf(stderr,
                     "gufo: session state of %zu bytes ran out of device "
                     "memory; falling back to managed memory\n",
                     bytes);
        e = hipMallocManaged(&p, bytes, hipMemAttachGlobal);
        if (e == hipSuccess)
          (void)hipMemAdvise(p, bytes, hipMemAdviseSetCoarseGrain, 0);
      }
      if (e != hipSuccess || p == nullptr) {
        (void)hipGetLastError();
        if (error)
          *error = "cannot allocate " + std::to_string(bytes) +
                   " bytes of session state: " + hipGetErrorString(e);
        return nullptr;
      }
      s->data_[id] = p;
      s->allocated_bytes_ += bytes;
      if (hipMemset(p, 0, bytes) != hipSuccess) {
        (void)hipGetLastError();
        if (error)
          *error = "cannot clear session state";
        return nullptr;
      }
      if (buffers[id].kind != StateKind::kFixed)
        s->regions_[id] = std::make_shared<Region>(buffers[id].shape);
    }
    if (hipDeviceSynchronize() != hipSuccess) {
      (void)hipGetLastError();
      if (error)
        *error = "cannot clear session state";
      return nullptr;
    }
    return s;
  }
  ~SessionState() {
    for (void* p : data_)
      if (p)
        (void)hipFree(p);
  }
  SessionState(const SessionState&) = delete;
  SessionState& operator=(const SessionState&) = delete;

  [[nodiscard]] void* data(StateBufferId id) const { return data_.at(id); }
  template<typename T>
  [[nodiscard]] T* data(StateBufferId id) const {
    return static_cast<T*>(data(id));
  }
  [[nodiscard]] const std::shared_ptr<Region>& region(StateBufferId id) const {
    return regions_.at(id);
  }
  [[nodiscard]] const std::shared_ptr<StateAccount>& account() const noexcept {
    return account_;
  }
  [[nodiscard]] std::size_t allocated_bytes() const noexcept {
    return allocated_bytes_;
  }

private:
  SessionState() = default;

  std::shared_ptr<StateAccount> account_;
  std::vector<void*> data_;
  std::vector<std::shared_ptr<Region>> regions_;
  std::size_t allocated_bytes_{0};
};

}  // namespace gufo::mem
