#include "src/models/qwen4_35b_a3b/kernels/rocm/expert_stream.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <system_error>

namespace gufo::models::qwen4_35b_a3b::rocm {
namespace {

void SetError(std::string* error_msg, std::string message) {
  if (error_msg != nullptr)
    *error_msg = std::move(message);
}

}  // namespace

bool EagerStaging() noexcept {
  static const bool eager = [] {
    const char* env = std::getenv("GUFO_FLASH_NEXT_EAGER_STAGING");
    return env != nullptr && env[0] == '1';
  }();
  return eager;
}

std::unique_ptr<ExpertStream> ExpertStream::Create(
    std::vector<Layer> layers, std::uint32_t num_experts, std::uint32_t slots,
    std::uint32_t max_misses, std::uint32_t threads, std::string* error_msg) {
  if (layers.empty() || num_experts == 0 || slots == 0 || slots > num_experts ||
      max_misses == 0 || threads == 0) {
    SetError(error_msg, "invalid expert stream configuration");
    return nullptr;
  }
  std::unique_ptr<ExpertStream> s(new ExpertStream());
  s->num_experts_ = num_experts;
  // Tuning knobs for measurements: recency ticks per counted use (in
  // tokens) and the Map() calls between halvings of the counts.
  if (const char* env = std::getenv("GUFO_FLASH_NEXT_LFU_TOKENS"))
    s->use_ticks_ = std::strtoull(env, nullptr, 10);
  if (const char* env = std::getenv("GUFO_FLASH_NEXT_AGE_MAPS"))
    s->age_maps_ = std::max<std::uint32_t>(
        1, static_cast<std::uint32_t>(std::strtoul(env, nullptr, 10)));
  s->slots_ = slots;
  s->max_misses_ = max_misses;
  std::uint64_t set_bytes = 0;
  for (const auto& layer : layers) {
    std::uint64_t bytes = 0;
    for (const auto& tensor : layer.tensors) {
      if (!platform::FileValid(tensor.file) || tensor.pool == nullptr ||
          tensor.expert_bytes == 0) {
        SetError(error_msg, "incomplete expert stream layer");
        return nullptr;
      }
      bytes += tensor.expert_bytes;
    }
    set_bytes = std::max(set_bytes, bytes);
  }
  s->staging_bytes_ = static_cast<std::size_t>(set_bytes) * max_misses;
  // The prefetch staging (as large as staging_) is pinned on the first
  // Prefetch() call: prefetch is off by default, and pinned host memory is
  // part of the worker's working set from the moment it is allocated.
  if (hipHostMalloc(reinterpret_cast<void**>(&s->staging_), s->staging_bytes_,
                    hipHostMallocDefault) != hipSuccess ||
      hipEventCreateWithFlags(&s->staging_done_, hipEventDisableTiming) !=
          hipSuccess ||
      hipEventCreateWithFlags(&s->prefetch_done_, hipEventDisableTiming) !=
          hipSuccess) {
    (void)hipGetLastError();
    SetError(error_msg, "cannot allocate expert staging");
    return nullptr;
  }
  // GUFO_FLASH_NEXT_EAGER_STAGING=1 pins it up front as before (A/B runs).
  if (EagerStaging() &&
      hipHostMalloc(reinterpret_cast<void**>(&s->prefetch_staging_),
                    s->staging_bytes_, hipHostMallocDefault) != hipSuccess) {
    (void)hipGetLastError();
    SetError(error_msg, "cannot allocate expert prefetch staging");
    return nullptr;
  }
  s->state_.resize(layers.size());
  for (auto& state : s->state_) {
    state.slot_of.assign(num_experts, -1);
    state.expert_in.assign(slots, -1);
    state.used.assign(slots, 0);
    state.uses.assign(num_experts, 0);
  }
  s->layers_ = std::move(layers);
  for (std::uint32_t i = 0; i < threads; ++i)
    s->workers_.emplace_back([raw = s.get()] { raw->Worker(); });
  return s;
}

ExpertStream::~ExpertStream() {
  if (!profile_path_.empty())
    (void)SaveProfile(profile_path_);
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  work_.notify_all();
  for (auto& worker : workers_)
    worker.join();
  if (staging_done_ != nullptr) {
    (void)hipEventSynchronize(staging_done_);
    (void)hipEventDestroy(staging_done_);
  }
  if (staging_ != nullptr)
    (void)hipHostFree(staging_);
  if (prefetch_done_ != nullptr) {
    (void)hipEventSynchronize(prefetch_done_);
    (void)hipEventDestroy(prefetch_done_);
  }
  if (prefetch_staging_ != nullptr)
    (void)hipHostFree(prefetch_staging_);
}

void ExpertStream::Worker() {
  for (;;) {
    Job job;
    {
      std::unique_lock lock(mutex_);
      work_.wait(lock, [this] { return stop_ || !queue_.empty(); });
      if (stop_)
        return;
      job = queue_.front();
      queue_.pop_front();
    }
    bool ok = true;
    std::uint64_t got = 0;
    while (got < job.bytes) {
      std::error_code ec;
      const std::size_t n =
          platform::ReadAt(job.file, job.offset + got, job.destination + got,
                           static_cast<std::size_t>(job.bytes - got), ec);
      if (n == 0 && ec == std::errc::interrupted)
        continue;
      if (n == 0) {
        ok = false;
        break;
      }
      got += n;
    }
    {
      std::lock_guard lock(mutex_);
      if (job.prefetch) {
        prefetch_failed_ = prefetch_failed_ || !ok;
        --prefetch_pending_;
      } else {
        failed_ = failed_ || !ok;
        --pending_;
      }
      done_.notify_all();
    }
  }
}

bool ExpertStream::ReadAll(std::vector<Job>& jobs, std::string* error_msg) {
  {
    std::lock_guard lock(mutex_);
    failed_ = false;
    pending_ = jobs.size();
    // Reads Map() waits for go ahead of background prefetch reads.
    for (auto job = jobs.rbegin(); job != jobs.rend(); ++job)
      queue_.push_front(*job);
  }
  work_.notify_all();
  std::unique_lock lock(mutex_);
  done_.wait(lock, [this] { return pending_ == 0; });
  if (failed_) {
    SetError(error_msg, "expert read failed");
    return false;
  }
  return true;
}

bool ExpertStream::Prefetch(std::uint32_t layer,
                            std::span<const std::int32_t> ids) {
  // One prediction in flight: it covers the next layer only.
  if (prefetch_.active || layer >= layers_.size()) {
    return false;
  }
  if (prefetch_staging_ == nullptr) {
    if (prefetch_unavailable_)
      return false;
    if (hipHostMalloc(reinterpret_cast<void**>(&prefetch_staging_),
                      staging_bytes_, hipHostMallocDefault) != hipSuccess) {
      // Without its staging the prediction is skipped; Map() still loads
      // every routed expert itself.
      (void)hipGetLastError();
      prefetch_staging_ = nullptr;
      prefetch_unavailable_ = true;
      return false;
    }
  }
  // Earlier prefetch uploads read this staging; they must have left it.
  if (hipEventSynchronize(prefetch_done_) != hipSuccess) {
    return false;
  }
  auto& state = state_[layer];
  const auto& tensors = layers_[layer].tensors;
  const std::uint64_t now = ++tick_;
  std::vector<std::int32_t> missing;
  for (const std::int32_t expert : ids) {
    if (expert < 0 || static_cast<std::uint32_t>(expert) >= num_experts_) {
      return false;
    }
    if (state.slot_of[expert] < 0 &&
        std::find(missing.begin(), missing.end(), expert) == missing.end()) {
      missing.push_back(expert);
    }
  }
  if (missing.empty()) {
    return true;
  }
  if (missing.size() > max_misses_) {
    missing.resize(max_misses_);
  }
  const std::uint64_t per_use = use_ticks_ * layers_.size();
  const auto score = [&](std::int32_t slot) {
    const std::int32_t held = state.expert_in[slot];
    return state.used[slot] + (held < 0 ? 0 : per_use * state.uses[held]);
  };
  std::vector<Job> jobs;
  std::uint8_t* cursor = prefetch_staging_;
  prefetch_.experts.clear();
  prefetch_.slots.clear();
  for (const std::int32_t expert : missing) {
    std::int32_t victim = -1;
    for (std::int32_t slot = 0; slot < static_cast<std::int32_t>(slots_);
         ++slot) {
      if (state.used[slot] != now &&
          (victim < 0 || score(slot) < score(victim))) {
        victim = slot;
      }
    }
    if (victim < 0) {
      break;
    }
    if (state.expert_in[victim] >= 0) {
      state.slot_of[state.expert_in[victim]] = -1;
    }
    // Reserved now so Map() sees the expert as resident once the read
    // lands; the upload happens there, before any kernel reads the slot.
    state.expert_in[victim] = expert;
    state.slot_of[expert] = victim;
    state.used[victim] = now;
    prefetch_.experts.push_back(expert);
    prefetch_.slots.push_back(victim);
    for (const auto& tensor : tensors) {
      jobs.push_back({tensor.file,
                      tensor.file_offset + static_cast<std::uint64_t>(expert) *
                                               tensor.expert_bytes,
                      tensor.expert_bytes, cursor, true});
      cursor += tensor.expert_bytes;
    }
  }
  if (jobs.empty()) {
    return false;
  }
  prefetch_.layer = layer;
  prefetch_.active = true;
  stats_.prefetched += prefetch_.experts.size();
  {
    std::lock_guard lock(mutex_);
    prefetch_failed_ = false;
    prefetch_pending_ = jobs.size();
    for (const auto& job : jobs) {
      queue_.push_back(job);
    }
  }
  work_.notify_all();
  return true;
}

bool ExpertStream::FinishPrefetch(hipStream_t stream, std::string* error_msg) {
  if (!prefetch_.active) {
    return true;
  }
  prefetch_.active = false;
  bool failed = false;
  {
    std::unique_lock lock(mutex_);
    done_.wait(lock, [this] { return prefetch_pending_ == 0; });
    failed = prefetch_failed_;
  }
  auto& state = state_[prefetch_.layer];
  const auto& tensors = layers_[prefetch_.layer].tensors;
  if (failed) {
    // Release the reservations; Map() loads what it needs itself.
    for (std::size_t i = 0; i < prefetch_.experts.size(); ++i) {
      state.slot_of[prefetch_.experts[i]] = -1;
      state.expert_in[prefetch_.slots[i]] = -1;
      state.used[prefetch_.slots[i]] = 0;
    }
    return true;
  }
  const std::uint8_t* source = prefetch_staging_;
  for (const std::int32_t slot : prefetch_.slots) {
    for (const auto& tensor : tensors) {
      auto* destination =
          static_cast<std::uint8_t*>(tensor.pool) +
          static_cast<std::uint64_t>(slot) * tensor.expert_bytes;
      if (hipMemcpyAsync(destination, source, tensor.expert_bytes,
                         hipMemcpyHostToDevice, stream) != hipSuccess) {
        SetError(error_msg, "expert prefetch upload failed");
        return false;
      }
      stats_.bytes_read += tensor.expert_bytes;
      source += tensor.expert_bytes;
    }
  }
  if (hipEventRecord(prefetch_done_, stream) != hipSuccess) {
    SetError(error_msg, "expert prefetch record failed");
    return false;
  }
  return true;
}

bool ExpertStream::Map(std::uint32_t layer, std::span<std::int32_t> ids,
                       hipStream_t stream, std::string* error_msg) {
  if (layer >= layers_.size()) {
    SetError(error_msg, "expert stream layer out of range");
    return false;
  }
  if (prefetch_.active && prefetch_.layer == layer) {
    const std::vector<std::int32_t> predicted = prefetch_.experts;
    if (!FinishPrefetch(stream, error_msg))
      return false;
    for (const std::int32_t expert : predicted)
      if (std::find(ids.begin(), ids.end(), expert) != ids.end())
        ++stats_.prefetch_hits;
  }
  auto& state = state_[layer];
  const auto& tensors = layers_[layer].tensors;
  const std::uint64_t now = ++tick_;
  stats_.routed += ids.size();

  // Routing counts feed the eviction score; halving them every kAgeMaps calls
  // lets the hot set follow the text.
  if (++state.maps >= age_maps_) {
    state.maps = 0;
    for (auto& count : state.uses)
      count /= 2;
  }
  if (count_routing_)
    for (const std::int32_t expert : ids)
      if (expert >= 0 && static_cast<std::uint32_t>(expert) < num_experts_)
        ++state.uses[expert];

  // Mark resident experts first, so loading never evicts one of this call's.
  std::vector<std::int32_t> missing;
  for (const std::int32_t expert : ids) {
    if (expert < 0 || static_cast<std::uint32_t>(expert) >= num_experts_) {
      SetError(error_msg, "routed expert id out of range");
      return false;
    }
    const std::int32_t slot = state.slot_of[expert];
    if (slot >= 0)
      state.used[slot] = now;
    else if (std::find(missing.begin(), missing.end(), expert) == missing.end())
      missing.push_back(expert);
  }
  if (missing.size() > max_misses_ || missing.size() > slots_) {
    SetError(error_msg, "expert stream batch exceeds its staging");
    return false;
  }

  if (!missing.empty()) {
    // The previous call's uploads must have left the staging buffer.
    if (hipEventSynchronize(staging_done_) != hipSuccess) {
      SetError(error_msg, "expert staging wait failed");
      return false;
    }
    std::vector<Job> jobs;
    std::vector<std::int32_t> targets;
    std::uint8_t* cursor = staging_;
    for (const std::int32_t expert : missing) {
      // Lowest score among slots this call has not touched: the last use
      // tick plus a bonus per aged routing count, so a frequently routed
      // expert outlives a burst of one-off experts (LRU blended with LFU).
      // Map() runs once per layer and token, so 2 * layers ticks are about
      // two tokens of recency per counted use.
      const std::uint64_t per_use = use_ticks_ * layers_.size();
      const auto score = [&](std::int32_t slot) {
        const std::int32_t held = state.expert_in[slot];
        return state.used[slot] + (held < 0 ? 0 : per_use * state.uses[held]);
      };
      std::int32_t victim = -1;
      for (std::int32_t slot = 0; slot < static_cast<std::int32_t>(slots_);
           ++slot)
        if (state.used[slot] != now &&
            (victim < 0 || score(slot) < score(victim)))
          victim = slot;
      if (victim < 0)
        victim = 0;
      if (state.used[victim] == now) {
        SetError(error_msg, "expert stream has no free slot");
        return false;
      }
      if (state.expert_in[victim] >= 0)
        state.slot_of[state.expert_in[victim]] = -1;
      state.expert_in[victim] = expert;
      state.slot_of[expert] = victim;
      state.used[victim] = now;
      targets.push_back(victim);
      for (const auto& tensor : tensors) {
        jobs.push_back(
            {tensor.file,
             tensor.file_offset +
                 static_cast<std::uint64_t>(expert) * tensor.expert_bytes,
             tensor.expert_bytes, cursor});
        cursor += tensor.expert_bytes;
      }
    }
    const auto start = std::chrono::steady_clock::now();
    if (!ReadAll(jobs, error_msg))
      return false;
    stats_.read_ms += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count();
    std::size_t job = 0;
    for (const std::int32_t slot : targets) {
      for (const auto& tensor : tensors) {
        auto* destination =
            static_cast<std::uint8_t*>(tensor.pool) +
            static_cast<std::uint64_t>(slot) * tensor.expert_bytes;
        if (hipMemcpyAsync(destination, jobs[job].destination,
                           tensor.expert_bytes, hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
          SetError(error_msg, "expert upload failed");
          return false;
        }
        stats_.bytes_read += tensor.expert_bytes;
        ++job;
      }
    }
    if (hipEventRecord(staging_done_, stream) != hipSuccess) {
      SetError(error_msg, "expert staging record failed");
      return false;
    }
    stats_.misses += missing.size();
  }
  for (std::int32_t& id : ids)
    id = state.slot_of[id];
  Report();
  return true;
}

void ExpertStream::Report() {
  const auto now = std::chrono::steady_clock::now();
  if (report_at_ == std::chrono::steady_clock::time_point{}) {
    report_at_ = now;
    return;
  }
  const double seconds =
      std::chrono::duration<double>(now - report_at_).count();
  if (seconds < 20)
    return;
  const std::uint64_t routed = stats_.routed - reported_.routed;
  const std::uint64_t misses = stats_.misses - reported_.misses;
  const double gb =
      static_cast<double>(stats_.bytes_read - reported_.bytes_read) / 1e9;
  const double read_s = (stats_.read_ms - reported_.read_ms) / 1000;
  // One line in the server's stderr log, beside its own event lines.
  std::fprintf(
      stderr,
      "[INFO] [experts] event=stream_stats window_s=%.0f routed=%llu "
      "misses=%llu hit_rate=%.1f%% read_gb=%.2f read_s=%.1f "
      "read_gbps=%.2f total_misses=%llu total_read_gb=%.1f prefetched=%llu "
      "prefetch_hits=%llu\n",
      seconds, static_cast<unsigned long long>(routed),
      static_cast<unsigned long long>(misses),
      routed == 0 ? 0.0 : 100.0 * (1.0 - double(misses) / double(routed)), gb,
      read_s, read_s > 0 ? gb / read_s : 0.0,
      static_cast<unsigned long long>(stats_.misses),
      static_cast<double>(stats_.bytes_read) / 1e9,
      static_cast<unsigned long long>(stats_.prefetched),
      static_cast<unsigned long long>(stats_.prefetch_hits));
  std::fflush(stderr);
  reported_ = stats_;
  report_at_ = now;
  if (!profile_path_.empty())
    (void)SaveProfile(profile_path_);
}

namespace {

constexpr char kProfileMagic[4] = {'G', 'X', 'P', 'F'};
constexpr std::uint32_t kProfileVersion = 1;

}  // namespace

bool ExpertStream::LoadProfile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  char magic[4] = {};
  std::uint32_t header[3] = {};
  if (!in.read(magic, sizeof(magic)) ||
      !in.read(reinterpret_cast<char*>(header), sizeof(header)) ||
      std::memcmp(magic, kProfileMagic, sizeof(magic)) != 0 ||
      header[0] != kProfileVersion || header[1] != state_.size() ||
      header[2] != num_experts_)
    return false;
  std::vector<std::uint32_t> counts(state_.size() * num_experts_);
  if (!in.read(reinterpret_cast<char*>(counts.data()),
               static_cast<std::streamsize>(counts.size() * sizeof(counts[0]))))
    return false;
  for (std::size_t layer = 0; layer < state_.size(); ++layer)
    std::copy_n(
        counts.begin() + static_cast<std::ptrdiff_t>(layer * num_experts_),
        num_experts_, state_[layer].uses.begin());
  return true;
}

bool ExpertStream::SaveProfile(const std::filesystem::path& path) const {
  std::error_code ec;
  if (path.has_parent_path())
    std::filesystem::create_directories(path.parent_path(), ec);
  auto temporary = path;
  temporary += ".tmp";
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    const std::uint32_t header[3] = {kProfileVersion,
                                     static_cast<std::uint32_t>(state_.size()),
                                     num_experts_};
    out.write(kProfileMagic, sizeof(kProfileMagic));
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (const auto& state : state_)
      out.write(reinterpret_cast<const char*>(state.uses.data()),
                static_cast<std::streamsize>(state.uses.size() *
                                             sizeof(state.uses[0])));
    if (!out)
      return false;
  }
  std::filesystem::rename(temporary, path, ec);
  return !ec;
}

bool ExpertStream::Warm(hipStream_t stream, std::uint64_t* warmed,
                        std::string* error_msg) {
  *warmed = 0;
  count_routing_ = false;
  bool ok = true;
  const std::uint32_t take = std::min(slots_, max_misses_);
  for (std::uint32_t layer = 0; ok && layer < state_.size(); ++layer) {
    const auto& uses = state_[layer].uses;
    std::vector<std::int32_t> ids(num_experts_);
    for (std::uint32_t e = 0; e < num_experts_; ++e)
      ids[e] = static_cast<std::int32_t>(e);
    std::stable_sort(
        ids.begin(), ids.end(),
        [&](std::int32_t a, std::int32_t b) { return uses[a] > uses[b]; });
    std::size_t n = 0;
    while (n < take && uses[ids[n]] > 0)
      ++n;
    ids.resize(n);
    if (!ids.empty())
      ok = Map(layer, ids, stream, error_msg);
    *warmed += n;
  }
  count_routing_ = true;
  if (ok && hipStreamSynchronize(stream) != hipSuccess) {
    SetError(error_msg, "expert warm-up wait failed");
    ok = false;
  }
  return ok;
}

}  // namespace gufo::models::qwen4_35b_a3b::rocm
