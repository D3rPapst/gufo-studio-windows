#ifndef GUFO_CLI_SERVE_ROUTER_POOL_HPP_
#define GUFO_CLI_SERVE_ROUTER_POOL_HPP_

// `placement = pool` for switchable models (a local section with a
// `[remote/<id>]` twin): every new request picks this machine or the remote
// router, so both machines serve the model at the same time and either one
// may be switched off. Pure decision code, no locks, sockets or clocks: the
// router fills a PoolInput under its state mutex and acts on the answer.
//
// Rule, in this order (owner's rule, 08.11.2026):
//  1. Warm and free: a machine that has the model loaded (or loading) and
//     no request of it in flight (a text model: fewer than its sessions,
//     2.2.7) -> there; this machine first.
//  2. Cold, idle and empty: a machine with no work in flight and no other
//     model loaded loads it without evicting anything.
//  3. Cold and idle: a machine with no work in flight whose loaded models
//     are all idle; its own memory guard / models-max evicts them.
//  4. Otherwise wait and decide again when something frees.
// Never on a machine busy with GPU work (its ComfyUI adapter queue is not
// empty, or an image/video/music model there has work in flight): an LLM
// and a ComfyUI graph never run on one machine at the same time.
// Hysteresis: in steps 2 and 3 the machine that held the model within the
// sticky window goes first, and loading it on the other machine while the
// first still holds (or just held) it waits kPoolSpillAfter first, so a
// short busy spell never loads the model twice. A machine that is gone or
// busy with GPU work holds nothing back.
// The partner's free memory (2.2.33): its probe answer says "load_blocked"
// when its memory guard could not load the model now even with every worker
// of its own gone; a cold load does not go there then (RemotePoolSide). An
// older partner says nothing; a cold load there relies on its own memory
// guard, and a refused one runs here (PartnerLoadRefused, the cooldown).
// A request another router relayed here (X-Gufo-Forwarded) is always served
// here (loop guard); it only waits while this machine has GPU work.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/router/preset.hpp"
#include "src/cli/serve/router/remote.hpp"
#include "src/core/json.hpp"

namespace gufo::router {

/// Set by the ComfyUI adapter on the requests its graphs make: they are
/// part of the GPU work that keeps pool requests off this machine, so the
/// busy rule does not hold them back (never honoured on a relayed request).
inline constexpr const char* kOriginHeader = "X-Gufo-Origin";

/// The live preview id (gufo.preview.id) of an image request, set by the
/// ComfyUI adapter so the pool need not parse a multipart body: the pool
/// records on which machine that preview renders, and /v1/previews/<id>
/// follows it there (2.1). A JSON body's gufo.preview.id counts as well.
inline constexpr const char* kPreviewIdHeader = "X-Gufo-Preview-Id";

/// One relay at a time per pool model to the remote router (its GPU runs
/// one request of it at a time), unless the partner reports more sessions
/// for a text model (2.2.7, PoolSessionsOf / RemotePoolSide).
inline constexpr int kPoolRemoteCapacity = 1;
/// After a machine held a pool model, the other machine loads it only once
/// a request has waited this long (hysteresis against load ping-pong).
inline constexpr std::chrono::seconds kPoolSpillAfter{10};
/// How long a machine counts as "had the model" after it was last warm.
inline constexpr std::chrono::seconds kPoolSticky{300};
/// A local load failure keeps pool requests off the local worker this long.
inline constexpr std::chrono::seconds kPoolLocalFailHold{60};
/// A partner that answered a pool request 502/503/504 (its worker did not
/// start, its load timed out) gets no pool request of that model this long.
inline constexpr std::chrono::seconds kPoolRemoteFailHold{60};

/// What one machine looks like for one pool model.
struct PoolSide {
  /// Remote: reachable and lists the model as served there (not relayed on,
  /// not failed for this request). Local: no recent load failure.
  bool available{false};
  /// The model is loaded or loading there.
  bool warm{false};
  /// No request of this model in flight there (ours or anyone's); for a
  /// text model with sessions = N (2.2.7): fewer than N in flight.
  bool free{false};
  /// GPU work runs there (ComfyUI queue, image/video/music model busy):
  /// never send a pool request there.
  bool gpu_busy{false};
  /// Nothing at all in flight there (every loaded model is idle, so a load
  /// may evict them).
  bool idle{false};
  /// No other model loaded or loading there (a load evicts nothing).
  bool empty{false};
  /// The model was warm there within kPoolSticky.
  bool sticky{false};
};

struct PoolInput {
  PoolSide local;
  PoolSide remote;
  /// The request carries X-Gufo-Forwarded: serve it here.
  bool forwarded{false};
  /// How long this request has been waiting for a decision.
  std::chrono::milliseconds waited{0};
};

enum class PoolChoice { kLocal, kRemote, kWait };

struct PoolDecision {
  PoolChoice choice{PoolChoice::kWait};
  /// Short reason for the log and /router/status ("warm", "load", ...).
  const char* reason{""};
};

[[nodiscard]] inline const char* PoolChoiceName(PoolChoice choice) {
  return choice == PoolChoice::kLocal    ? "local"
         : choice == PoolChoice::kRemote ? "remote"
                                         : "wait";
}

[[nodiscard]] inline PoolDecision ChoosePool(const PoolInput& in) {
  if (in.forwarded) {
    if (in.local.gpu_busy) {
      return {PoolChoice::kWait, "forwarded, local gpu busy"};
    }
    return {PoolChoice::kLocal, "forwarded"};
  }
  // GPU work on a machine keeps pool requests off it only while the other
  // machine can take them: with the partner gone (pause, restart, cable),
  // this machine serves despite its GPU work instead of waiting forever
  // (09.11.: the 27B on the .56 stood still beside a ComfyUI job while the
  // .198 was paused).
  const auto usable = [&in](const PoolSide& side) {
    const PoolSide& other = &side == &in.local ? in.remote : in.local;
    return side.available && (!side.gpu_busy || !other.available);
  };
  // 1. Warm and free, this machine first.
  if (usable(in.local) && in.local.warm && in.local.free) {
    return {PoolChoice::kLocal, "warm"};
  }
  if (usable(in.remote) && in.remote.warm && in.remote.free) {
    return {PoolChoice::kRemote, "warm"};
  }
  // 2./3. A cold load on an idle machine; the machine that had the model
  // recently goes first.
  const bool remote_first = in.remote.sticky && !in.local.sticky;
  const PoolSide* order[2] = {remote_first ? &in.remote : &in.local,
                              remote_first ? &in.local : &in.remote};
  // With the other machine out of the picture (gone, draining, or dropped
  // by the B5 fallback) a cold load here no longer needs an idle machine:
  // nothing else can take the request, and the local admission still
  // evicts idle models only and waits for room itself. Waiting for "idle"
  // instead waited forever beside a busy model (Regie #56-1003, 15.11.:
  // qwen-image-2.1 from a ComfyUI prompt, Whisper and hemmingway waited
  // 900 s each on the .56 while the 27B ran without a gap and the .198
  // drained; their waiting requests also kept each other from "idle").
  const auto ready = [&in](const PoolSide& side) {
    const PoolSide& other = &side == &in.local ? in.remote : in.local;
    return side.idle || (side.free && !other.available);
  };
  for (const bool need_empty : {true, false}) {
    for (const PoolSide* side : order) {
      const PoolSide& other = side == &in.local ? in.remote : in.local;
      if (!usable(*side) || side->warm || !ready(*side) ||
          (need_empty && !side->empty)) {
        continue;
      }
      // Hysteresis: the other machine holds (or just held) it and could
      // take it again soon; a machine that is gone or busy with GPU work
      // holds nothing back.
      if (usable(other) && (other.warm || other.sticky) && !side->sticky &&
          in.waited < kPoolSpillAfter) {
        continue;
      }
      return {side == &in.local ? PoolChoice::kLocal : PoolChoice::kRemote,
              !side->idle  ? "load beside busy models, partner out"
              : need_empty ? "load"
                           : "load after evicting idle models"};
    }
  }
  return {PoolChoice::kWait, "both busy"};
}

/// The LoRA names a preset registers: every `lora = ...` value (argv
/// "--lora", value) split at ';' into entries `name=path[,steps=N,...]`,
/// the name before '=' of each. One line may register several adapters
/// (`lora = a=p1;b=p2`, the form gufo 2.0's image worker requires since
/// it rejects a repeated --lora); ',' only separates an entry's own
/// attributes (video LoRAs), never two adapters. What GET
/// /router/capabilities lists and the pool checks a request's "loras"
/// against.
[[nodiscard]] inline std::vector<std::string> LoraNamesOf(
    const PresetModel& preset) {
  std::vector<std::string> names;
  for (std::size_t i = 0; i + 1 < preset.argv.size(); ++i) {
    if (preset.argv[i] != "--lora")
      continue;
    const std::string_view value = preset.argv[++i];
    std::size_t start = 0;
    while (start <= value.size()) {
      const std::size_t end = value.find(';', start);
      const std::string_view entry = value.substr(
          start, end == std::string_view::npos ? std::string_view::npos
                                               : end - start);
      const std::string_view name = entry.substr(0, entry.find('='));
      if (!name.empty() &&
          std::find(names.begin(), names.end(), name) == names.end())
        names.emplace_back(name);
      if (end == std::string_view::npos)
        break;
      start = end + 1;
    }
  }
  return names;
}

/// The "busy" a router reports to its partner for a model (GET /v1/models
/// "activity"): a request, socket or job of it is in flight here, or a
/// pool request picked this machine and is loading it (local claim). A
/// pool request that only waits for a machine is not busy; it is reported
/// apart as "waiting". 12.11. 17:34-18:05: two requests pinned to the
/// other side each saw the other's waiting request as busy and both
/// waited the full 900 s.
[[nodiscard]] inline bool PoolActivityBusy(bool in_flight, int local_claims) {
  return in_flight || local_claims > 0;
}

/// What the pool knows about the partner for one model.
struct RemoteObservation {
  /// The last probe's view of the model.
  RemoteHub::ModelView view;
  /// The partner counts as reachable.
  bool reachable{false};
  /// Relays of this model from here that are open now.
  std::size_t ours{0};
  /// The partner's GPU slot (if any) is idle.
  bool slot_idle{true};
  /// The probe ran before our last relay ended (may still count it).
  bool stale{false};
};

/// 2.2.33: whether the partner's last probe says it cannot load the model
/// now (activity "load_blocked": its memory guard would wait for memory
/// held outside its router). Only a cold model: a loaded or loading one
/// needs no load.
[[nodiscard]] inline bool RemoteLoadBlocked(const RemoteHub::ModelView& view) {
  return view.has_activity && view.activity.load_blocked &&
         view.status != "loaded" && view.status != "loading";
}

/// 2.2.7: the most requests of one pool model a machine runs at the same
/// time. A text model (modality llm, or `args = serve llm`) runs up to its
/// `sessions` (argv --sessions N, the worker's bounded execution session
/// pool, which batches ready requests); everything else, and a text model
/// without the key, one (image/video/music stay one GPU task). Clamped to
/// 1..kPoolSessionsMax.
inline constexpr int kPoolSessionsMax = 64;

[[nodiscard]] inline int PoolSessionsOf(const PresetModel& preset) {
  if (ReportedModality(preset) != "llm")
    return 1;
  int sessions = 1;
  for (std::size_t i = 0; i + 1 < preset.argv.size(); ++i) {
    if (preset.argv[i] != "--sessions")
      continue;
    const std::string& text = preset.argv[i + 1];
    int value = 0;
    bool digits = !text.empty() && text.size() <= 4;
    for (const char c : text) {
      if (c < '0' || c > '9') {
        digits = false;
        break;
      }
      value = value * 10 + (c - '0');
    }
    if (digits && value >= 1)
      sessions = std::min(value, kPoolSessionsMax);
  }
  return sessions;
}

/// Whether a machine has room for one more request of a model that runs up
/// to `sessions` at once: `in_flight` (its requests, sockets and jobs plus
/// pool claims that are not counted as requests yet) below `sessions`.
/// With sessions = 1 exactly the old rule "nothing of it in flight".
[[nodiscard]] inline bool PoolSessionFree(std::size_t in_flight,
                                          int sessions) {
  return in_flight < static_cast<std::size_t>(std::max(1, sessions));
}

/// The partner's PoolSide (without `sticky`, which the router keeps).
/// Only the partner's "busy" counts as occupied: its "waiting" requests
/// wait for a machine and hold nothing.
/// 2.2.7: a partner that reports "sessions" > 1 and "inflight" for a text
/// model takes up to that many requests at once. Its count (from the last
/// probe, which already saw our older relays) and our open relays overlap,
/// so the larger of the two counts as occupied: a relay of ours newer than
/// the probe beside the partner's own request may overshoot by one until
/// the next probe, and the partner's worker queues it (as before with one
/// session). A partner older than the fields counts as one session.
[[nodiscard]] inline PoolSide RemotePoolSide(const RemoteObservation& in) {
  PoolSide side;
  const RemoteHub::ModelView& view = in.view;
  // A draining partner (2.1.8) takes no new pool work: as if gone.
  side.available = view.served && in.reachable &&
                   !(view.has_activity && view.activity.draining);
  side.warm = view.status == "loaded" || view.status == "loading";
  const int sessions = view.has_activity
                           ? std::clamp(view.activity.sessions, 1,
                                        kPoolSessionsMax)
                           : kPoolRemoteCapacity;
  std::size_t theirs = 0;
  if (view.has_activity && !in.stale) {
    if (view.activity.inflight > 0)
      theirs = static_cast<std::size_t>(view.activity.inflight);
    // "busy" without a count (older partner), or a claim it did not count:
    // at least one; with one session that is the old "busy = occupied".
    if (view.activity.busy)
      theirs = std::max<std::size_t>(
          theirs, view.activity.inflight < 0
                      ? static_cast<std::size_t>(sessions)
                      : std::size_t{1});
  }
  side.free = PoolSessionFree(std::max(in.ours, theirs), sessions) &&
              in.slot_idle;
  side.gpu_busy = view.has_activity && view.activity.gpu_busy;
  // 2.2.33: a partner that cannot load the model now is no place for a
  // cold load (steps 2 and 3 need "idle"). It stays available: with this
  // machine out it is still the last resort, and its own admission answers.
  side.idle = side.free && in.ours == 0 && theirs == 0 &&
              !(view.has_activity && view.activity.others_busy) &&
              !RemoteLoadBlocked(view);
  side.empty = !view.others_loaded;
  return side;
}

/// How the pool treats the partner's answer to a relayed pool request
/// that has not reached the client yet (a relayed answer streams lazily,
/// so even a streaming error body can still be dropped).
enum class PoolRemoteAnswer {
  /// Pass it to the client (success, client errors, 500 and the like).
  kPass,
  /// 507: the partner could not fit the model; this machine tries once.
  kRetryMemory,
  /// No answer at all (503 remote_unavailable, made here): try here once.
  kRetryUnreachable,
  /// 502 (worker failed to start), 503 (upstream_unavailable, pool_busy,
  /// ...) or 504 (load timed out) from the partner: try here once and keep
  /// pool requests of this model off the partner for kPoolRemoteFailHold.
  kRetryFailed,
};

[[nodiscard]] inline PoolRemoteAnswer ClassifyPoolRemoteAnswer(
    int status, bool streaming_body, std::string_view log_details) {
  if (status == 507)
    return PoolRemoteAnswer::kRetryMemory;
  if (status == 503 && !streaming_body &&
      log_details.starts_with("remote_unavailable"))
    return PoolRemoteAnswer::kRetryUnreachable;
  if (status == 502 || status == 503 || status == 504)
    return PoolRemoteAnswer::kRetryFailed;
  return PoolRemoteAnswer::kPass;
}

/// Whether the partner should be held off after this answer: it failed the
/// model (502/503/504) or could not be reached at all (connect refused,
/// timeout, name lookup). Both keep pool requests of the model off it for
/// kPoolRemoteFailHold (B5: an unreachable partner is not retried on every
/// request until the next probe notices).
[[nodiscard]] inline bool PoolRemoteHold(PoolRemoteAnswer answer) {
  return answer == PoolRemoteAnswer::kRetryFailed ||
         answer == PoolRemoteAnswer::kRetryUnreachable;
}

/// 2.2.33: `[router] pool-partner-cooldown-seconds` default. After the
/// partner refused to load a pool model (PartnerLoadRefused) it gets no
/// pool request of that model this long; 0 = no cooldown.
inline constexpr int kPoolPartnerCooldownDefault = 300;

/// The reason of a local pick made because the partner is in its cooldown
/// (`event=pool ... choice=local reason="partner_cooldown"`).
inline constexpr const char* kPartnerCooldownReason = "partner_cooldown";

/// 2.2.33: the partner router's own answer to a relayed request whose model
/// it could not load: 507 `insufficient_memory` made by its admission
/// ("cannot load '<m>': ..." after its wait for memory held outside the
/// router, or "loading '<m>' was stopped because memory ran low" when its
/// watchdog ended the load). The admission runs before the request reaches
/// a worker, so nothing has started there and no job exists: also a video,
/// music or 3D create may run here instead. A worker's own 507 (a text
/// model whose prompt state does not fit) has another message and is not
/// meant: it says nothing about the next request.
/// 23.12.: 3D rig and paint requests of one machine got the partner's 507
/// forty times in a row, 45 s each, while the model ran here in 32 s.
[[nodiscard]] inline bool PartnerLoadRefused(int status,
                                             std::string_view body) {
  if (status != 507)
    return false;
  try {
    const json::Value parsed = json::parse(body);
    const json::Value* error =
        parsed.is_object() ? parsed.find("error") : nullptr;
    if (error == nullptr || !error->is_object() ||
        error->member_str("code") != "insufficient_memory")
      return false;
    const std::string message = error->member_str("message");
    return message.starts_with("cannot load '") ||
           message.starts_with("loading '");
  } catch (const std::exception&) {
    return false;
  }
}

/// 2.2.33: whether a relayed video, music or 3D create whose answer was
/// `status` may run on this machine instead. Only when the partner cannot
/// have started it: it refused the load (PartnerLoadRefused), or this
/// router never sent the request (kRemoteNotSentMark). Every other failure
/// (a lost answer, 502/503/504 of the partner, a 507 of its worker) may
/// have created the job there and is passed on as before, so no job ever
/// runs twice. 503 memory_busy / pool_busy have their own rule (2.2.12).
[[nodiscard]] inline bool PoolCreateRetrySafe(int status,
                                              bool load_refused,
                                              std::string_view log_details) {
  if (load_refused)
    return true;
  return status == 503 && log_details.starts_with("remote_unavailable") &&
         log_details.ends_with(kRemoteNotSentMark);
}

/// Whether the partner's cooldown still runs (`until` unset = none).
[[nodiscard]] inline bool PartnerCooldownActive(
    std::chrono::steady_clock::time_point until,
    std::chrono::steady_clock::time_point now) {
  return until != std::chrono::steady_clock::time_point{} && now < until;
}

/// 2.2.6: a request of the ComfyUI adapter (X-Gufo-Origin: comfy, also when
/// the partner relayed it) waits for a free machine without the remote
/// section's queue-timeout-seconds: with --comfy-parallel counted per
/// machine, a prompt may wait behind 7-27 min film clips on both machines,
/// and a 503 after 900 s would end the film. Only the client leaving (the
/// prompt's /interrupt or removal sets its cancel flag) or the router
/// stopping end such a wait; kComfyWaitCap only keeps the clock finite.
inline constexpr std::chrono::hours kComfyWaitCap{24 * 30};

[[nodiscard]] inline bool ComfyOriginWait(std::string_view origin) {
  return origin == "comfy";
}

/// 2.2.13: a request the partner relayed here ("forwarded") that waits only
/// because this machine's GPU is busy is turned back after this long with
/// 503 pool_busy, also for the ComfyUI adapter's requests (kComfyWaitCap
/// does not apply). The partner then decides again and runs it itself.
/// 20.11. 03:10-05:30: the .198 adapter's H3 request waited on the .56
/// behind the .56's ComfyUI queue while the .56 adapter's MMAudio request
/// waited on the .198 behind the .198's queue (each queue held by the
/// prompt whose request waited on the other machine): both stood for
/// hours.
inline constexpr std::chrono::seconds kForwardedGpuBusyCap{60};

/// 2.2.13 (Regie #56-1287): body limit for the router's own calls
/// (X-Gufo-Internal) instead of the front's --max-request-bytes.
inline constexpr std::size_t kInternalBodyMax =
    static_cast<std::size_t>(1) << 30;

/// 2.2.13 (Regie #56-1277): after the partner answered a request "nothing
/// started" (503 memory_busy or pool_busy) the request decides without the
/// partner; this long after that answer it may go to the partner again.
inline constexpr std::chrono::seconds kPartnerBusyRetry{30};

[[nodiscard]] inline bool PartnerBusyRetryDue(
    std::chrono::steady_clock::time_point busy_at,
    std::chrono::steady_clock::time_point now) {
  return now - busy_at >= kPartnerBusyRetry;
}

/// Whether a forwarded request that waits now gives up (see
/// kForwardedGpuBusyCap). Only GPU busy counts: other waits of a forwarded
/// request keep their own limits.
[[nodiscard]] inline bool ForwardedGpuBusyGiveUp(
    bool forwarded, bool local_gpu_busy, std::chrono::milliseconds waited,
    std::chrono::milliseconds cap = kForwardedGpuBusyCap) {
  return forwarded && local_gpu_busy && waited >= cap;
}

/// 2.2.13: what makes the ComfyUI adapter's queue keep pool requests off
/// this machine. Running prompts count only while not parked: a prompt is
/// parked while its current request waits in the pool, runs on the partner
/// or sleeps in a memory wait. A waiting prompt counts only when a slot is
/// free for it (it starts at once). Before 2.2.13 any non-empty queue
/// counted, so a prompt whose request waited on the partner made this
/// machine "GPU busy" for the partner's forwarded requests.
struct ComfyQueueLoad {
  int running{0};
  int pending{0};
  /// Prompts the adapter knows are parked (memory wait, remote video).
  int parked_adapter{0};
  /// Adapter requests the router holds in the pool wait or relays to the
  /// partner right now.
  int parked_router{0};
  /// The adapter's parallel limit now (0 = unknown: pending counts).
  int limit{0};
};

[[nodiscard]] inline bool ComfyQueueGpuBusy(const ComfyQueueLoad& load) {
  const int parked =
      std::max(0, load.parked_adapter) + std::max(0, load.parked_router);
  if (load.running - parked > 0)
    return true;
  return load.pending > 0 && (load.limit <= 0 || load.running < load.limit);
}

/// How long a pool or remote-GPU wait may last: queue-timeout-seconds, or
/// kComfyWaitCap for a ComfyUI adapter request.
[[nodiscard]] inline std::chrono::seconds PoolQueueTimeout(
    int queue_timeout_seconds, bool comfy_origin) {
  return comfy_origin ? std::chrono::seconds(kComfyWaitCap)
                      : std::chrono::seconds(queue_timeout_seconds);
}

/// 2.2.6: whether a new request of the model would find a machine (now or
/// after the hysteresis wait) instead of waiting "both busy": the ComfyUI
/// adapter starts a prompt beyond its own number only then.
[[nodiscard]] inline bool PoolCanStartSoon(PoolInput in) {
  in.forwarded = false;
  in.waited = std::max<std::chrono::milliseconds>(in.waited, kPoolSpillAfter);
  return ChoosePool(in).choice != PoolChoice::kWait;
}

/// pool-wait-seconds default: how long a pool request waits on the partner
/// before it falls back to this machine.
inline constexpr int kPoolWaitSecondsDefault = 60;

/// B5 "never stuck" (owner 13.11.): a pool request that could run here
/// never waits on the partner longer than pool-wait-seconds.
struct PoolFallbackInput {
  /// How long the request has waited for a decision.
  std::chrono::milliseconds waited{0};
  /// pool-wait-seconds of the model's remote section.
  std::chrono::seconds limit{kPoolWaitSecondsDefault};
  /// Relayed here by the partner (X-Gufo-Forwarded): the partner decides.
  bool forwarded{false};
  /// X-Gufo-Pool: remote (pulled by the partner, redirected, or a client).
  bool pinned_remote{false};
  /// This router serves the model with every LoRA the request names.
  bool local_capable{true};
};

/// Why the request stops counting on the partner now; nullptr while it
/// still may wait for it. With a reason, the router drops the partner from
/// the decision (WithoutPartner) and a remote pin no longer holds: the
/// request runs here as soon as this machine can load or run the model
/// (evicting idle models), and queue-timeout-seconds stays the last resort.
[[nodiscard]] inline const char* PoolFallbackReason(
    const PoolFallbackInput& in) {
  if (in.forwarded || !in.local_capable || in.waited < in.limit)
    return nullptr;
  return in.pinned_remote ? "pinned to the partner too long"
                          : "waited too long for the partner";
}

/// The decision input with the partner out of the picture.
[[nodiscard]] inline PoolInput WithoutPartner(PoolInput in) {
  in.remote = PoolSide{};
  return in;
}

/// After the B5 fallback: whether the partner may still take the request
/// because this machine cannot (`without` = the input without the partner
/// waits) while the full input picks the partner right now (2.2.14).
[[nodiscard]] inline bool PoolPartnerFreedFirst(const PoolInput& without,
                                                const PoolInput& with) {
  return ChoosePool(without).choice == PoolChoice::kWait &&
         ChoosePool(with).choice == PoolChoice::kRemote;
}

/// 2.2.17: the reason a pool decision gets when the partner took a request
/// after its B5 fallback (PoolPartnerFreedFirst): it shows in
/// `event=pool ... reason="..."` and in /router/status "last".
inline constexpr const char* kPartnerFreedAfterFallback =
    "partner freed after fallback";

/// 2.2.17: what the status read of a video, music or 3D job this router
/// relayed to the partner says about that job (the router's remote job
/// poll, every kRemoteProbeEvery): empty while it still runs there (or the
/// answer says nothing), otherwise why it ends here and stops counting as
/// this router's open relay. `holds_slot`: the job holds a GPU slot
/// (gpu-slot of the remote section); only such a job also ends when the
/// partner cannot be reached (its slot must not stay taken), a job without
/// one waits for the partner to answer again.
/// 22.11. 18:18 (.56): the .198 worker crashed under a relayed minimax-h3
/// clip; its status read answered 404 from then on, but only a 2xx terminal
/// status released the open remote job, so the .56 counted the partner as
/// busy with it for good (RemotePoolSide "ours") and an H3 request waited
/// 11 min behind its own clip while the .198 stood idle.
[[nodiscard]] inline std::string RemoteJobEndOf(int status,
                                                std::string_view body,
                                                bool holds_slot) {
  if (status == 404)
    return "unknown on the remote";
  if (status == 502 &&
      body.find("upstream_unavailable") != std::string_view::npos)
    return holds_slot ? "remote unreachable" : "";
  if (status < 200 || status >= 300)
    return "";
  try {
    const json::Value parsed = json::parse(body);
    if (!parsed.is_object())
      return "";
    const std::string value = parsed.member_str("status");
    if (value == "completed" || value == "failed" || value == "cancelled")
      return value;
  } catch (const std::exception&) {
    // Not a job object: ask again next round.
  }
  return "";
}

/// 2.2.17 per-model drain: the models whose remote section says
/// `pool-accept-remote = false`. The router starts with them drained: it
/// takes no new work of them from the partner (its own requests run as
/// before). POST /router/pool/drain {"model": id, "an": ...} switches one
/// at runtime; a restart starts from the preset again.
/// 23.11.: wan2.2-fun-vace-a14b needs 53.6-54.7 GB on the .198 (more than
/// its 47.8 + 7.8 GB GPU, 63.6 GB commit); the .56 (111 GB) relayed one
/// Fun-VACE job after another, the .198 ran them alone at 0.4 GB free
/// commit, and on 22.11. 19:12 the machine went down.
[[nodiscard]] inline std::vector<std::string> PresetDrainedModels(
    const std::vector<PresetModel>& models) {
  std::vector<std::string> ids;
  for (const PresetModel& model : models)
    if (model.remote.has_value() && !model.remote->pool_accept_remote &&
        std::find(ids.begin(), ids.end(), model.id) == ids.end())
      ids.push_back(model.id);
  return ids;
}

/// Whether a request is new work of a drained model that the partner
/// relays here (a POST with X-Gufo-Forwarded): it gets 503 pool_busy, so
/// the partner runs it itself. Reads, job control and anything of a model
/// that is not drained pass.
[[nodiscard]] inline bool RefuseDrainedModelWork(std::string_view method,
                                                 bool forwarded,
                                                 bool model_drained) {
  return model_drained && forwarded && method == "POST";
}

/// "local" | "remote" from an X-Gufo-Pool header value; "" for anything
/// else (any side).
[[nodiscard]] inline std::string PoolSideOf(std::string_view header) {
  return header == "local" || header == "remote" ? std::string(header)
                                                  : std::string();
}

/// A CPU-only model: its preset says `router-gpu-gb = 0` (Whisper/ASR on
/// CPU threads). GPU work and other models' requests on a machine do not
/// hold it back in the pool (Regie #56-1002, 15.11.: Whisper waited on
/// the .56 behind ComfyUI image tests until its clients gave up).
[[nodiscard]] inline bool IsCpuModel(const PresetModel& preset) {
  return preset.hints.gpu_gb == 0.0;
}

/// A machine's PoolSide for a CPU-only model: never "GPU busy", and idle
/// as soon as no request of the model itself runs there and `nothing_pending`
/// (local: no worker is stopping; remote: no relay of ours is open).
[[nodiscard]] inline PoolSide CpuModelSide(PoolSide side,
                                           bool nothing_pending) {
  side.gpu_busy = false;
  side.idle = side.free && nothing_pending;
  return side;
}

/// Whether a local model counts as GPU work for the pool's busy rule:
/// modality image or video, or an external
/// `args = serve image|video|music|objekt`.
[[nodiscard]] inline bool IsGpuWorkModel(const PresetModel& preset) {
  if (preset.modality == "image" || preset.modality == "video") {
    return true;
  }
  return preset.argv.size() >= 2 && preset.argv[0] == "serve" &&
         (preset.argv[1] == "image" || preset.argv[1] == "video" ||
          preset.argv[1] == "music" || preset.argv[1] == "objekt");
}

// ------------------------------------------------------------- priority

/// Priority of a request or job in the two-router pool (2.0.3): 0 (normal,
/// the default) to kPriorityMax; a higher value goes first, among equal
/// values the older request or job. Given as the header X-Gufo-Priority
/// (any request; it wins) or the JSON member "priority" of the body (a job
/// submit, a direct request). The job store forwards a job's priority as
/// the header on every request of the job, so the partner knows it.
inline constexpr const char* kPriorityHeader = "X-Gufo-Priority";
inline constexpr int kPriorityMax = 9;

/// The raw JSON text of the top-level member `key` of an object body
/// ("7", "\"7\"", "null", "{...}"), or nullopt when the body is not an
/// object or has no such member at depth 0. One pass over the text, no
/// allocation: the front reads a request's "priority" without parsing
/// a large body, and a key inside a string or a nested object (a chat
/// text mentioning "priority") never counts.
[[nodiscard]] inline std::optional<std::string_view> TopLevelMemberText(
    std::string_view body, std::string_view key) {
  std::size_t i = 0;
  const auto skip_ws = [&] {
    while (i < body.size() && std::isspace(static_cast<unsigned char>(body[i])))
      ++i;
  };
  // A JSON string from body[i] == '"': the index past its closing quote.
  const auto skip_string = [&]() -> bool {
    if (i >= body.size() || body[i] != '"')
      return false;
    for (++i; i < body.size(); ++i) {
      if (body[i] == '\\') {
        ++i;
      } else if (body[i] == '"') {
        ++i;
        return true;
      }
    }
    return false;
  };
  // Any value from body[i]: the index past it.
  const auto skip_value = [&]() -> bool {
    skip_ws();
    if (i >= body.size())
      return false;
    if (body[i] == '"')
      return skip_string();
    if (body[i] == '{' || body[i] == '[') {
      int depth = 0;
      for (; i < body.size(); ++i) {
        if (body[i] == '"') {
          if (!skip_string())
            return false;
          --i;
        } else if (body[i] == '{' || body[i] == '[') {
          ++depth;
        } else if (body[i] == '}' || body[i] == ']') {
          if (--depth == 0) {
            ++i;
            return true;
          }
        }
      }
      return false;
    }
    while (i < body.size() && body[i] != ',' && body[i] != '}' &&
           !std::isspace(static_cast<unsigned char>(body[i])))
      ++i;
    return true;
  };
  skip_ws();
  if (i >= body.size() || body[i] != '{')
    return std::nullopt;
  ++i;
  while (true) {
    skip_ws();
    if (i >= body.size() || body[i] == '}')
      return std::nullopt;
    const std::size_t key_begin = i;
    if (!skip_string())
      return std::nullopt;
    const std::string_view found = body.substr(key_begin + 1, i - key_begin - 2);
    skip_ws();
    if (i >= body.size() || body[i] != ':')
      return std::nullopt;
    ++i;
    skip_ws();
    const std::size_t value_begin = i;
    if (!skip_value())
      return std::nullopt;
    if (found == key)
      return body.substr(value_begin, i - value_begin);
    skip_ws();
    if (i < body.size() && body[i] == ',')
      ++i;
  }
}

/// " 7 " -> 7; nullopt for anything but an integer 0..kPriorityMax.
[[nodiscard]] inline std::optional<int> PriorityOfText(std::string_view text) {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())))
    text.remove_prefix(1);
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())))
    text.remove_suffix(1);
  if (text.size() != 1 || !std::isdigit(static_cast<unsigned char>(text[0])))
    return std::nullopt;
  const int value = text[0] - '0';
  return value <= kPriorityMax ? std::optional<int>(value) : std::nullopt;
}

/// The priority a request names: the header when present (wins), else the
/// JSON member `member` (nullptr or null = not given), else 0. False with
/// *error when a value is given but is not an integer 0..kPriorityMax (as
/// a number or a digit string).
inline bool ParsePriority(std::string_view header, const json::Value* member,
                          int* out, std::string* error) {
  *out = 0;
  if (!header.empty()) {
    const auto value = PriorityOfText(header);
    if (!value) {
      *error = std::string(kPriorityHeader) + " must be an integer 0.." +
               std::to_string(kPriorityMax) + ", got '" + std::string(header) +
               "'";
      return false;
    }
    *out = *value;
    return true;
  }
  if (member == nullptr || member->is_null())
    return true;
  std::optional<int> value;
  if (member->is_number()) {
    const double number = member->as_double();
    if (number == std::floor(number) && number >= 0 && number <= kPriorityMax)
      value = static_cast<int>(number);
  } else if (member->is_string()) {
    value = PriorityOfText(member->str());
  }
  if (!value) {
    *error = "'priority' must be an integer 0.." + std::to_string(kPriorityMax);
    return false;
  }
  *out = *value;
  return true;
}

/// The priority a job view or record carries ("priority", missing = 0),
/// clamped to 0..kPriorityMax (a partner older than 2.0.3 sends none).
[[nodiscard]] inline int PriorityOfView(const json::Value& view) {
  const double value = view.member_double("priority", 0);
  if (!(value >= 0))
    return 0;
  return static_cast<int>(std::min<double>(value, kPriorityMax));
}

/// Order of the shared queue: whether a job or request of (priority_a,
/// created_a) runs before one of (priority_b, created_b): the higher
/// priority first, then the older one. Equal pairs: false (neither first).
[[nodiscard]] inline bool RunsBefore(int priority_a, long long created_a,
                                     int priority_b, long long created_b) {
  if (priority_a != priority_b)
    return priority_a > priority_b;
  return created_a < created_b;
}

/// Synchronous pool requests (no job) only poll the pool every 200 ms and
/// take the first free machine they see, so there is no order among several
/// waiting ones. The precedence rule: a request that sees a free machine
/// lets a waiting request of the same model with a higher priority go
/// first, but at most kPoolYieldMax in a row (the higher one may be pinned
/// to the other side, or have left), so nothing waits forever (B5).
inline constexpr std::chrono::seconds kPoolYieldMax{2};

/// Over its whole wait a request yields at most this much in all.
inline constexpr std::chrono::seconds kPoolYieldTotalMax{3 * kPoolYieldMax};

struct PoolYieldInput {
  /// This request's priority.
  int priority{0};
  /// The highest priority among the model's waiting requests (-1 = none).
  int highest_waiting{-1};
  /// How long this request has already yielded to that priority.
  std::chrono::milliseconds yielded{0};
  /// How long it has yielded in all (every priority).
  std::chrono::milliseconds total_yielded{0};
  /// Relayed here by the partner: it decided already, never yields.
  bool forwarded{false};
};

[[nodiscard]] inline bool PoolShouldYield(const PoolYieldInput& in) {
  return !in.forwarded && in.highest_waiting > in.priority &&
         in.yielded < kPoolYieldMax && in.total_yielded < kPoolYieldTotalMax;
}

/// How long a request has actually yielded: only the stretches in which
/// it stood back count (never the time both machines were busy), booked
/// per waiting priority (0..kPriorityMax) and in all. Each higher
/// priority gets at most kPoolYieldMax of our time however often the
/// machine frees up or the waiters alternate, and the request yields at
/// most kPoolYieldTotalMax over its whole wait.
struct PoolYieldClock {
  using Clock = std::chrono::steady_clock;
  /// Booked yield time per waiting priority.
  std::chrono::milliseconds booked[kPriorityMax + 1]{};
  /// Booked yield time in all.
  std::chrono::milliseconds total{0};
  Clock::time_point began{};
  /// The waiting priority of the open stretch (-1 = none).
  int target{-1};

  [[nodiscard]] bool yielding() const { return began != Clock::time_point{}; }
  [[nodiscard]] std::chrono::milliseconds Open(Clock::time_point now) const {
    return yielding() ? std::chrono::duration_cast<std::chrono::milliseconds>(
                            now - began)
                      : std::chrono::milliseconds(0);
  }
  /// Yielded toward `highest` so far, the open stretch included.
  [[nodiscard]] std::chrono::milliseconds YieldedFor(int highest,
                                                     Clock::time_point now) const {
    if (highest < 0 || highest > kPriorityMax)
      return std::chrono::milliseconds(0);
    return booked[highest] +
           (target == highest ? Open(now) : std::chrono::milliseconds(0));
  }
  /// Yielded in all, the open stretch included.
  [[nodiscard]] std::chrono::milliseconds Total(Clock::time_point now) const {
    return total + Open(now);
  }
  /// A yield toward `highest` starts or goes on. True when a stretch just
  /// started (for the log).
  bool Begin(int highest, Clock::time_point now) {
    if (yielding() && target == highest)
      return false;
    Pause(now);
    target = highest;
    began = now;
    return true;
  }
  /// The request no longer yields (it waits for a machine, or runs): the
  /// open stretch is booked, the clock stops.
  void Pause(Clock::time_point now) {
    if (!yielding())
      return;
    const auto open = Open(now);
    if (target >= 0 && target <= kPriorityMax)
      booked[target] += open;
    total += open;
    began = {};
  }
};

}  // namespace gufo::router

#endif  // GUFO_CLI_SERVE_ROUTER_POOL_HPP_
