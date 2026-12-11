#include "src/sched/policy.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace gufo::sched {

Policy::Policy(PolicyOptions options) : options_(options) {
  if (options_.unit_tokens == 0)
    throw std::invalid_argument("prefill unit must be at least one token");
  const auto& profile = options_.profile;
  if (profile.pass_tokens == 0)
    throw std::invalid_argument(
        "text runner declares no scheduling profile "
        "(TextRunnerDescriptor::scheduling)");
  if (profile.max_layer_groups == 0 || profile.max_yield_decode_width == 0)
    throw std::invalid_argument("invalid text scheduling profile");
}

std::size_t Policy::LayerGroups(const PrefillRate& rate,
                                std::size_t remaining_tokens) const {
  const auto& profile = options_.profile;
  // A short remainder, such as a cached continuation, is a short pass: each
  // group adds a decode round to its time to first token. One within a unit
  // runs unsplit.
  if (remaining_tokens <= options_.unit_tokens)
    return 1;
  const std::size_t tokens = std::min(remaining_tokens, profile.pass_tokens);
  const auto pass = rate.Estimate(tokens);
  // Until a lone pass has been measured, assume a full pass needs the most
  // groups.
  const double groups =
      pass ? std::ceil(*pass / PrefillRate::Milliseconds(kTargetDecoderWait))
           : std::ceil(static_cast<double>(profile.max_layer_groups) *
                       static_cast<double>(tokens) /
                       static_cast<double>(profile.pass_tokens));
  // At most one group per unit of these tokens, which is how arXiv
  // 2510.08055 (section 4.4) sizes its groups: every group adds a decode
  // round to the prompt's time to first token. A dense model's full pass
  // saves too little over unit-sized passes to pay for more rounds; a deep
  // pass still gets groups no longer than a unit-sized pass at that depth.
  const std::size_t units =
      (tokens + options_.unit_tokens - 1) / options_.unit_tokens;
  return std::clamp<std::size_t>(static_cast<std::size_t>(groups), 1,
                                 std::min(profile.max_layer_groups, units));
}

std::optional<DecodeWork> Policy::BetweenGroups(
    std::span<const DecodingRequest> decoding) const {
  if (decoding.empty())
    return std::nullopt;
  return DecodeWork{
      .candidates =
          std::min(decoding.size(), options_.profile.max_yield_decode_width)};
}

std::size_t Policy::NextPrefill(
    std::span<const PrefillingRequest> prefilling) const {
  // A prompt one unit finishes costs its peers at most that unit and goes
  // first even ahead of an aged one, which would otherwise take every unit
  // in unit-sized passes while short peers wait. Sessions bound how many
  // such prompts can overtake.
  const auto rank = [&](const PrefillingRequest& request) {
    if (Short(request))
      return std::tuple(0, request.remaining_tokens, request.arrival);
    if (request.waited_tokens >= kPrefillAging * request.remaining_tokens)
      return std::tuple(1, std::size_t{0}, request.arrival);
    return std::tuple(2, request.remaining_tokens, request.arrival);
  };
  const auto next = std::ranges::min_element(prefilling, {}, rank);
  return static_cast<std::size_t>(next - prefilling.begin());
}

Work Policy::Next(const WorkQueues& queues, const PrefillRate& rate) const {
  if (queues.prefilling.empty() && queues.decoding.empty())
    throw std::invalid_argument("work decision requires a resident request");
  const std::size_t next =
      queues.prefilling.empty() ? 0 : NextPrefill(queues.prefilling);

  const auto due = std::ranges::count_if(
      queues.decoding,
      [](const DecodingRequest& request) { return request.due; });
  // Give simultaneous new requests one bounded chunk to form their first
  // batch. Once decoding starts, every due decoder runs before more prefill.
  const bool assemble_initial_batch =
      queues.forming_batch && queues.after_decode &&
      !queues.prefilling.empty() && Short(queues.prefilling[next]) &&
      std::ranges::none_of(queues.decoding, &DecodingRequest::started);
  if (!queues.prefilling.empty() && !queues.decoding.empty() &&
      (due == 0 || assemble_initial_batch)) {
    // A runner that cannot stop a prompt mid-way runs all of it.
    if (!options_.incremental_prefill)
      return PrefillWork{.request = next, .beside_decoders = true};
    // The runner keeps its efficient pass width and splits the pass by
    // layers, so decoders wait for one group, not one pass.
    return PrefillWork{.request = next,
                       .beside_decoders = true,
                       .max_tokens = options_.profile.pass_tokens,
                       .layer_groups = LayerGroups(
                           rate, queues.prefilling[next].remaining_tokens)};
  }

  if (!queues.decoding.empty()) {
    return DecodeWork{.candidates = due != 0 ? static_cast<std::size_t>(due)
                                             : queues.decoding.size(),
                      .due_only = due != 0};
  }

  // Bound work for short waiting prefills and captures as well as decoders.
  // Long prefills alone retain the model's efficient chunk size.
  bool peer_waiting = queues.capturing;
  for (std::size_t peer = 0; peer < queues.prefilling.size(); ++peer)
    peer_waiting |= peer != next && Short(queues.prefilling[peer]);
  return PrefillWork{.request = next,
                     .peer_waiting = peer_waiting,
                     .max_tokens = options_.incremental_prefill && peer_waiting
                                       ? std::optional(options_.unit_tokens)
                                       : std::nullopt};
}

}  // namespace gufo::sched
