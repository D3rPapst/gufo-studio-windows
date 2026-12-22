// Request body limits for audio uploads (gufo serve separate / isolate and
// the router routes in front of them).
// Written with AI assistance (Claude Code), 2.2.32.
#ifndef GUFO_CLI_SERVE_REQUEST_LIMITS_HPP_
#define GUFO_CLI_SERVE_REQUEST_LIMITS_HPP_

#include <cstddef>
#include <span>
#include <string_view>

namespace gufo::server {

/// `gufo serve` body limit when --max-request-bytes is not given.
inline constexpr std::size_t kDefaultMaxRequestBytes =
    static_cast<std::size_t>(8) * 1024 * 1024;
/// Songs are 10-60 MB as WAV and a third more as base64 JSON; with 8 MiB
/// the separate worker refused almost every song with 413.
inline constexpr std::size_t kAudioUploadMaxRequestBytes =
    static_cast<std::size_t>(256) * 1024 * 1024;

/// Default body limit of `gufo serve <subcommand>`: 256 MiB for the
/// audio-upload workers `separate` and `isolate`, 8 MiB otherwise.
[[nodiscard]] inline std::size_t DefaultMaxRequestBytes(
    std::string_view subcommand) {
  if (subcommand == "separate" || subcommand == "isolate")
    return kAudioUploadMaxRequestBytes;
  return kDefaultMaxRequestBytes;
}

/// True when `args` sets --max-request-bytes (`--max-request-bytes N` or
/// `--max-request-bytes=N`); an explicit value always wins over the default.
[[nodiscard]] inline bool HasMaxRequestBytesOption(
    std::span<const char* const> args) {
  constexpr std::string_view kFlag = "--max-request-bytes";
  for (const char* a : args) {
    if (a == nullptr)
      continue;
    const std::string_view arg = a;
    if (arg == kFlag || (arg.size() > kFlag.size() && arg.starts_with(kFlag) &&
                         arg[kFlag.size()] == '='))
      return true;
  }
  return false;
}

/// The router front's --max-request-bytes (64 MiB in production) refused
/// songs on the audio-upload routes (a 5 min stereo WAV is 53 MB, 71 MB as
/// base64 JSON). These routes accept at least this much; the worker's own
/// limit (max-request-bytes of the preset section) still applies behind it.
[[nodiscard]] inline std::size_t RouteBodyMinimum(std::string_view path) {
  if (path == "/v1/audio/separate" || path == "/v1/audio/isolate" ||
      path == "/v1/audio/convert")
    return kAudioUploadMaxRequestBytes;
  return 0;
}

}  // namespace gufo::server

#endif  // GUFO_CLI_SERVE_REQUEST_LIMITS_HPP_
