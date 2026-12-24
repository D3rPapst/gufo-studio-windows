#include "src/core/platform/process.hpp"

#include <chrono>
#include <string>
#include <utility>

#include "src/core/platform/watched_process.hpp"

namespace gufo::platform {

bool RunCapture(const char* program, std::span<const std::string> arguments,
                std::string* output, std::string* error) {
  // This fork's callers pass a full argv: arguments[0] is the program name.
  // RunWatched writes the program name itself, so it is left out here;
  // otherwise ffprobe receives "ffprobe" as an input file.
  if (!arguments.empty())
    arguments = arguments.subspan(1);
  const ProcessWatch watch;
  ProcessResult result = RunWatched(program, arguments, watch, output);
  if (result.end == ProcessEnd::kExited && result.status == 0)
    return true;
  if (result.end == ProcessEnd::kExited) {
    result.error = std::string(program) + " exited with status " +
                   std::to_string(result.status);
  } else if (result.end == ProcessEnd::kStalled) {
    result.error =
        std::string(program) + " made no progress for " +
        std::to_string(
            std::chrono::duration_cast<std::chrono::seconds>(watch.limits.stall)
                .count()) +
        " s";
  }
  if (error != nullptr)
    *error = std::move(result.error);
  return false;
}

}  // namespace gufo::platform
