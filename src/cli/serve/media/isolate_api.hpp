// inworld voice-isolator v1 behind /v1/audio/isolate (`gufo serve isolate`).
// Written with AI assistance (Claude Code).
// gufo-studio-windows; no upstream capability (see media_service.hpp).
#ifndef GUFO_SERVER_MEDIA_ISOLATE_API_HPP_
#define GUFO_SERVER_MEDIA_ISOLATE_API_HPP_

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/cli/serve/media/media_service.hpp"

namespace gufo::server {

inline constexpr std::string_view kIsolateApiPath = "/v1/audio/isolate";

/// Runs the network: 48 kHz mono in, voice out; `progress` (0..1) returns
/// false to stop. False with *error on failure.
using IsolateRunner = std::function<bool(
    const std::vector<float>& audio, std::vector<float>* voice,
    const std::function<bool(double)>& progress, std::string* error)>;

struct IsolateServiceOptions {
  std::string model_id{"voice-isolator"};
  std::string device{"cpu"};   // /v1/models `device`
  std::string details;         // /v1/models `runtime`
  double max_seconds{900.0};   // longest accepted input
  IsolateRunner runner;
};

/// Speech isolation (inworld voice-isolator v1, 48 kHz):
///   POST /v1/audio/isolate  JSON {audio (WAV / FLAC / MP3 / Ogg as data
///        URL, base64 or https URL), response_format ("wav" | "flac"),
///        sample_format ("s16" | "f32", WAV only), background (false),
///        async (false)} or multipart/form-data with the file in `file` (or
///        `audio`) and the same fields as text
///        -> JSON {id, object "audio.isolation", model, sample_rate 48000,
///        channels 1, response_format, voice, background?: data URLs,
///        input_seconds, input_sample_rate, seconds}
///        (async: 202 + job JSON)
///   GET  /v1/audio/isolate/{id}             job status
///   GET  /v1/audio/isolate/{id}/content     the JSON above
///   GET  /v1/audio/isolate/{id}/voice       audio/wav | audio/flac
///   GET  /v1/audio/isolate/{id}/background  (only when requested)
/// Input of any rate and channel count is mixed down and resampled to
/// 48 kHz; background = input - voice. One worker runs the jobs in order;
/// results are kept for an hour (at most kKeptJobs).
class IsolateService final : public MediaService {
public:
  static constexpr std::size_t kQueueCapacity = 8;
  static constexpr std::size_t kKeptJobs = 16;
  static constexpr std::size_t kMaxRequestBytes = 512U << 20U;

  explicit IsolateService(IsolateServiceOptions options);
  ~IsolateService() override;
  IsolateService(const IsolateService&) = delete;
  IsolateService& operator=(const IsolateService&) = delete;

  [[nodiscard]] bool ready() const override { return true; }
  [[nodiscard]] std::string model_id() const override {
    return options_.model_id;
  }
  [[nodiscard]] std::string_view capability() const override {
    return "voice_isolation";
  }
  [[nodiscard]] std::string_view owned_by() const override {
    return "operator-supplied-inworld-voice-isolator";
  }
  void Describe(json::Value* entry, bool ready) const override;
  [[nodiscard]] bool HandlesPath(std::string_view path) const override;
  [[nodiscard]] std::string_view unavailable_message() const override {
    return "the voice isolator is not ready";
  }
  [[nodiscard]] std::string_view unavailable_code() const override {
    return "isolate_service_unavailable";
  }

  HttpResponse Handle(const HttpRequest& request) override;

private:
  struct Job;
  HttpResponse Submit(const HttpRequest& request);
  HttpResponse Status(const std::string& id, std::string_view part);
  void Worker();
  void ExpireLocked();

  IsolateServiceOptions options_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::map<std::string, std::shared_ptr<Job>> jobs_;
  std::uint64_t next_id_{1};
  bool stop_{false};
  std::thread worker_;
};

[[nodiscard]] bool IsIsolateApiPath(std::string_view path) noexcept;

}  // namespace gufo::server

#endif  // GUFO_SERVER_MEDIA_ISOLATE_API_HPP_
