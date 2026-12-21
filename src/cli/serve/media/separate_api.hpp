// Music source separation behind /v1/audio/separate (`gufo serve separate`,
// Mel-Band RoFormer vocals model).
// Written with AI assistance (Claude Code).
// gufo-studio-windows; no upstream capability (see media_service.hpp).
#ifndef GUFO_SERVER_MEDIA_SEPARATE_API_HPP_
#define GUFO_SERVER_MEDIA_SEPARATE_API_HPP_

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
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

inline constexpr std::string_view kSeparateApiPath = "/v1/audio/separate";

/// Runs the model: audio[channel][frames] planar at `sample_rate` with
/// `channels` channels in, stems[target][channel][frames] out (the model's
/// target stems, usually one: vocals); `progress` (0..1) returns false to
/// stop. False with *error on failure.
using SeparateRunner = std::function<bool(
    const std::vector<float>& audio, std::size_t frames,
    std::vector<float>* stems, const std::function<bool(double)>& progress,
    std::string* error)>;

struct SeparateServiceOptions {
  std::string model_id{"melband-roformer-vocals"};
  std::string device{"cpu"};  // /v1/models `device`
  std::string details;        // /v1/models `runtime`
  double max_seconds{900.0};  // longest accepted input
  int sample_rate{44100};     // the model's rate
  int channels{2};            // the model's channels
  std::vector<std::string> targets{"vocals"};  // the runner's stems
  std::string other{"instrumental"};           // mix - sum of the targets
  SeparateRunner runner;
};

/// Stem separation (sung vocals / instrumental):
///   POST /v1/audio/separate  JSON {audio (WAV / FLAC / MP3 / Ogg as data
///        URL, base64 or https URL), stems (["vocals", "instrumental"]; the
///        other stem also answers to "accompaniment", "no_vocals", "other"),
///        response_format ("wav"), sample_format ("s16" | "f32"), async
///        (false)} or multipart/form-data with the file in `file` (or
///        `audio`), `stems` as a comma-separated text field and the other
///        fields as text
///        -> JSON {id, object "audio.separation", model, sample_rate 44100,
///        channels (1 or 2, as the input), response_format, stems [names],
///        <name>: data URL per stem, input_seconds, input_sample_rate,
///        input_channels, seconds} (async: 202 + job JSON)
///   GET  /v1/audio/separate/{id}            job status
///   GET  /v1/audio/separate/{id}/content    the JSON above
///   GET  /v1/audio/separate/{id}/{stem}     audio/wav of one stem
/// Input of any rate is resampled to the model rate; mono is fed as two equal
/// channels and answered in mono, more than two channels use the first two.
/// One worker runs the jobs in order; results are kept for an hour (at most
/// kKeptJobs).
class SeparateService final : public MediaService {
public:
  static constexpr std::size_t kQueueCapacity = 8;
  static constexpr std::size_t kKeptJobs = 8;
  static constexpr std::size_t kMaxRequestBytes = 512U << 20U;

  explicit SeparateService(SeparateServiceOptions options);
  ~SeparateService() override;
  SeparateService(const SeparateService&) = delete;
  SeparateService& operator=(const SeparateService&) = delete;

  [[nodiscard]] bool ready() const override { return true; }
  [[nodiscard]] std::string model_id() const override {
    return options_.model_id;
  }
  [[nodiscard]] std::string_view capability() const override {
    return "music_separation";
  }
  [[nodiscard]] std::string_view owned_by() const override {
    return "operator-supplied-mel-band-roformer";
  }
  void Describe(json::Value* entry, bool ready) const override;
  [[nodiscard]] bool HandlesPath(std::string_view path) const override;
  [[nodiscard]] std::string_view unavailable_message() const override {
    return "the music separator is not ready";
  }
  [[nodiscard]] std::string_view unavailable_code() const override {
    return "separate_service_unavailable";
  }

  HttpResponse Handle(const HttpRequest& request) override;

  /// The stem a request name means ("" when unknown).
  [[nodiscard]] std::string CanonicalStem(std::string_view name) const;

private:
  struct Job;
  HttpResponse Submit(const HttpRequest& request);
  HttpResponse Status(const std::string& id, std::string_view part);
  void Worker();
  void ExpireLocked();

  SeparateServiceOptions options_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::map<std::string, std::shared_ptr<Job>> jobs_;
  std::uint64_t next_id_{1};
  bool stop_{false};
  std::thread worker_;
};

[[nodiscard]] bool IsSeparateApiPath(std::string_view path) noexcept;

}  // namespace gufo::server

#endif  // GUFO_SERVER_MEDIA_SEPARATE_API_HPP_
