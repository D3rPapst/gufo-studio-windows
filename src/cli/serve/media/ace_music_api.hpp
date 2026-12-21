// ACE Music V1 Flash songs behind /v1/audio/music (`gufo serve music --model
// <ACE-Music-V1-Flash folder>`). gufo-studio-windows; no upstream capability
// (see media_service.hpp). Weights: ACE Music v1 Flash Community License
// (docs/models/ace-music.md). Written with AI assistance (Claude Code).
#ifndef GUFO_SERVER_MEDIA_ACE_MUSIC_API_HPP_
#define GUFO_SERVER_MEDIA_ACE_MUSIC_API_HPP_

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include "src/cli/serve/media/media_service.hpp"

namespace gufo::models::ace_music {
class SongPipeline;
}

namespace gufo::server {

/// ACE Music V1 Flash behind the music API of `gufo serve music`:
///   POST /v1/audio/music {prompt | tags | style (description of the song),
///        lyrics ("[Verse]" / "[Chorus]" sections, empty = instrumental),
///        language (vocal language code when the plan names none),
///        duration (seconds, 0 = the model plans the length, 10..600),
///        seed, steps (DiT solver intervals, default 16), response_format,
///        bitrate_kbps, async}
///        -> the audio (async: 202 + job JSON with the model's `plan`)
///   GET  /v1/audio/music/{id}          job status
///   GET  /v1/audio/music/{id}/content  the audio
/// One worker generates the jobs in order; results are kept for an hour.
class AceMusicService final : public MediaService {
public:
  static constexpr std::size_t kQueueCapacity = 8;
  static constexpr std::size_t kKeptJobs = 16;

  AceMusicService(const std::filesystem::path& model_dir, std::string model_id);
  ~AceMusicService();
  AceMusicService(const AceMusicService&) = delete;
  AceMusicService& operator=(const AceMusicService&) = delete;

  [[nodiscard]] bool ready() const override { return pipeline_ != nullptr; }
  [[nodiscard]] const std::string& initialization_error() const {
    return init_error_;
  }
  [[nodiscard]] std::string model_id() const override { return model_id_; }
  [[nodiscard]] std::string_view capability() const override {
    return "music";
  }
  [[nodiscard]] std::string_view owned_by() const override {
    return "operator-supplied-ace-music";
  }
  [[nodiscard]] bool HandlesPath(std::string_view path) const override;
  [[nodiscard]] std::string_view unavailable_message() const override {
    return "ACE Music is not ready";
  }
  [[nodiscard]] std::string_view unavailable_code() const override {
    return "music_service_unavailable";
  }
  void Describe(json::Value* entry, bool ready) const override;

  HttpResponse Handle(const HttpRequest& request) override;

private:
  struct Job;
  HttpResponse Submit(const HttpRequest& request);
  HttpResponse Status(const std::string& id, bool content);
  void Worker();
  void ExpireLocked();

  std::string model_id_;
  std::string init_error_;
  std::shared_ptr<models::ace_music::SongPipeline> pipeline_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::map<std::string, std::shared_ptr<Job>> jobs_;
  std::uint64_t next_id_{1};
  bool stop_{false};
  std::thread worker_;
};

/// True when `dir` is an ACE Music V1 Flash release folder (config.json with
/// "model": "ace-music-v1-flash", lm/, dit/, decoder/).
[[nodiscard]] bool IsAceMusicModelDir(const std::filesystem::path& dir);

}  // namespace gufo::server

#endif  // GUFO_SERVER_MEDIA_ACE_MUSIC_API_HPP_
