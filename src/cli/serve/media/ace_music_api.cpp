// Written with AI assistance (Claude Code). Structure of yue2_api.cpp.
#include "src/cli/serve/media/ace_music_api.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <system_error>
#include <utility>
#include <vector>

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/media/music_api.hpp"
#include "src/cli/serve/music_encode.hpp"
#include "src/core/json.hpp"
#include "src/models/ace_step/audio_io.hpp"
#include "src/models/ace_music/output.hpp"
#include "src/models/ace_music/pipeline.hpp"

#if !defined(ENGINE_ENABLE_HIP)
namespace gufo::models::ace_music {
SongPipeline::~SongPipeline() = default;
}  // namespace gufo::models::ace_music
#endif

namespace gufo::server {
namespace {

namespace a = models::ace_music;

std::int64_t Now() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

HttpResponse Json(int status, std::string reason, const json::Value& body) {
  HttpResponse response;
  response.status = status;
  response.reason = std::move(reason);
  response.body = body.dump();
  response.headers = {{"Content-Type", "application/json"}};
  return response;
}

HttpResponse Error(int status, std::string reason, std::string message,
                   std::string code) {
  json::Value root = json::Value::object();
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = status >= 500 ? "server_error" : "invalid_request_error";
  error["code"] = std::move(code);
  root["error"] = std::move(error);
  return Json(status, std::move(reason), root);
}

}  // namespace

struct AceMusicService::Job {
  std::string id;
  a::SongRequest request;
  std::string status{"queued"};
  std::string phase;
  double progress{0};
  std::string error;
  MusicOutputFormat format;
  std::string output;
  std::string plan, caption, language;
  double audio_seconds{0};
  double generation_seconds{0};
  double lm_seconds{0}, dit_seconds{0}, decode_seconds{0};
  int codes{0};
  std::atomic<bool> cancel{false};
  std::int64_t created_at{0};
  std::int64_t completed_at{0};
  bool done{false};
};

bool IsAceMusicModelDir(const std::filesystem::path& dir) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(dir / "config.json", ec) ||
      !std::filesystem::is_directory(dir / "dit", ec) ||
      !std::filesystem::is_directory(dir / "decoder", ec))
    return false;
  std::ifstream in(dir / "config.json", std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), {});
  return text.find("\"ace-music-v1-flash\"") != std::string::npos;
}

bool AceMusicService::HandlesPath(std::string_view path) const {
  return IsMusicApiPath(path);
}

AceMusicService::AceMusicService(const std::filesystem::path& model_dir,
                                 std::string model_id)
    : model_id_(model_id.empty() ? "ace-music-v1-flash" : std::move(model_id)) {
  if (!IsAceMusicModelDir(model_dir)) {
    init_error_ = "not an ACE Music V1 Flash folder (config.json, lm/, dit/, "
                  "decoder/): " + model_dir.string();
    return;
  }
#if defined(ENGINE_ENABLE_HIP)
  auto loaded = std::make_shared<a::SongPipeline>();
  a::PipelineOptions options;
  if (const char* depth = std::getenv("GUFO_ACE_MUSIC_LOOP_DEPTH"))
    options.loop_depth = std::clamp(std::atoi(depth), 1, 3);
  if (loaded->Load(model_dir, options, &init_error_)) {
    pipeline_ = std::move(loaded);
    worker_ = std::thread([this] { Worker(); });
  }
#else
  init_error_ = "ACE Music needs a ROCm HIP build of gufo";
#endif
}

AceMusicService::~AceMusicService() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
    for (auto& [id, job] : jobs_) job->cancel = true;
  }
  changed_.notify_all();
  if (worker_.joinable())
    worker_.join();
}

void AceMusicService::Describe(json::Value* entry, bool /*ready*/) const {
  (*entry)["license"] = "weights ACE Music v1 Flash Community License";
}

void AceMusicService::ExpireLocked() {
  const std::int64_t now = Now();
  std::vector<std::pair<std::int64_t, std::string>> finished;
  for (const auto& [id, job] : jobs_)
    if (job->done)
      finished.emplace_back(job->completed_at, id);
  std::sort(finished.begin(), finished.end());
  const std::size_t surplus =
      finished.size() > kKeptJobs ? finished.size() - kKeptJobs : 0;
  for (std::size_t i = 0; i < finished.size(); ++i)
    if (i < surplus || now - finished[i].first > 3600)
      jobs_.erase(finished[i].second);
}

void AceMusicService::Worker() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock lock(mutex_);
      changed_.wait(lock, [&] { return stop_ || !queue_.empty(); });
      if (stop_)
        return;
      job = queue_.front();
      queue_.pop_front();
      job->status = "in_progress";
    }
    std::string error, output;
    bool ok = false;
    a::SongResult result;
    const auto started = std::chrono::steady_clock::now();
#if defined(ENGINE_ENABLE_HIP)
    ok = pipeline_->Generate(
        job->request, &result,
        [this, job](const std::string& phase, double fraction) {
          std::lock_guard lock(mutex_);
          // plan 0-5 %, music 5-60 %, diffusion 60-90 %, decode 90-100 %.
          double base = 0, span = 0.05;
          if (phase == "music") base = 0.05, span = 0.55;
          else if (phase == "diffusion") base = 0.6, span = 0.3;
          else if (phase == "decode") base = 0.9, span = 0.1;
          else if (phase == "done") base = 1.0, span = 0;
          job->progress = base + span * fraction;
          job->phase = phase;
        },
        &job->cancel, &error);
    if (ok) {
      // Listening master as audio_output.py write_wav: one track gain to
      // -16 LUFS, then the 4x oversampled soft clip (was a hard clip).
      const double gain = a::TrackGain(result.pcm);
      const std::vector<float> master = a::ListeningMaster(result.pcm, gain);
      const std::size_t n = master.size() / 2;
      std::vector<float> planar(master.size());
      for (std::size_t i = 0; i < n; ++i) {
        planar[i] = master[2 * i];
        planar[n + i] = master[2 * i + 1];
      }
      Logger::Info("music", "job=" + job->id + " ace-music loudness gain " +
                                std::to_string(20.0 * std::log10(gain)) + " dB");
      const std::string wav = models::ace_step::EncodeStereoWav(planar, 48000);
      ok = EncodeMusic(wav, job->format, &output, &error);
    }
#endif
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    Logger::Info("music", "job=" + job->id + " ace-music " + (ok ? std::string("ok") : "failed: " + error) +
                              " audio_s=" + std::to_string(result.pcm.size() / 2 / 48000.0) +
                              " total_s=" + std::to_string(total) +
                              " codes=" + std::to_string(result.codes.size()));
    {
      std::lock_guard lock(mutex_);
      job->plan = result.plan;
      job->caption = result.caption;
      job->language = result.language;
      job->audio_seconds = result.pcm.size() / 2 / 48000.0;
      job->generation_seconds = total;
      job->lm_seconds = result.plan_seconds + result.music_seconds;
      job->dit_seconds = result.dit_seconds;
      job->decode_seconds = result.decode_seconds;
      job->codes = static_cast<int>(result.codes.size());
      job->status = ok ? "completed" : "failed";
      job->error = error;
      job->output = std::move(output);
      job->progress = 1.0;
      job->completed_at = Now();
      job->done = true;
    }
    changed_.notify_all();
  }
}

HttpResponse AceMusicService::Handle(const HttpRequest& request) {
  if (request.path == kMusicApiPath) {
    if (request.method != "POST")
      return Error(405, "Method Not Allowed", "use POST", "method_not_allowed");
    return Submit(request);
  }
  std::string rest(request.path.substr(kMusicApiPath.size() + 1));
  if (request.method == "DELETE") {
    std::lock_guard lock(mutex_);
    const auto it = jobs_.find(rest);
    if (it == jobs_.end())
      return Error(404, "Not Found", "unknown music job " + rest, "not_found");
    it->second->cancel = true;
    json::Value body = json::Value::object();
    body["id"] = rest;
    body["deleted"] = true;
    return Json(200, "OK", body);
  }
  if (request.method != "GET")
    return Error(405, "Method Not Allowed", "use GET", "method_not_allowed");
  bool content = false;
  if (const auto slash = rest.find('/'); slash != std::string::npos) {
    const std::string verb = rest.substr(slash);
    rest.resize(slash);
    if (verb != "/content")
      return Error(404, "Not Found", "unknown music path", "not_found");
    content = true;
  }
  return Status(rest, content);
}

HttpResponse AceMusicService::Submit(const HttpRequest& request) {
  json::Value body;
  try {
    const std::string_view text = request.body;
    body = json::parse(std::string(
        text.substr(0, 3) == "\xEF\xBB\xBF" ? text.substr(3) : text));
  } catch (const std::exception&) {
    return Error(400, "Bad Request", "request body must be valid JSON",
                 "parse_error");
  }
  if (!body.is_object())
    return Error(400, "Bad Request", "request body must be a JSON object",
                 "invalid_request");
  auto job = std::make_shared<Job>();
  a::SongRequest& r = job->request;
  r.caption = body.member_str("prompt");
  if (r.caption.empty()) r.caption = body.member_str("tags", body.member_str("style"));
  if (r.caption.empty())
    return Error(400, "Bad Request", "prompt (description of the song) is required",
                 "missing_prompt");
  r.lyrics = body.member_str("lyrics");
  r.language = body.member_str("language");
  if (r.lyrics.size() > 16000 || r.caption.size() > 4000)
    return Error(400, "Bad Request", "lyrics or prompt too long", "invalid_request");
  if (const json::Value* seed = body.find("seed"); seed != nullptr && seed->is_number())
    r.seed = static_cast<std::uint64_t>(seed->as_double());
  else
    r.seed = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count() & 0x7fffffff);
  const double duration = body.member_double("duration", 0.0);
  if (!std::isfinite(duration) || duration < 0 || duration > 600 || (duration > 0 && duration < 10))
    return Error(400, "Bad Request", "duration must be 0 (planned) or 10..600 seconds",
                 "invalid_duration");
  r.duration = duration;
  if (const json::Value* steps = body.find("steps"); steps != nullptr && steps->is_number()) {
    if (steps->as_double() < 1 || steps->as_double() > 100)
      return Error(400, "Bad Request", "steps must be 1..100", "invalid_steps");
    r.steps = static_cast<int>(steps->as_double());
  }
  {
    std::string message, code;
    if (!ParseMusicOutputFormat(body, &job->format, &message, &code))
      return Error(400, "Bad Request", std::move(message), std::move(code));
  }
  const json::Value* async_value = body.find("async");
  const bool async = async_value != nullptr && async_value->as_bool();
  {
    std::lock_guard lock(mutex_);
    ExpireLocked();
    if (queue_.size() >= kQueueCapacity)
      return Error(429, "Too Many Requests", "music queue is full", "queue_full");
    job->id = "music_" + std::to_string(next_id_++);
    job->created_at = Now();
    jobs_[job->id] = job;
    queue_.push_back(job);
  }
  changed_.notify_all();
  if (async)
    return Status(job->id, false);
  {
    std::unique_lock lock(mutex_);
    while (!job->done && !(request.is_cancelled && request.is_cancelled()))
      changed_.wait_for(lock, std::chrono::seconds(1));
    if (!job->done) {
      job->cancel = true;
      return Error(499, "Client Closed Request", "request cancelled", "cancelled");
    }
  }
  return Status(job->id, true);
}

HttpResponse AceMusicService::Status(const std::string& id, bool content) {
  std::lock_guard lock(mutex_);
  const auto it = jobs_.find(id);
  if (it == jobs_.end())
    return Error(404, "Not Found", "unknown music job " + id, "not_found");
  const Job& job = *it->second;
  if (content) {
    if (job.status == "failed")
      return Error(500, "Internal Server Error", job.error, "generation_failed");
    if (!job.done)
      return Error(409, "Conflict", "music job is not finished", "not_ready");
    HttpResponse response;
    response.body = job.output;
    response.headers = {
        {"Content-Type", job.format.content_type},
        {"Content-Disposition", "attachment; filename=\"" + job.format.filename + "\""},
        {"X-Gufo-Music-Id", job.id},
        {"X-Gufo-Seed", std::to_string(job.request.seed)},
        {"X-Gufo-Generation-Seconds", std::to_string(job.generation_seconds)}};
    return response;
  }
  json::Value body = json::Value::object();
  body["id"] = job.id;
  body["object"] = "audio.music";
  body["model"] = model_id_;
  body["status"] = job.status;
  body["phase"] = job.phase;
  body["progress"] = static_cast<double>(std::lround(job.progress * 100));
  body["created_at"] = static_cast<double>(job.created_at);
  if (job.done)
    body["completed_at"] = static_cast<double>(job.completed_at);
  body["seed"] = std::to_string(job.request.seed);
  body["prompt"] = job.request.caption;
  body["steps"] = static_cast<double>(job.request.steps);
  if (job.done) {
    body["duration"] = job.audio_seconds;
    body["generation_seconds"] = job.generation_seconds;
    body["lm_seconds"] = job.lm_seconds;
    body["dit_seconds"] = job.dit_seconds;
    body["decode_seconds"] = job.decode_seconds;
    body["codes"] = static_cast<double>(job.codes);
    body["plan"] = job.plan;
    body["caption"] = job.caption;
    body["language"] = job.language;
  }
  body["response_format"] = job.format.name;
  if (!job.error.empty())
    body["error"] = job.error;
  body["preview_url"] = nullptr;
  return Json(job.done || job.status != "queued" ? 200 : 202,
              job.done ? "OK" : "Accepted", body);
}

}  // namespace gufo::server
