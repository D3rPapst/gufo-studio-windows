// Speech isolation behind /v1/audio/isolate (see isolate_api.hpp).
// Written with AI assistance (Claude Code).
#include "src/cli/serve/media/isolate_api.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <span>
#include <utility>

#include "src/cli/serve/multipart.hpp"
#include "src/core/audio.hpp"
#include "src/core/base64.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/models/voice_isolator/audio_files.hpp"

namespace gufo::server {
namespace {

namespace vi = models::voice_isolator;

constexpr int kRate = 48000;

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

std::string DataUrl(std::string_view mime, const std::string& bytes) {
  return "data:" + std::string(mime) + ";base64," + core::EncodeBase64(bytes);
}

// "true" / "1" / "yes" (multipart text) or a JSON bool.
bool TextFlag(std::string_view text) {
  return text == "true" || text == "1" || text == "yes" || text == "on";
}

}  // namespace

struct IsolateService::Job {
  std::string id;
  std::vector<std::uint8_t> input;  // encoded, decoded by the worker
  bool flac{false};
  bool f32{false};
  bool background{false};
  std::string status{"queued"};
  double progress{0};
  std::string error;
  std::string error_code;
  std::string voice, rest;  // encoded results
  double input_seconds{0};
  int input_rate{0};
  int input_channels{0};
  double seconds{0};
  std::int64_t created_at{0};
  std::int64_t completed_at{0};
  bool done{false};
  std::atomic<bool> cancelled{false};
};

bool IsIsolateApiPath(std::string_view path) noexcept {
  return path == kIsolateApiPath ||
         (path.size() > kIsolateApiPath.size() &&
          path.substr(0, kIsolateApiPath.size()) == kIsolateApiPath &&
          path[kIsolateApiPath.size()] == '/');
}

bool IsolateService::HandlesPath(std::string_view path) const {
  return IsIsolateApiPath(path);
}

IsolateService::IsolateService(IsolateServiceOptions options)
    : options_(std::move(options)) {
  worker_ = std::thread([this] { Worker(); });
}

IsolateService::~IsolateService() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  changed_.notify_all();
  if (worker_.joinable())
    worker_.join();
}

void IsolateService::Describe(json::Value* entry, bool /*ready*/) const {
  (*entry)["device"] = options_.device;
  if (!options_.details.empty())
    (*entry)["runtime"] = options_.details;
  (*entry)["sample_rate"] = static_cast<double>(kRate);
  (*entry)["max_seconds"] = options_.max_seconds;
}

void IsolateService::ExpireLocked() {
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

void IsolateService::Worker() {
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
    const auto start = std::chrono::steady_clock::now();
    std::string error, code = "isolation_failed";
    bool ok = true;
    std::vector<float> audio, voice;
    // Decode (any rate, any channels) -> mono -> 48 kHz.
    try {
      core::AudioLimits limits;
      limits.formats = core::AudioFormats::kAll;
      limits.max_channels = 8;
      limits.max_seconds =
          static_cast<std::uint64_t>(std::ceil(options_.max_seconds));
      limits.downmix_mono = true;
      const core::DecodedAudio decoded = core::DecodeAudio(
          std::as_bytes(std::span(job->input)), limits,
          [job] { return job->cancelled.load(); });
      job->input_rate = static_cast<int>(decoded.sample_rate);
      job->input_seconds = static_cast<double>(decoded.samples.size()) /
                           static_cast<double>(decoded.sample_rate);
      audio = decoded.sample_rate == kRate
                  ? decoded.samples
                  : core::Resample(decoded.samples, decoded.sample_rate, kRate);
    } catch (const std::exception& e) {
      ok = false;
      error = std::string("audio: ") + e.what();
      code = "invalid_audio";
    }
    if (ok && audio.empty()) {
      ok = false;
      error = "audio: no samples";
      code = "invalid_audio";
    }
    if (ok)
      ok = options_.runner(
          audio, &voice,
          [this, job](double fraction) {
            std::lock_guard lock(mutex_);
            job->progress = fraction;
            return !stop_ && !job->cancelled.load();
          },
          &error);
    std::string voice_file, rest_file;
    if (ok) {
      if (voice.size() != audio.size()) {
        ok = false;
        error = "the isolator returned a wrong length";
      }
    }
    if (ok) {
      auto encode = [&](std::span<const float> samples) {
        return job->flac ? vi::EncodeFlac(samples, kRate)
                         : vi::EncodeWav(samples, kRate,
                                         job->f32 ? vi::WavSamples::kFloat32
                                                  : vi::WavSamples::kPcm16);
      };
      voice_file = encode(voice);
      if (job->background) {
        std::vector<float> rest(audio.size());
        for (std::size_t i = 0; i < audio.size(); ++i)
          rest[i] = audio[i] - voice[i];
        rest_file = encode(rest);
      }
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    {
      std::lock_guard lock(mutex_);
      job->status = ok ? "completed"
                       : (job->cancelled.load() ? "cancelled" : "failed");
      job->error = ok ? std::string() : error;
      job->error_code = ok ? std::string() : code;
      job->voice = std::move(voice_file);
      job->rest = std::move(rest_file);
      job->input.clear();
      job->input.shrink_to_fit();
      job->seconds = seconds;
      job->progress = 1.0;
      job->completed_at = Now();
      job->done = true;
    }
    changed_.notify_all();
  }
}

HttpResponse IsolateService::Handle(const HttpRequest& request) {
  if (request.path == kIsolateApiPath) {
    if (request.method != "POST")
      return Error(405, "Method Not Allowed", "use POST", "method_not_allowed");
    return Submit(request);
  }
  if (request.method != "GET")
    return Error(405, "Method Not Allowed", "use GET", "method_not_allowed");
  std::string rest(request.path.substr(kIsolateApiPath.size() + 1));
  std::string part;
  if (const auto slash = rest.find('/'); slash != std::string::npos) {
    part = rest.substr(slash + 1);
    rest.resize(slash);
    if (part != "content" && part != "voice" && part != "background")
      return Error(404, "Not Found", "unknown isolate path", "not_found");
  }
  return Status(rest, part);
}

HttpResponse IsolateService::Submit(const HttpRequest& request) {
  if (request.body.size() > kMaxRequestBytes)
    return Error(413, "Payload Too Large", "request body is too large",
                 "payload_too_large");
  auto job = std::make_shared<Job>();
  std::string audio_url, format = "wav", sample_format = "s16";
  bool async = false;
  const std::string content_type = request.header("content-type");
  if (content_type.starts_with("multipart/form-data")) {
    bool have_file = false;
    MultipartResult form;
    try {
      form = ParseMultipart(
          content_type, request.body, {.max_fields = 16, .unique_names = true},
          [&](const MultipartField& field) {
            if (field.name == "file" || field.name == "audio") {
              if (field.has_filename || field.name == "file") {
                job->input.assign(field.content.begin(), field.content.end());
                have_file = true;
              } else {
                audio_url = std::string(field.content);
              }
            } else if (field.name == "response_format") {
              format = std::string(field.content);
            } else if (field.name == "sample_format") {
              sample_format = std::string(field.content);
            } else if (field.name == "background") {
              job->background = TextFlag(field.content);
            } else if (field.name == "async") {
              async = TextFlag(field.content);
            }
            return true;
          });
    } catch (const std::exception& e) {
      return Error(400, "Bad Request",
                   std::string("bad multipart body: ") + e.what(),
                   "invalid_multipart");
    }
    if (form.status != MultipartStatus::kComplete)
      return Error(400, "Bad Request",
                   form.detail.empty() ? "bad multipart/form-data body"
                                       : "bad multipart/form-data body: " +
                                             form.detail,
                   "invalid_multipart");
    if (!have_file && audio_url.empty())
      return Error(400, "Bad Request",
                   "send the recording in the multipart field file",
                   "missing_audio");
  } else {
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
    audio_url = body.member_str("audio");
    if (audio_url.empty())
      return Error(400, "Bad Request",
                   "audio is required (WAV, FLAC, MP3 or Ogg as data URL, "
                   "base64 or https URL)",
                   "missing_audio");
    if (const json::Value* f = body.find("response_format");
        f != nullptr && !f->is_null())
      format = f->is_string() ? f->str() : std::string("?");
    if (const json::Value* f = body.find("sample_format");
        f != nullptr && !f->is_null())
      sample_format = f->is_string() ? f->str() : std::string("?");
    if (const json::Value* b = body.find("background"); b != nullptr)
      job->background = b->as_bool(false);
    if (const json::Value* a = body.find("async"); a != nullptr)
      async = a->as_bool(false);
  }
  if (format != "wav" && format != "flac")
    return Error(400, "Bad Request", "response_format must be wav or flac",
                 "unsupported_format");
  if (sample_format != "s16" && sample_format != "f32")
    return Error(400, "Bad Request", "sample_format must be s16 or f32",
                 "unsupported_format");
  job->flac = format == "flac";
  job->f32 = sample_format == "f32";
  if (!audio_url.empty()) {
    try {
      core::ImageReadBudget budget;
      budget.remaining_bytes = kMaxRequestBytes;
      budget.deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(120);
      job->input = core::ReadAudioUrl(audio_url, budget);
    } catch (const std::exception& e) {
      return Error(400, "Bad Request", std::string("audio: ") + e.what(),
                   "invalid_audio");
    }
  }
  if (job->input.empty())
    return Error(400, "Bad Request", "audio is empty", "invalid_audio");
  {
    std::lock_guard lock(mutex_);
    ExpireLocked();
    if (queue_.size() >= kQueueCapacity)
      return Error(429, "Too Many Requests", "isolate queue is full",
                   "queue_full");
    job->id = "iso_" + std::to_string(next_id_++);
    job->created_at = Now();
    jobs_[job->id] = job;
    queue_.push_back(job);
  }
  changed_.notify_all();
  if (async)
    return Status(job->id, "");
  {
    std::unique_lock lock(mutex_);
    while (!job->done && !(request.is_cancelled && request.is_cancelled()))
      changed_.wait_for(lock, std::chrono::milliseconds(200));
    if (!job->done) {
      // Nobody reads a synchronous result: a waiting job leaves the queue, a
      // running one stops at its next progress check.
      const auto queued = std::find(queue_.begin(), queue_.end(), job);
      if (queued != queue_.end())
        queue_.erase(queued);
      job->cancelled.store(true);
      jobs_.erase(job->id);
      return Error(499, "Client Closed Request", "request cancelled",
                   "cancelled");
    }
  }
  return Status(job->id, "content");
}

HttpResponse IsolateService::Status(const std::string& id,
                                    std::string_view part) {
  std::lock_guard lock(mutex_);
  const auto it = jobs_.find(id);
  if (it == jobs_.end())
    return Error(404, "Not Found", "unknown isolate job " + id, "not_found");
  const Job& job = *it->second;
  if (!part.empty()) {
    if (job.status == "failed" || job.status == "cancelled")
      return Error(job.error_code == "invalid_audio" ? 400 : 500,
                   job.error_code == "invalid_audio" ? "Bad Request"
                                                     : "Internal Server Error",
                   job.error, job.error_code);
    if (!job.done)
      return Error(409, "Conflict", "isolate job is not finished",
                   "not_ready");
    const std::string_view mime = job.flac ? "audio/flac" : "audio/wav";
    if (part == "content") {
      json::Value body = json::Value::object();
      body["id"] = job.id;
      body["object"] = "audio.isolation";
      body["model"] = options_.model_id;
      body["sample_rate"] = static_cast<double>(kRate);
      body["channels"] = 1.0;
      body["response_format"] = job.flac ? "flac" : "wav";
      body["voice"] = DataUrl(mime, job.voice);
      if (job.background)
        body["background"] = DataUrl(mime, job.rest);
      body["input_seconds"] = job.input_seconds;
      body["input_sample_rate"] = static_cast<double>(job.input_rate);
      body["seconds"] = job.seconds;
      return Json(200, "OK", body);
    }
    if (part == "background" && !job.background)
      return Error(404, "Not Found",
                   "background was not requested for this job",
                   "not_requested");
    HttpResponse response;
    response.body = part == "voice" ? job.voice : job.rest;
    const std::string name =
        std::string(part) + (job.flac ? ".flac" : ".wav");
    response.headers = {
        {"Content-Type", std::string(mime)},
        {"Content-Disposition", "attachment; filename=\"" + name + "\""},
        {"X-Gufo-Isolate-Id", job.id},
        {"X-Gufo-Generation-Seconds", std::to_string(job.seconds)}};
    return response;
  }
  json::Value body = json::Value::object();
  body["id"] = job.id;
  body["object"] = "audio.isolation";
  body["model"] = options_.model_id;
  body["status"] = job.status;
  body["progress"] = static_cast<double>(std::lround(job.progress * 100));
  body["created_at"] = static_cast<double>(job.created_at);
  if (job.done) {
    body["completed_at"] = static_cast<double>(job.completed_at);
    body["seconds"] = job.seconds;
    body["input_seconds"] = job.input_seconds;
  }
  body["response_format"] = job.flac ? "flac" : "wav";
  body["background"] = job.background;
  if (!job.error.empty()) {
    json::Value error = json::Value::object();
    error["message"] = job.error;
    error["code"] = job.error_code;
    body["error"] = std::move(error);
  }
  return Json(job.done || job.status != "queued" ? 200 : 202,
              job.done ? "OK" : "Accepted", body);
}

}  // namespace gufo::server
