// Music source separation behind /v1/audio/separate (see separate_api.hpp).
// Written with AI assistance (Claude Code).
#include "src/cli/serve/media/separate_api.hpp"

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
#include "src/models/music_separator/wav_out.hpp"

namespace gufo::server {
namespace {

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

bool TextFlag(std::string_view text) {
  return text == "true" || text == "1" || text == "yes" || text == "on";
}

std::string Trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '"' || s.front() == '['))
    s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '"' || s.back() == ']'))
    s.remove_suffix(1);
  return std::string(s);
}

}  // namespace

struct SeparateService::Job {
  std::string id;
  std::vector<std::uint8_t> input;
  bool f32{false};
  std::vector<std::string> names;      // as requested
  std::vector<std::string> canonical;  // the stem each name means
  std::string status{"queued"};
  double progress{0};
  std::string error;
  std::string error_code;
  std::map<std::string, std::string> files;  // name -> WAV
  double input_seconds{0};
  int input_rate{0};
  int input_channels{0};
  int channels{0};
  double seconds{0};
  std::int64_t created_at{0};
  std::int64_t completed_at{0};
  bool done{false};
  std::atomic<bool> cancelled{false};
};

bool IsSeparateApiPath(std::string_view path) noexcept {
  return path == kSeparateApiPath ||
         (path.size() > kSeparateApiPath.size() &&
          path.substr(0, kSeparateApiPath.size()) == kSeparateApiPath &&
          path[kSeparateApiPath.size()] == '/');
}

bool SeparateService::HandlesPath(std::string_view path) const {
  return IsSeparateApiPath(path);
}

SeparateService::SeparateService(SeparateServiceOptions options)
    : options_(std::move(options)) {
  worker_ = std::thread([this] { Worker(); });
}

SeparateService::~SeparateService() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  changed_.notify_all();
  if (worker_.joinable())
    worker_.join();
}

void SeparateService::Describe(json::Value* entry, bool /*ready*/) const {
  (*entry)["device"] = options_.device;
  if (!options_.details.empty())
    (*entry)["runtime"] = options_.details;
  (*entry)["sample_rate"] = static_cast<double>(options_.sample_rate);
  (*entry)["max_seconds"] = options_.max_seconds;
  json::Value stems = json::Value::array();
  for (const std::string& t : options_.targets)
    stems.push_back(t);
  stems.push_back(options_.other);
  (*entry)["stems"] = std::move(stems);
}

std::string SeparateService::CanonicalStem(std::string_view name) const {
  for (const std::string& t : options_.targets)
    if (name == t)
      return t;
  if (name == options_.other || name == "instrumental" ||
      name == "accompaniment" || name == "no_vocals" || name == "other")
    return options_.other;
  return "";
}

void SeparateService::ExpireLocked() {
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

void SeparateService::Worker() {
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
    std::string error, code = "separation_failed";
    bool ok = true;
    const int rate = options_.sample_rate, model_ch = options_.channels;
    std::vector<float> audio, stems;
    std::size_t frames = 0;
    int out_ch = 1;
    try {
      core::AudioLimits limits;
      limits.formats = core::AudioFormats::kAll;
      limits.max_channels = 8;
      limits.max_pcm_bits = 32;
      limits.max_seconds =
          static_cast<std::uint64_t>(std::ceil(options_.max_seconds));
      const core::DecodedAudio decoded = core::DecodeAudio(
          std::as_bytes(std::span(job->input)), limits,
          [job] { return job->cancelled.load(); });
      const int in_ch = static_cast<int>(std::max(1U, decoded.channels));
      const std::size_t in_frames = decoded.samples.size() / in_ch;
      job->input_rate = static_cast<int>(decoded.sample_rate);
      job->input_channels = in_ch;
      job->input_seconds = static_cast<double>(in_frames) /
                           static_cast<double>(decoded.sample_rate);
      out_ch = std::min(in_ch, model_ch);
      std::vector<std::vector<float>> planes(model_ch);
      for (int s = 0; s < model_ch; ++s) {
        const int src = std::min(s, in_ch - 1);
        std::vector<float> one(in_frames);
        for (std::size_t i = 0; i < in_frames; ++i)
          one[i] = decoded.samples[i * in_ch + src];
        planes[s] = static_cast<int>(decoded.sample_rate) == rate
                        ? std::move(one)
                        : core::Resample(one, decoded.sample_rate, rate);
      }
      frames = planes[0].size();
      audio.resize(static_cast<std::size_t>(model_ch) * frames);
      for (int s = 0; s < model_ch; ++s)
        std::copy_n(planes[s].begin(), frames,
                    audio.begin() + static_cast<long long>(s * frames));
    } catch (const std::exception& e) {
      ok = false;
      error = std::string("audio: ") + e.what();
      code = "invalid_audio";
    }
    if (ok && frames == 0) {
      ok = false;
      error = "audio: no samples";
      code = "invalid_audio";
    }
    if (ok)
      ok = options_.runner(
          audio, frames, &stems,
          [this, job](double fraction) {
            std::lock_guard lock(mutex_);
            job->progress = fraction;
            return !stop_ && !job->cancelled.load();
          },
          &error);
    const std::size_t targets = options_.targets.size();
    if (ok && stems.size() != targets * model_ch * frames) {
      ok = false;
      error = "the separator returned a wrong length";
    }
    std::map<std::string, std::string> files;
    if (ok) {
      // stem -> planar [out_ch][frames]
      std::vector<float> plane(static_cast<std::size_t>(out_ch) * frames);
      for (std::size_t n = 0; n < job->names.size(); ++n) {
        const std::string& want = job->canonical[n];
        const auto target = std::find(options_.targets.begin(),
                                      options_.targets.end(), want);
        for (int s = 0; s < out_ch; ++s) {
          float* dst = plane.data() + static_cast<std::size_t>(s) * frames;
          const float* mix = audio.data() + static_cast<std::size_t>(s) * frames;
          if (target != options_.targets.end()) {
            const std::size_t t =
                static_cast<std::size_t>(target - options_.targets.begin());
            std::copy_n(stems.data() + (t * model_ch + s) * frames, frames, dst);
          } else {
            std::copy_n(mix, frames, dst);
            for (std::size_t t = 0; t < targets; ++t) {
              const float* st = stems.data() + (t * model_ch + s) * frames;
              for (std::size_t i = 0; i < frames; ++i)
                dst[i] -= st[i];
            }
          }
        }
        files[job->names[n]] = models::music_separator::EncodeWavPlanar(
            plane.data(), out_ch, frames, rate, job->f32);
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
      job->files = std::move(files);
      job->channels = out_ch;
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

HttpResponse SeparateService::Handle(const HttpRequest& request) {
  if (request.path == kSeparateApiPath) {
    if (request.method != "POST")
      return Error(405, "Method Not Allowed", "use POST", "method_not_allowed");
    return Submit(request);
  }
  if (request.method != "GET")
    return Error(405, "Method Not Allowed", "use GET", "method_not_allowed");
  std::string rest(request.path.substr(kSeparateApiPath.size() + 1));
  std::string part;
  if (const auto slash = rest.find('/'); slash != std::string::npos) {
    part = rest.substr(slash + 1);
    rest.resize(slash);
    if (part.empty())
      return Error(404, "Not Found", "unknown separate path", "not_found");
  }
  return Status(rest, part);
}

HttpResponse SeparateService::Submit(const HttpRequest& request) {
  if (request.body.size() > kMaxRequestBytes)
    return Error(413, "Payload Too Large", "request body is too large",
                 "payload_too_large");
  auto job = std::make_shared<Job>();
  std::string audio_url, format = "wav", sample_format = "s16";
  std::vector<std::string> names;
  bool async = false;
  const std::string content_type = request.header("content-type");
  if (content_type.starts_with("multipart/form-data")) {
    bool have_file = false;
    MultipartResult form;
    try {
      form = ParseMultipart(
          content_type, request.body, {.max_fields = 16, .unique_names = false},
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
            } else if (field.name == "stems" || field.name == "stems[]") {
              std::string_view text = field.content;
              while (!text.empty()) {
                const std::size_t comma = text.find(',');
                const std::string one = Trim(text.substr(0, comma));
                if (!one.empty())
                  names.push_back(one);
                if (comma == std::string_view::npos)
                  break;
                text.remove_prefix(comma + 1);
              }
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
    if (const json::Value* s = body.find("stems"); s != nullptr && !s->is_null()) {
      if (s->is_string()) {
        names.push_back(s->str());
      } else if (s->is_array()) {
        for (const json::Value& v : s->items()) {
          if (!v.is_string())
            return Error(400, "Bad Request", "stems must be strings",
                         "invalid_stems");
          names.push_back(v.str());
        }
      } else {
        return Error(400, "Bad Request", "stems must be a list of names",
                     "invalid_stems");
      }
    }
    if (const json::Value* a = body.find("async"); a != nullptr)
      async = a->as_bool(false);
  }
  if (format != "wav")
    return Error(400, "Bad Request", "response_format must be wav",
                 "unsupported_format");
  if (sample_format != "s16" && sample_format != "f32")
    return Error(400, "Bad Request", "sample_format must be s16 or f32",
                 "unsupported_format");
  job->f32 = sample_format == "f32";
  if (names.empty()) {
    names = options_.targets;
    names.push_back(options_.other);
  }
  for (const std::string& name : names) {
    const std::string canonical = CanonicalStem(name);
    if (canonical.empty()) {
      std::string known;
      for (const std::string& t : options_.targets)
        known += t + ", ";
      return Error(400, "Bad Request",
                   "unknown stem '" + name + "' (this model gives " + known +
                       options_.other + ")",
                   "unsupported_stem");
    }
    if (name == "content" ||
        std::find(job->names.begin(), job->names.end(), name) != job->names.end())
      return Error(400, "Bad Request", "stem '" + name + "' is listed twice",
                   "invalid_stems");
    job->names.push_back(name);
    job->canonical.push_back(canonical);
  }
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
      return Error(429, "Too Many Requests", "separate queue is full",
                   "queue_full");
    job->id = "sep_" + std::to_string(next_id_++);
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

HttpResponse SeparateService::Status(const std::string& id,
                                     std::string_view part) {
  std::lock_guard lock(mutex_);
  const auto it = jobs_.find(id);
  if (it == jobs_.end())
    return Error(404, "Not Found", "unknown separate job " + id, "not_found");
  const Job& job = *it->second;
  if (!part.empty()) {
    if (part != "content" &&
        std::find(job.names.begin(), job.names.end(), part) == job.names.end())
      return Error(404, "Not Found",
                   "stem '" + std::string(part) + "' was not requested for this job",
                   "not_requested");
    if (job.status == "failed" || job.status == "cancelled")
      return Error(job.error_code == "invalid_audio" ? 400 : 500,
                   job.error_code == "invalid_audio" ? "Bad Request"
                                                     : "Internal Server Error",
                   job.error, job.error_code);
    if (!job.done)
      return Error(409, "Conflict", "separate job is not finished",
                   "not_ready");
    if (part == "content") {
      json::Value body = json::Value::object();
      body["id"] = job.id;
      body["object"] = "audio.separation";
      body["model"] = options_.model_id;
      body["sample_rate"] = static_cast<double>(options_.sample_rate);
      body["channels"] = static_cast<double>(job.channels);
      body["response_format"] = "wav";
      json::Value stems = json::Value::array();
      for (const std::string& name : job.names)
        stems.push_back(name);
      body["stems"] = std::move(stems);
      for (const std::string& name : job.names)
        body[name] = "data:audio/wav;base64," +
                     core::EncodeBase64(job.files.at(name));
      body["input_seconds"] = job.input_seconds;
      body["input_sample_rate"] = static_cast<double>(job.input_rate);
      body["input_channels"] = static_cast<double>(job.input_channels);
      body["seconds"] = job.seconds;
      return Json(200, "OK", body);
    }
    HttpResponse response;
    response.body = job.files.at(std::string(part));
    response.headers = {
        {"Content-Type", "audio/wav"},
        {"Content-Disposition",
         "attachment; filename=\"" + std::string(part) + ".wav\""},
        {"X-Gufo-Separate-Id", job.id},
        {"X-Gufo-Generation-Seconds", std::to_string(job.seconds)}};
    return response;
  }
  json::Value body = json::Value::object();
  body["id"] = job.id;
  body["object"] = "audio.separation";
  body["model"] = options_.model_id;
  body["status"] = job.status;
  body["progress"] = static_cast<double>(std::lround(job.progress * 100));
  body["created_at"] = static_cast<double>(job.created_at);
  json::Value stems = json::Value::array();
  for (const std::string& name : job.names)
    stems.push_back(name);
  body["stems"] = std::move(stems);
  if (job.done) {
    body["completed_at"] = static_cast<double>(job.completed_at);
    body["seconds"] = job.seconds;
    body["input_seconds"] = job.input_seconds;
  }
  body["response_format"] = "wav";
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
