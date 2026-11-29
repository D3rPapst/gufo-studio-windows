// `gufo serve isolate` request handling (/v1/audio/isolate) with a fake
// isolator (voice = half the input): JSON and multipart input, mixing down
// and rate conversion to 48 kHz, WAV (s16 / f32) and FLAC results read back
// through core::DecodeAudio, background = input - voice, async jobs and the
// error replies. No model, no GPU.
// Written with AI assistance (Claude Code).
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "src/cli/serve/media/isolate_api.hpp"
#include "src/core/audio.hpp"
#include "src/core/base64.hpp"
#include "src/core/json.hpp"
#include "src/models/voice_isolator/audio_files.hpp"

using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using gufo::server::IsolateService;
using gufo::server::IsolateServiceOptions;
namespace json = gufo::json;
namespace core = gufo::core;
namespace vi = gufo::models::voice_isolator;

namespace {

int calls = 0;

IsolateServiceOptions FakeOptions() {
  IsolateServiceOptions options;
  options.model_id = "voice-isolator";
  options.max_seconds = 5;
  options.runner = [](const std::vector<float>& audio,
                      std::vector<float>* voice,
                      const std::function<bool(double)>& progress,
                      std::string*) {
    ++calls;
    voice->resize(audio.size());
    for (std::size_t i = 0; i < audio.size(); ++i)
      (*voice)[i] = 0.5f * audio[i];
    return progress(1.0);
  };
  return options;
}

// Interleaved PCM16 WAV.
std::string Wav(const std::vector<float>& interleaved, int rate,
                int channels) {
  std::string out = "RIFF";
  auto put16 = [&](unsigned v) {
    out.push_back(static_cast<char>(v & 0xFF));
    out.push_back(static_cast<char>((v >> 8) & 0xFF));
  };
  auto put32 = [&](unsigned v) {
    put16(v & 0xFFFF);
    put16(v >> 16);
  };
  const unsigned data = static_cast<unsigned>(interleaved.size() * 2);
  put32(36 + data);
  out += "WAVEfmt ";
  put32(16);
  put16(1);
  put16(static_cast<unsigned>(channels));
  put32(static_cast<unsigned>(rate));
  put32(static_cast<unsigned>(rate * channels * 2));
  put16(static_cast<unsigned>(channels * 2));
  put16(16);
  out += "data";
  put32(data);
  for (float s : interleaved)
    put16(static_cast<unsigned>(
        static_cast<short>(std::lrint(s * 32767.0f)) & 0xFFFF));
  return out;
}

std::vector<float> Tone(int rate, double seconds, double hz, double level) {
  std::vector<float> out(static_cast<std::size_t>(rate * seconds));
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = static_cast<float>(level * std::sin(6.283185307179586 * hz * i /
                                                 rate));
  return out;
}

HttpResponse Send(IsolateService& service, const std::string& method,
                  const std::string& path, const std::string& body,
                  const std::string& content_type = "application/json") {
  HttpRequest request;
  request.method = method;
  request.path = path;
  request.body = body;
  request.headers = {{"Content-Type", content_type}};
  return service.Handle(request);
}

json::Value Body(const HttpResponse& r) { return json::parse(r.body); }

std::string Code(const HttpResponse& r) {
  const json::Value body = Body(r);
  const json::Value* error = body.find("error");
  return error == nullptr ? std::string() : error->member_str("code");
}

core::DecodedAudio DecodeDataUrl(const std::string& url) {
  const std::size_t comma = url.find(',');
  assert(comma != std::string::npos);
  std::vector<std::uint8_t> bytes;
  core::Base64Options options;
  assert(core::DecodeBase64(url.substr(comma + 1), options, bytes) ==
         core::Base64Status::kOk);
  core::AudioLimits limits;
  limits.formats = core::AudioFormats::kAll;
  return core::DecodeAudio(std::as_bytes(std::span(bytes)), limits);
}

std::string DataUrl(const std::string& wav) {
  return "data:audio/wav;base64," + core::EncodeBase64(wav);
}

void TestJsonResampleAndBackground() {
  IsolateService service(FakeOptions());
  // Stereo 16 kHz: left = tone, right = silence -> mono = tone / 2.
  const std::vector<float> tone = Tone(16000, 0.5, 440, 0.6);
  std::vector<float> stereo(tone.size() * 2, 0.0f);
  for (std::size_t i = 0; i < tone.size(); ++i)
    stereo[2 * i] = tone[i];
  json::Value request = json::Value::object();
  request["audio"] = DataUrl(Wav(stereo, 16000, 2));
  request["background"] = true;
  const HttpResponse r =
      Send(service, "POST", "/v1/audio/isolate", request.dump());
  assert(r.status == 200);
  const json::Value body = Body(r);
  assert(body.member_str("object") == "audio.isolation");
  assert(body.member_double("sample_rate") == 48000.0);
  assert(body.member_double("input_sample_rate") == 16000.0);
  assert(std::fabs(body.member_double("input_seconds") - 0.5) < 1e-9);
  const core::DecodedAudio voice = DecodeDataUrl(body.member_str("voice"));
  const core::DecodedAudio rest = DecodeDataUrl(body.member_str("background"));
  assert(voice.sample_rate == 48000 && voice.channels == 1);
  assert(voice.samples.size() == 24000);  // 0.5 s at 48 kHz
  assert(rest.samples.size() == voice.samples.size());
  // voice = rest = half the (mono) input: amplitude ~0.6 / 2 / 2 = 0.15.
  double peak = 0, diff = 0;
  for (std::size_t i = 1000; i < voice.samples.size() - 1000; ++i) {
    peak = std::fmax(peak, std::fabs(voice.samples[i]));
    diff = std::fmax(diff, std::fabs(voice.samples[i] - rest.samples[i]));
  }
  assert(std::fabs(peak - 0.15) < 0.01);
  assert(diff < 2.0 / 32767);
}

void TestFlacAndFloat() {
  IsolateService service(FakeOptions());
  const std::vector<float> tone = Tone(48000, 0.3, 1000, 0.8);
  for (const char* format : {"flac", "wav-f32"}) {
    json::Value request = json::Value::object();
    request["audio"] = DataUrl(Wav(tone, 48000, 1));
    const bool flac = std::strcmp(format, "flac") == 0;
    request["response_format"] = flac ? "flac" : "wav";
    if (!flac)
      request["sample_format"] = "f32";
    const HttpResponse r =
        Send(service, "POST", "/v1/audio/isolate", request.dump());
    assert(r.status == 200);
    const json::Value body = Body(r);
    const std::string url = body.member_str("voice");
    assert(url.starts_with(flac ? "data:audio/flac;base64,"
                                : "data:audio/wav;base64,"));
    const core::DecodedAudio voice = DecodeDataUrl(url);
    assert(voice.samples.size() == tone.size());
    double worst = 0;
    for (std::size_t i = 0; i < tone.size(); ++i) {
      const float input = std::lrint(tone[i] * 32767.0f) / 32768.0f;
      worst = std::fmax(worst, std::fabs(voice.samples[i] - 0.5 * input));
    }
    assert(worst < 1e-5);
  }
}

void TestFlacEncoderEdges() {
  // Lengths around the block size and order-2 prediction, a full-scale
  // square (large residuals) and silence.
  for (std::size_t n : {1u, 2u, 3u, 4095u, 4096u, 4097u, 10000u}) {
    std::vector<float> x(n);
    for (std::size_t i = 0; i < n; ++i)
      x[i] = (i / 7) % 2 ? 1.0f : -1.0f;
    if (n == 10000)
      std::fill(x.begin(), x.end(), 0.0f);
    const std::string flac = vi::EncodeFlac(x, 48000);
    core::AudioLimits limits;
    limits.formats = core::AudioFormats::kAll;
    const core::DecodedAudio d = core::DecodeAudio(
        std::as_bytes(std::span(flac.data(), flac.size())), limits);
    assert(d.sample_rate == 48000 && d.channels == 1);
    assert(d.samples.size() == n);
    for (std::size_t i = 0; i < n; ++i)
      assert(std::fabs(d.samples[i] - x[i]) < 1e-6);
  }
}

void TestMultipartAndAsync() {
  IsolateService service(FakeOptions());
  const std::string wav = Wav(Tone(48000, 0.2, 300, 0.5), 48000, 1);
  const std::string boundary = "XbOuNdArY";
  std::string body;
  body += "--" + boundary +
          "\r\nContent-Disposition: form-data; name=\"file\"; "
          "filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n" +
          wav + "\r\n";
  body += "--" + boundary +
          "\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
          "voice-isolator\r\n";
  body += "--" + boundary +
          "\r\nContent-Disposition: form-data; name=\"async\"\r\n\r\ntrue\r\n";
  body += "--" + boundary +
          "\r\nContent-Disposition: form-data; name=\"background\"\r\n\r\n"
          "true\r\n";
  body += "--" + boundary + "--\r\n";
  const HttpResponse created =
      Send(service, "POST", "/v1/audio/isolate", body,
           "multipart/form-data; boundary=" + boundary);
  assert(created.status == 202 || created.status == 200);
  const std::string id = Body(created).member_str("id");
  assert(id.starts_with("iso_"));
  for (int i = 0; i < 200; ++i) {
    const json::Value status =
        Body(Send(service, "GET", "/v1/audio/isolate/" + id, ""));
    if (status.member_str("status") == "completed")
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const HttpResponse voice =
      Send(service, "GET", "/v1/audio/isolate/" + id + "/voice", "");
  assert(voice.status == 200);
  assert(voice.body.starts_with("RIFF"));
  const HttpResponse rest =
      Send(service, "GET", "/v1/audio/isolate/" + id + "/background", "");
  assert(rest.status == 200);
  const HttpResponse content =
      Send(service, "GET", "/v1/audio/isolate/" + id + "/content", "");
  assert(content.status == 200);
  assert(Body(content).contains("background"));
}

void TestErrors() {
  IsolateService service(FakeOptions());
  assert(Send(service, "GET", "/v1/audio/isolate", "").status == 405);
  assert(Code(Send(service, "POST", "/v1/audio/isolate", "{}")) ==
         "missing_audio");
  assert(Code(Send(service, "POST", "/v1/audio/isolate", "not json")) ==
         "parse_error");
  json::Value bad = json::Value::object();
  bad["audio"] = DataUrl(Wav(Tone(48000, 0.1, 100, 0.1), 48000, 1));
  bad["response_format"] = "mp3";
  assert(Code(Send(service, "POST", "/v1/audio/isolate", bad.dump())) ==
         "unsupported_format");
  // Not audio: the worker rejects it, the sync reply is a 400.
  json::Value garbage = json::Value::object();
  garbage["audio"] = "data:audio/wav;base64," + core::EncodeBase64(
                                                    std::string("hello"));
  const HttpResponse g =
      Send(service, "POST", "/v1/audio/isolate", garbage.dump());
  assert(g.status == 400 && Code(g) == "invalid_audio");
  // Longer than max_seconds (5 s).
  json::Value longer = json::Value::object();
  longer["audio"] = DataUrl(Wav(Tone(8000, 6.0, 100, 0.1), 8000, 1));
  assert(Code(Send(service, "POST", "/v1/audio/isolate", longer.dump())) ==
         "invalid_audio");
  assert(Send(service, "GET", "/v1/audio/isolate/iso_999", "").status == 404);
  assert(Send(service, "GET", "/v1/audio/isolate/iso_1/nothing", "").status ==
         404);
  json::Value fine = json::Value::object();
  fine["audio"] = DataUrl(Wav(Tone(48000, 0.1, 100, 0.1), 48000, 1));
  const std::string id =
      Body(Send(service, "POST", "/v1/audio/isolate", fine.dump()))
          .member_str("id");
  assert(Code(Send(service, "GET", "/v1/audio/isolate/" + id + "/background",
                   "")) == "not_requested");
}

}  // namespace

int main() {
  TestJsonResampleAndBackground();
  TestFlacAndFloat();
  TestFlacEncoderEdges();
  TestMultipartAndAsync();
  TestErrors();
  assert(calls > 0);
  std::printf("isolate_api_test: PASS\n");
  return 0;
}
