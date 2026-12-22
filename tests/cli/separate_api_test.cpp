// `gufo serve separate` request handling (/v1/audio/separate) with a fake
// separator (vocals = 0.25 * mix): JSON and multipart input, stem names and
// aliases, mono / stereo answers, rate conversion to 44.1 kHz, instrumental
// = mix - vocals, async jobs and the error replies. No model, no GPU.
// Written with AI assistance (Claude Code).
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "src/cli/serve/media/separate_api.hpp"
#include "src/core/audio.hpp"
#include "src/core/base64.hpp"
#include "src/core/json.hpp"
#include "src/models/music_separator/wav_out.hpp"

using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using gufo::server::SeparateService;
using gufo::server::SeparateServiceOptions;
namespace json = gufo::json;
namespace core = gufo::core;
namespace ms = gufo::models::music_separator;

namespace {

int calls = 0;

SeparateServiceOptions FakeOptions() {
  SeparateServiceOptions options;
  options.model_id = "melband-roformer-vocals";
  options.max_seconds = 5;
  options.runner = [](const std::vector<float>& audio, std::size_t frames,
                      std::vector<float>* stems,
                      const std::function<bool(double)>& progress,
                      std::string*) {
    ++calls;
    assert(audio.size() == 2 * frames);
    stems->resize(audio.size());
    for (std::size_t i = 0; i < audio.size(); ++i)
      (*stems)[i] = 0.25f * audio[i];
    return progress(1.0);
  };
  return options;
}

std::vector<float> Tone(int rate, double seconds, double hz, double level) {
  std::vector<float> out(static_cast<std::size_t>(rate * seconds));
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = static_cast<float>(level * std::sin(6.283185307179586 * hz * i / rate));
  return out;
}

std::string DataUrl(const std::string& wav) {
  return "data:audio/wav;base64," + core::EncodeBase64(wav);
}

HttpResponse Send(SeparateService& service, const std::string& method,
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

// Bits per sample of a WAV in a data URL (fmt chunk right after RIFF/WAVE).
int WavBits(const std::string& url) {
  std::vector<std::uint8_t> bytes;
  core::Base64Options options;
  assert(core::DecodeBase64(url.substr(url.find(",") + 1), options, bytes) ==
         core::Base64Status::kOk);
  assert(bytes.size() > 44);
  return bytes[34] | (bytes[35] << 8);
}

std::string Code(const HttpResponse& r) {
  const json::Value body = Body(r);
  const json::Value* error = body.find("error");
  return error == nullptr ? std::string() : error->member_str("code");
}

core::DecodedAudio Decode(const std::string& bytes) {
  core::AudioLimits limits;
  limits.formats = core::AudioFormats::kAll;
  limits.max_pcm_bits = 32;
  return core::DecodeAudio(std::as_bytes(std::span(bytes.data(), bytes.size())), limits);
}

core::DecodedAudio DecodeDataUrl(const std::string& url) {
  const std::size_t comma = url.find(',');
  assert(comma != std::string::npos);
  std::vector<std::uint8_t> bytes;
  core::Base64Options options;
  assert(core::DecodeBase64(url.substr(comma + 1), options, bytes) ==
         core::Base64Status::kOk);
  return Decode(std::string(bytes.begin(), bytes.end()));
}

void TestStereoDefaultStems() {
  SeparateService service(FakeOptions());
  const std::vector<float> left = Tone(44100, 0.5, 440, 0.6);
  const std::vector<float> right = Tone(44100, 0.5, 220, 0.4);
  std::vector<float> planar(left);
  planar.insert(planar.end(), right.begin(), right.end());
  json::Value request = json::Value::object();
  request["audio"] = DataUrl(ms::EncodeWavPlanar(planar.data(), 2, left.size(), 44100, true));
  request["sample_format"] = "f32";
  const HttpResponse r = Send(service, "POST", "/v1/audio/separate", request.dump());
  assert(r.status == 200);
  const json::Value body = Body(r);
  assert(body.member_str("object") == "audio.separation");
  assert(body.member_double("sample_rate") == 44100.0);
  assert(body.member_double("channels") == 2.0);
  assert(body.find("stems")->size() == 2);
  assert(WavBits(body.member_str("vocals")) == 32);  // sample_format f32
  const core::DecodedAudio vocals = DecodeDataUrl(body.member_str("vocals"));
  const core::DecodedAudio rest = DecodeDataUrl(body.member_str("instrumental"));
  assert(vocals.channels == 2 && vocals.sample_rate == 44100);
  assert(vocals.samples.size() == 2 * left.size());
  for (std::size_t i = 0; i < left.size(); ++i) {
    assert(std::fabs(vocals.samples[2 * i] - 0.25f * left[i]) < 1e-6);
    assert(std::fabs(vocals.samples[2 * i + 1] - 0.25f * right[i]) < 1e-6);
    assert(std::fabs(rest.samples[2 * i] - 0.75f * left[i]) < 1e-6);
  }
}

void TestMonoResampleAliases() {
  SeparateService service(FakeOptions());
  const std::vector<float> tone = Tone(16000, 0.5, 300, 0.5);
  json::Value request = json::Value::object();
  request["audio"] = DataUrl(ms::EncodeWavPlanar(tone.data(), 1, tone.size(), 16000, false));
  json::Value stems = json::Value::array();
  stems.push_back("accompaniment");
  request["stems"] = std::move(stems);
  const HttpResponse r = Send(service, "POST", "/v1/audio/separate", request.dump());
  assert(r.status == 200);
  const json::Value body = Body(r);
  assert(body.member_double("channels") == 1.0);
  assert(body.member_double("input_sample_rate") == 16000.0);
  assert(!body.contains("vocals"));
  assert(WavBits(body.member_str("accompaniment")) == 16);  // default s16
  const core::DecodedAudio rest = DecodeDataUrl(body.member_str("accompaniment"));
  assert(rest.channels == 1 && rest.sample_rate == 44100);
  assert(std::abs(static_cast<long long>(rest.samples.size()) - 22050) <= 2);
  double peak = 0;
  for (std::size_t i = 2000; i < rest.samples.size() - 2000; ++i)
    peak = std::fmax(peak, std::fabs(rest.samples[i]));
  assert(std::fabs(peak - 0.375) < 0.01);  // 0.75 * 0.5
}

void TestMultipartAsync() {
  SeparateService service(FakeOptions());
  const std::vector<float> tone = Tone(44100, 0.2, 300, 0.5);
  const std::string wav = ms::EncodeWavPlanar(tone.data(), 1, tone.size(), 44100, false);
  const std::string boundary = "XbOuNdArY";
  std::string body;
  body += "--" + boundary +
          "\r\nContent-Disposition: form-data; name=\"file\"; "
          "filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n" + wav + "\r\n";
  body += "--" + boundary +
          "\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
          "melband-roformer-vocals\r\n";
  body += "--" + boundary +
          "\r\nContent-Disposition: form-data; name=\"stems\"\r\n\r\nvocals, instrumental\r\n";
  body += "--" + boundary +
          "\r\nContent-Disposition: form-data; name=\"async\"\r\n\r\ntrue\r\n";
  body += "--" + boundary + "--\r\n";
  const HttpResponse created = Send(service, "POST", "/v1/audio/separate", body,
                                    "multipart/form-data; boundary=" + boundary);
  assert(created.status == 202 || created.status == 200);
  const std::string id = Body(created).member_str("id");
  assert(id.starts_with("sep_"));
  for (int i = 0; i < 300; ++i) {
    const json::Value status = Body(Send(service, "GET", "/v1/audio/separate/" + id, ""));
    if (status.member_str("status") == "completed")
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const HttpResponse vocals = Send(service, "GET", "/v1/audio/separate/" + id + "/vocals", "");
  assert(vocals.status == 200 && vocals.body.starts_with("RIFF"));
  assert(Decode(vocals.body).channels == 1);
  assert(Send(service, "GET", "/v1/audio/separate/" + id + "/instrumental", "").status == 200);
  assert(Send(service, "GET", "/v1/audio/separate/" + id + "/content", "").status == 200);
  assert(Code(Send(service, "GET", "/v1/audio/separate/" + id + "/drums", "")) ==
         "not_requested");
}

void TestErrors() {
  SeparateService service(FakeOptions());
  const std::vector<float> tone = Tone(44100, 0.1, 100, 0.1);
  const std::string wav = DataUrl(ms::EncodeWavPlanar(tone.data(), 1, tone.size(), 44100, false));
  assert(Send(service, "GET", "/v1/audio/separate", "").status == 405);
  assert(Code(Send(service, "POST", "/v1/audio/separate", "{}")) == "missing_audio");
  assert(Code(Send(service, "POST", "/v1/audio/separate", "nope")) == "parse_error");
  json::Value bad = json::Value::object();
  bad["audio"] = wav;
  bad["response_format"] = "flac";
  assert(Code(Send(service, "POST", "/v1/audio/separate", bad.dump())) == "unsupported_format");
  json::Value bits = json::Value::object();
  bits["audio"] = wav;
  bits["sample_format"] = "s24";
  assert(Code(Send(service, "POST", "/v1/audio/separate", bits.dump())) == "unsupported_format");
  json::Value drums = json::Value::object();
  drums["audio"] = wav;
  drums["stems"] = "drums";
  assert(Code(Send(service, "POST", "/v1/audio/separate", drums.dump())) == "unsupported_stem");
  json::Value twice = json::Value::object();
  twice["audio"] = wav;
  json::Value list = json::Value::array();
  list.push_back("vocals");
  list.push_back("vocals");
  twice["stems"] = std::move(list);
  assert(Code(Send(service, "POST", "/v1/audio/separate", twice.dump())) == "invalid_stems");
  json::Value garbage = json::Value::object();
  garbage["audio"] = "data:audio/wav;base64," + core::EncodeBase64(std::string("hello"));
  const HttpResponse g = Send(service, "POST", "/v1/audio/separate", garbage.dump());
  assert(g.status == 400 && Code(g) == "invalid_audio");
  const std::vector<float> longer = Tone(8000, 6.0, 100, 0.1);
  json::Value too_long = json::Value::object();
  too_long["audio"] = DataUrl(ms::EncodeWavPlanar(longer.data(), 1, longer.size(), 8000, false));
  assert(Code(Send(service, "POST", "/v1/audio/separate", too_long.dump())) == "invalid_audio");
  assert(Send(service, "GET", "/v1/audio/separate/sep_999", "").status == 404);
}

}  // namespace

int main() {
  TestStereoDefaultStems();
  TestMonoResampleAliases();
  TestMultipartAsync();
  TestErrors();
  assert(calls > 0);
  std::printf("separate_api_test: PASS\n");
  return 0;
}
