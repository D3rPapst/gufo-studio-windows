// gufo-studio-windows media services without a model (src/cli/serve/media):
// /v1/images/upscale request handling and PNG output through a stand-in
// engine, /v1/videos/upscale png_zip frames (with FFmpeg), music / foley start-up errors, the `gufo serve` media commands and
// the video post-step options, and the post-step request parser.
// Written with AI assistance (Claude Code).
#include <zlib.h>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/cli/serve/audio_stream.hpp"
#include "src/cli/serve/media/foley_api.hpp"
#include "src/cli/serve/media/media_serve.hpp"
#include "src/cli/serve/media/music_api.hpp"
#include "src/cli/serve/media/omni_service.hpp"
#include "src/cli/serve/media/png_fast.hpp"
#include "src/cli/serve/media/upscale_api.hpp"
#include "src/cli/serve/media/video_postprocess.hpp"
#include "src/core/base64.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/models/realesrgan/cpu_post.hpp"
#include "src/models/rife/video_io.hpp"

namespace server = gufo::server;
namespace json = gufo::json;

namespace {

// A 1x1 RGBA PNG.
constexpr std::string_view kPng =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGA"
    "hKmMIQAAAABJRU5ErkJggg==";

server::HttpResponse Post(server::MediaService& service, std::string path,
                          std::string body) {
  server::HttpRequest request{
      .method = "POST",
      .path = std::move(path),
      .query = {},
      .body = std::move(body),
      .headers = {},
      .is_cancelled = {},
  };
  return service.Handle(request);
}

// Nearest-neighbour stand-in for Real-ESRGAN: x4 or into out_w x out_h.
std::unique_ptr<server::UpscaleEngine> FakeEngine(std::vector<std::string>* calls) {
  auto engine = std::make_unique<server::UpscaleEngine>();
  engine->device = "cpu";
  engine->model_names = {"anime", "general"};
  engine->models = {{"anime", "", "anime.onnx"}, {"general", "", "general.onnx"}};
  engine->runtime = "stand-in";
  engine->run = [calls](const std::string& model, const std::string&,
                        const std::uint8_t* rgb24, int w, int h, int out_w,
                        int out_h, const std::string& fit, int creativity,
                        server::UpscaleOutcome* out, std::string*) {
    calls->push_back(model + ":" + fit +
                     (creativity >= 0 ? ":c" + std::to_string(creativity)
                                      : std::string()));
    out->width = out_w == 0 ? w * 4 : out_w;
    out->height = out_h == 0 ? h * 4 : out_h;
    out->rgb24.resize(static_cast<std::size_t>(out->width) * out->height * 3);
    for (int y = 0; y < out->height; ++y)
      for (int x = 0; x < out->width; ++x)
        for (int c = 0; c < 3; ++c)
          out->rgb24[(static_cast<std::size_t>(y) * out->width + x) * 3 + c] =
              rgb24[(static_cast<std::size_t>(y * h / out->height) * w +
                     x * w / out->width) *
                        3 +
                    c];
    out->model_file = model + ".onnx";
    return true;
  };
  return engine;
}

// The one-pass PNG encoder: lossless for odd sizes, one strip and many.
void TestFastPng() {
  for (const auto [w, h, threads] :
       {std::tuple{1, 1, 0}, std::tuple{7, 3, 1}, std::tuple{333, 517, 4},
        std::tuple{64, 640, 8}, std::tuple{1, 200, 3}}) {
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3);
    std::uint32_t state = 12345U + static_cast<std::uint32_t>(w * 31 + h);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
      state = state * 1664525U + 1013904223U;
      // Smooth ramps with noise, so deflate finds matches and literals.
      rgb[i] = static_cast<std::uint8_t>((i / 3 % 97) + (state >> 28U));
    }
    const std::vector<std::uint8_t> png =
        server::EncodePngRgbFast(rgb.data(), w, h, threads);
    assert(png.size() > 8 && png[1] == 'P');
    const gufo::core::Image decoded = gufo::core::DecodeImage(png);
    assert(static_cast<int>(decoded.width) == w &&
           static_cast<int>(decoded.height) == h);
    assert(decoded.pixels == rgb);
  }
  assert(server::EncodePngRgbFast(nullptr, 4, 4).empty());
}

// A Kandinsky-ImageSR model next to Real-ESRGAN: scale 1 and `creativity`
// only for it, images only.
void TestUpscaleKandinskyFamily() {
  std::vector<std::string> calls;
  auto engine = FakeEngine(&calls);
  engine->model_names.push_back("kandinsky-imagesr-2.0");
  server::UpscaleModelInfo kandinsky;
  kandinsky.name = "kandinsky-imagesr-2.0";
  kandinsky.path = "kandinsky-imagesr-2.0";
  kandinsky.family = "kandinsky";
  engine->models.push_back(kandinsky);
  server::UpscaleService service(std::move(engine));
  const std::string image = "data:image/png;base64," + std::string(kPng);
  auto response = Post(service, "/v1/images/upscale",
                       R"({"model":"kandinsky-imagesr-2.0","scale":1,)"
                       R"("creativity":6,"image":")" +
                           image + R"("})");
  assert(response.status == 200);
  const json::Value body = json::parse(response.body);
  assert(body.member_double("width") == 1 && body.member_double("height") == 1);
  assert(body.member_double("scale") == 1);
  assert((calls ==
          std::vector<std::string>{"kandinsky-imagesr-2.0:crop:c6"}));
  // Scale 1 is a Kandinsky option; creativity is range-checked.
  assert(Post(service, "/v1/images/upscale",
              R"({"model":"general","scale":1,"image":")" + image + R"("})")
             .status == 400);
  assert(Post(service, "/v1/images/upscale",
              R"({"model":"kandinsky-imagesr-2.0","creativity":9,"image":")" +
                  image + R"("})")
             .status == 400);
  assert(Post(service, "/v1/images/upscale",
              R"({"model":"kandinsky-imagesr-2.0","creativity":2.5,)"
              R"("image":")" +
                  image + R"("})")
             .status == 400);
  assert(Post(service, "/v1/videos/upscale",
              R"({"model":"kandinsky-imagesr-2.0","video":"AAAA"})")
             .status == 400);
  json::Value entry = json::Value::object();
  entry["id"] = "kandinsky-imagesr-2.0";
  service.Describe(&entry, false);
  assert(entry.find("variants")->items().front().member_str("family") ==
         "kandinsky");
}

void TestUpscaleService() {
  std::vector<std::string> calls;
  server::UpscaleService service(FakeEngine(&calls));
  assert(service.ready());
  assert(service.capability() == "upscale");
  assert(service.model_id() == "anime");
  assert((service.model_ids() == std::vector<std::string>{"anime", "general"}));
  assert(service.HandlesPath("/v1/images/upscale"));
  assert(!service.HandlesPath("/v1/images/generations"));
  json::Value entry = json::Value::object();
  service.Describe(&entry, false);
  assert(entry.member_str("device") == "cpu" &&
         entry.member_str("runtime") == "stand-in");

  const std::string image =
      "data:image/png;base64," + std::string(kPng);
  // Default: x4, crop, JSON with a base64 PNG.
  auto response = Post(service, "/v1/images/upscale",
                       R"({"image":")" + image + R"("})");
  assert(response.status == 200);
  const json::Value body = json::parse(response.body);
  assert(body.member_str("model") == "anime" &&
         body.member_str("fit") == "crop");
  assert(body.member_double("width") == 4 && body.member_double("height") == 4);
  std::string png;
  assert(server::DecodeAudioBase64(
      body.find("data")->items().front().member_str("b64_json"), 1 << 20,
      &png));
  const gufo::core::Image decoded = gufo::core::DecodeImage(
      std::span(reinterpret_cast<const std::uint8_t*>(png.data()), png.size()));
  assert(decoded.width == 4 && decoded.height == 4 &&
         decoded.pixels.size() == 4 * 4 * 3);

  // Named model, explicit size and fit, raw PNG.
  response = Post(
      service, "/v1/images/upscale",
      R"({"model":"general","image":")" + image +
          R"(","size":"6x2","fit":"pad","response_format":"png"})");
  assert(response.status == 200 && response.body.starts_with("\x89PNG"));
  const gufo::core::Image raw = gufo::core::DecodeImage(std::span(
      reinterpret_cast<const std::uint8_t*>(response.body.data()),
      response.body.size()));
  assert(raw.width == 6 && raw.height == 2);
  assert((calls == std::vector<std::string>{"anime:crop", "general:pad"}));

  assert(Post(service, "/v1/images/upscale",
              R"({"model":"x","image":")" + image + R"("})")
             .status == 404);
  assert(Post(service, "/v1/images/upscale",
              R"({"image":")" + image + R"(","size":"big"})")
             .status == 400);
  assert(Post(service, "/v1/images/upscale",
              R"({"image":")" + image + R"(","width":8})")
             .status == 400);
  assert(Post(service, "/v1/images/upscale", R"({"size":"8x8"})").status ==
         400);
  assert(Post(service, "/v1/images/upscale", "not json").status == 400);

  // images: [...] answers one data item per image, in order.
  calls.clear();
  response = Post(service, "/v1/images/upscale",
                  R"({"images":[")" + image + R"(",{"image":")" + image +
                      R"("},")" + image + R"(",")" + image +
                      R"("],"size":"6x2","fit":"stretch"})");
  assert(response.status == 200);
  const json::Value batch = json::parse(response.body);
  assert(batch.find("data")->items().size() == 4);
  for (const json::Value& item : batch.find("data")->items()) {
    assert(item.member_double("width") == 6 &&
           item.member_double("height") == 2 &&
           item.member_str("input") == "1x1");
    std::string bytes;
    assert(server::DecodeAudioBase64(item.member_str("b64_json"), 1 << 20,
                                     &bytes));
    const gufo::core::Image one = gufo::core::DecodeImage(std::span(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
    assert(one.width == 6 && one.height == 2);
  }
  assert(batch.find("cost")->member_double("images") == 4);
  assert(calls.size() == 4 && calls.front() == "anime:stretch");
  assert(Post(service, "/v1/images/upscale", R"({"images":[]})").status ==
         400);
  assert(Post(service, "/v1/images/upscale",
              R"({"images":[")" + image + R"("],"image":")" + image + R"("})")
             .status == 400);
  assert(Post(service, "/v1/images/upscale",
              R"({"images":[")" + image + R"("],"response_format":"png"})")
             .status == 400);
  assert(Post(service, "/v1/images/upscale",
              R"({"images":[")" + image + R"("],"async":true})")
             .status == 400);
  assert(Post(service, "/v1/images/upscale",
              R"({"images":[")" + image + R"(","data:image/png;base64,AAAA"]})")
             .status == 400);
  int w = 0, h = 0;
  assert(server::ParseUpscaleSize("1920x1080", &w, &h) && w == 1920 &&
         h == 1080);
  assert(!server::ParseUpscaleSize("x1080", &w, &h));
}

std::uint32_t Le32(const std::string& b, std::size_t at) {
  return static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[at])) |
         static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[at + 1])) << 8U |
         static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[at + 2])) << 16U |
         static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[at + 3])) << 24U;
}

std::uint32_t Le16(const std::string& b, std::size_t at) {
  return static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[at])) |
         static_cast<std::uint32_t>(static_cast<std::uint8_t>(b[at + 1])) << 8U;
}

// Reads a store-only ZIP: entries in order (name, bytes), CRC-32 checked,
// central directory count checked.
std::vector<std::pair<std::string, std::string>> ReadStoredZip(
    const std::string& zip) {
  std::vector<std::pair<std::string, std::string>> entries;
  std::size_t at = 0;
  while (at + 30 <= zip.size() && Le32(zip, at) == 0x04034b50U) {
    assert(Le16(zip, at + 8) == 0);  // stored
    const std::uint32_t crc = Le32(zip, at + 14);
    const std::uint32_t size = Le32(zip, at + 18);
    assert(Le32(zip, at + 22) == size);
    const std::uint32_t name_len = Le16(zip, at + 26);
    const std::uint32_t extra = Le16(zip, at + 28);
    std::string name = zip.substr(at + 30, name_len);
    std::string data = zip.substr(at + 30 + name_len + extra, size);
    assert(data.size() == size);
    assert(crc32(crc32(0L, Z_NULL, 0),
                 reinterpret_cast<const Bytef*>(data.data()),
                 static_cast<uInt>(data.size())) == crc);
    entries.emplace_back(std::move(name), std::move(data));
    at += 30 + name_len + extra + size;
  }
  assert(zip.size() >= 22);
  const std::size_t end = zip.size() - 22;
  assert(Le32(zip, end) == 0x06054b50U);
  assert(Le16(zip, end + 10) == entries.size());
  assert(Le32(zip, end + 16) == at);  // central directory follows the data
  return entries;
}

gufo::core::Image DecodePng(const std::string& bytes) {
  return gufo::core::DecodeImage(std::span(
      reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
}

// /v1/videos/upscale "output_format": "png_zip": one lossless PNG per frame
// in a stored ZIP, pixels equal to /v1/images/upscale of the same decoded
// frame. Needs FFmpeg for the test MP4 (skipped without it).
void TestVideoPngZip(const std::filesystem::path& root) {
  namespace io = gufo::models::rife;
  constexpr int kW = 16, kH = 12, kFrames = 3;
  const std::filesystem::path mp4 = root / "png-zip-in.mp4";
  io::FrameWriter writer;
  std::string error;
  if (!writer.Open(mp4, kW, kH, 24, 1, {}, &error)) {
    std::cout << "png_zip video test skipped (no FFmpeg): " << error << '\n';
    return;
  }
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(kW) * kH * 3);
  for (int f = 0; f < kFrames; ++f) {
    for (std::size_t i = 0; i < rgb.size(); ++i)
      rgb[i] = static_cast<std::uint8_t>((i * 7 + static_cast<std::size_t>(f) * 60) % 256);
    assert(writer.Write(rgb.data(), &error));
  }
  assert(writer.Finish(&error));

  // The frames as the worker's decoder sees them.
  std::vector<std::vector<std::uint8_t>> frames;
  {
    io::FrameReader reader;
    assert(reader.Open(mp4, kW, kH, &error));
    std::vector<std::uint8_t> frame(rgb.size());
    bool end = false;
    while (reader.Read(frame.data(), &end, &error))
      frames.push_back(frame);
    assert(end);
    reader.Close();
  }
  assert(static_cast<int>(frames.size()) == kFrames);

  std::ifstream in(mp4, std::ios::binary);
  const std::string video((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  in.close();
  const std::string video_url =
      "data:video/mp4;base64," + gufo::core::EncodeBase64(video);

  std::vector<std::string> calls;
  server::UpscaleService service(FakeEngine(&calls));
  const auto response = Post(
      service, "/v1/videos/upscale",
      R"({"video":")" + video_url +
          R"(","size":"40x24","fit":"crop","output_format":"png_zip","async":false})");
  assert(response.status == 200);
  bool zip_type = false;
  for (const auto& [name, value] : response.headers)
    zip_type = zip_type || (name == "Content-Type" && value == "application/zip");
  assert(zip_type);
  const auto entries = ReadStoredZip(response.body);
  assert(static_cast<int>(entries.size()) == kFrames);
  for (int f = 0; f < kFrames; ++f) {
    char name[32];
    std::snprintf(name, sizeof(name), "f_%05d.png", f + 1);
    assert(entries[f].first == name);
    const gufo::core::Image zipped = DecodePng(entries[f].second);
    assert(zipped.width == 40 && zipped.height == 24);
    // The same decoded frame through /v1/images/upscale.
    const std::vector<std::uint8_t> png =
        server::EncodePngRgbFast(frames[f].data(), kW, kH, 1);
    const std::string image_url =
        "data:image/png;base64," +
        gufo::core::EncodeBase64(std::string_view(
            reinterpret_cast<const char*>(png.data()), png.size()));
    const auto single = Post(service, "/v1/images/upscale",
                             R"({"image":")" + image_url +
                                 R"(","size":"40x24","fit":"crop","response_format":"png"})");
    assert(single.status == 200);
    assert(DecodePng(single.body).pixels == zipped.pixels);
  }
  assert(Post(service, "/v1/videos/upscale",
              R"({"video":")" + video_url + R"(","output_format":"webm"})")
             .status == 400);
  std::error_code ignored;
  std::filesystem::remove(mp4, ignored);
}

void TestMusicAndFoleyStartup(const std::filesystem::path& root) {
  // A directory without the model files: not ready, with a reason, and the
  // routes they own.
  std::filesystem::create_directories(root / "empty");
  server::MusicServiceOptions music_options;
  music_options.model_root = root / "empty";
  music_options.model_id = "ace-step-1.5-xl-turbo";
  server::MusicService music(music_options);
  assert(!music.ready());
  assert(music.initialization_error().find("dit.safetensors") !=
         std::string::npos);
  assert(music.capability() == "music" &&
         music.model_id() == "ace-step-1.5-xl-turbo");
  assert(music.HandlesPath("/v1/audio/music") &&
         music.HandlesPath("/v1/audio/music/music_1/content") &&
         !music.HandlesPath("/v1/audio/musical"));
  assert(music.unavailable_code() == "music_service_unavailable");

  server::FoleyService foley(root / "empty", "mmaudio-44k");
  assert(!foley.ready() && !foley.initialization_error().empty());
  assert(foley.capability() == "foley");
  assert(foley.HandlesPath("/v1/audio/foley") &&
         foley.HandlesPath("/v1/audio/foley/foley_1") &&
         !foley.HandlesPath("/v1/audio/foleys"));
}

// gufo serve omni (2.0 media service): options, and the 1.4.9 Chat
// Completions contract through a fake captioner (no model, no GPU).
void TestOmni() {
  assert(server::IsMediaServeCommand("omni"));
  assert(server::MediaServeCommandsHelp().find("omni") != std::string::npos);
  server::MediaServeArgs args;
  gufo::cli::ArgParser parser("gufo serve omni");
  server::AddMediaServeOptions("omni", parser, &args);
  assert(args.name == "qwen3-omni-captioner" && args.context == 8192 &&
         args.max_tokens == 1024);
  std::string error;
  assert(!server::ValidateMediaServeArgs("omni", &args, &error) &&
         error.find("--mmproj") != std::string::npos);
  const char* argv[] = {"-m", "text.gguf", "--mmproj", "proj.gguf", "-c",
                        "32"};
  assert(parser.Parse(argv, &error));
  assert(!server::ValidateMediaServeArgs("omni", &args, &error) &&
         error.find("--context") != std::string::npos);

  std::size_t calls = 0;
  std::size_t seen_bytes = 0;
  auto omni = std::make_shared<server::OmniService>(server::OmniServiceOptions{
      .model_id = "qwen3-omni-captioner",
      .context_tokens = 8192,
      .max_tokens = 64,
      .runner =
          [&](const gufo::models::qwen3_omni::CaptionRequest& request,
              const gufo::models::qwen3_omni::CancellationCheck&,
              gufo::models::qwen3_omni::CaptionResult* result, std::string*) {
            ++calls;
            seen_bytes = request.wav.size();
            assert(request.max_tokens == 64);  // capped by the service
            result->text = "rain on a roof";
            result->finish_reason = "stop";
            result->completion_tokens = 4;
            return true;
          },
  });
  server::OmniMediaService service(omni);
  assert(service.ready() && service.capability() == "audio_caption" &&
         service.model_id() == "qwen3-omni-captioner");
  assert(service.HandlesPath("/v1/chat/completions") &&
         !service.HandlesPath("/v1/completions"));
  json::Value entry = json::Value::object();
  service.Describe(&entry, false);
  assert(entry.member_size("context_length", 0) == 8192);

  // "RIFF" + 8 bytes, canonical base64.
  server::HttpRequest request;
  request.method = "POST";
  request.path = "/v1/chat/completions";
  request.request_id = "t1";
  request.body =
      R"({"model":"qwen3-omni-captioner","max_tokens":500,"messages":[)"
      R"({"role":"user","content":[{"type":"input_audio","input_audio":)"
      R"({"data":"UklGRgAAAABXQVZF","format":"wav"}}]}]})";
  const server::HttpResponse ok = service.Handle(request);
  assert(ok.status == 200 && calls == 1 && seen_bytes == 12);
  const json::Value reply = json::parse(ok.body);
  const json::Value* choices = reply.find("choices");
  assert(choices != nullptr && choices->size() == 1);
  const json::Value* message = choices->items().front().find("message");
  assert(message != nullptr &&
         message->member_str("content") == "rain on a roof");

  request.body = R"({"messages":[{"role":"user","content":"hi"}]})";
  assert(service.Handle(request).status == 400 && calls == 1);
}

void TestServeOptions(const std::filesystem::path& root) {
  assert(server::IsMediaServeCommand("music") &&
         server::IsMediaServeCommand("foley") &&
         server::IsMediaServeCommand("upscale") &&
         !server::IsMediaServeCommand("video"));
  assert(server::MediaServeCommandsHelp().find("/v1/images/upscale") !=
         std::string::npos);

  // gufo serve upscale: NAME=FILE, default name from --served-model-name.
  std::ofstream(root / "body.onnx") << "x";
  server::MediaServeArgs args;
  gufo::cli::ArgParser parser("gufo serve upscale");
  server::AddMediaServeOptions("upscale", parser, &args);
  const std::string body = (root / "body.onnx").string();
  const std::string named = "anime=" + body;
  const char* argv[] = {"--device", "cpu",  "-m",
                        named.c_str(), "-m", body.c_str(),
                        "--served-model-name", "section"};
  std::string error;
  assert(parser.Parse(argv, &error));
  assert(server::ValidateMediaServeArgs("upscale", &args, &error));
  assert(args.upscale.models.size() == 2 &&
         args.upscale.models[0].name == "anime" &&
         args.upscale.models[1].name == "section");
  args.upscale.device = "tpu";
  assert(!server::ValidateMediaServeArgs("upscale", &args, &error) &&
         error.find("--device") != std::string::npos);

  server::MediaServeArgs music_args;
  gufo::cli::ArgParser music_parser("gufo serve music");
  server::AddMediaServeOptions("music", music_parser, &music_args);
  // The model id follows the DiT variant (ace-step-1.5-xl-<variant>) unless
  // --served-model-name says otherwise.
  assert(music_args.name.empty());
  assert(!server::ValidateMediaServeArgs("music", &music_args, &error) &&
         error.find("--model") != std::string::npos);

  // gufo serve video --rife-model / --upscale-model.
  std::ofstream(root / "rife47.safetensors") << "x";
  std::ofstream(root / "realesr-general-x4v3.safetensors") << "x";
  server::VideoPostProcessArgs post;
  gufo::cli::ArgParser video("gufo serve video");
  server::AddVideoPostProcessOptions(video, &post);
  const std::string rife = (root / "rife47.safetensors").string();
  const std::string anime =
      "anime=" + (root / "rife47.safetensors").string();
  const std::string general =
      (root / "realesr-general-x4v3.safetensors").string();
  const char* video_argv[] = {"--rife-model", rife.c_str(), "--upscale-model",
                              anime.c_str(), "--upscale-model",
                              general.c_str()};
  assert(video.Parse(video_argv, &error));
  server::VideoPostProcessors tools;
  assert(server::BuildVideoPostProcessors(post, &tools, &error));
  assert(tools.interpolator && tools.upscaler);
  assert((tools.upscale_models ==
          std::vector<std::string>{"anime", "realesr-general-x4v3"}));
  const char* repeated[] = {"--upscale-model", anime.c_str()};
  assert(!video.Parse(repeated, &error) &&
         error.find("repeated") != std::string::npos);
  server::VideoPostProcessArgs missing;
  missing.rife_model = root / "missing.safetensors";
  assert(!server::BuildVideoPostProcessors(missing, &tools, &error) &&
         error.find("--rife-model") != std::string::npos);
#if !defined(ENGINE_ENABLE_HIP)
  // Without HIP the post-steps exist but refuse to run, with a reason.
  (void)server::BuildVideoPostProcessors(post, &tools, &error);
  std::string run_error;
  assert(!tools.interpolator(root / "in.mp4", root / "out.mp4",
                             server::VideoInterpolation{.multiplier = 2}, {},
                             nullptr, nullptr, &run_error) &&
         run_error.find("HIP") != std::string::npos);
#endif
}

void TestPostProcessParser() {
  json::Value body = json::parse(
      R"({"model":"m","gufo":{"seed":1,"interpolate":{"fps":"30000/1001"},"upscale":{"width":1280,"height":720,"fit":"crop"}}})");
  server::VideoPostProcess post;
  server::VideoPostProcessError error;
  assert(server::ExtractVideoPostProcess(&body, &post, &error));
  assert(post.interpolation.fps_num == 30000 &&
         post.interpolation.fps_den == 1001 && post.upscale.width == 1280 &&
         post.upscale.fit == "crop");
  assert(body.find("gufo")->contains("seed") &&
         !body.find("gufo")->contains("interpolate") &&
         !body.find("gufo")->contains("upscale"));

  body = json::parse(R"({"model":"m","gufo":{"interpolate":3}})");
  assert(server::ExtractVideoPostProcess(&body, &post, &error));
  assert(post.interpolation.multiplier == 3 && !post.upscale.enabled());
  assert(!body.contains("gufo") && body.contains("model"));

  for (const char* bad : {R"({"gufo":{"interpolate":0}})",
                          R"({"gufo":{"interpolate":{"fps":"x"}}})",
                          R"({"gufo":{"upscale":"1x"}})",
                          R"({"gufo":{"upscale":{"width":2,"height":2,"x":1}}})"}) {
    body = json::parse(bad);
    assert(!server::ExtractVideoPostProcess(&body, &post, &error));
    assert(error.code == "invalid_interpolate" ||
           error.code == "invalid_upscale");
  }

  server::VideoPostProcessors tools;
  std::string message;
  post = {};
  post.upscale = {.width = 1280, .height = 720};
  assert(!server::ValidateVideoPostProcess(post, tools, "mp4", &message) &&
         message.find("--upscale-model") != std::string::npos);
  tools.upscaler = [](const std::filesystem::path&,
                      const std::filesystem::path&, const server::VideoUpscale&,
                      const gufo::ext::CancellationCheck&,
                      gufo::ext::VideoProgress, void*,
                      std::string*) { return true; };
  tools.upscale_models = {"anime"};
  assert(server::ValidateVideoPostProcess(post, tools, "mp4", &message));
  assert(!server::ValidateVideoPostProcess(post, tools, "ppm", &message));
  assert(server::VideoPostProcessPercent("upscale", 1, 2) == 98);
  assert(server::VideoPostProcessPercent("upscale", 2, 2) == 99);
  assert(!server::VideoPostProcessPercent("denoiser", 1, 2).has_value());
}

}  // namespace

// fit "crop" geometry of every device (the GPU too, after 2.1.3): Take One's
// npu_upscale_worker.fit_1080 crops the x4 picture in whole rows first and
// then area-resizes. 896x512 -> 3584x2048: rows 16..2031 (2016 rows), so the
// 1080 output loses 8.57 lines top and bottom; the old GPU Lanczos placement
// (content 1098 rows, offset 8) sat one line off.
void TestUpscaleCropGeometry() {
  namespace cpu = gufo::models::realesrgan::cpu;
  const cpu::AreaCropPlan film = cpu::PlanAreaCrop(3584, 2048, 1920, 1080);
  assert(film.crop_x == 0 && film.crop_w == 3584);
  assert(film.crop_y == 16 && film.crop_h == 2016);
  assert(film.resize_w == 1920 && film.resize_h == 1080);
  assert(film.out_x == 0 && film.out_y == 0);
  // 4:3 (640x480 -> 2560x1920): rows 240..1679, then 1920x1080.
  const cpu::AreaCropPlan four_three =
      cpu::PlanAreaCrop(2560, 1920, 1920, 1080);
  assert(four_three.crop_x == 0 && four_three.crop_w == 2560);
  assert(four_three.crop_y == 240 && four_three.crop_h == 1440);
  assert(four_three.resize_w == 1920 && four_three.resize_h == 1080);
  // 1344x768 (vision-detect frames) -> 5376x3072: rows 24..3047.
  const cpu::AreaCropPlan frames = cpu::PlanAreaCrop(5376, 3072, 1920, 1080);
  assert(frames.crop_y == 24 && frames.crop_h == 3024);
  // x4 without a size: the whole picture, no resize.
  const cpu::AreaCropPlan same = cpu::PlanAreaCrop(3584, 2048, 3584, 2048);
  assert(same.crop_y == 0 && same.crop_h == 2048 && same.resize_w == 3584 &&
         same.resize_h == 2048);
}

int main() {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / "gufo-media-services-test";
  std::error_code ignored;
  std::filesystem::remove_all(root, ignored);
  std::filesystem::create_directories(root);
  TestFastPng();
  TestUpscaleService();
  TestUpscaleKandinskyFamily();
  TestUpscaleCropGeometry();
  TestVideoPngZip(root);
  TestMusicAndFoleyStartup(root);
  TestServeOptions(root);
  TestOmni();
  TestPostProcessParser();
  std::filesystem::remove_all(root, ignored);
  std::cout << "media services tests passed\n";
  return 0;
}
