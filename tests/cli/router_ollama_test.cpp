// Ollama-compatible routes (src/cli/serve/router/ollama.*): the request
// translation to /v1/chat/completions (images, tool calls and tool results,
// think, format, options, ":latest"), the SSE -> NDJSON stream translation
// (content, thinking, tool calls collected whole, done line with counts and
// durations, early end, error events), the unstreamed answer, the service
// against a fake inner router (tags, ps, show, chat, generate, inner
// refusals, ComfyUI /api/* paths left alone) and the gate's classification
// of the paths. Pure state, no sockets, no models.

#include <chrono>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/router/auth.hpp"
#include "src/cli/serve/router/ollama.hpp"
#include "src/cli/serve/router/strings.hpp"
#include "src/core/json.hpp"

namespace {

namespace auth = gufo::router::auth;
namespace ollama = gufo::router::ollama;
namespace json = gufo::json;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;

int failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond \
                << "\n";                                                   \
      ++failures;                                                          \
    }                                                                      \
  } while (0)

#define CHECK_EQ(a, b)                                                  \
  do {                                                                  \
    const auto va = (a);                                                \
    const auto vb = (b);                                                \
    if (!(va == vb)) {                                                  \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK_EQ failed: " \
                << #a << " == " << #b << " (" << va << " vs " << vb      \
                << ")\n";                                               \
      ++failures;                                                       \
    }                                                                   \
  } while (0)

std::vector<json::Value> Lines(const std::string& ndjson) {
  std::vector<json::Value> out;
  std::size_t start = 0;
  while (start < ndjson.size()) {
    auto end = ndjson.find('\n', start);
    if (end == std::string::npos)
      end = ndjson.size();
    if (end > start)
      out.push_back(json::parse(ndjson.substr(start, end - start)));
    start = end + 1;
  }
  return out;
}

std::string Sse(const std::string& data) { return "data: " + data + "\n\n"; }

void TestTranslateChat() {
  const json::Value in = json::parse(R"({
    "model": "qwen4:latest",
    "messages": [
      {"role": "system", "content": "sei kurz"},
      {"role": "user", "content": "was ist das?", "images": ["iVBORw0KGgoAAA", "/9j/4AAQ"]},
      {"role": "assistant", "content": "", "thinking": "hm",
       "tool_calls": [{"function": {"name": "wetter", "arguments": {"ort": "Berlin"}}},
                      {"function": {"name": "zeit", "arguments": {}}}]},
      {"role": "tool", "tool_name": "zeit", "content": "12:00"},
      {"role": "tool", "content": "sonnig"}
    ],
    "tools": [{"type": "function", "function": {"name": "wetter", "parameters": {"type": "object"}}}],
    "think": false,
    "format": "json",
    "keep_alive": "5m",
    "options": {"num_ctx": 32768, "temperature": 0.3, "top_p": 0.9, "top_k": 20,
                "num_predict": 128, "stop": "ENDE", "seed": 7, "mirostat": 1}
  })");
  ollama::ChatRequest out;
  std::string error;
  CHECK(ollama::TranslateChat(in, &out, &error));
  CHECK_EQ(error, std::string());
  CHECK_EQ(out.model, std::string("qwen4"));
  CHECK(out.stream);
  const json::Value& b = out.body;
  CHECK_EQ(b.member_str("model"), std::string("qwen4"));
  CHECK(b.find("stream")->as_bool());
  CHECK(b.find("stream_options")->find("include_usage")->as_bool());
  CHECK(!b.find("chat_template_kwargs")->find("enable_thinking")->as_bool());
  CHECK_EQ(b.find("response_format")->member_str("type"),
           std::string("json_object"));
  CHECK_EQ(b.member_double("temperature"), 0.3);
  CHECK_EQ(b.member_double("top_k"), 20.0);
  CHECK_EQ(b.member_double("max_tokens"), 128.0);
  CHECK_EQ(b.member_double("seed"), 7.0);
  CHECK_EQ(b.find("stop")->items().front().str(), std::string("ENDE"));
  CHECK(b.find("num_ctx") == nullptr);
  CHECK(b.find("mirostat") == nullptr);
  CHECK(b.find("keep_alive") == nullptr);
  CHECK(b.find("think") == nullptr);
  CHECK_EQ(b.find("tools")->size(), std::size_t{1});
  const auto& messages = b.find("messages")->items();
  CHECK_EQ(messages.size(), std::size_t{5});
  // Images: a text part, then data URLs with sniffed types.
  const json::Value* parts = messages[1].find("content");
  CHECK(parts->is_array());
  CHECK_EQ(parts->size(), std::size_t{3});
  CHECK_EQ(parts->items()[0].member_str("type"), std::string("text"));
  CHECK_EQ(parts->items()[1].find("image_url")->member_str("url"),
           std::string("data:image/png;base64,iVBORw0KGgoAAA"));
  CHECK_EQ(parts->items()[2].find("image_url")->member_str("url"),
           std::string("data:image/jpeg;base64,/9j/4AAQ"));
  // Assistant tool calls: ids, string arguments, thinking kept.
  const json::Value& assistant = messages[2];
  CHECK_EQ(assistant.member_str("reasoning_content"), std::string("hm"));
  const auto& calls = assistant.find("tool_calls")->items();
  CHECK_EQ(calls.size(), std::size_t{2});
  CHECK_EQ(calls[0].member_str("id"), std::string("call_0"));
  CHECK_EQ(calls[0].member_str("type"), std::string("function"));
  CHECK_EQ(calls[0].find("function")->member_str("arguments"),
           std::string(R"({"ort":"Berlin"})"));
  CHECK_EQ(calls[1].find("function")->member_str("arguments"),
           std::string("{}"));
  // Tool results: by name first, then in order.
  CHECK_EQ(messages[3].member_str("tool_call_id"), std::string("call_1"));
  CHECK_EQ(messages[3].member_str("name"), std::string("zeit"));
  CHECK_EQ(messages[4].member_str("tool_call_id"), std::string("call_0"));
  CHECK_EQ(messages[4].member_str("name"), std::string("wetter"));

  // stream:false, think levels, schema format.
  ollama::ChatRequest plain;
  CHECK(ollama::TranslateChat(
      json::parse(R"({"model":"m","stream":false,"think":"high",
        "format":{"type":"object"},"messages":[{"role":"user","content":"hi"}]})"),
      &plain, &error));
  CHECK(!plain.stream);
  CHECK(!plain.body.find("stream")->as_bool());
  CHECK(plain.body.find("stream_options") == nullptr);
  CHECK_EQ(plain.body.member_str("reasoning_effort"), std::string("high"));
  CHECK_EQ(plain.body.find("response_format")->member_str("type"),
           std::string("json_schema"));
  ollama::ChatRequest think_on;
  CHECK(ollama::TranslateChat(
      json::parse(R"({"model":"m","think":true,"messages":[]})"), &think_on,
      &error));
  CHECK(think_on.body.find("chat_template_kwargs")
            ->find("enable_thinking")
            ->as_bool());

  // Malformed requests.
  ollama::ChatRequest bad;
  CHECK(!ollama::TranslateChat(json::parse(R"({"messages":[]})"), &bad,
                               &error));
  CHECK(!ollama::TranslateChat(
      json::parse(R"({"model":"m","messages":{}})"), &bad, &error));
  CHECK(!ollama::TranslateChat(
      json::parse(R"({"model":"m","stream":"ja","messages":[]})"), &bad,
      &error));
  CHECK(!ollama::TranslateChat(
      json::parse(R"({"model":"m","think":"sehr","messages":[]})"), &bad,
      &error));

  // /api/generate: system + prompt + images.
  ollama::ChatRequest gen;
  CHECK(ollama::TranslateGenerate(
      json::parse(R"({"model":"m","system":"s","prompt":"p","images":["UklGRxx"]})"),
      &gen, &error));
  const auto& gm = gen.body.find("messages")->items();
  CHECK_EQ(gm.size(), std::size_t{2});
  CHECK_EQ(gm[0].member_str("role"), std::string("system"));
  CHECK_EQ(gm[1].find("content")->items()[1].find("image_url")->member_str("url"),
           std::string("data:image/webp;base64,UklGRxx"));
}

void TestHelpers() {
  CHECK_EQ(ollama::ModelName("a:latest"), std::string("a"));
  CHECK_EQ(ollama::ModelName("a:q8"), std::string("a:q8"));
  CHECK_EQ(ollama::ImageDataUrl("data:image/png;base64,xx"),
           std::string("data:image/png;base64,xx"));
  const std::string ts = ollama::Timestamp(std::chrono::system_clock::time_point(
      std::chrono::seconds(1766257200) + std::chrono::microseconds(5)));
  CHECK_EQ(ts, std::string("2025-12-20T19:00:00.000005000Z"));
  CHECK(ollama::ArgumentsValue(R"({"a":1})").is_object());
  CHECK(ollama::ArgumentsValue("").is_object());
  CHECK(ollama::ArgumentsValue("kaputt").is_string());
  CHECK(ollama::ThinkingHint("qwen4-35b-a3b-huihui-q8"));
  CHECK(ollama::ThinkingHint("inkling-2-mini"));
  CHECK(!ollama::ThinkingHint("qwen3-omni-captioner"));
  CHECK(!ollama::ThinkingHint("lfm3-vl-2b"));

  gufo::router::PresetModel preset;
  preset.id = "lfm3-vl-2b";
  preset.modality = "llm";
  preset.argv = {"--model", "D:\\m\\LFM3-VL-2B-Q8_0.gguf", "--mmproj", "x",
                 "--context", "32768"};
  const ollama::ModelFacts facts = ollama::FactsOf(preset);
  CHECK(facts.vision);
  CHECK(!facts.thinking);
  CHECK_EQ(facts.context, 32768LL);
  CHECK_EQ(facts.quantization, std::string("Q8_0"));
  const json::Value caps = ollama::CapabilitiesOf(facts);
  CHECK_EQ(caps.dump(), std::string(R"(["completion","tools","vision"])"));
  preset.id = "qwen3.8-27b";
  preset.argv = {"--model", "D:\\m\\Qwen3.8-27B-UD-Q4_K_XL.gguf"};
  const ollama::ModelFacts q = ollama::FactsOf(preset);
  CHECK(!q.vision);
  CHECK(q.thinking);
  CHECK_EQ(q.quantization, std::string("Q4_K_XL"));
  CHECK_EQ(ollama::CapabilitiesOf(q).dump(),
           std::string(R"(["completion","tools","thinking"])"));
}

std::string ChatStream() {
  return Sse(R"({"choices":[{"index":0,"delta":{"role":"assistant"}}]})") +
         ": ping\n\n" +
         Sse(R"({"choices":[{"index":0,"delta":{"reasoning_content":"denke"}}]})") +
         Sse(R"({"choices":[{"index":0,"delta":{"content":"Hal"}}]})") +
         Sse(R"({"choices":[{"index":0,"delta":{"content":"lo"}}]})") +
         Sse(R"({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_x","type":"function","function":{"name":"wetter","arguments":"{\"ort\":"}}]}}]})") +
         Sse(R"({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Berlin\"}"}}]}}]})") +
         Sse(R"({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"timings":{"prompt_n":11,"prompt_ms":20.5,"predicted_n":9,"predicted_ms":90}})") +
         Sse(R"({"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":9,"total_tokens":21}})") +
         "data: [DONE]\n\n";
}

void TestStream() {
  const std::string sse = ChatStream();
  // Fed in small pieces: lines split anywhere.
  ollama::StreamTranslator translator("m", false);
  std::string out;
  for (std::size_t i = 0; i < sse.size(); i += 7)
    out += translator.Feed(std::string_view(sse).substr(i, 7));
  out += translator.Finish();
  CHECK(translator.finished());
  const auto lines = Lines(out);
  CHECK_EQ(lines.size(), std::size_t{5});
  if (lines.size() != 5)
    return;
  CHECK_EQ(lines[0].find("message")->member_str("thinking"),
           std::string("denke"));
  CHECK_EQ(lines[0].find("message")->member_str("content"), std::string());
  CHECK_EQ(lines[1].find("message")->member_str("content"), std::string("Hal"));
  CHECK_EQ(lines[1].find("message")->member_str("role"),
           std::string("assistant"));
  CHECK(!lines[1].find("done")->as_bool());
  CHECK_EQ(lines[1].member_str("model"), std::string("m"));
  CHECK(lines[1].member_str("created_at").ends_with("Z"));
  CHECK_EQ(lines[2].find("message")->member_str("content"), std::string("lo"));
  const json::Value* calls = lines[3].find("message")->find("tool_calls");
  CHECK(calls != nullptr && calls->size() == 1);
  if (calls != nullptr && calls->size() == 1) {
    const json::Value* fn = calls->items()[0].find("function");
    CHECK_EQ(fn->member_str("name"), std::string("wetter"));
    CHECK(fn->find("arguments")->is_object());
    CHECK_EQ(fn->find("arguments")->member_str("ort"), std::string("Berlin"));
    CHECK_EQ(calls->items()[0].member_str("id"), std::string("call_x"));
  }
  const json::Value& done = lines[4];
  CHECK(done.find("done")->as_bool());
  CHECK_EQ(done.member_str("done_reason"), std::string("stop"));
  CHECK_EQ(done.member_double("prompt_eval_count"), 12.0);
  CHECK_EQ(done.member_double("eval_count"), 9.0);
  CHECK_EQ(done.member_double("eval_duration"), 90e6);
  CHECK_EQ(done.member_double("prompt_eval_duration"), 20.5e6);
  CHECK(done.member_double("total_duration") >= 0);

  // Length, generate mode.
  ollama::StreamTranslator gen("m", true);
  std::string g =
      gen.Feed(Sse(R"({"choices":[{"delta":{"content":"x"}}]})") +
               Sse(R"({"choices":[{"delta":{},"finish_reason":"length"}]})"));
  g += gen.Finish();
  const auto gl = Lines(g);
  CHECK_EQ(gl.size(), std::size_t{2});
  if (gl.size() == 2) {
    CHECK_EQ(gl[0].member_str("response"), std::string("x"));
    CHECK_EQ(gl[1].member_str("done_reason"), std::string("length"));
  }

  // Early end: an error line, no done line.
  ollama::StreamTranslator early("m", false);
  std::string e = early.Feed(Sse(R"({"choices":[{"delta":{"content":"x"}}]})"));
  e += early.Finish();
  const auto el = Lines(e);
  CHECK_EQ(el.size(), std::size_t{2});
  if (el.size() == 2)
    CHECK(!el[1].member_str("error").empty());

  // An error event of the worker.
  ollama::StreamTranslator failed("m", false);
  std::string f = failed.Feed(Sse(R"({"error":{"message":"device lost","code":"x"}})"));
  f += failed.Finish();
  const auto fl = Lines(f);
  CHECK_EQ(fl.size(), std::size_t{1});
  if (fl.size() == 1)
    CHECK_EQ(fl[0].member_str("error"), std::string("device lost"));
}

void TestCompletion() {
  const json::Value completion = json::parse(R"({
    "choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant",
      "content":null,"reasoning_content":"r",
      "tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}]}}],
    "usage":{"prompt_tokens":5,"completion_tokens":3},
    "timings":{"prompt_ms":1,"predicted_ms":2}})");
  const json::Value o = ollama::TranslateCompletion(
      completion, "m", false, std::chrono::milliseconds(10));
  CHECK(o.find("done")->as_bool());
  CHECK_EQ(o.member_str("done_reason"), std::string("stop"));
  const json::Value* message = o.find("message");
  CHECK_EQ(message->member_str("content"), std::string());
  CHECK_EQ(message->member_str("thinking"), std::string("r"));
  CHECK_EQ(message->find("tool_calls")
               ->items()[0]
               .find("function")
               ->find("arguments")
               ->member_double("a"),
           1.0);
  CHECK_EQ(o.member_double("prompt_eval_count"), 5.0);
  CHECK_EQ(o.member_double("eval_duration"), 2e6);
}

struct FakeRouter {
  std::vector<HttpRequest> seen;
  int chat_status{200};
  bool all_loaded{false};
  HttpResponse Serve(const HttpRequest& req) {
    seen.push_back(req);
    HttpResponse r;
    if (req.path == "/v1/models") {
      r.body = all_loaded ? R"({"object":"list","data":[
        {"id":"lfm3-vl-2b","modality":"llm","loaded":true},
        {"id":"qwen4-35b-a3b-huihui-q8","modality":"llm","loaded":true},
        {"id":"qwen-image-2.1","modality":"image","loaded":true},
        {"id":"qwen3-omni-captioner","modality":"omni","loaded":true}]})"
                          : R"({"object":"list","data":[
        {"id":"lfm3-vl-2b","modality":"llm","loaded":true},
        {"id":"qwen4-35b-a3b-huihui-q8","modality":"llm","remote":true,"loaded":false},
        {"id":"qwen-image-2.1","modality":"image"},
        {"id":"qwen3-omni-captioner","modality":"omni"}]})";
      return r;
    }
    if (req.path == "/v1/chat/completions") {
      if (chat_status != 200) {
        r.status = chat_status;
        r.headers.emplace_back("Retry-After", "5");
        r.body = R"({"error":{"message":"login required","code":"not_authenticated"}})";
        return r;
      }
      const json::Value body = json::parse(req.body);
      if (body.find("stream")->as_bool()) {
        r.headers.emplace_back("Content-Type", "text/event-stream");
        const std::string sse = ChatStream();
        r.streaming_body = [sse](const HttpResponse::BodyWriter& write) {
          for (std::size_t i = 0; i < sse.size(); i += 50)
            if (!write(std::string_view(sse).substr(i, 50)))
              return;
        };
      } else {
        r.body = R"({"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"Hallo"}}],
                    "usage":{"prompt_tokens":4,"completion_tokens":1}})";
      }
      return r;
    }
    r.status = 404;
    r.body = "{}";
    return r;
  }
};

HttpRequest Request(std::string method, std::string path, std::string body) {
  HttpRequest req;
  req.method = std::move(method);
  req.path = std::move(path);
  req.body = std::move(body);
  req.client_id = "192.168.178.50";
  req.headers.emplace_back("Authorization", "Bearer gufo_x");
  req.headers.emplace_back("Cookie", "gufo_sitzung=y");
  return req;
}

// /api/ps: most recently used first, unknown last (Ollama clients take the
// first entry).
void TestPsOrder() {
  auto fake = std::make_shared<FakeRouter>();
  fake->all_loaded = true;
  ollama::Options options;
  options.serve = [fake](const HttpRequest& req) { return fake->Serve(req); };
  options.idle_seconds = [](const std::string& id) -> std::optional<double> {
    if (id == "qwen4-35b-a3b-huihui-q8")
      return 5.0;
    if (id == "qwen3-omni-captioner")
      return 0.0;  // busy
    return std::nullopt;
  };
  const ollama::OllamaService service(std::move(options));
  auto ps = service.Handle(Request("GET", "/api/ps", ""));
  CHECK(ps.has_value() && ps->status == 200);
  if (ps.has_value()) {
    const json::Value body = json::parse(ps->body);
    const auto& models = body.find("models")->items();
    CHECK_EQ(models.size(), std::size_t{3});
    if (models.size() == 3) {
      CHECK_EQ(models[0].member_str("name"),
               std::string("qwen3-omni-captioner"));
      CHECK_EQ(models[1].member_str("name"),
               std::string("qwen4-35b-a3b-huihui-q8"));
      CHECK_EQ(models[2].member_str("name"), std::string("lfm3-vl-2b"));
    }
  }
}

void TestService() {
  auto fake = std::make_shared<FakeRouter>();
  ollama::Options options;
  options.serve = [fake](const HttpRequest& req) { return fake->Serve(req); };
  options.facts = [](const std::string& id)
      -> std::optional<ollama::ModelFacts> {
    if (id != "lfm3-vl-2b")
      return std::nullopt;
    ollama::ModelFacts facts;
    facts.modality = "llm";
    facts.vision = true;
    facts.context = 32768;
    return facts;
  };
  const ollama::OllamaService service(std::move(options));

  CHECK(!service.Handle(Request("GET", "/v1/models", "")).has_value());
  CHECK(!service.Handle(Request("POST", "/api/prompt", "{}")).has_value());
  CHECK(!service.Handle(Request("GET", "/api/queue", "")).has_value());

  auto version = service.Handle(Request("GET", "/api/version", ""));
  CHECK(version.has_value() && version->status == 200);

  auto tags = service.Handle(Request("GET", "/api/tags", ""));
  CHECK(tags.has_value() && tags->status == 200);
  if (tags.has_value()) {
    const json::Value body = json::parse(tags->body);
    const auto& models = body.find("models")->items();
    CHECK_EQ(models.size(), std::size_t{3});  // llm + omni only
    CHECK_EQ(models[0].member_str("name"), std::string("lfm3-vl-2b"));
    CHECK_EQ(models[0].member_str("digest").size(), std::size_t{64});
    CHECK_EQ(models[1].find("details")->member_str("parameter_size"),
             std::string("35B"));
    CHECK_EQ(models[1].find("details")->member_str("family"),
             std::string("qwen4"));
  }
  // The inner request: caller's token only, its peer address.
  CHECK(!fake->seen.empty());
  if (!fake->seen.empty()) {
    const HttpRequest& inner = fake->seen.back();
    CHECK_EQ(inner.header("Authorization"), std::string("Bearer gufo_x"));
    CHECK_EQ(inner.header("Cookie"), std::string());
    CHECK_EQ(inner.client_id, std::string("192.168.178.50"));
  }
  auto ps = service.Handle(Request("GET", "/api/ps", ""));
  CHECK(ps.has_value() &&
        json::parse(ps->body).find("models")->size() == 1);
  auto post_tags = service.Handle(Request("POST", "/api/tags", "{}"));
  CHECK(post_tags.has_value() && post_tags->status == 405);

  auto show = service.Handle(
      Request("POST", "/api/show", R"({"model":"lfm3-vl-2b:latest"})"));
  CHECK(show.has_value() && show->status == 200);
  if (show.has_value()) {
    const json::Value body = json::parse(show->body);
    CHECK_EQ(body.find("capabilities")->dump(),
             std::string(R"(["completion","tools","vision"])"));
    CHECK_EQ(body.find("model_info")->member_double("lfm3.context_length"),
             32768.0);
  }
  auto show_remote = service.Handle(Request(
      "POST", "/api/show", R"({"name":"qwen4-35b-a3b-huihui-q8"})"));
  CHECK(show_remote.has_value() && show_remote->status == 200);
  if (show_remote.has_value())
    CHECK_EQ(json::parse(show_remote->body).find("capabilities")->dump(),
             std::string(R"(["completion","tools","vision","thinking"])"));
  auto show_missing =
      service.Handle(Request("POST", "/api/show", R"({"model":"nix"})"));
  CHECK(show_missing.has_value() && show_missing->status == 404);
  if (show_missing.has_value())
    CHECK(!json::parse(show_missing->body).member_str("error").empty());

  // Streamed chat through the fake worker.
  auto chat = service.Handle(Request(
      "POST", "/api/chat",
      R"({"model":"lfm3-vl-2b","messages":[{"role":"user","content":"hi"}]})"));
  CHECK(chat.has_value() && chat->status == 200 && chat->streaming_body);
  if (chat.has_value() && chat->streaming_body) {
    CHECK_EQ(chat->headers.front().second,
             std::string("application/x-ndjson"));
    std::string out;
    chat->streaming_body([&](std::string_view s) {
      out.append(s);
      return true;
    });
    const auto lines = Lines(out);
    CHECK_EQ(lines.size(), std::size_t{5});
    if (!lines.empty())
      CHECK(lines.back().find("done")->as_bool());
    const json::Value inner = json::parse(fake->seen.back().body);
    CHECK_EQ(inner.member_str("model"), std::string("lfm3-vl-2b"));
    CHECK_EQ(fake->seen.back().header("Accept"),
             std::string("text/event-stream"));
  }
  // A client that leaves: the writer's false stops the inner stream.
  auto leave = service.Handle(Request(
      "POST", "/api/chat",
      R"({"model":"lfm3-vl-2b","messages":[{"role":"user","content":"hi"}]})"));
  if (leave.has_value() && leave->streaming_body) {
    int writes = 0;
    leave->streaming_body([&](std::string_view) { return ++writes < 1; });
    CHECK_EQ(writes, 1);
  }

  // Unstreamed chat and generate.
  auto once = service.Handle(Request(
      "POST", "/api/chat",
      R"({"model":"lfm3-vl-2b","stream":false,"messages":[{"role":"user","content":"hi"}]})"));
  CHECK(once.has_value() && once->status == 200);
  if (once.has_value()) {
    const json::Value body = json::parse(once->body);
    CHECK_EQ(body.find("message")->member_str("content"), std::string("Hallo"));
    CHECK(body.find("done")->as_bool());
    CHECK_EQ(body.member_double("eval_count"), 1.0);
  }
  auto gen = service.Handle(Request(
      "POST", "/api/generate",
      R"({"model":"lfm3-vl-2b","stream":false,"prompt":"hi"})"));
  CHECK(gen.has_value() && gen->status == 200);
  if (gen.has_value())
    CHECK_EQ(json::parse(gen->body).member_str("response"),
             std::string("Hallo"));

  // Empty messages: answered at once (Ollama's load request).
  auto load = service.Handle(
      Request("POST", "/api/chat", R"({"model":"lfm3-vl-2b","messages":[]})"));
  CHECK(load.has_value() && load->status == 200);
  if (load.has_value())
    CHECK_EQ(Lines(load->body).front().member_str("done_reason"),
             std::string("load"));

  // Bad JSON and an inner refusal in Ollama's error shape.
  auto bad = service.Handle(Request("POST", "/api/chat", "{"));
  CHECK(bad.has_value() && bad->status == 400);
  fake->chat_status = 401;
  auto refused = service.Handle(Request(
      "POST", "/api/chat",
      R"({"model":"lfm3-vl-2b","messages":[{"role":"user","content":"hi"}]})"));
  CHECK(refused.has_value() && refused->status == 401);
  if (refused.has_value()) {
    CHECK_EQ(json::parse(refused->body).member_str("error"),
             std::string("login required"));
    bool retry = false;
    for (const auto& [name, value] : refused->headers)
      retry = retry || (name == "Retry-After" && value == "5");
    CHECK(retry);
  }
}

void TestClassify() {
  const auto kind = [](std::string method, std::string path) {
    HttpRequest req;
    req.method = std::move(method);
    req.path = std::move(path);
    return auth::Classify(req).kind;
  };
  using K = auth::Route::Kind;
  CHECK(kind("GET", "/api/version") == K::kFree);
  CHECK(kind("GET", "/api/tags") == K::kAnyUser);
  CHECK(kind("GET", "/api/ps") == K::kAnyUser);
  CHECK(kind("POST", "/api/show") == K::kAnyUser);
  CHECK(kind("POST", "/api/chat") == K::kAnyUser);
  CHECK(kind("POST", "/api/generate") == K::kAnyUser);
  // ComfyUI's /api/* stays as before.
  CHECK(kind("POST", "/api/prompt") == K::kOther);
  CHECK(kind("POST", "/v1/chat/completions") == K::kWork);
}

}  // namespace

int main() {
  TestTranslateChat();
  TestHelpers();
  TestStream();
  TestCompletion();
  TestService();
  TestPsOrder();
  TestClassify();
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "router_ollama_test: ok\n";
  return 0;
}
