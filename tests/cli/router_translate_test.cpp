// The router's translation layer (translate.hpp) with a scripted router
// path: the translation model ("tr") answers "EN<text>" as a stream, the
// main model ("main") echoes what it got. Markers and code, direction
// parsing, POST /v1/translate (cache, errors), chat / responses / messages
// with translate_user and translate_answer (only the last user turn asked,
// older ones from the cache, system / assistant / tool / images untouched,
// reasoning and tool calls untouched), failures that pass the original on,
// the synthetic stream and its 400 on /v1/responses. With
// GUFO_TRANSLATE_LIVE=<port> (a running router on 127.0.0.1) one real
// translation of Fabian's test sentence through its qwen3.8-27b
// (GUFO_TRANSLATE_MODEL overrides).
// Written with AI assistance (Claude Code).
#undef NDEBUG
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#include "src/cli/serve/router/auth.hpp"
#include "src/cli/serve/router/preset.hpp"
#include "src/cli/serve/router/proxy.hpp"
#include "src/cli/serve/router/translate.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/net.hpp"

namespace json = gufo::json;
namespace translate = gufo::router::translate;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;

namespace {

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond \
                << "\n";                                                   \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

/// The scripted router path.
struct Fake {
  enum class Mode { kOk, kFail, kDropMarker, kChatty };
  Mode mode{Mode::kOk};
  std::mutex mutex;
  std::vector<std::string> translated;  // texts the translation model got
  std::vector<json::Value> main_bodies;  // bodies the main model got
  std::string main_path;
  bool stream_answer_as_sse{true};

  HttpResponse Serve(const HttpRequest& req) {
    const json::Value body = json::parse(req.body);
    HttpResponse out;
    out.headers = {{"Content-Type", "application/json"}};
    if (body.member_str("model") == "tr") {
      const json::Value& messages = *body.find("messages");
      CHECK(messages.items()[0].member_str("role") == "system");
      CHECK(messages.items()[0].member_str("content").find("Do not answer") !=
            std::string::npos);
      CHECK(body.find("temperature")->as_double(1) == 0);
      CHECK(!body.find("chat_template_kwargs")->find("enable_thinking")->as_bool(true));
      CHECK(req.header("X-Gufo-Pool").empty());
      const std::string text = messages.items()[1].member_str("content");
      {
        const std::lock_guard<std::mutex> lock(mutex);
        translated.push_back(text);
      }
      if (mode == Mode::kFail) {
        out.status = 500;
        out.body = R"({"error":{"message":"boom","code":"x"}})";
        return out;
      }
      std::string answer = "EN<" + text + ">";
      if (mode == Mode::kDropMarker) {
        const auto at = answer.find("[[C0]]");
        if (at != std::string::npos)
          answer.erase(at, 6);
      }
      if (mode == Mode::kChatty)
        answer = std::string(5000, 'x');
      json::Value delta = json::Value::object();
      delta["content"] = answer;
      json::Value choice = json::Value::object();
      choice["index"] = 0;
      choice["delta"] = std::move(delta);
      json::Value choices = json::Value::array();
      choices.push_back(std::move(choice));
      json::Value chunk = json::Value::object();
      chunk["choices"] = std::move(choices);
      out.headers = {{"Content-Type", "text/event-stream"}};
      out.body = "data: " + chunk.dump() +
                 "\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                 "data: [DONE]\n\n";
      return out;
    }
    {
      const std::lock_guard<std::mutex> lock(mutex);
      main_bodies.push_back(body);
      main_path = req.path;
    }
    const json::Value* stream = body.find("stream");
    if (stream != nullptr && stream->as_bool()) {
      out.headers = {{"Content-Type", "text/event-stream"}};
      out.streaming_body = [](const HttpResponse::BodyWriter& write) {
        write("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n");
        write("data: [DONE]\n\n");
      };
      return out;
    }
    if (req.path == "/v1/responses") {
      out.body = R"({"id":"resp_1","object":"response","output":[)"
                 R"({"type":"reasoning","summary":[{"type":"summary_text","text":"think"}]},)"
                 R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"Hello there"}]}],)"
                 R"("output_text":"Hello there"})";
      return out;
    }
    if (req.path == "/v1/messages") {
      out.body = R"({"id":"msg_1","type":"message","role":"assistant","content":[)"
                 R"({"type":"thinking","thinking":"hmm"},{"type":"text","text":"Hello"},)"
                 R"({"type":"tool_use","id":"t1","name":"ls","input":{"n":1.50}}]})";
      return out;
    }
    out.body = R"({"id":"c1","object":"chat.completion","created":7,"model":"main",)"
               R"("choices":[{"index":0,"message":{"role":"assistant","content":"Hello `code` world",)"
               R"("reasoning_content":"I think","tool_calls":[{"id":"call_1","type":"function",)"
               R"("function":{"name":"ls","arguments":"{\"n\":1.50}"}}]},"finish_reason":"tool_calls"}],)"
               R"("usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}})";
    return out;
  }
};

translate::TranslateService Service(Fake* fake) {
  translate::Options options;
  options.default_model = "tr";
  options.serve = [fake](const HttpRequest& req) { return fake->Serve(req); };
  options.wait_seconds = 5;
  options.timeout_seconds = 5;
  return translate::TranslateService(std::move(options));
}

HttpRequest Post(const std::string& path, const std::string& body) {
  HttpRequest req;
  req.method = "POST";
  req.path = path;
  req.body = body;
  req.headers = {{"Content-Type", "application/json"},
                 {"Authorization", "Bearer k"},
                 {"X-Gufo-Pool", "local"}};
  return req;
}

std::string Collect(HttpResponse& response) {
  if (!response.streaming_body)
    return response.body;
  std::string out;
  response.streaming_body([&](std::string_view chunk) {
    out.append(chunk);
    return true;
  });
  return out;
}

std::string Header(const HttpResponse& response, const std::string& name) {
  for (const auto& [key, value] : response.headers)
    if (key == name)
      return value;
  return "";
}

void TestHelpers() {
  std::string from, to;
  CHECK(translate::ParseDirection("de->en", &from, &to) && from == "de" && to == "en");
  CHECK(translate::ParseDirection(" DE -> EN ", &from, &to) && from == "de");
  CHECK(!translate::ParseDirection("de-en", &from, &to));
  CHECK(!translate::ParseDirection("de->de", &from, &to));
  CHECK(!translate::ParseDirection("->en", &from, &to));
  CHECK(!translate::ParseDirection("d1->en", &from, &to));
  CHECK(translate::LanguageName("de") == "German");
  CHECK(translate::LanguageName("xx") == "xx");

  const std::string text =
      "nimm `foo()` und dann\n```cpp\nint a = 1;\n```\nfertig ``a`b`` ende";
  const translate::Protected p = translate::ProtectCode(text);
  CHECK(p.pieces.size() == 3);
  CHECK(p.pieces[0] == "`foo()`");
  CHECK(p.pieces[1] == "```cpp\nint a = 1;\n```");
  CHECK(p.pieces[2] == "``a`b``");
  CHECK(p.text == "nimm [[C0]] und dann\n[[C1]]\nfertig [[C2]] ende");
  CHECK(translate::HasWords(p));
  CHECK(translate::RestoreCode(p.text, p).value() == text);
  CHECK(translate::RestoreCode("take [[C0]] then\n[[C1]]\ndone [[C2]] end", p)
            .value() == "take `foo()` then\n```cpp\nint a = 1;\n```\ndone ``a`b`` end");
  // Missing, doubled or unknown markers: no restore.
  CHECK(!translate::RestoreCode("take [[C0]] [[C1]]", p).has_value());
  CHECK(!translate::RestoreCode("[[C0]][[C0]][[C1]][[C2]]", p).has_value());
  CHECK(!translate::RestoreCode("[[C0]][[C1]][[C2]][[C3]]", p).has_value());
  // A lone backtick stays text; an unterminated fence runs to the end.
  const translate::Protected lone = translate::ProtectCode("it`s fine");
  CHECK(lone.pieces.empty() && lone.text == "it`s fine");
  const translate::Protected open = translate::ProtectCode("a\n```\ncode");
  CHECK(open.pieces.size() == 1 && open.pieces[0] == "```\ncode");
  // Only code: nothing to translate.
  CHECK(!translate::HasWords(translate::ProtectCode("```\nls -la\n```")));
  CHECK(!translate::HasWords(translate::ProtectCode("  123 ")));
  // Text that holds "[[C" gets another marker letter.
  const translate::Protected other = translate::ProtectCode("[[C0]] `x`");
  CHECK(other.marker_prefix == "[[K" && other.text == "[[C0]] [[K0]]");
  std::cout << "helpers ok\n";
}

void TestTranslateEndpoint() {
  Fake fake;
  translate::TranslateService service = Service(&fake);
  auto r = service.Handle(Post("/v1/translate", R"({"text":"  Hallo `x` Welt\n","from":"de","to":"en"})"));
  CHECK(r.has_value() && r->status == 200);
  json::Value body = json::parse(r->body);
  CHECK(body.member_str("text") == "  EN<Hallo `x` Welt>\n");
  CHECK(body.member_str("model") == "tr");
  CHECK(!body.find("cached")->as_bool(true));
  CHECK(fake.translated.size() == 1 && fake.translated[0] == "Hallo [[C0]] Welt");
  // Second time from the cache.
  r = service.Handle(Post("/v1/translate", R"({"text":"  Hallo `x` Welt\n","from":"de","to":"en"})"));
  CHECK(json::parse(r->body).find("cached")->as_bool(false));
  CHECK(fake.translated.size() == 1);
  // Errors.
  CHECK(service.Handle(Post("/v1/translate", R"({"from":"de"})"))->status == 400);
  CHECK(service.Handle(Post("/v1/translate", R"({"text":"a","from":"de","to":"de"})"))->status == 400);
  CHECK(service.Handle(Post("/v1/translate", "nope"))->status == 400);
  fake.mode = Fake::Mode::kFail;
  r = service.Handle(Post("/v1/translate", R"({"text":"Neu","model":"tr"})"));
  CHECK(r->status == 502);
  CHECK(json::parse(r->body).find("error")->member_str("code") == "translation_failed");
  fake.mode = Fake::Mode::kChatty;
  CHECK(service.Handle(Post("/v1/translate", R"({"text":"Wie geht es"})"))->status == 502);
  // Not ours.
  CHECK(!service.Handle(Post("/v1/chat/completions", R"({"model":"main","messages":[]})")).has_value());
  CHECK(!service.Handle(Post("/v1/chat/completions",
                             R"({"model":"main","gufo":{"seed":1},"messages":[{"role":"user","content":"translate_x"}]})"))
             .has_value());
  HttpRequest get = Post("/v1/translate", "");
  get.method = "GET";
  CHECK(!service.Handle(get).has_value());
  std::cout << "translate endpoint ok\n";
}

const char* kChat = R"({"model":"main","temperature":0.70,
  "gufo":{"translate_user":"de->en","translate_answer":"en->de","keep":1},
  "messages":[
    {"role":"system","content":"Sei nett"},
    {"role":"user","content":"Erste Frage"},
    {"role":"assistant","content":"Antwort"},
    {"role":"user","content":[{"type":"text","text":"Zweite"},{"type":"image_url","image_url":{"url":"data:x"}}]},
    {"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"ls","arguments":"{}"}}]},
    {"role":"tool","tool_call_id":"c","content":"Datei a"},
    {"role":"user","content":"Die Nachrichten die im Chat landen sollten bleiben bei euch im denkt und schreibt"}]})";

void TestChat() {
  Fake fake;
  translate::TranslateService service = Service(&fake);
  auto r = service.Handle(Post("/v1/chat/completions", kChat));
  CHECK(r.has_value() && r->status == 200);
  // Only the last user turn went to the translation model (then the answer).
  CHECK(fake.translated.size() == 2);
  CHECK(fake.translated[0] ==
        "Die Nachrichten die im Chat landen sollten bleiben bei euch im denkt und schreibt");
  CHECK(fake.translated[1] == "Hello [[C0]] world");
  const json::Value& sent = fake.main_bodies.at(0);
  const json::Value& messages = *sent.find("messages");
  CHECK(messages.items()[0].member_str("content") == "Sei nett");
  CHECK(messages.items()[1].member_str("content") == "Erste Frage");  // not cached
  CHECK(messages.items()[3].find("content")->items()[0].member_str("text") == "Zweite");
  CHECK(messages.items()[3].find("content")->items()[1].member_str("type") == "image_url");
  CHECK(messages.items()[5].member_str("content") == "Datei a");
  CHECK(messages.items()[6].member_str("content") ==
        "EN<Die Nachrichten die im Chat landen sollten bleiben bei euch im denkt und schreibt>");
  // The translate keys are gone, the rest of "gufo" and the numbers stay.
  CHECK(sent.find("gufo")->find("translate_user") == nullptr);
  CHECK(sent.find("gufo")->member_size("keep") == 1);
  CHECK(fake.main_bodies.size() == 1);
  json::Value answer = json::parse(r->body);
  const json::Value& message = *answer.find("choices")->items()[0].find("message");
  CHECK(message.member_str("content") == "EN<Hello `code` world>");
  CHECK(message.member_str("reasoning_content") == "I think");
  CHECK(message.find("tool_calls")->items()[0].find("function")->member_str("arguments") ==
        "{\"n\":1.50}");
  const json::Value& summary = *answer.find("gufo")->find("translation");
  CHECK(summary.member_str("user") == "ok");
  CHECK(summary.member_str("answer") == "ok");
  CHECK(summary.member_str("model") == "tr");
  CHECK(Header(*r, "X-Gufo-Translation").starts_with("user=ok; answer=ok; ms="));
  CHECK(r->body.find("\"temperature\"") == std::string::npos);  // answer body
  CHECK(fake.main_bodies[0].dump(json::Value::Numbers::kAsParsed).find("0.70") !=
        std::string::npos);

  // Next turn: the earlier user text comes from the cache, the new one is
  // asked; with translate_model the request names the model.
  fake.translated.clear();
  fake.main_bodies.clear();
  const std::string next = R"({"model":"main","gufo":{"translate_user":"de->en"},"messages":[
    {"role":"user","content":"Die Nachrichten die im Chat landen sollten bleiben bei euch im denkt und schreibt"},
    {"role":"assistant","content":"ok"},
    {"role":"user","content":"Und jetzt?"}]})";
  r = service.Handle(Post("/v1/chat/completions", next));
  CHECK(fake.translated.size() == 1 && fake.translated[0] == "Und jetzt?");
  const json::Value& sent2 = *fake.main_bodies.at(0).find("messages");
  CHECK(sent2.items()[0].member_str("content").starts_with("EN<Die Nachrichten"));
  CHECK(sent2.items()[2].member_str("content") == "EN<Und jetzt?>");
  CHECK(fake.main_bodies[0].find("gufo") == nullptr);
  answer = json::parse(r->body);
  CHECK(answer.find("gufo")->find("translation")->member_str("answer") == "skipped");
  CHECK(answer.find("gufo")->find("translation")->member_size("user_cached") == 1);
  CHECK(answer.find("choices")->items()[0].find("message")->member_str("content") ==
        "Hello `code` world");
  std::cout << "chat ok\n";
}

void TestFailures() {
  Fake fake;
  translate::TranslateService service = Service(&fake);
  fake.mode = Fake::Mode::kFail;
  auto r = service.Handle(Post("/v1/chat/completions", kChat));
  CHECK(r->status == 200);
  CHECK(fake.main_bodies.at(0).find("messages")->items()[6].member_str("content") ==
        "Die Nachrichten die im Chat landen sollten bleiben bei euch im denkt und schreibt");
  json::Value answer = json::parse(r->body);
  CHECK(answer.find("choices")->items()[0].find("message")->member_str("content") ==
        "Hello `code` world");
  const json::Value& summary = *answer.find("gufo")->find("translation");
  CHECK(summary.member_str("user") == "failed");
  CHECK(summary.member_str("answer") == "failed");
  CHECK(summary.member_str("error").find("500") != std::string::npos);
  // A marker that does not come back: the original text.
  fake.mode = Fake::Mode::kDropMarker;
  fake.main_bodies.clear();
  r = service.Handle(Post("/v1/chat/completions",
                          R"({"model":"main","gufo":{"translate_user":"de->en"},
                              "messages":[{"role":"user","content":"Lies `a.txt` bitte"}]})"));
  CHECK(fake.main_bodies.at(0).find("messages")->items()[0].member_str("content") ==
        "Lies `a.txt` bitte");
  CHECK(json::parse(r->body).find("gufo")->find("translation")->member_str("user") == "failed");
  // Bad direction: 400.
  r = service.Handle(Post("/v1/chat/completions",
                          R"({"model":"main","gufo":{"translate_user":"deutsch"},"messages":[]})"));
  CHECK(r->status == 400);
  CHECK(json::parse(r->body).find("error")->member_str("code") == "invalid_translate");
  // A user text of only code: skipped, no model call.
  fake.mode = Fake::Mode::kOk;
  fake.translated.clear();
  r = service.Handle(Post("/v1/chat/completions",
                          R"({"model":"main","gufo":{"translate_user":"de->en"},
                              "messages":[{"role":"user","content":"```\nls\n```"}]})"));
  CHECK(fake.translated.empty());
  CHECK(json::parse(r->body).find("gufo")->find("translation")->member_str("user") == "skipped");
  std::cout << "failures ok\n";
}

void TestStreams() {
  Fake fake;
  translate::TranslateService service = Service(&fake);
  std::string body = kChat;
  body.insert(1, R"("stream":true,"stream_options":{"include_usage":true},)");
  auto r = service.Handle(Post("/v1/chat/completions", body));
  CHECK(r.has_value() && r->status == 200 && r->streaming_body);
  CHECK(Header(*r, "Content-Type") == "text/event-stream");
  const std::string sse = Collect(*r);
  CHECK(sse.starts_with(": translating\n\n"));
  CHECK(sse.find("\"content\":\"EN<Hello `code` world>\"") != std::string::npos);
  CHECK(sse.find("\"reasoning_content\":\"I think\"") != std::string::npos);
  CHECK(sse.find("\"tool_calls\":[{\"index\":0,\"id\":\"call_1\"") != std::string::npos);
  CHECK(sse.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
  CHECK(sse.find("\"usage\":{\"prompt_tokens\":3") != std::string::npos);
  CHECK(sse.find("\"translation\":{\"user\":\"ok\",\"answer\":\"ok\"") != std::string::npos);
  CHECK(sse.ends_with("data: [DONE]\n\n"));
  // The model was asked without streaming.
  CHECK(!fake.main_bodies.at(0).find("stream")->as_bool(true));
  CHECK(fake.main_bodies[0].find("stream_options") == nullptr);
  // Every stream chunk is JSON.
  std::size_t at = 0;
  int chunks = 0;
  while ((at = sse.find("data: {", at)) != std::string::npos) {
    const std::size_t end = sse.find("\n\n", at);
    (void)json::parse(sse.substr(at + 6, end - at - 6));
    ++chunks;
    at = end;
  }
  CHECK(chunks == 3);

  // translate_user alone: the stream goes through, the header tells.
  fake.main_bodies.clear();
  r = service.Handle(Post("/v1/chat/completions",
                          R"({"model":"main","stream":true,"gufo":{"translate_user":"de->en"},
                              "messages":[{"role":"user","content":"Hallo"}]})"));
  CHECK(r->streaming_body);
  CHECK(Collect(*r).find("\"content\":\"Hi\"") != std::string::npos);
  CHECK(Header(*r, "X-Gufo-Translation").starts_with("user=ok; answer=skipped"));
  CHECK(fake.main_bodies.at(0).find("stream")->as_bool(false));

  // /v1/responses with stream and translate_answer: 400.
  r = service.Handle(Post("/v1/responses",
                          R"({"model":"main","stream":true,"input":"Hallo",
                              "gufo":{"translate_answer":"en->de"}})"));
  CHECK(r->status == 400);
  CHECK(json::parse(r->body).find("error")->member_str("code") ==
        "translate_stream_unsupported");

  // An error of the main model in the synthetic stream.
  Fake failing;
  translate::Options options;
  options.default_model = "tr";
  options.serve = [&failing](const HttpRequest& req) {
    if (json::parse(req.body).member_str("model") == "tr")
      return failing.Serve(req);
    HttpResponse out;
    out.status = 503;
    out.body = R"({"error":{"message":"busy","code":"memory_busy_x"}})";
    return out;
  };
  translate::TranslateService broken(std::move(options));
  r = broken.Handle(Post("/v1/chat/completions", body));
  const std::string err = Collect(*r);
  CHECK(err.find("\"code\":\"memory_busy_x\"") != std::string::npos);
  CHECK(err.ends_with("data: [DONE]\n\n"));
  std::cout << "streams ok\n";
}

void TestResponsesAndMessages() {
  Fake fake;
  translate::TranslateService service = Service(&fake);
  auto r = service.Handle(Post("/v1/responses",
                               R"({"model":"main","input":"Hallo Welt",
                                   "instructions":"Sei kurz",
                                   "gufo":{"translate_user":"de->en","translate_answer":"en->de"}})"));
  CHECK(fake.main_path == "/v1/responses");
  CHECK(fake.main_bodies.at(0).member_str("input") == "EN<Hallo Welt>");
  CHECK(fake.main_bodies[0].member_str("instructions") == "Sei kurz");
  json::Value answer = json::parse(r->body);
  CHECK(answer.member_str("output_text") == "EN<Hello there>");
  CHECK(answer.find("output")->items()[0].find("summary")->items()[0].member_str("text") ==
        "think");
  CHECK(answer.find("output")->items()[1].find("content")->items()[0].member_str("text") ==
        "EN<Hello there>");

  fake.main_bodies.clear();
  r = service.Handle(Post("/v1/responses",
                          R"({"model":"main","gufo":{"translate_user":"de->en"},"input":[
                              {"role":"user","content":[{"type":"input_text","text":"Eins"}]},
                              {"type":"function_call_output","call_id":"x","output":"Ausgabe"},
                              {"role":"user","content":[{"type":"input_text","text":"Zwei"},
                                                        {"type":"input_image","image_url":"data:y"}]}]})"));
  const json::Value& input = *fake.main_bodies.at(0).find("input");
  CHECK(input.items()[0].find("content")->items()[0].member_str("text") == "Eins");
  CHECK(input.items()[1].member_str("output") == "Ausgabe");
  CHECK(input.items()[2].find("content")->items()[0].member_str("text") == "EN<Zwei>");
  CHECK(input.items()[2].find("content")->items()[1].member_str("image_url") == "data:y");

  fake.main_bodies.clear();
  r = service.Handle(Post("/v1/messages",
                          R"({"model":"main","max_tokens":10,
                              "gufo":{"translate_user":"de->en","translate_answer":"en->de"},
                              "messages":[{"role":"user","content":[
                                {"type":"tool_result","tool_use_id":"t","content":"Ergebnis"},
                                {"type":"text","text":"Weiter"}]}]})"));
  const json::Value& blocks = *fake.main_bodies.at(0).find("messages")->items()[0].find("content");
  CHECK(blocks.items()[0].member_str("content") == "Ergebnis");
  CHECK(blocks.items()[1].member_str("text") == "EN<Weiter>");
  answer = json::parse(r->body);
  CHECK(answer.find("content")->items()[0].member_str("thinking") == "hmm");
  CHECK(answer.find("content")->items()[1].member_str("text") == "EN<Hello>");
  CHECK(r->body.find("\"n\":1.50") != std::string::npos);
  std::cout << "responses and messages ok\n";
}

void TestPresetAndGate() {
  // [router] translate-model; empty is an error, unknown keys name it.
  const auto dir = std::filesystem::temp_directory_path() / "gufo_translate_test";
  std::filesystem::create_directories(dir);
  const auto file = dir / "preset.ini";
  std::vector<gufo::router::PresetModel> models;
  gufo::router::RouterSection section;
  std::string error;
  const auto load = [&](const std::string& router) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << "[remote/m]\nurl = http://192.168.1.2:8081\nmodality = llm\n[router]\n" << router;
    out.close();
    section = {};
    return gufo::router::LoadPreset(file, {}, &models, &error, &section);
  };
  CHECK(load("auth = lan\n") && section.translate_model.empty());
  CHECK(load("translate-model = qwen3.8-27b\n") && section.translate_model == "qwen3.8-27b");
  CHECK(!load("translate-model =\n"));
  CHECK(!load("translate = x\n") && error.find("translate-model") != std::string::npos);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  // The gate treats POST /v1/translate as text work (not counted).
  HttpRequest req = Post("/v1/translate", "{}");
  const gufo::router::auth::Route route = gufo::router::auth::Classify(req);
  CHECK(route.kind == gufo::router::auth::Route::Kind::kWork);
  CHECK(route.area == "text" && route.counts == 0);
  std::cout << "preset and gate ok\n";
}

void TestLive(int port, const std::string& model) {
  gufo::net::EnsureSocketRuntimeStarted();  // WSAStartup on Windows
  translate::Options options;
  options.default_model = model;
  options.serve = [port](const HttpRequest& req) {
    gufo::router::UpstreamTarget target;
    target.port = port;
    return gufo::router::ProxyToWorker(target, req);
  };
  translate::TranslateService service(std::move(options));
  const std::string sentence =
      "Die Nachrichten die im Chat landen sollten bleiben bei euch im denkt und schreibt";
  for (const char* text :
       {sentence.c_str(), "lies bitte `README.md` und sag mir was fehlt"}) {
    json::Value body = json::Value::object();
    body["text"] = text;
    body["from"] = "de";
    body["to"] = "en";
    auto r = service.Handle(Post("/v1/translate", body.dump()));
    std::cout << "live " << r->status << ": " << r->body << "\n";
    CHECK(r->status == 200);
  }
  json::Value back = json::Value::object();
  back["text"] = "The messages that end up in the chat should stay with you while you think and write.";
  back["from"] = "en";
  back["to"] = "de";
  auto r = service.Handle(Post("/v1/translate", back.dump()));
  std::cout << "live " << r->status << ": " << r->body << "\n";
  CHECK(r->status == 200);
}

}  // namespace

int main() {
  TestHelpers();
  TestTranslateEndpoint();
  TestChat();
  TestFailures();
  TestStreams();
  TestResponsesAndMessages();
  TestPresetAndGate();
  if (const char* live = std::getenv("GUFO_TRANSLATE_LIVE"); live != nullptr && *live != '\0') {
    const char* model = std::getenv("GUFO_TRANSLATE_MODEL");
    TestLive(std::atoi(live), model != nullptr && *model != '\0' ? model : "qwen3.8-27b");
  } else {
    std::cout << "live translation skipped (set GUFO_TRANSLATE_LIVE=<router port>)\n";
  }
  std::cout << "router_translate_test ok\n";
  return 0;
}
