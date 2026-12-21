#ifndef GUFO_CLI_SERVE_ROUTER_OLLAMA_HPP_
#define GUFO_CLI_SERVE_ROUTER_OLLAMA_HPP_

// Ollama-compatible routes of the router (`gufo router`), for clients that
// speak only the Ollama API (agent frameworks, Open WebUI, ...):
//
//   GET  /api/version   {"version": kCompatVersion}
//   GET  /api/tags      the chat models (modality llm or omni) of /v1/models
//   GET  /api/ps        the loaded ones among them
//   POST /api/show      {"model"|"name"} -> details, model_info, capabilities
//   POST /api/chat      Ollama chat, NDJSON stream (default) or one object
//   POST /api/generate  Ollama completion (prompt/system/images), the same
//
// Every model request is translated to one inner `POST /v1/chat/completions`
// through the gate and Dispatch (as the MCP tools do), under the caller's
// own Authorization header and peer address: auth, area rights, the word
// filter, placement, the pool and the access log apply unchanged. The
// worker's SSE answer is translated back on the fly (application/x-ndjson).
// Other /api/* paths answer 404 {"error": "..."}.
//
// Mapping (request): messages[].images (raw base64, as Ollama sends them, or
// data URLs) -> image_url content parts with a data URL; assistant
// tool_calls (arguments as an object) -> OpenAI tool_calls with ids and
// string arguments; role "tool" -> tool_call_id of the matching earlier
// call (by tool_name, else in order); assistant "thinking" ->
// reasoning_content; tools pass through; think true/false ->
// chat_template_kwargs.enable_thinking, think "low"|"medium"|"high" ->
// reasoning_effort; format "json" | schema -> response_format; options
// temperature, top_p, top_k, min_p, seed, stop, num_predict (max_tokens),
// repeat_penalty, presence_penalty, frequency_penalty pass on; num_ctx,
// keep_alive and every other option are ignored (the preset fixes the
// context). A model name with ":latest" is looked up without it.
//
// Mapping (answer): delta content -> message.content, reasoning_content ->
// message.thinking; tool call deltas are collected and sent whole (arguments
// as a JSON object) when the stream ends, then the final line with
// done_reason ("stop", "length") and eval counts/durations from usage and
// timings (nanoseconds).

#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/router/preset.hpp"
#include "src/core/json.hpp"

namespace gufo::router::ollama {

/// The Ollama version /api/version reports (clients gate features on it).
inline constexpr const char* kCompatVersion = "0.12.0";

/// The paths OllamaService answers (the other /api/* paths are the ComfyUI
/// adapter's).
[[nodiscard]] bool IsOllamaPath(std::string_view path);

/// What the router knows about one model beyond /v1/models.
struct ModelFacts {
  std::string modality;   // "llm", "omni", ... ("" = unknown)
  bool vision{false};     // the section loads an image projector
  bool thinking{false};   // ThinkingHint
  long long context{0};   // --context, 0 = unknown
  std::string quantization;  // from the model file name, "" = unknown
};

/// Facts from a local preset section (argv); a remote-only section has no
/// argv, then only modality and the name-based thinking hint are filled.
[[nodiscard]] ModelFacts FactsOf(const PresetModel& preset);

/// Whether a model's names suggest a reasoning model (Qwen3/4, QwQ,
/// DeepSeek, Gemma 4, Inkling, "think"/"reason", gpt-oss), or its argv sets
/// --think / --reasoning-effort / --reasoning-budget. Captioners never.
[[nodiscard]] bool ThinkingHint(std::string_view names);

/// Ollama capabilities: "completion" always, "tools" for llm, "vision",
/// "thinking".
[[nodiscard]] json::Value CapabilitiesOf(const ModelFacts& facts);

/// "name:latest" -> "name"; other tags stay.
[[nodiscard]] std::string ModelName(std::string_view name);

/// Raw base64 (Ollama) or a data URL -> a data URL with the image type
/// sniffed from the first bytes (jpeg, png, gif, webp, bmp).
[[nodiscard]] std::string ImageDataUrl(std::string_view image);

/// RFC 3339 UTC with nanoseconds, as Ollama writes created_at.
[[nodiscard]] std::string Timestamp(std::chrono::system_clock::time_point at);

/// One translated request.
struct ChatRequest {
  std::string model;  // ModelName applied
  bool stream{true};
  json::Value body;   // the /v1/chat/completions body
};

/// POST /api/chat body -> /v1/chat/completions body. False with `error`
/// for a malformed request (400).
[[nodiscard]] bool TranslateChat(const json::Value& in, ChatRequest* out,
                                 std::string* error);
/// POST /api/generate body (prompt, system, images, suffix-less) -> the
/// same.
[[nodiscard]] bool TranslateGenerate(const json::Value& in, ChatRequest* out,
                                     std::string* error);

/// Turns the inner SSE stream of /v1/chat/completions into Ollama NDJSON
/// lines. `generate` writes "response"/"thinking" instead of a message.
class StreamTranslator {
public:
  using Clock = std::chrono::steady_clock;
  StreamTranslator(std::string model, bool generate,
                   Clock::time_point started = Clock::now());

  /// Raw SSE bytes in, NDJSON out (complete lines only; may be empty).
  [[nodiscard]] std::string Feed(std::string_view sse);
  /// After the inner stream ended: the collected tool calls and the final
  /// done line, or an error line when the stream broke off.
  [[nodiscard]] std::string Finish();
  /// A terminal line (done or error) was produced.
  [[nodiscard]] bool finished() const { return finished_; }

private:
  struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;
  };
  std::string Line(json::Value message_or_text, bool thinking) const;
  std::string Event(std::string_view data);
  std::string model_;
  bool generate_;
  Clock::time_point started_;
  std::optional<Clock::time_point> first_token_;
  std::string buffer_;
  std::vector<ToolCall> calls_;
  std::string finish_reason_;
  json::Value usage_;
  json::Value timings_;
  bool done_seen_{false};
  bool finished_{false};
};

/// One /v1/chat/completions answer (not streamed) -> the Ollama object.
[[nodiscard]] json::Value TranslateCompletion(
    const json::Value& completion, const std::string& model, bool generate,
    std::chrono::steady_clock::duration total);

/// The final-line numbers (done_reason, durations, counts) into `out`.
void AddDoneFields(const json::Value& usage, const json::Value& timings,
                   const std::string& finish_reason,
                   std::chrono::steady_clock::duration total,
                   std::optional<std::chrono::steady_clock::duration> to_first,
                   json::Value* out);

/// Tool call arguments (a JSON text) as Ollama sends them: the parsed
/// object, or the text itself when it is no JSON object.
[[nodiscard]] json::Value ArgumentsValue(const std::string& text);

struct Options {
  /// One request through the gate and the router, in process (as for MCP).
  std::function<server::HttpResponse(const server::HttpRequest&)> serve;
  /// What the preset knows about a model id (or alias); nullopt = unknown.
  /// May block briefly (remote-only models ask the partner's
  /// capabilities); never called under the router's lock.
  std::function<std::optional<ModelFacts>(const std::string&)> facts;
  /// Seconds since a model's last request (0 while one is open); nullopt
  /// = unknown. /api/ps lists the most recently used model first (Ollama
  /// clients take the first entry).
  std::function<std::optional<double>(const std::string&)> idle_seconds;
};

class OllamaService {
public:
  explicit OllamaService(Options options);
  /// Answers /api/* (nullopt for every other path).
  [[nodiscard]] std::optional<server::HttpResponse> Handle(
      const server::HttpRequest& req) const;

private:
  struct Listed {
    std::string id;
    std::string modality;
    bool loaded{false};
  };
  server::HttpResponse Inner(const server::HttpRequest& outer,
                             std::string method, std::string path,
                             std::string body, bool stream) const;
  /// The chat models of /v1/models; nullopt with `failure` set when the
  /// inner request failed.
  std::optional<std::vector<Listed>> ListModels(
      const server::HttpRequest& outer, server::HttpResponse* failure) const;
  server::HttpResponse Tags(const server::HttpRequest& req, bool ps) const;
  server::HttpResponse Show(const server::HttpRequest& req) const;
  server::HttpResponse Chat(const server::HttpRequest& req,
                            bool generate) const;
  Options options_;
};

}  // namespace gufo::router::ollama

#endif  // GUFO_CLI_SERVE_ROUTER_OLLAMA_HPP_
