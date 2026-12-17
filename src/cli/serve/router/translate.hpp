#ifndef GUFO_CLI_SERVE_ROUTER_TRANSLATE_HPP_
#define GUFO_CLI_SERVE_ROUTER_TRANSLATE_HPP_

// Translation layer of the router front (2.2.30): agent harnesses talk to a
// model in English while the person writes German.
//
// A chat request (/v1/chat/completions, /v1/responses, /v1/messages) may
// carry
//   "gufo": {"translate_user": "de->en", "translate_answer": "en->de",
//            "translate_model": "<model id>"}
// translate_user translates the text parts of role=user messages before the
// request goes on (system, assistant, tool messages, tool results, images
// and audio stay as they are). Only the last user message with text is sent
// to the translation model; earlier ones are replaced from a small cache
// (hash of model, direction and text) when they were translated before, and
// otherwise stay as written. Fenced code (```...```) and inline code (`...`)
// are replaced by markers before the translation and put back afterwards;
// when a marker does not come back the original text is used.
// translate_answer translates the text content of the answer back
// (message content / output_text / text blocks); reasoning and tool calls
// stay as they are. With "stream": true on /v1/chat/completions the router
// asks the model without streaming, sends SSE comments (": translating")
// while it waits and then the whole translated answer as one chunk plus the
// finish chunk (and the usage chunk with stream_options.include_usage);
// /v1/responses and /v1/messages answer 400 translate_stream_unsupported for
// a stream with translate_answer.
// The translation model is asked through the router's own
// /v1/chat/completions (gate and Dispatch, so the pool or a remote section
// applies) with temperature 0, thinking off and a fixed system prompt.
// A translation that fails never stops the request: the original text goes
// on, the answer carries "gufo": {"translation": {"user": "ok|failed|skipped",
// "answer": ..., "ms": ...}} (non-streamed JSON answers; header
// X-Gufo-Translation on every answer) and the router logs
// event=translate.
// POST /v1/translate {"text", "from", "to", "model"?} -> {"text", "model",
// "ms", "cached"} translates one text the same way.
// Written with AI assistance (Claude Code).

#include <chrono>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/core/json.hpp"

namespace gufo::router::translate {

/// The translation model when neither the request nor [router]
/// translate-model names one.
inline constexpr const char* kDefaultModel = "qwen3.8-27b";
/// Longest text (bytes) sent to the translation model; a longer text stays
/// as written ("skipped").
inline constexpr std::size_t kMaxTextBytes = 64 * 1024;

/// "de->en" (spaces and case ignored) into its two language codes (2-8
/// letters or '-'). False for anything else.
bool ParseDirection(std::string_view spec, std::string* from, std::string* to);

/// The English name of a language code for the prompt ("de" -> "German"),
/// the code itself for one it does not know.
std::string LanguageName(const std::string& code);

/// The fixed system prompt of a translation.
std::string SystemPrompt(const std::string& from, const std::string& to);

/// `text` with every fenced code block and inline code span replaced by a
/// marker ("[[C0]]", "[[C1]]", ...; another letter when the text already
/// holds "[[C"); `pieces` are the replaced parts in marker order.
struct Protected {
  std::string text;
  std::vector<std::string> pieces;
  std::string marker_prefix;  // "[[C"
};
Protected ProtectCode(std::string_view text);

/// The translated text with the markers replaced by their pieces; nullopt
/// when a marker is missing or appears more than once.
std::optional<std::string> RestoreCode(std::string_view translated,
                                       const Protected& protected_text);

/// Whether a text has anything to translate (a letter outside code
/// markers).
bool HasWords(const Protected& protected_text);

struct Options {
  /// [router] translate-model; empty: kDefaultModel.
  std::string default_model;
  /// The router's own request path (gate and Dispatch, caller's rights).
  std::function<server::HttpResponse(const server::HttpRequest&)> serve;
  std::size_t cache_entries{512};
  /// Until the translation model's first token (queue, load) and from then
  /// on (see vision_chat.hpp ChatLimits).
  int wait_seconds{300};
  int timeout_seconds{300};
};

/// Outcome of the translations of one request part (user or answer).
struct PartResult {
  std::string status{"skipped"};  // ok | failed | skipped
  int texts{0};                   // texts translated (fresh or cached)
  int cached{0};
  int failed{0};
  std::string error;  // first failure
  void Add(const PartResult& other);
};

class TranslateService {
public:
  explicit TranslateService(Options options);

  /// POST /v1/translate, and a chat request whose "gufo" object asks for a
  /// translation; nullopt for every other request.
  std::optional<server::HttpResponse> Handle(const server::HttpRequest& req);

  /// One text through the translation model (or the cache). Throws
  /// std::runtime_error with the reason.
  std::string Translate(const std::string& text, const std::string& from,
                        const std::string& to, const std::string& model,
                        const server::HttpRequest& outer, bool* cached);

  /// The cached translation of `text`, if any.
  std::optional<std::string> Cached(const std::string& text,
                                    const std::string& from,
                                    const std::string& to,
                                    const std::string& model);

  const std::string& default_model() const { return default_model_; }

private:
  server::HttpResponse HandleTranslate(const server::HttpRequest& req);
  void Remember(const std::string& key, const std::string& value);

  Options options_;
  std::string default_model_;
  std::mutex cache_mutex_;
  std::unordered_map<std::string, std::string> cache_;
  std::deque<std::string> cache_order_;
};

}  // namespace gufo::router::translate

#endif  // GUFO_CLI_SERVE_ROUTER_TRANSLATE_HPP_
