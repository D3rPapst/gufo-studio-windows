#include "src/cli/serve/router/ollama.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <exception>
#include <initializer_list>
#include <memory>
#include <utility>

#include "src/cli/serve/router/strings.hpp"

namespace gufo::router::ollama {

using server::HttpRequest;
using server::HttpResponse;

namespace {

constexpr std::size_t kMaxAnswerBytes = static_cast<std::size_t>(64) << 20;

HttpResponse JsonAnswer(int status, const json::Value& body) {
  HttpResponse response;
  response.status = status;
  response.reason = status == 200   ? "OK"
                    : status == 400 ? "Bad Request"
                    : status == 404 ? "Not Found"
                    : status == 405 ? "Method Not Allowed"
                                    : "Error";
  response.headers.emplace_back("Content-Type",
                                "application/json; charset=utf-8");
  response.body = body.dump();
  return response;
}

/// Ollama's error shape: {"error": "<text>"}.
HttpResponse ErrorAnswer(int status, const std::string& message) {
  json::Value body = json::Value::object();
  body["error"] = message;
  return JsonAnswer(status, body);
}

/// Reads an inner answer to the end (streamed or not), at most `limit`.
std::string Collect(HttpResponse& response, std::size_t limit,
                    bool* truncated = nullptr) {
  if (!response.streaming_body)
    return std::move(response.body);
  std::string out;
  bool cut = false;
  response.streaming_body([&](std::string_view chunk) {
    if (out.size() + chunk.size() > limit) {
      cut = true;
      return false;
    }
    out.append(chunk);
    return true;
  });
  if (truncated != nullptr)
    *truncated = cut;
  return out;
}

/// An inner error answer as Ollama's {"error"}; status and Retry-After kept.
HttpResponse InnerFailure(HttpResponse& inner) {
  std::string retry_after;
  for (const auto& [name, value] : inner.headers)
    if (EqualsIgnoreCase(name, "Retry-After"))
      retry_after = value;
  const std::string body = Collect(inner, 1 << 20);
  std::string message;
  try {
    const json::Value parsed = json::parse(body);
    if (const json::Value* error = parsed.find("error")) {
      if (error->is_object())
        message = error->member_str("message");
      else if (error->is_string())
        message = error->str();
    }
  } catch (const std::exception&) {
  }
  if (message.empty())
    message = body.empty() ? "upstream error " + std::to_string(inner.status)
                           : std::string(Utf8Prefix(body, 2000));
  HttpResponse out = ErrorAnswer(inner.status, message);
  out.reason = inner.reason;
  if (!retry_after.empty())
    out.headers.emplace_back("Retry-After", retry_after);
  return out;
}

std::string Digest(std::string_view id) {
  // Ollama clients show the digest, none verifies it: a stable 64-digit
  // hex from four FNV-1a passes over the id.
  std::string out;
  for (std::uint64_t seed : {0xcbf29ce484222325ULL, 0x84222325cbf29ce4ULL,
                             0x9e3779b97f4a7c15ULL, 0x7f4a7c159e3779b9ULL}) {
    std::uint64_t hash = seed;
    for (const char c : id) {
      hash ^= static_cast<unsigned char>(c);
      hash *= 0x100000001b3ULL;
    }
    char part[17];
    std::snprintf(part, sizeof(part), "%016llx",
                  static_cast<unsigned long long>(hash));
    out += part;
  }
  return out;
}

std::string FamilyOf(std::string_view id) {
  const auto dash = id.find('-');
  return Lower(id.substr(0, dash));
}

std::string ParameterSizeOf(std::string_view id) {
  for (const std::string& part : Split(Lower(id), '-')) {
    if (part.size() < 2 || part.back() != 'b' ||
        !std::isdigit(static_cast<unsigned char>(part.front())))
      continue;
    const std::string number = part.substr(0, part.size() - 1);
    if (std::all_of(number.begin(), number.end(), [](char c) {
          return std::isdigit(static_cast<unsigned char>(c)) || c == '.';
        })) {
      std::string upper = number + "B";
      return upper;
    }
  }
  return {};
}

std::string QuantizationOf(std::string_view file) {
  // The last path component, upper case: "Qwen3.8-27B-UD-Q4_K_XL.gguf".
  const auto slash = file.find_last_of("/\\");
  std::string name(slash == std::string_view::npos ? file
                                                   : file.substr(slash + 1));
  std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
    return static_cast<char>(std::toupper(c));
  });
  for (const char* plain : {"BF16", "F16", "F32"}) {
    const auto at = name.find(plain);
    if (at != std::string::npos &&
        (at == 0 || !std::isalnum(static_cast<unsigned char>(name[at - 1]))))
      return plain;
  }
  for (std::size_t i = 0; i + 1 < name.size(); ++i) {
    const bool iq = name.compare(i, 2, "IQ") == 0;
    const std::size_t q = iq ? i + 1 : i;
    if (name[q] != 'Q' || q + 1 >= name.size() ||
        !std::isdigit(static_cast<unsigned char>(name[q + 1])))
      continue;
    if (i > 0 && std::isalnum(static_cast<unsigned char>(name[i - 1])))
      continue;
    std::size_t end = q + 2;
    while (end < name.size() &&
           (std::isalnum(static_cast<unsigned char>(name[end])) ||
            name[end] == '_'))
      ++end;
    return name.substr(i, end - i);
  }
  return {};
}

std::string ArgValue(const std::vector<std::string>& argv,
                     std::string_view key) {
  for (std::size_t i = 0; i + 1 < argv.size(); ++i)
    if (argv[i] == key)
      return argv[i + 1];
  return {};
}

bool HasArg(const std::vector<std::string>& argv, std::string_view key) {
  return std::find(argv.begin(), argv.end(), key) != argv.end();
}

long long NanosOfMs(const json::Value* ms) {
  if (ms == nullptr || !ms->is_number() || !(ms->as_double() >= 0))
    return -1;
  return static_cast<long long>(std::llround(ms->as_double() * 1e6));
}

long long Nanos(std::chrono::steady_clock::duration d) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}

long long CountOf(const json::Value& usage, const char* usage_key,
                  const json::Value& timings, const char* timings_key) {
  if (usage.is_object())
    if (const json::Value* v = usage.find(usage_key);
        v != nullptr && v->is_number())
      return static_cast<long long>(v->as_double());
  if (timings.is_object())
    if (const json::Value* v = timings.find(timings_key);
        v != nullptr && v->is_number())
      return static_cast<long long>(v->as_double());
  return 0;
}

json::Value Details(const std::string& id, const ModelFacts* facts) {
  json::Value details = json::Value::object();
  details["parent_model"] = "";
  details["format"] = "gguf";
  const std::string family = FamilyOf(id);
  details["family"] = family;
  json::Value families = json::Value::array();
  families.push_back(family);
  details["families"] = std::move(families);
  details["parameter_size"] = ParameterSizeOf(id);
  details["quantization_level"] =
      facts != nullptr ? facts->quantization : std::string();
  return details;
}

/// One assistant/tool message conversion state: ids of earlier tool calls
/// that no tool message answered yet.
struct PendingCall {
  std::string id;
  std::string name;
};

bool ConvertMessage(const json::Value& in, std::vector<PendingCall>* pending,
                    int* next_id, json::Value* out, std::string* error) {
  if (!in.is_object()) {
    *error = "each message must be an object";
    return false;
  }
  const std::string role = in.member_str("role");
  if (role.empty()) {
    *error = "each message needs a role";
    return false;
  }
  json::Value message = json::Value::object();
  message["role"] = role;
  const json::Value* content = in.find("content");
  const json::Value* images = in.find("images");
  const bool has_images =
      images != nullptr && images->is_array() && !images->empty();
  if (content != nullptr && content->is_array()) {
    // Already OpenAI content parts: passed on.
    message["content"] = *content;
  } else if (content != nullptr && !content->is_null() &&
             !content->is_string()) {
    *error = "message content must be a string";
    return false;
  } else {
    const std::string text =
        content != nullptr && content->is_string() ? content->str() : "";
    if (has_images) {
      json::Value parts = json::Value::array();
      if (!text.empty()) {
        json::Value part = json::Value::object();
        part["type"] = "text";
        part["text"] = text;
        parts.push_back(std::move(part));
      }
      for (const json::Value& image : images->items()) {
        if (!image.is_string() || image.str().empty()) {
          *error = "message images must be base64 strings";
          return false;
        }
        json::Value url = json::Value::object();
        url["url"] = ImageDataUrl(image.str());
        json::Value part = json::Value::object();
        part["type"] = "image_url";
        part["image_url"] = std::move(url);
        parts.push_back(std::move(part));
      }
      message["content"] = std::move(parts);
    } else {
      message["content"] = text;
    }
  }
  if (role == "assistant") {
    const std::string thinking = in.member_str("thinking");
    if (!thinking.empty())
      message["reasoning_content"] = thinking;
    if (const json::Value* calls = in.find("tool_calls");
        calls != nullptr && calls->is_array() && !calls->empty()) {
      json::Value converted = json::Value::array();
      for (const json::Value& call : calls->items()) {
        const json::Value* function =
            call.is_object() ? call.find("function") : nullptr;
        if (function == nullptr || !function->is_object() ||
            function->member_str("name").empty()) {
          *error = "assistant tool_calls need function.name";
          return false;
        }
        std::string arguments = "{}";
        if (const json::Value* args = function->find("arguments");
            args != nullptr && !args->is_null())
          arguments = args->is_string() ? args->str() : args->dump();
        std::string id = call.member_str("id");
        if (id.empty())
          id = "call_" + std::to_string((*next_id)++);
        json::Value fn = json::Value::object();
        fn["name"] = function->member_str("name");
        fn["arguments"] = arguments;
        json::Value item = json::Value::object();
        item["id"] = id;
        item["type"] = "function";
        item["function"] = std::move(fn);
        converted.push_back(std::move(item));
        pending->push_back({id, function->member_str("name")});
      }
      message["tool_calls"] = std::move(converted);
    }
  } else if (role == "tool") {
    std::string id = in.member_str("tool_call_id");
    std::string name = in.member_str("tool_name");
    if (name.empty())
      name = in.member_str("name");
    auto match = pending->end();
    if (!id.empty()) {
      match = std::find_if(pending->begin(), pending->end(),
                           [&](const PendingCall& c) { return c.id == id; });
    } else {
      if (!name.empty())
        match = std::find_if(
            pending->begin(), pending->end(),
            [&](const PendingCall& c) { return c.name == name; });
      if (match == pending->end() && !pending->empty())
        match = pending->begin();
      if (match != pending->end())
        id = match->id;
      else
        id = "call_" + std::to_string((*next_id)++);
    }
    if (match != pending->end()) {
      if (name.empty())
        name = match->name;
      pending->erase(match);
    }
    message["tool_call_id"] = id;
    if (!name.empty())
      message["name"] = name;
  }
  *out = std::move(message);
  return true;
}

/// The shared part of /api/chat and /api/generate: think, format, options,
/// stream.
bool ApplyCommon(const json::Value& in, ChatRequest* out, std::string* error) {
  json::Value& body = out->body;
  if (const json::Value* stream = in.find("stream");
      stream != nullptr && !stream->is_null()) {
    if (!stream->is_bool()) {
      *error = "stream must be a boolean";
      return false;
    }
    out->stream = stream->as_bool();
  }
  if (const json::Value* think = in.find("think");
      think != nullptr && !think->is_null()) {
    if (think->is_bool()) {
      json::Value kwargs = json::Value::object();
      kwargs["enable_thinking"] = think->as_bool();
      body["chat_template_kwargs"] = std::move(kwargs);
    } else if (think->is_string()) {
      const std::string level = Lower(think->str());
      if (level == "low" || level == "medium" || level == "high") {
        body["reasoning_effort"] = level;
      } else if (level == "none" || level == "off" || level == "false") {
        json::Value kwargs = json::Value::object();
        kwargs["enable_thinking"] = false;
        body["chat_template_kwargs"] = std::move(kwargs);
      } else if (level == "true" || level == "on") {
        json::Value kwargs = json::Value::object();
        kwargs["enable_thinking"] = true;
        body["chat_template_kwargs"] = std::move(kwargs);
      } else {
        *error = "think must be true, false, low, medium or high";
        return false;
      }
    } else {
      *error = "think must be a boolean or low, medium, high";
      return false;
    }
  }
  if (const json::Value* format = in.find("format");
      format != nullptr && !format->is_null()) {
    if (format->is_string()) {
      if (format->str() == "json") {
        json::Value rf = json::Value::object();
        rf["type"] = "json_object";
        body["response_format"] = std::move(rf);
      } else if (!format->str().empty()) {
        *error = "format must be \"json\" or a JSON schema object";
        return false;
      }
    } else if (format->is_object()) {
      json::Value schema = json::Value::object();
      schema["name"] = "ollama_format";
      schema["schema"] = *format;
      json::Value rf = json::Value::object();
      rf["type"] = "json_schema";
      rf["json_schema"] = std::move(schema);
      body["response_format"] = std::move(rf);
    } else {
      *error = "format must be \"json\" or a JSON schema object";
      return false;
    }
  }
  if (const json::Value* options = in.find("options");
      options != nullptr && options->is_object()) {
    for (const char* key :
         {"temperature", "top_p", "top_k", "min_p", "seed", "repeat_penalty",
          "presence_penalty", "frequency_penalty"}) {
      if (const json::Value* v = options->find(key);
          v != nullptr && v->is_number())
        body[key] = *v;
    }
    if (const json::Value* n = options->find("num_predict");
        n != nullptr && n->is_number() && n->as_double() >= 1)
      body["max_tokens"] = static_cast<long long>(n->as_double());
    if (const json::Value* stop = options->find("stop"); stop != nullptr) {
      if (stop->is_string() && !stop->str().empty()) {
        json::Value list = json::Value::array();
        list.push_back(stop->str());
        body["stop"] = std::move(list);
      } else if (stop->is_array() && !stop->empty()) {
        body["stop"] = *stop;
      }
    }
  }
  body["stream"] = out->stream;
  if (out->stream) {
    json::Value so = json::Value::object();
    so["include_usage"] = true;
    body["stream_options"] = std::move(so);
  }
  return true;
}

bool ModelOf(const json::Value& in, ChatRequest* out, std::string* error) {
  if (!in.is_object()) {
    *error = "request body must be a JSON object";
    return false;
  }
  std::string model = in.member_str("model");
  if (model.empty())
    model = in.member_str("name");
  if (model.empty()) {
    *error = "model is required";
    return false;
  }
  out->model = ModelName(model);
  out->body = json::Value::object();
  out->body["model"] = out->model;
  return true;
}

json::Value ToolCallsOllama(const json::Value& openai_calls) {
  json::Value out = json::Value::array();
  std::size_t index = 0;
  for (const json::Value& call : openai_calls.items()) {
    const json::Value* function =
        call.is_object() ? call.find("function") : nullptr;
    if (function == nullptr || !function->is_object())
      continue;
    json::Value fn = json::Value::object();
    fn["index"] = static_cast<long long>(index++);
    fn["name"] = function->member_str("name");
    fn["arguments"] = ArgumentsValue(function->member_str("arguments"));
    json::Value item = json::Value::object();
    if (!call.member_str("id").empty())
      item["id"] = call.member_str("id");
    item["function"] = std::move(fn);
    out.push_back(std::move(item));
  }
  return out;
}

}  // namespace

bool ThinkingHint(std::string_view names) {
  const std::string text = Lower(names);
  if (text.find("captioner") != std::string::npos)
    return false;
  for (const char* key :
       {"qwen3", "qwen4", "qwq", "deepseek", "gemma4", "gemma-4", "inkling",
        "think", "reason", "gpt-oss", "magistral"})
    if (text.find(key) != std::string::npos)
      return true;
  return false;
}

ModelFacts FactsOf(const PresetModel& preset) {
  ModelFacts facts;
  facts.modality = ReportedModality(preset);
  const std::vector<std::string>& argv = preset.argv;
  facts.vision = facts.modality == "llm" &&
                 (HasArg(argv, "--mmproj") || HasArg(argv, "--vision-projector"));
  std::string names = preset.id;
  for (const char* key : {"--model", "--served-model-name"})
    names += " " + ArgValue(argv, key);
  facts.thinking =
      (facts.modality == "llm" || facts.modality == "omni") &&
      (HasArg(argv, "--think") || HasArg(argv, "--reasoning-effort") ||
       HasArg(argv, "--reasoning-budget") || ThinkingHint(names));
  if (ArgValue(argv, "--think") == "off")
    facts.thinking = false;
  const std::string context = ArgValue(argv, "--context");
  if (!context.empty()) {
    try {
      facts.context = std::stoll(context);
    } catch (const std::exception&) {
    }
  }
  facts.quantization = QuantizationOf(ArgValue(argv, "--model"));
  return facts;
}

json::Value CapabilitiesOf(const ModelFacts& facts) {
  json::Value caps = json::Value::array();
  caps.push_back("completion");
  if (facts.modality == "llm")
    caps.push_back("tools");
  if (facts.vision)
    caps.push_back("vision");
  if (facts.thinking)
    caps.push_back("thinking");
  return caps;
}

std::string ModelName(std::string_view name) {
  constexpr std::string_view kLatest = ":latest";
  if (name.size() > kLatest.size() && name.ends_with(kLatest))
    name.remove_suffix(kLatest.size());
  return std::string(name);
}

std::string ImageDataUrl(std::string_view image) {
  if (image.starts_with("data:"))
    return std::string(image);
  std::string_view kind = "image/png";
  if (image.starts_with("/9j/"))
    kind = "image/jpeg";
  else if (image.starts_with("iVBOR"))
    kind = "image/png";
  else if (image.starts_with("UklGR"))
    kind = "image/webp";
  else if (image.starts_with("R0lGOD"))
    kind = "image/gif";
  else if (image.starts_with("Qk"))
    kind = "image/bmp";
  std::string url = "data:";
  url += kind;
  url += ";base64,";
  url += image;
  return url;
}

std::string Timestamp(std::chrono::system_clock::time_point at) {
  const auto since = at.time_since_epoch();
  const auto seconds = std::chrono::floor<std::chrono::seconds>(since);
  const long long nanos =
      std::chrono::duration_cast<std::chrono::nanoseconds>(since - seconds)
          .count();
  const std::time_t t = static_cast<std::time_t>(seconds.count());
  std::tm tm{};
#ifdef _WIN32
  gmtime_s(&tm, &t);
#else
  gmtime_r(&t, &tm);
#endif
  char text[48];
  std::snprintf(text, sizeof(text), "%04d-%02d-%02dT%02d:%02d:%02d.%09lldZ",
                tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour,
                tm.tm_min, tm.tm_sec, nanos);
  return text;
}

json::Value ArgumentsValue(const std::string& text) {
  if (text.empty())
    return json::Value::object();
  try {
    json::Value parsed = json::parse(text);
    if (parsed.is_object())
      return parsed;
  } catch (const std::exception&) {
  }
  return json::Value(text);
}

bool TranslateChat(const json::Value& in, ChatRequest* out,
                   std::string* error) {
  if (!ModelOf(in, out, error))
    return false;
  json::Value messages = json::Value::array();
  if (const json::Value* list = in.find("messages");
      list != nullptr && !list->is_null()) {
    if (!list->is_array()) {
      *error = "messages must be an array";
      return false;
    }
    std::vector<PendingCall> pending;
    int next_id = 0;
    for (const json::Value& item : list->items()) {
      json::Value message;
      if (!ConvertMessage(item, &pending, &next_id, &message, error))
        return false;
      messages.push_back(std::move(message));
    }
  }
  out->body["messages"] = std::move(messages);
  if (const json::Value* tools = in.find("tools");
      tools != nullptr && !tools->is_null()) {
    if (!tools->is_array()) {
      *error = "tools must be an array";
      return false;
    }
    if (!tools->empty())
      out->body["tools"] = *tools;
  }
  return ApplyCommon(in, out, error);
}

bool TranslateGenerate(const json::Value& in, ChatRequest* out,
                       std::string* error) {
  if (!ModelOf(in, out, error))
    return false;
  json::Value messages = json::Value::array();
  std::vector<PendingCall> pending;
  int next_id = 0;
  const std::string system = in.member_str("system");
  if (!system.empty()) {
    json::Value message = json::Value::object();
    message["role"] = "system";
    message["content"] = system;
    messages.push_back(std::move(message));
  }
  const json::Value* prompt = in.find("prompt");
  if (prompt != nullptr && !prompt->is_null() && !prompt->is_string()) {
    *error = "prompt must be a string";
    return false;
  }
  if (prompt != nullptr && prompt->is_string() && !prompt->str().empty()) {
    json::Value user = json::Value::object();
    user["role"] = "user";
    user["content"] = prompt->str();
    if (const json::Value* images = in.find("images"))
      user["images"] = *images;
    json::Value message;
    if (!ConvertMessage(user, &pending, &next_id, &message, error))
      return false;
    messages.push_back(std::move(message));
  }
  out->body["messages"] = std::move(messages);
  return ApplyCommon(in, out, error);
}

void AddDoneFields(const json::Value& usage, const json::Value& timings,
                   const std::string& finish_reason,
                   std::chrono::steady_clock::duration total,
                   std::optional<std::chrono::steady_clock::duration> to_first,
                   json::Value* out) {
  json::Value& o = *out;
  o["done_reason"] = finish_reason == "length" ? "length" : "stop";
  o["done"] = true;
  const long long total_ns = Nanos(total);
  o["total_duration"] = total_ns;
  o["load_duration"] = 0LL;
  o["prompt_eval_count"] =
      CountOf(usage, "prompt_tokens", timings, "prompt_n");
  long long prompt_ns =
      timings.is_object() ? NanosOfMs(timings.find("prompt_ms")) : -1;
  if (prompt_ns < 0)
    prompt_ns = to_first.has_value() ? Nanos(*to_first) : 0;
  o["prompt_eval_duration"] = prompt_ns;
  o["eval_count"] =
      CountOf(usage, "completion_tokens", timings, "predicted_n");
  long long eval_ns =
      timings.is_object() ? NanosOfMs(timings.find("predicted_ms")) : -1;
  if (eval_ns < 0)
    eval_ns = std::max(0LL, total_ns - prompt_ns);
  o["eval_duration"] = eval_ns;
}

StreamTranslator::StreamTranslator(std::string model, bool generate,
                                   Clock::time_point started)
    : model_(std::move(model)), generate_(generate), started_(started) {}

std::string StreamTranslator::Line(json::Value message_or_text,
                                   bool thinking) const {
  json::Value o = json::Value::object();
  o["model"] = model_;
  o["created_at"] = Timestamp(std::chrono::system_clock::now());
  if (generate_) {
    o["response"] = thinking ? json::Value("") : message_or_text;
    if (thinking)
      o["thinking"] = std::move(message_or_text);
  } else if (message_or_text.is_object()) {
    o["message"] = std::move(message_or_text);
  } else {
    json::Value message = json::Value::object();
    message["role"] = "assistant";
    message["content"] = thinking ? json::Value("") : message_or_text;
    if (thinking)
      message["thinking"] = std::move(message_or_text);
    o["message"] = std::move(message);
  }
  o["done"] = false;
  return o.dump() + "\n";
}

std::string StreamTranslator::Event(std::string_view data) {
  if (finished_)
    return {};
  if (data == "[DONE]") {
    done_seen_ = true;
    return {};
  }
  json::Value event;
  try {
    event = json::parse(data);
  } catch (const std::exception&) {
    return {};
  }
  if (!event.is_object())
    return {};
  if (const json::Value* error = event.find("error");
      error != nullptr && !error->is_null()) {
    finished_ = true;
    json::Value o = json::Value::object();
    o["error"] = error->is_object() ? error->member_str("message")
                 : error->is_string() ? error->str()
                                      : error->dump();
    return o.dump() + "\n";
  }
  if (const json::Value* usage = event.find("usage");
      usage != nullptr && usage->is_object())
    usage_ = *usage;
  if (const json::Value* timings = event.find("timings");
      timings != nullptr && timings->is_object())
    timings_ = *timings;
  const json::Value* choices = event.find("choices");
  if (choices == nullptr || !choices->is_array() || choices->empty())
    return {};
  const json::Value& choice = choices->items().front();
  std::string out;
  if (const json::Value* delta = choice.find("delta");
      delta != nullptr && delta->is_object()) {
    const auto note_first = [this] {
      if (!first_token_.has_value())
        first_token_ = Clock::now();
    };
    if (const json::Value* reasoning = delta->find("reasoning_content");
        reasoning != nullptr && reasoning->is_string() &&
        !reasoning->str().empty()) {
      note_first();
      out += Line(json::Value(reasoning->str()), true);
    }
    if (const json::Value* content = delta->find("content");
        content != nullptr && content->is_string() &&
        !content->str().empty()) {
      note_first();
      out += Line(json::Value(content->str()), false);
    }
    if (const json::Value* calls = delta->find("tool_calls");
        calls != nullptr && calls->is_array()) {
      note_first();
      for (const json::Value& call : calls->items()) {
        if (!call.is_object())
          continue;
        const double raw = call.member_double("index", -1);
        std::size_t index =
            raw >= 0 && raw < 1024 ? static_cast<std::size_t>(raw)
                                   : calls_.size();
        if (index >= calls_.size())
          calls_.resize(index + 1);
        ToolCall& target = calls_[index];
        if (!call.member_str("id").empty())
          target.id = call.member_str("id");
        if (const json::Value* fn = call.find("function");
            fn != nullptr && fn->is_object()) {
          if (!fn->member_str("name").empty())
            target.name = fn->member_str("name");
          target.arguments += fn->member_str("arguments");
        }
      }
    }
  }
  if (const json::Value* reason = choice.find("finish_reason");
      reason != nullptr && reason->is_string())
    finish_reason_ = reason->str();
  return out;
}

std::string StreamTranslator::Feed(std::string_view sse) {
  buffer_.append(sse);
  std::string out;
  std::size_t start = 0;
  while (true) {
    const auto end = buffer_.find('\n', start);
    if (end == std::string::npos)
      break;
    std::string_view line(buffer_.data() + start, end - start);
    start = end + 1;
    if (!line.empty() && line.back() == '\r')
      line.remove_suffix(1);
    if (!line.starts_with("data:"))
      continue;  // comments (": ping"), event names, blank separators
    line.remove_prefix(5);
    if (!line.empty() && line.front() == ' ')
      line.remove_prefix(1);
    out += Event(line);
  }
  buffer_.erase(0, start);
  return out;
}

std::string StreamTranslator::Finish() {
  if (finished_)
    return {};
  std::string out;
  if (!buffer_.empty()) {
    out += Feed("\n");
    if (finished_)
      return out;
  }
  if (!calls_.empty() && !generate_) {
    json::Value calls = json::Value::array();
    for (std::size_t i = 0; i < calls_.size(); ++i) {
      if (calls_[i].name.empty())
        continue;
      json::Value fn = json::Value::object();
      fn["index"] = static_cast<long long>(i);
      fn["name"] = calls_[i].name;
      fn["arguments"] = ArgumentsValue(calls_[i].arguments);
      json::Value item = json::Value::object();
      if (!calls_[i].id.empty())
        item["id"] = calls_[i].id;
      item["function"] = std::move(fn);
      calls.push_back(std::move(item));
    }
    json::Value message = json::Value::object();
    message["role"] = "assistant";
    message["content"] = "";
    message["tool_calls"] = std::move(calls);
    out += Line(std::move(message), false);
  }
  finished_ = true;
  if (!done_seen_ && finish_reason_.empty()) {
    json::Value o = json::Value::object();
    o["error"] = "the model's answer ended before it was complete";
    return out + o.dump() + "\n";
  }
  json::Value o = json::Value::object();
  o["model"] = model_;
  o["created_at"] = Timestamp(std::chrono::system_clock::now());
  if (generate_) {
    o["response"] = "";
  } else {
    json::Value message = json::Value::object();
    message["role"] = "assistant";
    message["content"] = "";
    o["message"] = std::move(message);
  }
  std::optional<Clock::duration> to_first;
  if (first_token_.has_value())
    to_first = *first_token_ - started_;
  AddDoneFields(usage_, timings_, finish_reason_, Clock::now() - started_,
                to_first, &o);
  return out + o.dump() + "\n";
}

json::Value TranslateCompletion(const json::Value& completion,
                                const std::string& model, bool generate,
                                std::chrono::steady_clock::duration total) {
  json::Value o = json::Value::object();
  o["model"] = model;
  o["created_at"] = Timestamp(std::chrono::system_clock::now());
  std::string content;
  std::string thinking;
  std::string finish_reason;
  json::Value calls;
  if (const json::Value* choices = completion.find("choices");
      choices != nullptr && choices->is_array() && !choices->empty()) {
    const json::Value& choice = choices->items().front();
    finish_reason = choice.member_str("finish_reason");
    if (const json::Value* message = choice.find("message");
        message != nullptr && message->is_object()) {
      content = message->member_str("content");
      thinking = message->member_str("reasoning_content");
      if (const json::Value* tool_calls = message->find("tool_calls");
          tool_calls != nullptr && tool_calls->is_array() &&
          !tool_calls->empty())
        calls = ToolCallsOllama(*tool_calls);
    }
  }
  if (generate) {
    o["response"] = content;
    if (!thinking.empty())
      o["thinking"] = thinking;
  } else {
    json::Value message = json::Value::object();
    message["role"] = "assistant";
    message["content"] = content;
    if (!thinking.empty())
      message["thinking"] = thinking;
    if (calls.is_array() && !calls.empty())
      message["tool_calls"] = std::move(calls);
    o["message"] = std::move(message);
  }
  const json::Value* usage = completion.find("usage");
  const json::Value* timings = completion.find("timings");
  AddDoneFields(usage != nullptr ? *usage : json::Value(),
                timings != nullptr ? *timings : json::Value(), finish_reason,
                total, std::nullopt, &o);
  return o;
}

OllamaService::OllamaService(Options options) : options_(std::move(options)) {}

HttpResponse OllamaService::Inner(const HttpRequest& outer, std::string method,
                                  std::string path, std::string body,
                                  bool stream) const {
  HttpRequest inner;
  inner.method = std::move(method);
  inner.path = std::move(path);
  inner.body = std::move(body);
  inner.client_id = outer.client_id;
  inner.is_cancelled = outer.is_cancelled;
  inner.request_id = outer.request_id;
  // The caller's token and job priority; nothing else of the outer
  // headers (as the MCP tools).
  for (const auto& [name, value] : outer.headers) {
    if (EqualsIgnoreCase(name, "Authorization") ||
        EqualsIgnoreCase(name, "X-Gufo-Priority"))
      inner.headers.emplace_back(name, value);
  }
  if (!inner.body.empty())
    inner.headers.emplace_back("Content-Type", "application/json");
  inner.headers.emplace_back("Accept",
                             stream ? "text/event-stream" : "application/json");
  return options_.serve(inner);
}

std::optional<std::vector<OllamaService::Listed>> OllamaService::ListModels(
    const HttpRequest& outer, HttpResponse* failure) const {
  HttpResponse answer = Inner(outer, "GET", "/v1/models", {}, false);
  if (answer.status != 200) {
    *failure = InnerFailure(answer);
    return std::nullopt;
  }
  const std::string body = Collect(answer, kMaxAnswerBytes);
  std::vector<Listed> out;
  try {
    const json::Value parsed = json::parse(body);
    const json::Value* data = parsed.find("data");
    if (data == nullptr || !data->is_array()) {
      *failure = ErrorAnswer(502, "unexpected model list");
      return std::nullopt;
    }
    for (const json::Value& model : data->items()) {
      const std::string modality = model.member_str("modality");
      if (modality != "llm" && modality != "omni")
        continue;
      Listed entry;
      entry.id = model.member_str("id");
      entry.modality = modality;
      if (const json::Value* loaded = model.find("loaded"))
        entry.loaded = loaded->as_bool();
      if (!entry.id.empty())
        out.push_back(std::move(entry));
    }
  } catch (const std::exception&) {
    *failure = ErrorAnswer(502, "unexpected model list");
    return std::nullopt;
  }
  return out;
}

HttpResponse OllamaService::Tags(const HttpRequest& req, bool ps) const {
  HttpResponse failure;
  const auto listed = ListModels(req, &failure);
  if (!listed.has_value())
    return failure;
  const std::string now = Timestamp(std::chrono::system_clock::now());
  std::vector<const Listed*> order;
  for (const Listed& model : *listed)
    if (!ps || model.loaded)
      order.push_back(&model);
  if (ps && options_.idle_seconds) {
    // Most recently used first; unknown last, list order otherwise.
    std::vector<std::pair<std::optional<double>, const Listed*>> keyed;
    for (const Listed* model : order)
      keyed.emplace_back(options_.idle_seconds(model->id), model);
    std::stable_sort(keyed.begin(), keyed.end(),
                     [](const auto& a, const auto& b) {
                       if (a.first.has_value() != b.first.has_value())
                         return a.first.has_value();
                       return a.first.has_value() && *a.first < *b.first;
                     });
    for (std::size_t i = 0; i < keyed.size(); ++i)
      order[i] = keyed[i].second;
  }
  json::Value models = json::Value::array();
  for (const Listed* listed_model : order) {
    const Listed& model = *listed_model;
    std::optional<ModelFacts> facts;
    if (options_.facts)
      facts = options_.facts(model.id);
    json::Value entry = json::Value::object();
    entry["name"] = model.id;
    entry["model"] = model.id;
    if (!ps)
      entry["modified_at"] = now;
    entry["size"] = 0LL;
    entry["digest"] = Digest(model.id);
    entry["details"] = Details(model.id, facts ? &*facts : nullptr);
    if (ps) {
      entry["expires_at"] = now;
      entry["size_vram"] = 0LL;
      if (facts && facts->context > 0)
        entry["context_length"] = facts->context;
    }
    models.push_back(std::move(entry));
  }
  json::Value body = json::Value::object();
  body["models"] = std::move(models);
  return JsonAnswer(200, body);
}

HttpResponse OllamaService::Show(const HttpRequest& req) const {
  json::Value in;
  try {
    in = json::parse(req.body);
  } catch (const std::exception&) {
    return ErrorAnswer(400, "invalid JSON body");
  }
  std::string name = in.is_object() ? in.member_str("model") : "";
  if (name.empty() && in.is_object())
    name = in.member_str("name");
  if (name.empty())
    return ErrorAnswer(400, "model is required");
  HttpResponse failure;
  const auto listed = ListModels(req, &failure);
  if (!listed.has_value())
    return failure;
  const Listed* found = nullptr;
  for (const std::string& candidate : {name, ModelName(name)}) {
    for (const Listed& model : *listed)
      if (model.id == candidate)
        found = &model;
    if (found != nullptr)
      break;
  }
  if (found == nullptr)
    return ErrorAnswer(404, "model '" + name + "' not found");
  std::optional<ModelFacts> facts;
  if (options_.facts)
    facts = options_.facts(found->id);
  if (!facts.has_value()) {
    facts = ModelFacts{};
    facts->modality = found->modality;
    facts->thinking = ThinkingHint(found->id);
    // Start arguments not visible: assume an image projector for chat
    // models (as the Ollama bridge did), so clients offer image input.
    facts->vision = facts->modality == "llm" || facts->modality == "omni";
  }
  if (facts->modality.empty())
    facts->modality = found->modality;
  const std::string family = FamilyOf(found->id);
  json::Value body = json::Value::object();
  body["modelfile"] = "# gufo router model\nFROM " + found->id + "\n";
  body["parameters"] = "";
  body["template"] = "";
  body["details"] = Details(found->id, &*facts);
  json::Value info = json::Value::object();
  info["general.architecture"] = family;
  info["general.basename"] = found->id;
  if (facts->context > 0)
    info[family + ".context_length"] = facts->context;
  body["model_info"] = std::move(info);
  body["capabilities"] = CapabilitiesOf(*facts);
  body["modified_at"] = Timestamp(std::chrono::system_clock::now());
  return JsonAnswer(200, body);
}

HttpResponse OllamaService::Chat(const HttpRequest& req, bool generate) const {
  const auto started = std::chrono::steady_clock::now();
  json::Value in;
  try {
    in = json::parse(req.body);
  } catch (const std::exception&) {
    return ErrorAnswer(400, "invalid JSON body");
  }
  ChatRequest translated;
  std::string error;
  if (!(generate ? TranslateGenerate(in, &translated, &error)
                 : TranslateChat(in, &translated, &error)))
    return ErrorAnswer(400, error);
  const json::Value* messages = translated.body.find("messages");
  if (messages == nullptr || messages->empty()) {
    // Ollama loads the model for an empty request and answers at once;
    // the router loads on the first real request, so only the answer.
    json::Value o = json::Value::object();
    o["model"] = translated.model;
    o["created_at"] = Timestamp(std::chrono::system_clock::now());
    if (generate) {
      o["response"] = "";
    } else {
      json::Value message = json::Value::object();
      message["role"] = "assistant";
      message["content"] = "";
      o["message"] = std::move(message);
    }
    o["done_reason"] = "load";
    o["done"] = true;
    HttpResponse answer = JsonAnswer(200, o);
    if (translated.stream) {
      answer.body += "\n";
      answer.headers.clear();
      answer.headers.emplace_back("Content-Type", "application/x-ndjson");
    }
    return answer;
  }
  HttpResponse inner =
      Inner(req, "POST", "/v1/chat/completions", translated.body.dump(),
            translated.stream);
  if (inner.status >= 400)
    return InnerFailure(inner);
  if (!translated.stream) {
    bool truncated = false;
    const std::string body = Collect(inner, kMaxAnswerBytes, &truncated);
    if (truncated)
      return ErrorAnswer(502, "answer too large");
    json::Value completion;
    try {
      completion = json::parse(body);
    } catch (const std::exception&) {
      return ErrorAnswer(502, "unexpected answer from the model");
    }
    return JsonAnswer(200, TranslateCompletion(completion, translated.model,
                                               generate,
                                               std::chrono::steady_clock::now() -
                                                   started));
  }
  auto translator = std::make_shared<StreamTranslator>(translated.model,
                                                       generate, started);
  HttpResponse out;
  out.status = 200;
  out.reason = "OK";
  out.headers.emplace_back("Content-Type", "application/x-ndjson");
  out.headers.emplace_back("Cache-Control", "no-cache");
  out.headers.emplace_back("X-Accel-Buffering", "no");
  out.defer_stream_headers = inner.defer_stream_headers;
  out.stream_log = inner.stream_log;
  out.log_details = inner.log_details;
  if (inner.streaming_body) {
    out.streaming_body = [body = std::move(inner.streaming_body),
                          translator](const HttpResponse::BodyWriter& write) {
      bool connected = true;
      body([&](std::string_view chunk) {
        const std::string lines = translator->Feed(chunk);
        if (!lines.empty())
          connected = write(lines);
        return connected;
      });
      if (!connected)
        return;
      const std::string tail = translator->Finish();
      if (!tail.empty())
        (void)write(tail);
    };
  } else {
    // An unstreamed answer although a stream was asked (an older remote):
    // translated whole.
    out.body = translator->Feed(inner.body);
    out.body += translator->Finish();
  }
  return out;
}

std::optional<HttpResponse> OllamaService::Handle(const HttpRequest& req) const {
  const std::string& p = req.path;
  if (!p.starts_with("/api/"))
    return std::nullopt;
  const bool get = req.method == "GET" || req.method == "HEAD";
  const bool post = req.method == "POST";
  const auto wrong_method = [] {
    return ErrorAnswer(405, "method not allowed");
  };
  if (p == "/api/version") {
    if (!get)
      return wrong_method();
    json::Value body = json::Value::object();
    body["version"] = kCompatVersion;
    return JsonAnswer(200, body);
  }
  if (p == "/api/tags" || p == "/api/ps") {
    if (!get)
      return wrong_method();
    return Tags(req, p == "/api/ps");
  }
  if (p == "/api/show") {
    if (!post)
      return wrong_method();
    return Show(req);
  }
  if (p == "/api/chat" || p == "/api/generate") {
    if (!post)
      return wrong_method();
    return Chat(req, p == "/api/generate");
  }
  // /api/prompt, /api/queue, ... belong to the ComfyUI adapter.
  return std::nullopt;
}

bool IsOllamaPath(std::string_view path) {
  return path == "/api/version" || path == "/api/tags" ||
         path == "/api/ps" || path == "/api/show" || path == "/api/chat" ||
         path == "/api/generate";
}

}  // namespace gufo::router::ollama
