#include "src/cli/serve/router/mcp.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/router/comfy_graph.hpp"
#include "src/cli/serve/router/strings.hpp"
#include "src/core/platform/os_info.hpp"

#ifndef GUFO_RELEASE_VERSION
#define GUFO_RELEASE_VERSION "development"
#endif
#ifndef GUFO_REVISION
#define GUFO_REVISION "unknown"
#endif

namespace gufo::router::mcp {

using server::HttpRequest;
using server::HttpResponse;
using server::Logger;

namespace {

constexpr const char* kPath = "/mcp";

HttpResponse JsonResponse(
    int status, std::string_view reason, const json::Value& body,
    std::vector<std::pair<std::string, std::string>> headers = {}) {
  headers.emplace_back("Content-Type", "application/json");
  headers.emplace_back("Cache-Control", "no-store");
  return HttpResponse{.status = status,
                      .reason = std::string(reason),
                      .body = body.dump(),
                      .headers = std::move(headers)};
}

/// The router's error shape for the HTTP-level refusals of the endpoint
/// itself (wrong method, wrong content type, endpoint off).
HttpResponse HttpError(
    int status, std::string_view reason, std::string_view message,
    std::string_view code,
    std::vector<std::pair<std::string, std::string>> headers = {}) {
  json::Value detail = json::Value::object();
  detail["message"] = std::string(message);
  detail["type"] = "invalid_request_error";
  detail["code"] = std::string(code);
  json::Value body = json::Value::object();
  body["error"] = std::move(detail);
  return JsonResponse(status, reason, body, std::move(headers));
}

json::Value RpcError(int code, std::string_view message,
                     std::optional<json::Value> data = std::nullopt) {
  json::Value error = json::Value::object();
  error["code"] = code;
  error["message"] = std::string(message);
  if (data.has_value())
    error["data"] = std::move(*data);
  return error;
}

json::Value Envelope(const json::Value& id) {
  json::Value body = json::Value::object();
  body["jsonrpc"] = "2.0";
  body["id"] = id;
  return body;
}

/// HTTP `status` with a JSON-RPC error object (the frame's own errors are
/// 400, an unknown method of a modern request 404, everything else 200).
HttpResponse ErrorResponse(int status, const json::Value& id,
                           json::Value error) {
  json::Value body = Envelope(id);
  body["error"] = std::move(error);
  return JsonResponse(status,
                      status == 400   ? "Bad Request"
                      : status == 404 ? "Not Found"
                                      : "OK",
                      body);
}

HttpResponse ResultResponse(const json::Value& id, json::Value result) {
  json::Value body = Envelope(id);
  body["result"] = std::move(result);
  return JsonResponse(200, "OK", body);
}

json::Value SupportedVersions() {
  json::Value list = json::Value::array();
  for (const std::string_view version : kProtocolVersions)
    list.push_back(std::string(version));
  return list;
}

std::string VersionList() {
  std::string out;
  for (const std::string_view version : kProtocolVersions) {
    if (!out.empty())
      out += ", ";
    out += version;
  }
  return out;
}

/// 2026-07-28, Versioning -> Protocol Version Negotiation: "If the server
/// does not implement the requested version ... it MUST respond with an
/// UnsupportedProtocolVersionError listing the versions it does support"
/// (`{"code": -32022, "message": "Unsupported protocol version", "data":
/// {"supported": [...], "requested": "..."}}`); on Streamable HTTP with
/// `400 Bad Request`. A dual-era client reads this body before falling
/// back to `initialize` (Streamable HTTP -> Backward Compatibility).
HttpResponse UnsupportedVersion(const json::Value& id,
                                std::string_view requested) {
  json::Value data = json::Value::object();
  data["supported"] = SupportedVersions();
  data["requested"] = std::string(requested);
  return ErrorResponse(
      400, id,
      RpcError(kUnsupportedProtocolVersion,
               "Unsupported protocol version '" + std::string(requested) +
                   "' (supported: " + VersionList() + ")",
               std::move(data)));
}

/// 2026-07-28, Streamable HTTP -> Server Validation: a mirrored header
/// (`MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name`) that does not match
/// the body is `400 Bad Request` with `-32020 HeaderMismatch`.
HttpResponse HeaderMismatch(const json::Value& id, std::string_view header,
                            std::string_view value, std::string_view body) {
  return ErrorResponse(
      400, id,
      RpcError(kHeaderMismatch, "Header mismatch: " + std::string(header) +
                                    " header value '" + std::string(value) +
                                    "' does not match body value '" +
                                    std::string(body) + "'"));
}

/// The value of a mirrored header, decoded when it carries the Base64
/// sentinel `=?base64?...?=` (Streamable HTTP -> Value Encoding).
std::string HeaderValue(std::string_view raw) {
  const std::string value(Trim(raw));
  constexpr std::string_view kPrefix = "=?base64?";
  constexpr std::string_view kSuffix = "?=";
  if (value.size() > kPrefix.size() + kSuffix.size() &&
      value.starts_with(kPrefix) && value.ends_with(kSuffix)) {
    if (auto decoded = comfy::Base64Decode(std::string_view(value).substr(
            kPrefix.size(), value.size() - kPrefix.size() - kSuffix.size())))
      return *decoded;
  }
  return value;
}

/// A tool result that is an error the model can read (spec: execution
/// errors are results with isError, not protocol errors).
json::Value ToolError(std::string_view text) {
  json::Value item = json::Value::object();
  item["type"] = "text";
  item["text"] = std::string(text);
  json::Value content = json::Value::array();
  content.push_back(std::move(item));
  json::Value result = json::Value::object();
  result["content"] = std::move(content);
  result["isError"] = true;
  return result;
}

/// The preset's model ids whose reported modality is one of `modalities`
/// ("external" sections without `args = serve <modality>` are not
/// recognised and stay out: the lists are a hint, not a restriction).
std::vector<std::string> ModelIds(
    const std::vector<PresetModel>& models,
    std::initializer_list<std::string_view> modalities) {
  std::vector<std::string> ids;
  for (const PresetModel& model : models) {
    const std::string modality = ReportedModality(model);
    if (std::find(modalities.begin(), modalities.end(), modality) !=
            modalities.end() &&
        std::find(ids.begin(), ids.end(), model.id) == ids.end())
      ids.push_back(model.id);
  }
  return ids;
}

/// 3D models that objekt_3d drives on the object generation worker
/// (gufo-3d.exe `serve object-generation`, request fields under `gufo`):
/// Hunyuan3D-2mv, also as a [remote/...] twin.
bool IsShapeOnObjectGeneration(std::string_view id) {
  return id == "hunyuan3d-2mv" || id.starts_with("hunyuan3d-2mv-") ||
         id.ends_with("/hunyuan3d-2mv");
}

/// `preferred` when the preset has it, else the preset's first model of
/// the modality, else `preferred` as the documented default.
std::string PickDefault(const std::vector<std::string>& ids,
                        std::string_view preferred) {
  if (std::find(ids.begin(), ids.end(), preferred) != ids.end())
    return std::string(preferred);
  if (!ids.empty())
    return ids.front();
  return std::string(preferred);
}

/// Sets `properties.model.default` and names the preset's models in its
/// description. No `enum`: a model the preset lists under another
/// modality spelling (an `[external/...]` section without `args = serve
/// <modality>`) must stay callable; the gate answers 403 model_forbidden
/// for a model the user may not use.
void SetModelHint(json::Value* schema, const std::vector<std::string>& ids,
                  std::string_view preferred) {
  json::Value& model = (*schema)["properties"]["model"];
  model["default"] = PickDefault(ids, preferred);
  std::string description = model.member_str("description");
  if (!ids.empty()) {
    if (!description.empty())
      description += description.back() == '.' ? " " : ". ";
    description += "Modelle in diesem Preset (models in this preset): ";
    for (std::size_t i = 0; i < ids.size(); ++i)
      description += (i == 0 ? "" : ", ") + ids[i];
    description += ".";
    model["description"] = description;
  }
}

/// The uniform answer of every job tool.
json::Value JobOutputSchema() {
  return json::parse(R"json({
    "type": "object",
    "required": ["auftrag_id", "status", "url", "modell"],
    "properties": {
      "auftrag_id": {"type": "string", "description": "Auftrags-ID (job id)"},
      "status": {"type": "string",
                 "enum": ["queued", "in_progress", "completed", "failed", "cancelled"]},
      "position": {"type": "integer", "description": "Platz in der Warteschlange (queue position)"},
      "url": {"type": "string", "description": "/v1/jobs/<id>"},
      "modell": {"type": "string", "description": "Das verwendete Modell (model id)"},
      "geschaetzt": {"type": "boolean", "description": "Fortschritt wird nur geschätzt (progress is an estimate)"}
    }
  })json");
}

const char* kTitelSchema =
    R"json({"type": "string", "maxLength": 200,
            "description": "Titel in der Ablage (job title)"})json";

json::Value Titel() {
  return json::parse(kTitelSchema);
}

const char* kVorrangSchema =
    R"json({"type": "integer", "minimum": 0, "maximum": 9, "default": 0,
            "description": "Vorrang 0-9, 9 zuerst (priority, 9 runs first)"})json";

json::Value Vorrang() {
  return json::parse(kVorrangSchema);
}

std::vector<Tool> BuildTools(const Options& options) {
  std::vector<Tool> tools;
  const auto add = [&tools](Tool tool) { tools.push_back(std::move(tool)); };
  const std::vector<std::string> llm = ModelIds(options.models, {"llm"});
  const std::vector<std::string> image = ModelIds(options.models, {"image"});
  const std::vector<std::string> video = ModelIds(options.models, {"video"});
  const std::vector<std::string> tts = ModelIds(options.models, {"tts"});
  const std::vector<std::string> asr = ModelIds(options.models, {"asr"});
  const std::vector<std::string> music =
      ModelIds(options.models, {"music", "moss-music"});
  const std::vector<std::string> objekt = ModelIds(options.models, {"objekt"});
  // Object generation worker (gufo-3d.exe): rigging and texturing models.
  const std::vector<std::string> objekt_werk =
      ModelIds(options.models, {"object-generation"});
  const std::vector<std::string> upscale =
      ModelIds(options.models, {"upscale"});

  // modelle ----------------------------------------------------------------
  {
    Tool t;
    t.name = "modelle";
    t.title = "Modelle";
    t.description =
        "Listet die Modelle des Routers (Kennung, Art, geladen, lokal oder "
        "Partner). Lists the router's models with modality, load state and "
        "placement.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "properties": {
        "modalitaet": {"type": "string",
                       "enum": ["text", "bild", "video", "stimme", "musik", "3d", "hochskalieren"],
                       "description": "Nur diese Art (only this modality)"}
      }
    })json");
    t.output_schema = json::parse(R"json({
      "type": "object",
      "required": ["modelle"],
      "properties": {
        "modelle": {"type": "array", "items": {"type": "object",
          "properties": {
            "id": {"type": "string"},
            "modalitaet": {"type": "string"},
            "geladen": {"type": "boolean"},
            "ort": {"type": "string", "enum": ["lokal", "partner"]}
          }}}
      }
    })json");
    add(std::move(t));
  }
  // chat --------------------------------------------------------------------
  {
    Tool t;
    t.name = "chat";
    t.title = "Chat";
    t.area = "text";
    t.description =
        "Eine Frage an ein Sprachmodell des Routers, Antwort sofort (ohne "
        "Stream); mit bilder auch Bildverstehen. Asks a chat model and "
        "returns the answer synchronously; images for vision models.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["nachricht"],
      "properties": {
        "nachricht": {"type": "string", "description": "Die Nutzer-Nachricht (the user message)"},
        "system": {"type": "string", "description": "System-Anweisung (system prompt)"},
        "verlauf": {"type": "array",
                    "description": "Frühere Runden (earlier turns), älteste zuerst",
                    "items": {"type": "object", "required": ["rolle", "text"],
                              "properties": {"rolle": {"type": "string", "enum": ["user", "assistant"]},
                                             "text": {"type": "string"}}}},
        "bilder": {"type": "array", "items": {"type": "string"},
                   "description": "Ablage-Pfade /v1/jobs/<id>/files/<name> oder data:-URLs; nur für Bildversteher wie qwen3.8-27b (file paths or data URLs for vision models)"},
        "model": {"type": "string", "description": "Modell-Kennung (model id)"},
        "denken": {"type": "boolean", "default": false, "description": "Nachdenken einschalten (enable thinking)"},
        "max_tokens": {"type": "integer", "minimum": 1},
        "temperature": {"type": "number", "minimum": 0},
        "json": {"type": "boolean", "default": false,
                 "description": "Antwort als JSON-Objekt erzwingen (force a JSON object answer)"}
      }
    })json");
    SetModelHint(&t.input_schema, llm, "qwen3.8-27b");
    t.output_schema = json::parse(R"json({
      "type": "object",
      "required": ["text", "model"],
      "properties": {
        "text": {"type": "string"},
        "gedanken": {"type": "string", "description": "Gedankengang, wenn denken an (thinking)"},
        "model": {"type": "string"},
        "usage": {"type": "object", "properties": {
          "prompt_tokens": {"type": "integer"}, "completion_tokens": {"type": "integer"}}},
        "finish_reason": {"type": "string"}
      }
    })json");
    add(std::move(t));
  }
  // bild_erzeugen -----------------------------------------------------------
  {
    Tool t;
    t.name = "bild_erzeugen";
    t.title = "Bild erzeugen";
    t.area = "bild";
    t.needs_jobs = true;
    t.description =
        "Erzeugt ein Bild aus Text als Auftrag; Ergebnis über auftrag_status "
        "und ablage_lesen. Generates an image from a prompt as a background "
        "job and returns the job id.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["prompt"],
      "properties": {
        "prompt": {"type": "string", "description": "Bildbeschreibung (prompt)"},
        "negativ": {"type": "string", "description": "Was nicht im Bild sein soll (negative prompt)"},
        "model": {"type": "string", "description": "Bildmodell (image model id)"},
        "breite": {"type": "integer", "minimum": 64, "maximum": 4096, "description": "Vielfaches von 32, Breite x Höhe höchstens 4 Megapixel (multiple of 32, at most 4 MP)"},
        "hoehe": {"type": "integer", "minimum": 64, "maximum": 4096},
        "schritte": {"type": "integer", "minimum": 1, "maximum": 100, "description": "Rechenschritte (steps)"},
        "seed": {"type": "integer", "minimum": 0},
        "anzahl": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1, "description": "Bilder je Auftrag (images per job)"},
        "lora": {"type": "array", "items": {"type": "object", "required": ["name"],
                 "properties": {"name": {"type": "string"}, "staerke": {"type": "number", "default": 1.0}}},
                 "description": "LoRA-Zusätze, nur für qwen-image-2.1 (LoRA adapters, qwen-image-2.1 only)"}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    SetModelHint(&t.input_schema, image, "qwen-image-2.1-turbo");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // bild_bearbeiten ---------------------------------------------------------
  {
    Tool t;
    t.name = "bild_bearbeiten";
    t.title = "Bild bearbeiten";
    t.area = "bild";
    t.needs_jobs = true;
    t.description =
        "Bearbeitet ein oder mehrere Bilder nach Anweisung als Auftrag "
        "(Bilder als Ablage-Pfad oder data:-URL). Edits images by "
        "instruction as a background job and returns the job id.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["prompt", "bilder"],
      "properties": {
        "prompt": {"type": "string", "description": "Was geändert werden soll (edit instruction)"},
        "bilder": {"type": "array", "minItems": 1, "maxItems": 10, "items": {"type": "string"},
                   "description": "Ablage-Pfade /v1/jobs/<id>/files/<name> oder data:-URLs, zusammen höchstens 20 MB (file paths or data URLs, 20 MB in total)"},
        "maske": {"type": "string", "description": "Maske (PNG) als Ablage-Pfad oder data:-URL; gilt für das erste Bild: weiß = neu malen, schwarz = behalten; mit durchsichtigen Pixeln zählt der Alphakanal (durchsichtig = neu malen); außerhalb bleibt das Bild erhalten (mask for the first image: white or transparent = repaint, the rest is kept)"},
        "staerke": {"type": "number", "minimum": 0.01, "maximum": 1, "description": "Wie stark das erste Bild verändert wird, unter 1 = Teilstärke, 0.01 bis 1 (edit strength of the first image)"},
        "negativ": {"type": "string", "description": "Was nicht im Bild sein soll (negative prompt)"},
        "model": {"type": "string", "description": "Bildmodell; nur Qwen-Image kann bearbeiten (image model id; Qwen-Image only)"},
        "breite": {"type": "integer", "minimum": 64, "maximum": 4096, "description": "Zielgröße, Vielfaches von 32; ohne Angabe die Größe des Bildes (target size)"},
        "hoehe": {"type": "integer", "minimum": 64, "maximum": 4096},
        "schritte": {"type": "integer", "minimum": 1, "maximum": 100},
        "seed": {"type": "integer", "minimum": 0}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    SetModelHint(&t.input_schema, image, "qwen-image-2.1");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // video_erzeugen ----------------------------------------------------------
  {
    Tool t;
    t.name = "video_erzeugen";
    t.title = "Video erzeugen";
    t.area = "video";
    t.needs_jobs = true;
    t.description =
        "Erzeugt ein Video aus Text, Startbild, Endbild oder Ton als Auftrag "
        "(zählt doppelt im Tageslimit). Generates a video from a prompt and "
        "optional start/end image or audio as a background job.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["prompt"],
      "properties": {
        "prompt": {"type": "string"},
        "model": {"type": "string", "description": "Videomodell: minimax-h3 (Text, Start-/Endbild, Ton-Anker, 512x512 oder 1344x768, bis 14 s), wan2.1-uni3c (Kamerafahrt vom Startbild, 832x480, bis 5 s), wan2.1-infinitetalk-14b (Sprechen: Startbild + Ton, Länge vom Ton), longcat-avatar-1.6 (Sprechen mit lebhafteren Bewegungen: Startbild + Ton, ein Sprecher, langsamer) (video model id)"},
        "startbild": {"type": "string", "description": "Erstes Bild als Ablage-Pfad oder data:-URL (start frame); Pflicht bei wan2.1-uni3c, wan2.1-infinitetalk-14b und longcat-avatar-1.6"},
        "kamera": {"type": "string", "enum": ["static", "orbit_left", "orbit_right", "dolly_in", "dolly_out", "zoom_in", "zoom_out", "pan_left", "pan_right", "tilt_up", "tilt_down", "truck_left", "truck_right", "crane_up", "crane_down"], "description": "Nur Kamerafahrt (wan2.1-uni3c): Bewegung, Vorgabe static (camera move)"},
        "endbild": {"type": "string", "description": "Letztes Bild, nur minimax-h3 (end frame, H3 only)"},
        "ton": {"type": "string", "description": "Tonspur als Ablage-Pfad oder data:-URL: Pflicht bei wan2.1-infinitetalk-14b und longcat-avatar-1.6 (Sprechen), bei minimax-h3 ein Ton-Anker; WAN 2.2 und Uni3C nehmen keinen Ton (audio track)"},
        "sekunden": {"type": "number", "minimum": 1, "maximum": 14, "description": "Länge; WAN höchstens 5, H3 höchstens 14; beim Sprechen kommt sie vom Ton (duration in seconds)"},
        "breite": {"type": "integer", "minimum": 64, "description": "Nur WAN 2.2 (480x480, 832x480, 1280x704) und H3 (512x512, 1344x768); Uni3C und Sprechen rechnen fest 832x480 (width)"},
        "hoehe": {"type": "integer", "minimum": 64},
        "schritte": {"type": "integer", "minimum": 1, "description": "Nur WAN 2.2 (Vorgabe 20) und longcat-avatar-1.6 (1..8, Vorgabe 4); H3 nimmt sie aus qualitaet, Uni3C und InfiniteTalk rechnen fest 4 (steps)"},
        "qualitaet": {"type": "string", "enum": ["genau", "schnell", "schnellste"], "default": "genau",
                      "description": "Nur minimax-h3: genau = beste Qualität (512 px); schnell/schnellste schwächen Ton und Gesichter (H3 only; exact is the default, fast modes degrade audio and faces)"},
        "guidance": {"type": "number", "minimum": 0, "description": "Nur WAN 2.2 (guidance, WAN 2.2 only)"},
        "negativ": {"type": "string", "description": "Nur WAN 2.2 (negative prompt, WAN 2.2 only)"},
        "seed": {"type": "integer", "minimum": 0}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    SetModelHint(&t.input_schema, video, "minimax-h3");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // stimme ------------------------------------------------------------------
  {
    Tool t;
    t.name = "stimme";
    t.title = "Stimme";
    t.area = "stimme";
    t.needs_jobs = true;
    t.description =
        "Spricht einen Text als Auftrag (Ergebnis output.wav in der Ablage); "
        "mit probe und wortlaut wird eine Stimme geklont. Text to speech as "
        "a background job; a reference sample with its transcript clones a "
        "voice.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["text"],
      "properties": {
        "text": {"type": "string", "description": "Der zu sprechende Text (text to speak)"},
        "model": {"type": "string", "description": "Stimmmodell (speech model id)"},
        "stimme": {"type": "string", "description": "Name der Stimme aus /v1/audio/voices; Vorgabe die Standardstimme des Modells, mit probe voice-clone (voice name)"},
        "sprache": {"type": "string", "description": "Sprachkürzel, z. B. de, en (language code)"},
        "beschreibung": {"type": "string", "description": "Anweisung zur Sprechweise; bei qwen3-tts-voicedesign die Stimmbeschreibung (style instructions)"},
        "probe": {"type": "string", "description": "Stimmprobe (WAV) als Ablage-Pfad oder data:-URL zum Klonen (reference audio for cloning)"},
        "wortlaut": {"type": "string", "description": "Was die Probe sagt; Pflicht bei fish-drama-3 (transcript of the reference)"},
        "format": {"type": "string", "enum": ["wav"], "default": "wav", "description": "Nur WAV, normales Tempo: der Sprach-Endpunkt kennt kein mp3 und kein anderes Tempo (WAV at speed 1 only)"},
        "seed": {"type": "integer", "minimum": 0}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    SetModelHint(&t.input_schema, tts, "fish-drama-3");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // transkribieren ----------------------------------------------------------
  {
    Tool t;
    t.name = "transkribieren";
    t.title = "Transkribieren";
    t.area = "stimme";
    t.needs_jobs = true;
    t.description =
        "Schreibt gesprochene Sprache aus einer Audio- oder Videodatei als "
        "Text auf (Spracherkennung) als Auftrag; Ergebnis mit auftrag_status. "
        "Speech to text as a background job.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["datei"],
      "properties": {
        "datei": {"type": "string", "description": "Audio (WAV, MP3, FLAC, OGG ...) als Ablage-Pfad oder data:-URL (audio file)"},
        "model": {"type": "string", "description": "Erkennungsmodell: cohere-transcribe-2 (Standard, 14 Sprachen, robust bei Rauschen), cohere-transcribe-2-nano (schneller), whisper-large-v3-turbo (Zeitabschnitte) (speech recognition model id)"},
        "sprache": {"type": "string", "description": "Sprachcode, z. B. de, en; leer = automatisch (language)"},
        "format": {"type": "string", "enum": ["json", "text", "verbose_json", "srt", "vtt"], "default": "json", "description": "Antwortformat; Zeitabschnitte (verbose_json/srt/vtt) nur bei Modellen, die sie liefern (response format)"}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    SetModelHint(&t.input_schema, asr, "cohere-transcribe-2");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // musik -------------------------------------------------------------------
  {
    Tool t;
    t.name = "musik";
    t.title = "Musik";
    t.area = "musik";
    t.needs_jobs = true;
    t.description =
        "Erzeugt Musik aus Stil und Liedtext als Auftrag. Generates music "
        "from a style description and lyrics as a background job.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["stil"],
      "properties": {
        "stil": {"type": "string", "description": "Stil, Instrumente, Stimmung, auf Englisch (style tags, English)"},
        "liedtext": {"type": "string", "description": "Liedtext; [Instrumental] für ohne Gesang (lyrics; [Instrumental] for none)"},
        "sekunden": {"type": "number", "minimum": 1, "maximum": 600, "default": 30, "description": "Länge (duration in seconds)"},
        "model": {"type": "string", "description": "Musikmodell (music model id)"},
        "format": {"type": "string", "enum": ["wav", "mp3"], "default": "wav"},
        "seed": {"type": "integer", "minimum": 0}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    SetModelHint(&t.input_schema, music, "ace-step-1.5-xl-turbo");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // objekt_3d ---------------------------------------------------------------
  {
    Tool t;
    t.name = "objekt_3d";
    t.title = "3D-Objekt";
    t.area = "3d";
    t.needs_jobs = true;
    t.description =
        "Macht aus einem Bild (PNG mit Transparenz) ein 3D-Objekt (GLB) als "
        "Auftrag. Image to 3D (GLB) as a background job.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["bild"],
      "properties": {
        "bild": {"type": "string", "description": "PNG mit Alpha als Ablage-Pfad oder data:-URL (PNG with alpha)"},
        "model": {"type": "string", "description": "3D-Modell (3D model id)"},
        "schritte": {"type": "integer", "minimum": 1, "maximum": 200},
        "guidance": {"type": "number", "minimum": 1, "maximum": 15, "description": "Nur triposg (guidance, triposg only)"},
        "seed": {"type": "integer", "minimum": 0},
        "aufloesung": {"type": "integer", "enum": [256, 384, 512, 1024, 1536, 2048], "description": "Gitterauflösung: triposg 256|512|1024 (Vorgabe)|1536|2048 (ab 1024 langsamer, 2048 bis etwa 25 min), trellis2 512|1024|1536, hunyuan3d-2.1 und hunyuan3d-2mv 256|384|512; das Modell prüft (grid resolution)"},
        "weitere_ansichten": {"type": "array", "maxItems": 3, "items": {"type": "string"}, "description": "Nur trellis2: bis zu 3 weitere Ansichten desselben Objekts, PNG mit Alpha (more views of the same object, trellis2 only)"},
        "multi_modus": {"type": "string", "enum": ["stochastic", "multidiffusion"], "description": "Nur trellis2 mit mehreren Ansichten: stochastic (schnell) oder multidiffusion (alle Ansichten je Schritt) (multi-view mode)"},
        "max_dreiecke": {"type": "integer", "minimum": 0, "description": "Höchstzahl Dreiecke, 0 = unbegrenzt (max faces)"},
        "textur": {"type": "boolean", "description": "Nur trellis2: Farben als Textur (texture, trellis2 only)"},
        "kein_metall": {"type": "boolean", "description": "Nur trellis2 mit textur: true = kein Metall (metallic_scale 0; die Textur sagt bei 1024/1536 oft Metall auf Stoff voraus) (no metal)"},
        "metall": {"type": "number", "minimum": 0, "maximum": 1, "description": "Nur trellis2 mit textur: Faktor auf den Metallanteil 0..1, Standard 1 = wie das Modell; nicht zusammen mit kein_metall (metallic_scale)"},
        "ansicht_links": {"type": "string", "description": "Nur hunyuan3d-2mv: linke Seite (Vorderseite um 90° im Uhrzeigersinn gedreht), PNG mit Alpha als Ablage-Pfad oder data:-URL (left view)"},
        "ansicht_rechts": {"type": "string", "description": "Nur hunyuan3d-2mv: rechte Seite (um 270° gedreht), PNG mit Alpha (right view)"},
        "ansicht_hinten": {"type": "string", "description": "Nur hunyuan3d-2mv: Rückseite, PNG mit Alpha (back view)"},
        "druckfertig": {"type": "boolean", "description": "Zusätzlich geschlossenes, glattes Druckmodell als STL (mm) und farbiges GLB (print_ready)"},
        "druck_augenhoehe_mm": {"type": "number", "minimum": 1, "maximum": 2000, "description": "Figuren: Sohle bis Augen in mm, Augen = 93 % der Höhe; Standard 28 (print_eye_height_mm)"},
        "druck_hoehe_mm": {"type": "number", "minimum": 1, "maximum": 2000, "description": "Gesamthöhe in mm statt Augenhöhe, für Nicht-Figuren (print_height_mm)"}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    // 2.2.32: hunyuan3d-2mv runs on the object generation worker; objekt_3d
    // sends it the object-generation request shape (RunObjekt3d).
    std::vector<std::string> objekt_alle = objekt;
    for (const std::string& id : objekt_werk)
      if (IsShapeOnObjectGeneration(id) &&
          std::find(objekt_alle.begin(), objekt_alle.end(), id) ==
              objekt_alle.end())
        objekt_alle.push_back(id);
    SetModelHint(&t.input_schema, objekt_alle, "trellis2");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // rig ---------------------------------------------------------------------
  {
    Tool t;
    t.name = "rig";
    t.title = "3D-Rig";
    t.area = "3d";
    t.needs_jobs = true;
    t.description =
        "Gibt einem 3D-Netz (GLB) ein Skelett mit Hautgewichten (UniRig) als "
        "Auftrag; Geometrie, UVs und Texturen bleiben. Ergebnis: model.glb "
        "(auftrag_status, ablage_lesen). Rigs a GLB mesh (skeleton + skin) as "
        "a background job.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["netz"],
      "properties": {
        "netz": {"type": "string", "description": "GLB als Ablage-Pfad oder data:-URL, z. B. das model.glb eines objekt_3d- oder bemalen-Auftrags (mesh)"},
        "model": {"type": "string", "description": "Rig-Modell (rigging model id)"},
        "skelett": {"type": "string", "enum": ["articulationxl", "vroid"], "description": "articulationxl (Standard, jedes Objekt) oder vroid (Menschenfigur, VRoid-Knochennamen) (skeleton class)"},
        "kopf_starr": {"type": "boolean", "description": "true: der ganze Kopf (Haare, Brille) folgt dem Kopfknochen; false = rohe Netzgewichte. Standard: bei vroid an, bei articulationxl aus (seit 2.2.32 mit gufo-3d 0.3) (rigid head)"},
        "volle_haende": {"type": "boolean", "description": "true: erzwingt das vollständige Menschenskelett mit 22 Körper- und 30 Hand-Gelenken (alle Finger); nur mit skelett \"vroid\". Standard: aus, das Modell entscheidet selbst, wie viele Fingerknochen es setzt (seit 2.2.33) (full hands)"},
        "kopf_art": {"type": "string", "enum": ["height", "connected"], "description": "wie der starre Kopf gefunden wird: connected = alles, was mit dem Schädel zusammenhängt (Bart, Haare bis zur Schulter), height = alles oberhalb des Halses. Standard: bei vroid connected, sonst height; findet connected keinen sauberen Schnitt, nimmt der Worker height und meldet es (seit 2.2.34) (rigid head mode)"},
        "kopfgelenk_korrigieren": {"type": "boolean", "description": "true: ein Kopfgelenk, das unplausibel hoch am Scheitel sitzt, wird an den Schädelansatz gesetzt. Standard: bei vroid an. Die Prüfung selbst läuft immer und warnt (seit 2.2.34) (fix head joint)"},
        "streuknochen_korrigieren": {"type": "boolean", "description": "true: ein freier Knochen am falschen Ort (z. B. ein Fingerknochen, der Bart oder Brust mitzieht) verliert seine Gewichte an die übrigen Knochen. Standard: bei vroid an. Die Prüfung selbst läuft immer und warnt (seit 2.2.34) (fix stray bones)"},
        "wiederholungen": {"type": "integer", "minimum": 0, "maximum": 10, "description": "wie oft ein unplausibles Skelett (z. B. Brust unter der Wirbelsäule) mit dem nächsten Startwert neu erzeugt wird; 0 = nie. Standard: bei vroid 3, sonst 0. Der benutzte Startwert steht im Ergebnis (seit 2.2.34) (retry implausible)"},
        "seed": {"type": "integer", "minimum": 0}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    SetModelHint(&t.input_schema, objekt_werk, "unirig");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // bemalen -----------------------------------------------------------------
  {
    Tool t;
    t.name = "bemalen";
    t.title = "3D bemalen";
    t.area = "3d";
    t.needs_jobs = true;
    t.description =
        "Bemalt ein 3D-Netz (GLB) nach 1 bis 4 Referenzbildern (Hunyuan3D-2.1 "
        "Paint): UVs + PBR-Texturen, Geometrie bleibt. Ergebnis: model.glb "
        "(auftrag_status, ablage_lesen). Textures a GLB mesh from reference "
        "images as a background job.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["netz", "bilder"],
      "properties": {
        "netz": {"type": "string", "description": "GLB als Ablage-Pfad oder data:-URL (mesh)"},
        "bilder": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string"}, "description": "1 bis 4 Referenzbilder (Ablage-Pfad oder data:-URL), das erste ist die Hauptansicht (reference images)"},
        "model": {"type": "string", "description": "Mal-Modell (texturing model id)"},
        "schritte": {"type": "integer", "minimum": 1, "maximum": 100, "description": "Diffusionsschritte, Standard 15 (steps)"},
        "guidance": {"type": "number", "minimum": 1, "maximum": 15, "description": "Standard 3 (guidance)"},
        "ansichten": {"type": "integer", "minimum": 6, "maximum": 9, "description": "Ansichten der Multiview-Diffusion, Standard 6 (views)"},
        "aufloesung": {"type": "integer", "enum": [512, 768], "description": "Ansichtsgröße, Standard 512 (view size)"},
        "hochskalieren": {"type": "boolean", "description": "Standard true: RealESRGAN x4 vor dem Backen (super resolution)"},
        "pbr": {"type": "boolean", "description": "Standard true: auch Metall/Rauheit backen"},
        "seed": {"type": "integer", "minimum": 0}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    SetModelHint(&t.input_schema, objekt_werk, "hunyuan3d-2.1-paint");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // hochskalieren -----------------------------------------------------------
  {
    Tool t;
    t.name = "hochskalieren";
    t.title = "Hochskalieren";
    t.area = "bild|video";
    t.needs_jobs = true;
    t.description =
        "Vergrößert ein Bild oder Video 2x/4x als Auftrag (Video zählt "
        "doppelt). Upscales an image or video 2x/4x as a background job.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["datei"],
      "properties": {
        "datei": {"type": "string", "description": "Bild oder Video als Ablage-Pfad /v1/jobs/<id>/files/<name> oder data:-URL (file path or data URL)"},
        "faktor": {"type": "integer", "enum": [2, 4], "default": 2},
        "variante": {"type": "string", "enum": ["allgemein", "entrauscht", "anime"], "default": "allgemein",
                     "description": "Modellvariante (general, denoised, anime)"},
        "ausgabe": {"type": "string", "enum": ["png", "jpg"], "default": "png", "description": "Bildformat der Ausgabe (output format for images)"},
        "model": {"type": "string", "description": "Hochskalierer (upscale model id)"}
      }
    })json");
    t.input_schema["properties"]["titel"] = Titel();
    t.input_schema["properties"]["vorrang"] = Vorrang();
    SetModelHint(&t.input_schema, upscale, "gufo-upscale");
    t.output_schema = JobOutputSchema();
    add(std::move(t));
  }
  // auftrag_status ----------------------------------------------------------
  {
    Tool t;
    t.name = "auftrag_status";
    t.title = "Auftragsstand";
    t.area = "ablage";
    t.needs_jobs = true;
    t.description =
        "Stand eines Auftrags: Status, Fortschritt, Position, Dateien, "
        "Fehler. Status, progress and result files of a job.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["auftrag_id"],
      "properties": {"auftrag_id": {"type": "string", "description": "Auftrags-ID (job id)"}}
    })json");
    t.output_schema = json::parse(R"json({
      "type": "object",
      "required": ["auftrag_id", "status"],
      "properties": {
        "auftrag_id": {"type": "string"},
        "status": {"type": "string", "enum": ["queued", "in_progress", "completed", "failed", "cancelled"]},
        "fortschritt": {"type": ["number", "null"], "description": "0-100 oder null (percent or null)"},
        "geschaetzt": {"type": "boolean", "description": "Fortschritt ist geschätzt (progress is an estimate)"},
        "laeuft_auf": {"type": "string", "description": "lokal oder Partner (where it runs)"},
        "position": {"type": "integer"},
        "dateien": {"type": "array", "items": {"type": "object", "properties": {
          "name": {"type": "string"}, "url": {"type": "string"},
          "content_type": {"type": "string"}, "bytes": {"type": "integer"}}}},
        "fehler": {"type": "string"},
        "vorschau_url": {"type": "string"},
        "erstellt": {"type": "string"},
        "fertig": {"type": "string"}
      }
    })json");
    add(std::move(t));
  }
  // auftrag_liste -----------------------------------------------------------
  {
    Tool t;
    t.name = "auftrag_liste";
    t.title = "Auftragsliste";
    t.area = "ablage";
    t.needs_jobs = true;
    t.description =
        "Die eigenen Aufträge, neueste zuerst, mit Filtern. Lists the "
        "caller's jobs (admins see all), newest first.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "properties": {
        "status": {"type": "string", "enum": ["queued", "in_progress", "completed", "failed", "cancelled"]},
        "art": {"type": "string", "enum": ["image", "music", "speech", "video", "other"], "description": "Art des Auftrags (job kind)"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
        "suche": {"type": "string", "description": "Suchwort in Titel und Prompt (search text)"}
      }
    })json");
    t.output_schema = json::parse(R"json({
      "type": "object",
      "required": ["auftraege"],
      "properties": {
        "auftraege": {"type": "array", "items": {"type": "object", "properties": {
          "auftrag_id": {"type": "string"}, "status": {"type": "string"},
          "art": {"type": "string"}, "model": {"type": "string"},
          "titel": {"type": "string"}, "fortschritt": {"type": ["number", "null"]},
          "erstellt": {"type": "string"}}}}
      }
    })json");
    add(std::move(t));
  }
  // auftrag_abbrechen -------------------------------------------------------
  {
    Tool t;
    t.name = "auftrag_abbrechen";
    t.title = "Auftrag abbrechen";
    t.area = "ablage";
    t.needs_jobs = true;
    t.description =
        "Bricht einen wartenden oder laufenden Auftrag ab; ein fertiger wird "
        "nur mit loeschen = true samt Dateien entfernt. Cancels a queued or "
        "running job; a finished one is deleted only with loeschen = true.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["auftrag_id"],
      "properties": {
        "auftrag_id": {"type": "string"},
        "loeschen": {"type": "boolean", "default": false, "description": "Fertigen Auftrag mit Dateien löschen (delete a finished job)"}
      }
    })json");
    t.output_schema = json::parse(R"json({
      "type": "object",
      "required": ["auftrag_id", "status"],
      "properties": {"auftrag_id": {"type": "string"}, "status": {"type": "string"},
                     "geloescht": {"type": "boolean"}}
    })json");
    add(std::move(t));
  }
  // ablage_lesen ------------------------------------------------------------
  {
    Tool t;
    t.name = "ablage_lesen";
    t.title = "Ablage lesen";
    t.area = "ablage";
    t.needs_jobs = true;
    t.description =
        "Holt eine Ergebnisdatei eines Auftrags: Vorgabe ist der Link mit "
        "Metadaten, mit inhalt = true ein Bild oder Ton eingebettet (bis "
        "max_bytes). Fetches a job's result file: a link by default, the "
        "image or audio inline on request up to max_bytes.";
    t.input_schema = json::parse(R"json({
      "type": "object",
      "required": ["auftrag_id"],
      "properties": {
        "auftrag_id": {"type": "string"},
        "datei": {"type": "string", "description": "Dateiname, z. B. image-1.png; Vorgabe: die erste Mediendatei (file name; default: the first media file)"},
        "inhalt": {"type": "boolean", "default": false, "description": "Inhalt eingebettet liefern (embed the content)"},
        "max_bytes": {"type": "integer", "minimum": 1, "description": "Größte eingebettete Datei; darüber nur der Link (inline limit)"}
      }
    })json");
    // The default is the router's cap ([router] mcp-inline-mb); at 0
    // nothing is embedded and the schema names no default.
    if (options.inline_limit > 0)
      t.input_schema["properties"]["max_bytes"]["default"] =
          static_cast<long long>(options.inline_limit);
    t.output_schema = json::parse(R"json({
      "type": "object",
      "required": ["auftrag_id", "name", "url"],
      "properties": {
        "auftrag_id": {"type": "string"}, "name": {"type": "string"},
        "url": {"type": "string"}, "content_type": {"type": "string"},
        "bytes": {"type": "integer"}
      }
    })json");
    add(std::move(t));
  }
  return tools;
}

json::Value ToolJson(const Tool& tool) {
  json::Value out = json::Value::object();
  out["name"] = tool.name;
  out["title"] = tool.title;
  out["description"] = tool.description;
  out["inputSchema"] = tool.input_schema;
  if (!tool.output_schema.is_null())
    out["outputSchema"] = tool.output_schema;
  return out;
}

auth::Identity AdminIdentity() {
  auth::Identity who;
  who.source = auth::Identity::Source::kOff;
  who.name = "lokal";
  who.rolle = "admin";
  who.placeholder = true;
  return who;
}

// --- tools/call: arguments, results, inner answers ------------------------

/// Bad arguments of a tools/call: JSON-RPC -32602 naming the field.
struct InvalidParams : std::runtime_error {
  using std::runtime_error::runtime_error;
};

const json::Value* Arg(const json::Value& args, const std::string& key) {
  const json::Value* v = args.find(key);
  return (v == nullptr || v->is_null()) ? nullptr : v;
}

std::string ArgString(const json::Value& args, const std::string& key,
                      bool required) {
  const json::Value* v = Arg(args, key);
  if (v == nullptr) {
    if (required)
      throw InvalidParams("arguments." + key + " is required");
    return {};
  }
  if (!v->is_string())
    throw InvalidParams("arguments." + key + " must be a string");
  if (required && Trim(v->str()).empty())
    throw InvalidParams("arguments." + key + " must not be empty");
  return v->str();
}

std::optional<bool> ArgBool(const json::Value& args, const std::string& key) {
  const json::Value* v = Arg(args, key);
  if (v == nullptr)
    return std::nullopt;
  if (!v->is_bool())
    throw InvalidParams("arguments." + key + " must be true or false");
  return v->as_bool();
}

std::optional<long long> ArgInt(const json::Value& args, const std::string& key,
                                long long min, long long max) {
  const json::Value* v = Arg(args, key);
  if (v == nullptr)
    return std::nullopt;
  // The range is checked on the double before any cast: a 1e300 or an
  // infinity cast to long long is undefined behaviour (review finding 11).
  const double d = v->as_double(-1e300);
  if (!v->is_number() || !std::isfinite(d) || std::floor(d) != d)
    throw InvalidParams("arguments." + key + " must be an integer");
  if (d < static_cast<double>(min) || d > static_cast<double>(max))
    throw InvalidParams("arguments." + key + " must be between " +
                        std::to_string(min) + " and " + std::to_string(max));
  return static_cast<long long>(d);
}

std::optional<double> ArgNumber(const json::Value& args, const std::string& key,
                                double min) {
  const json::Value* v = Arg(args, key);
  if (v == nullptr)
    return std::nullopt;
  if (!v->is_number() || v->as_double() < min)
    throw InvalidParams("arguments." + key +
                        " must be a number >= " + std::to_string(min));
  return v->as_double();
}

/// Job ids and file names travel in a path: one segment, nothing odd.
bool PlainSegment(std::string_view text) {
  if (text.empty() || text.size() > 200 || text == "." || text == "..")
    return false;
  for (const char c : text)
    if (c == '/' || c == '\\' || c == '?' || c == '#' || c == '%' ||
        static_cast<unsigned char>(c) < 0x20)
      return false;
  return true;
}

std::string ArgSegment(const json::Value& args, const std::string& key,
                       bool required) {
  const std::string value = ArgString(args, key, required);
  if (!value.empty() && !PlainSegment(value))
    throw InvalidParams("arguments." + key + " is not a valid name");
  return value;
}

std::string PercentEncode(std::string_view text) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  for (const unsigned char c : text) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out += static_cast<char>(c);
    } else {
      out += '%';
      out += kHex[c >> 4];
      out += kHex[c & 15];
    }
  }
  return out;
}

/// Unix seconds as ISO 8601 UTC ("" for 0).
std::string IsoUtc(long long seconds) {
  if (seconds <= 0)
    return {};
  std::tm tm{};
  if (!platform::UtcTime(static_cast<std::time_t>(seconds), &tm))
    return {};
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour,
                tm.tm_min, tm.tm_sec);
  return buf;
}

long long NumberOf(const json::Value& object, const std::string& key) {
  const json::Value* v = object.find(key);
  return v != nullptr && v->is_number() ? static_cast<long long>(v->as_double())
                                        : 0;
}

/// A text content block.
json::Value TextBlock(std::string text) {
  json::Value item = json::Value::object();
  item["type"] = "text";
  item["text"] = std::move(text);
  return item;
}

/// A tool result: `structured` as structuredContent and, for clients
/// without it, its JSON as the first text block; `extra` blocks (an
/// image, a link) follow.
json::Value ToolResult(json::Value structured,
                       std::vector<json::Value> extra = {}) {
  json::Value content = json::Value::array();
  content.push_back(TextBlock(structured.dump()));
  for (json::Value& block : extra)
    content.push_back(std::move(block));
  json::Value result = json::Value::object();
  result["content"] = std::move(content);
  result["structuredContent"] = std::move(structured);
  return result;
}

/// An execution error with the router's error shape: isError and one
/// text block, "<status> <code>: <message>" and on the next line the JSON
/// {http_status, code, message, retry_after?} (plus `extra` members).
/// No structuredContent: it would not match the tool's outputSchema, and
/// clients that check it (the TypeScript SDK of Claude Code) would throw
/// a schema error instead of showing the reason (ultra review #16,
/// finding 1; MCP 2025-06-18 asks the schema only of results without
/// isError).
json::Value ToolFailure(int status, std::string code, std::string message,
                        long long retry_after = 0,
                        json::Value extra = json::Value()) {
  json::Value detail = json::Value::object();
  detail["http_status"] = status;
  detail["code"] = code;
  detail["message"] = message;
  if (retry_after > 0)
    detail["retry_after"] = retry_after;
  if (extra.is_object())
    for (const auto& [key, value] : extra.members())
      detail[key] = value;
  json::Value content = json::Value::array();
  content.push_back(TextBlock(std::to_string(status) + " " + code + ": " +
                              message + "\n" + detail.dump()));
  json::Value result = json::Value::object();
  result["content"] = std::move(content);
  result["isError"] = true;
  return result;
}

/// The error code of a ToolFailure result: the word after the status on
/// the text's first line ("fehler" when there is none).
std::string FailureCodeOf(const json::Value& result) {
  const json::Value* content = result.find("content");
  if (content == nullptr || !content->is_array() || content->size() == 0)
    return "fehler";
  const std::string text = content->items()[0].member_str("text");
  const std::size_t space = text.find(' ');
  const std::size_t colon = text.find(": ");
  if (space == std::string::npos || colon == std::string::npos ||
      colon <= space + 1)
    return "fehler";
  return text.substr(space + 1, colon - space - 1);
}

/// The tool failure for an inner answer >= 400: code and message from the
/// router's error object, else the status and the body's first 200 bytes.
json::Value HttpFailure(const McpService::InnerAnswer& answer) {
  std::string code;
  std::string message;
  try {
    const json::Value body = json::parse(answer.body);
    if (const json::Value* error = body.find("error");
        error != nullptr && error->is_object()) {
      code = error->member_str("code");
      message = error->member_str("message");
    }
  } catch (const std::exception&) {
  }
  if (code.empty())
    code = "http_" + std::to_string(answer.status);
  if (message.empty())
    message = answer.body.empty() ? "no details"
                                  : std::string(Utf8Prefix(answer.body, 200));
  return ToolFailure(answer.status, std::move(code), std::move(message),
                     answer.retry_after);
}

/// A 2xx answer that is not the JSON the tool expected.
json::Value UnexpectedAnswer(const McpService::InnerAnswer& answer) {
  return ToolFailure(answer.status, "unexpected_answer",
                     "unerwartete Antwort (unexpected answer): " +
                         std::string(Utf8Prefix(answer.body, 200)));
}

/// Parses a 2xx JSON answer; nullopt when it is none.
std::optional<json::Value> JsonOf(const McpService::InnerAnswer& answer) {
  try {
    json::Value body = json::parse(answer.body);
    if (body.is_object())
      return body;
  } catch (const std::exception&) {
  }
  return std::nullopt;
}

bool IsError(const json::Value& result) {
  const json::Value* flag = result.find("isError");
  return flag != nullptr && flag->as_bool();
}

/// The German modality name of a /v1/models entry (the `modelle` tool and
/// its filter).
std::string GermanModality(std::string_view modality) {
  if (modality == "llm" || modality == "omni")
    return "text";
  if (modality == "image")
    return "bild";
  if (modality == "video")
    return "video";
  if (modality == "tts")
    return "stimme";
  if (modality == "music" || modality == "moss-music")
    return "musik";
  if (modality == "objekt" || modality == "object-generation")
    return "3d";
  if (modality == "upscale")
    return "hochskalieren";
  return std::string(modality);
}

/// The job kind the list filter uses (image|music|speech|video|other),
/// from the wrapped request's path.
std::string KindOfPath(std::string_view path) {
  if (path.starts_with("/v1/images"))
    return "image";
  if (path.starts_with("/v1/audio/music"))
    return "music";
  if (path.starts_with("/v1/audio/speech"))
    return "speech";
  if (path.starts_with("/v1/videos"))
    return "video";
  return "other";
}

/// Result files of a job view as [{name, url, content_type, bytes}].
json::Value FilesOf(const json::Value& view) {
  json::Value out = json::Value::array();
  const json::Value* result = view.find("result");
  const json::Value* files =
      result != nullptr ? result->find("files") : nullptr;
  if (files == nullptr || !files->is_array())
    return out;
  for (const json::Value& file : files->items()) {
    json::Value entry = json::Value::object();
    entry["name"] = file.member_str("name");
    entry["url"] = file.member_str("url");
    entry["content_type"] = file.member_str("content_type");
    entry["bytes"] = NumberOf(file, "bytes");
    out.push_back(std::move(entry));
  }
  return out;
}

/// The job view (jobs.cpp ViewLocked) as the tool's answer; `full` adds
/// progress details, files and error.
json::Value MapJob(const json::Value& view, bool full) {
  json::Value out = json::Value::object();
  const std::string id = view.member_str("id");
  out["auftrag_id"] = id;
  out["status"] = view.member_str("status");
  const json::Value* request = view.find("request");
  const std::string path =
      request != nullptr ? request->member_str("path") : std::string();
  out["art"] = KindOfPath(path);
  if (request != nullptr && !request->member_str("model").empty())
    out["model"] = request->member_str("model");
  if (const json::Value* metadata = view.find("metadata");
      metadata != nullptr && !metadata->member_str("titel").empty())
    out["titel"] = metadata->member_str("titel");
  const json::Value* progress = view.find("progress");
  out["fortschritt"] = progress != nullptr && progress->is_number()
                           ? json::Value(progress->as_double())
                           : json::Value();
  out["erstellt"] = IsoUtc(NumberOf(view, "created_at"));
  if (!full) {
    out["url"] = "/v1/jobs/" + id;
    return out;
  }
  if (const json::Value* flag = view.find("progress_estimated");
      flag != nullptr && flag->is_bool())
    out["geschaetzt"] = flag->as_bool();
  if (const json::Value* on = view.find("running_on");
      on != nullptr && on->is_string())
    out["laeuft_auf"] = on->str() == "local" ? std::string("lokal") : on->str();
  if (const json::Value* position = view.find("position");
      position != nullptr && position->is_number())
    out["position"] = static_cast<long long>(position->as_double());
  out["dateien"] = FilesOf(view);
  if (const json::Value* error = view.find("error");
      error != nullptr && !error->is_null()) {
    if (error->is_string()) {
      if (!error->str().empty())
        out["fehler"] = error->str();
    } else if (error->is_object() && !error->member_str("message").empty()) {
      out["fehler"] = error->member_str("message");
    } else {
      out["fehler"] = error->dump();
    }
  }
  if (const json::Value* preview = view.find("preview_url");
      preview != nullptr && preview->is_string())
    out["vorschau_url"] = preview->str();
  if (const long long done = NumberOf(view, "completed_at"); done > 0)
    out["fertig"] = IsoUtc(done);
  out["url"] = "/v1/jobs/" + id;
  return out;
}

bool Finished(std::string_view status) {
  return status == "completed" || status == "failed" || status == "cancelled";
}

/// The jobs auftrag_liste asks the job store for (its own maximum,
/// JobQueue::List); the tool's `limit` applies after the gate's owner
/// filter.
constexpr int kJobListFetch = 1000;

/// Paths a tool may send inward (never /mcp itself).
bool InnerPathAllowed(std::string_view path) {
  return path == "/v1/models" || path == "/v1/chat/completions" ||
         path == "/v1/jobs" || path.starts_with("/v1/jobs/");
}

// --- media job tools (Commit 3) -------------------------------------------

/// Reference images of an edit, together (the Bild page's limit).
constexpr std::size_t kEditBytesLimit = static_cast<std::size_t>(20) << 20;
/// The images of one chat call, together (review finding 5).
constexpr std::size_t kChatImagesLimit = static_cast<std::size_t>(20) << 20;

bool IsAblagePath(std::string_view value) {
  return value.starts_with("/v1/jobs/") &&
         value.find("/files/") != std::string_view::npos;
}

/// "data:<type>;base64,<data>" -> bytes and type; nullopt when it is no
/// base64 data URL.
std::optional<std::pair<std::string, std::string>> ParseDataUrl(
    std::string_view value) {
  if (!value.starts_with("data:"))
    return std::nullopt;
  const auto comma = value.find(',');
  if (comma == std::string_view::npos)
    return std::nullopt;
  const std::string_view head = value.substr(5, comma - 5);
  if (!head.ends_with(";base64"))
    return std::nullopt;
  std::string type(head.substr(0, head.size() - 7));
  if (type.empty())
    type = "application/octet-stream";
  const auto bytes = comfy::Base64Decode(value.substr(comma + 1));
  if (!bytes.has_value())
    return std::nullopt;
  return std::make_pair(std::move(*bytes), std::move(type));
}

std::string DataUrlOf(const McpService::Media& media) {
  return "data:" + media.content_type + ";base64," +
         comfy::Base64Encode(media.bytes);
}

/// The file's extension for a multipart part name ("bild.png").
std::string FileNameOf(const McpService::Media& media,
                       std::string_view fallback) {
  if (!media.name.empty())
    return media.name;
  const std::string type = Lower(media.content_type);
  std::string ext = "bin";
  if (type.starts_with("image/png"))
    ext = "png";
  else if (type.starts_with("image/jpeg") || type.starts_with("image/jpg"))
    ext = "jpg";
  else if (type.starts_with("image/webp"))
    ext = "webp";
  else if (type.starts_with("audio/wav") || type.starts_with("audio/x-wav"))
    ext = "wav";
  else if (type.starts_with("audio/mpeg"))
    ext = "mp3";
  else if (type.starts_with("video/mp4"))
    ext = "mp4";
  return std::string(fallback) + "." + ext;
}

bool IsVideoMedia(const McpService::Media& media) {
  const std::string type = Lower(media.content_type);
  if (type.starts_with("video/"))
    return true;
  if (type.starts_with("image/"))
    return false;
  const std::string name = Lower(media.name);
  return name.ends_with(".mp4") || name.ends_with(".webm") ||
         name.ends_with(".mov") || name.ends_with(".mkv");
}

/// `breite` x `hoehe` as "WxH"; both or neither, multiples of `step`, at
/// most `max_pixels` together; "" without them.
std::string SizeArg(const json::Value& args, int step, long long max_pixels) {
  const auto breite = ArgInt(args, "breite", 16, 8192);
  const auto hoehe = ArgInt(args, "hoehe", 16, 8192);
  if (breite.has_value() != hoehe.has_value())
    throw InvalidParams("arguments.breite and arguments.hoehe go together");
  if (!breite.has_value())
    return {};
  if (step > 1 && (*breite % step != 0 || *hoehe % step != 0))
    throw InvalidParams(
        "arguments.breite and arguments.hoehe must be multiples of " +
        std::to_string(step));
  if (max_pixels > 0 && *breite * *hoehe > max_pixels)
    throw InvalidParams("arguments.breite x arguments.hoehe must be at most " +
                        std::to_string(max_pixels) + " pixels");
  return std::to_string(*breite) + "x" + std::to_string(*hoehe);
}

std::string ArgEnum(const json::Value& args, const std::string& key,
                    std::initializer_list<std::string_view> allowed,
                    std::string_view fallback) {
  const std::string value = ArgString(args, key, false);
  if (value.empty())
    return std::string(fallback);
  if (std::find(allowed.begin(), allowed.end(), value) == allowed.end()) {
    std::string list;
    for (const std::string_view item : allowed)
      list += (list.empty() ? "" : ", ") + std::string(item);
    throw InvalidParams("arguments." + key + " must be one of " + list);
  }
  return value;
}

/// At most the first `n` bytes of a prompt (job title, metadata), cut
/// before a character, never inside one (Utf8Prefix), with "…" when cut.
std::string Short(std::string_view text, std::size_t n) {
  const std::string_view trimmed = Trim(text);
  if (trimmed.size() <= n)
    return std::string(trimmed);
  return std::string(Utf8Prefix(trimmed, n)) + "…";
}

json::Value MetadataFor(const std::string& seite, const json::Value& args,
                        const std::string& titel, const std::string& model) {
  json::Value metadata = json::Value::object();
  metadata["quelle"] = "mcp";
  metadata["seite"] = seite;
  metadata["titel"] = titel;
  metadata["modell"] = model;
  if (const json::Value* seed = Arg(args, "seed");
      seed != nullptr && seed->is_number())
    metadata["seed"] = *seed;
  return metadata;
}

/// The ISO-like title: the caller's `titel` or `fallback`.
std::string TitelArg(const json::Value& args, const std::string& fallback) {
  const std::string titel = ArgString(args, "titel", false);
  if (titel.size() > 200)
    throw InvalidParams("arguments.titel must be at most 200 characters");
  return Trim(titel).empty() ? fallback : std::string(Trim(titel));
}

}  // namespace

bool IsProtocolVersion(std::string_view version) {
  return std::find(std::begin(kProtocolVersions), std::end(kProtocolVersions),
                   version) != std::end(kProtocolVersions);
}

bool IsLegacyProtocolVersion(std::string_view version) {
  return std::find(std::begin(kLegacyProtocolVersions),
                   std::end(kLegacyProtocolVersions),
                   version) != std::end(kLegacyProtocolVersions);
}

bool IsModernProtocolVersion(std::string_view version) {
  return version == kModernProtocolVersion;
}

McpService::McpService(Options options) : options_(std::move(options)) {
  if (options_.version.empty())
    options_.version = GUFO_RELEASE_VERSION " (" GUFO_REVISION ")";
  tools_ = BuildTools(options_);
}

bool McpService::Visible(const Tool& tool, const auth::Identity& who) const {
  if (tool.needs_jobs && !options_.jobs_api)
    return false;
  if (tool.area.empty() || who.admin() || who.trusted())
    return true;
  return who.rechte.AllowsArea(tool.area);
}

const Tool* McpService::FindTool(std::string_view name,
                                 const auth::Identity& who) const {
  for (const Tool& tool : tools_)
    if (tool.name == name)
      return Visible(tool, who) ? &tool : nullptr;
  return nullptr;
}

json::Value McpService::ToolsFor(const auth::Identity& who) const {
  json::Value list = json::Value::array();
  for (const Tool& tool : tools_)
    if (Visible(tool, who))
      list.push_back(ToolJson(tool));
  return list;
}

json::Value McpService::ServerInfo() const {
  json::Value info = json::Value::object();
  info["name"] = kServerName;
  info["title"] = "gufo Router";
  info["version"] = options_.version;
  return info;
}

namespace {

constexpr const char* kInstructions =
    "Werkzeuge des gufo-Routers: Chat, Bild, Video, Stimme, Musik, 3D, "
    "Hochskalieren und die Ablage. Lange Arbeiten laufen als Auftrag: das "
    "Werkzeug gibt eine auftrag_id zurück, auftrag_status zeigt den "
    "Fortschritt, ablage_lesen holt das Ergebnis. (gufo router tools: "
    "chat, image, video, speech, music, 3D, upscaling and the job store. "
    "Long work runs as a job: the tool returns an auftrag_id, "
    "auftrag_status reports progress, ablage_lesen fetches the result.)";

}  // namespace

json::Value McpService::Initialize(const json::Value& params) const {
  // Version rule of the legacy spec (Lifecycle -> Version Negotiation):
  // the client's version when supported, else the server's own (the client
  // then decides whether to go on). Only a legacy version: the modern one
  // has no handshake (2026-07-28 Changelog, Major changes 2).
  const std::string requested = params.member_str("protocolVersion");
  json::Value result = json::Value::object();
  result["protocolVersion"] = IsLegacyProtocolVersion(requested)
                                  ? requested
                                  : std::string(kDefaultProtocolVersion);
  json::Value tools = json::Value::object();
  tools["listChanged"] = false;
  json::Value capabilities = json::Value::object();
  capabilities["tools"] = std::move(tools);
  result["capabilities"] = std::move(capabilities);
  result["serverInfo"] = ServerInfo();
  result["instructions"] = kInstructions;
  return result;
}

json::Value McpService::Discover(const auth::Identity& who) const {
  // 2026-07-28, Server -> Discovery: "server/discover lets a client query
  // a server's supported protocol versions, capabilities, and identity
  // before sending any other requests. Servers MUST implement it."
  // DiscoverResult: supportedVersions, capabilities,
  // _meta["io.modelcontextprotocol/serverInfo"] (SHOULD), instructions;
  // with the CacheableResult fields ttlMs and cacheScope (Changelog, Minor
  // changes 5). The instructions name the tools `who` may see, so the
  // result is private to the caller.
  json::Value result = json::Value::object();
  result["resultType"] = "complete";
  result["supportedVersions"] = SupportedVersions();
  json::Value capabilities = json::Value::object();
  capabilities["tools"] = json::Value::object();
  result["capabilities"] = std::move(capabilities);
  json::Value meta = json::Value::object();
  meta[kMetaServerInfo] = ServerInfo();
  result["_meta"] = std::move(meta);
  std::string names;
  for (const Tool& tool : tools_) {
    if (!Visible(tool, who))
      continue;
    if (!names.empty())
      names += ", ";
    names += tool.name;
  }
  result["instructions"] =
      std::string(kInstructions) + " Werkzeuge (tools): " + names + ".";
  result["ttlMs"] = 300000;
  result["cacheScope"] = "private";
  return result;
}

McpService::InnerAnswer McpService::Inner(
    const HttpRequest& outer, std::string method, std::string path,
    std::string query, std::string body,
    std::vector<std::pair<std::string, std::string>> extra,
    std::size_t max_body) const {
  if (!InnerPathAllowed(path))
    throw std::logic_error("mcp: inner path not allowed: " + path);
  if (!options_.serve)
    throw std::logic_error("mcp: no inner dispatch (Options::serve)");
  // The front's body limit holds for the bodies the tools build as well
  // (a job submit carries its input files as base64; ultra review #16,
  // finding 6): the front's own 413.
  if (options_.max_request_bytes > 0 &&
      body.size() > options_.max_request_bytes) {
    InnerAnswer refused;
    refused.status = 413;
    refused.content_type = "application/json";
    json::Value detail = json::Value::object();
    detail["message"] = "request body is too large (" +
                        std::to_string(body.size()) + " bytes, at most " +
                        std::to_string(options_.max_request_bytes) +
                        ", --max-request-bytes); send smaller files";
    detail["type"] = "invalid_request_error";
    detail["code"] = "payload_too_large";
    json::Value error = json::Value::object();
    error["error"] = std::move(detail);
    refused.body = error.dump();
    return refused;
  }
  HttpRequest inner;
  inner.method = std::move(method);
  inner.path = std::move(path);
  inner.query = std::move(query);
  inner.body = std::move(body);
  inner.client_id = outer.client_id;
  inner.is_cancelled = outer.is_cancelled;
  inner.request_id = outer.request_id;
  bool own_priority = false;
  for (const auto& [name, value] : extra) {
    if (EqualsIgnoreCase(name, "X-Gufo-Priority"))
      own_priority = true;
    inner.headers.emplace_back(name, value);
  }
  // The caller's token (never a cookie: the gate refused it before) and
  // its job priority (unless the tool set one); nothing else of the outer
  // headers.
  for (const auto& [name, value] : outer.headers) {
    if (EqualsIgnoreCase(name, "Authorization") ||
        (EqualsIgnoreCase(name, "X-Gufo-Priority") && !own_priority))
      inner.headers.emplace_back(name, value);
  }
  if (!inner.body.empty())
    inner.headers.emplace_back("Content-Type", "application/json");
  inner.headers.emplace_back("Accept", "application/json");
  HttpResponse response = options_.serve(inner);
  InnerAnswer out;
  out.status = response.status;
  for (const auto& [name, value] : response.headers) {
    if (EqualsIgnoreCase(name, "Content-Type"))
      out.content_type = value;
    else if (EqualsIgnoreCase(name, "Retry-After"))
      out.retry_after = std::atoll(value.c_str());
  }
  if (response.streaming_body) {
    // The worker's answer streams through the relay even without
    // `stream`: read it to the end, as the job runner does, but never
    // past `max_body` (a GB video must not land in RAM; review finding 5).
    response.streaming_body([&out, max_body](std::string_view chunk) {
      if (out.body.size() + chunk.size() > max_body) {
        out.truncated = true;
        return false;
      }
      out.body.append(chunk);
      return true;
    });
  } else if (response.body.size() > max_body) {
    out.truncated = true;
  } else {
    out.body = std::move(response.body);
  }
  if (out.truncated)
    std::string().swap(out.body);
  return out;
}

std::string McpService::DefaultModel(std::string_view tool) const {
  for (const Tool& t : tools_)
    if (t.name == tool)
      if (const json::Value* properties = t.input_schema.find("properties"))
        if (const json::Value* model = properties->find("model"))
          return model->member_str("default");
  return {};
}

json::Value McpService::RunModelle(const json::Value& args,
                                   const auth::Identity& who,
                                   const HttpRequest& outer) const {
  const std::string filter = ArgString(args, "modalitaet", false);
  if (!filter.empty()) {
    static constexpr std::string_view kKinds[] = {
        "text", "bild", "video", "stimme", "musik", "3d", "hochskalieren"};
    if (std::find(std::begin(kKinds), std::end(kKinds), filter) ==
        std::end(kKinds))
      throw InvalidParams(
          "arguments.modalitaet must be one of text, bild, video, stimme, "
          "musik, 3d, hochskalieren");
  }
  const InnerAnswer answer = Inner(outer, "GET", "/v1/models");
  if (answer.status >= 400)
    return HttpFailure(answer);
  const std::optional<json::Value> body = JsonOf(answer);
  const json::Value* data = body.has_value() ? body->find("data") : nullptr;
  if (data == nullptr || !data->is_array())
    return UnexpectedAnswer(answer);
  // Only the models the caller may use (Rights::modelle); the gate hid the
  // worker command lines already.
  const bool all_models = who.admin() || who.trusted();
  json::Value list = json::Value::array();
  for (const json::Value& model : data->items()) {
    const std::string id = model.member_str("id");
    if (id.empty() || (!all_models && !who.rechte.AllowsModel(id)))
      continue;
    const std::string modality = GermanModality(model.member_str("modality"));
    if (!filter.empty() && modality != filter)
      continue;
    json::Value entry = json::Value::object();
    entry["id"] = id;
    entry["modalitaet"] = modality;
    const json::Value* loaded = model.find("loaded");
    entry["geladen"] = loaded != nullptr && loaded->as_bool();
    const bool remote = model.find("remote") != nullptr ||
                        model.member_str("placement") == "remote";
    entry["ort"] = remote ? "partner" : "lokal";
    list.push_back(std::move(entry));
  }
  json::Value structured = json::Value::object();
  structured["modelle"] = std::move(list);
  return ToolResult(std::move(structured));
}

json::Value McpService::RunChat(const json::Value& args,
                                const HttpRequest& outer) const {
  const std::string nachricht = ArgString(args, "nachricht", true);
  const std::string system = ArgString(args, "system", false);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("chat");
  const bool denken = ArgBool(args, "denken").value_or(false);
  const bool as_json = ArgBool(args, "json").value_or(false);
  const auto max_tokens = ArgInt(args, "max_tokens", 1, 1LL << 31);
  const auto temperature = ArgNumber(args, "temperature", 0.0);

  json::Value messages = json::Value::array();
  const auto message = [](std::string role, json::Value content) {
    json::Value m = json::Value::object();
    m["role"] = std::move(role);
    m["content"] = std::move(content);
    return m;
  };
  if (!system.empty())
    messages.push_back(message("system", json::Value(system)));
  if (const json::Value* verlauf = Arg(args, "verlauf")) {
    if (!verlauf->is_array())
      throw InvalidParams("arguments.verlauf must be an array");
    for (const json::Value& turn : verlauf->items()) {
      if (!turn.is_object())
        throw InvalidParams("arguments.verlauf[] must be {rolle, text}");
      const std::string rolle = turn.member_str("rolle");
      if (rolle != "user" && rolle != "assistant")
        throw InvalidParams(
            "arguments.verlauf[].rolle must be user or assistant");
      const json::Value* text = turn.find("text");
      if (text == nullptr || !text->is_string())
        throw InvalidParams("arguments.verlauf[].text must be a string");
      messages.push_back(message(rolle, json::Value(text->str())));
    }
  }
  // The user turn: text alone, or text plus image parts (vision models).
  // An Ablage path is read through the gate (own files only) and sent as
  // a data URL; the worker cannot fetch router paths itself.
  json::Value user_content;
  const json::Value* bilder = Arg(args, "bilder");
  // The type first: size() is 0 for a string, which must not pass as "no
  // images" (ultra review #16, finding 4).
  if (bilder != nullptr && !bilder->is_array())
    throw InvalidParams("arguments.bilder must be an array of strings");
  if (bilder != nullptr && bilder->size() > 0) {
    json::Value parts = json::Value::array();
    json::Value text_part = json::Value::object();
    text_part["type"] = "text";
    text_part["text"] = nachricht;
    parts.push_back(std::move(text_part));
    std::size_t index = 0;
    std::size_t total = 0;  // the images' bytes so far (kChatImagesLimit)
    const auto too_large = [](const std::string& where) {
      return InvalidParams(where +
                           ": the images are larger than 20 MB together "
                           "(send smaller or fewer images)");
    };
    for (const json::Value& bild : bilder->items()) {
      const std::string where =
          "arguments.bilder[" + std::to_string(index++) + "]";
      if (!bild.is_string())
        throw InvalidParams(where + " must be a string");
      std::string url = bild.str();
      if (IsAblagePath(url)) {
        // ReadMedia as for the media tools (empty file, type without
        // parameters), capped at what is left of the 20 MB (ultra review
        // #16, finding 6).
        Media media = ReadMedia(outer, url, where, kChatImagesLimit - total,
                                too_large(where).what());
        if (media.failure.has_value())
          return std::move(*media.failure);
        total += media.bytes.size();
        url = DataUrlOf(media);
      } else if (url.starts_with("data:")) {
        // The decoded size, about 3/4 of the base64 text.
        total += (url.size() - std::min(url.size(), url.find(',') + 1)) / 4 * 3;
        if (total > kChatImagesLimit)
          throw too_large(where);
      } else {
        throw InvalidParams(
            where + " must be /v1/jobs/<id>/files/<name> or a data: URL");
      }
      json::Value image = json::Value::object();
      json::Value ref = json::Value::object();
      ref["url"] = std::move(url);
      image["type"] = "image_url";
      image["image_url"] = std::move(ref);
      parts.push_back(std::move(image));
    }
    user_content = std::move(parts);
  } else {
    user_content = nachricht;
  }
  messages.push_back(message("user", std::move(user_content)));

  json::Value body = json::Value::object();
  body["model"] = model;
  body["messages"] = std::move(messages);
  body["stream"] = false;
  json::Value kwargs = json::Value::object();
  kwargs["enable_thinking"] = denken;
  body["chat_template_kwargs"] = std::move(kwargs);
  if (max_tokens.has_value())
    body["max_tokens"] = *max_tokens;
  if (temperature.has_value())
    body["temperature"] = *temperature;
  if (as_json) {
    json::Value format = json::Value::object();
    format["type"] = "json_object";
    body["response_format"] = std::move(format);
  }
  const InnerAnswer answer =
      Inner(outer, "POST", "/v1/chat/completions", {}, body.dump());
  if (answer.status >= 400)
    return HttpFailure(answer);
  const std::optional<json::Value> reply = JsonOf(answer);
  const json::Value* choices =
      reply.has_value() ? reply->find("choices") : nullptr;
  if (choices == nullptr || !choices->is_array() || choices->size() == 0)
    return UnexpectedAnswer(answer);
  const json::Value& choice = choices->items()[0];
  const json::Value* msg = choice.find("message");
  std::string text;
  std::string gedanken;
  if (msg != nullptr) {
    if (const json::Value* content = msg->find("content")) {
      if (content->is_string()) {
        text = content->str();
      } else if (content->is_array()) {
        for (const json::Value& part : content->items())
          if (part.member_str("type") == "text")
            text += part.member_str("text");
      }
    }
    gedanken = msg->member_str("reasoning_content");
  }
  // A worker that leaves the thinking in the text: split it off.
  if (gedanken.empty() && text.starts_with("<think>")) {
    if (const auto end = text.find("</think>"); end != std::string::npos) {
      gedanken = std::string(Trim(text.substr(7, end - 7)));
      text = std::string(Trim(text.substr(end + 8)));
    }
  }
  json::Value structured = json::Value::object();
  structured["text"] = text;
  if (!gedanken.empty())
    structured["gedanken"] = gedanken;
  structured["model"] =
      reply->member_str("model").empty() ? model : reply->member_str("model");
  json::Value usage = json::Value::object();
  if (const json::Value* u = reply->find("usage");
      u != nullptr && u->is_object()) {
    usage["prompt_tokens"] = NumberOf(*u, "prompt_tokens");
    usage["completion_tokens"] = NumberOf(*u, "completion_tokens");
  }
  structured["usage"] = std::move(usage);
  if (!choice.member_str("finish_reason").empty())
    structured["finish_reason"] = choice.member_str("finish_reason");
  return ToolResult(std::move(structured));
}

json::Value McpService::RunAuftragStatus(const json::Value& args,
                                         const HttpRequest& outer) const {
  const std::string id = ArgSegment(args, "auftrag_id", true);
  const InnerAnswer answer = Inner(outer, "GET", "/v1/jobs/" + id);
  if (answer.status >= 400)
    return HttpFailure(answer);
  const std::optional<json::Value> view = JsonOf(answer);
  if (!view.has_value() || view->member_str("id").empty())
    return UnexpectedAnswer(answer);
  return ToolResult(MapJob(*view, true));
}

json::Value McpService::RunAuftragListe(const json::Value& args,
                                        const HttpRequest& outer) const {
  const std::string status = ArgString(args, "status", false);
  const std::string art = ArgString(args, "art", false);
  const std::string suche = ArgString(args, "suche", false);
  const long long limit = ArgInt(args, "limit", 1, 50).value_or(20);
  static constexpr std::string_view kStatus[] = {
      "queued", "in_progress", "completed", "failed", "cancelled"};
  if (!status.empty() && std::find(std::begin(kStatus), std::end(kStatus),
                                   status) == std::end(kStatus))
    throw InvalidParams(
        "arguments.status must be one of queued, in_progress, "
        "completed, failed, cancelled");
  static constexpr std::string_view kKinds[] = {"image", "music", "speech",
                                                "video", "other"};
  if (!art.empty() &&
      std::find(std::begin(kKinds), std::end(kKinds), art) == std::end(kKinds))
    throw InvalidParams(
        "arguments.art must be one of image, music, speech, video, other");
  // The gate keeps a non-admin's own jobs only after the job store cut
  // its list: ask for the store's most (1000) and cut to `limit` here, so
  // other users' newer jobs do not push the caller's out (ultra review
  // #16, finding 2).
  std::string query = "limit=" + std::to_string(kJobListFetch);
  if (!status.empty())
    query += "&status=" + status;
  if (!art.empty())
    query += "&kind=" + art;
  if (!suche.empty())
    query += "&q=" + PercentEncode(suche);
  const InnerAnswer answer = Inner(outer, "GET", "/v1/jobs", query);
  if (answer.status >= 400)
    return HttpFailure(answer);
  const std::optional<json::Value> body = JsonOf(answer);
  const json::Value* data = body.has_value() ? body->find("data") : nullptr;
  if (data == nullptr || !data->is_array())
    return UnexpectedAnswer(answer);
  json::Value list = json::Value::array();
  for (const json::Value& job : data->items()) {
    if (list.size() >= static_cast<std::size_t>(limit))
      break;
    list.push_back(MapJob(job, false));
  }
  json::Value structured = json::Value::object();
  structured["auftraege"] = std::move(list);
  return ToolResult(std::move(structured));
}

json::Value McpService::RunAuftragAbbrechen(const json::Value& args,
                                            const HttpRequest& outer) const {
  const std::string id = ArgSegment(args, "auftrag_id", true);
  const bool loeschen = ArgBool(args, "loeschen").value_or(false);
  // The state first (own jobs only, the gate answers 404 for others): a
  // finished job is never removed by accident.
  const InnerAnswer current = Inner(outer, "GET", "/v1/jobs/" + id);
  if (current.status >= 400)
    return HttpFailure(current);
  const std::optional<json::Value> view = JsonOf(current);
  if (!view.has_value() || view->member_str("id").empty())
    return UnexpectedAnswer(current);
  const std::string status = view->member_str("status");
  if (Finished(status) && !loeschen) {
    json::Value extra = json::Value::object();
    extra["auftrag_id"] = id;
    extra["status"] = status;
    return ToolFailure(409, "job_finished",
                       "Auftrag " + id + " ist schon " + status +
                           "; zum Löschen samt Dateien loeschen = true setzen "
                           "(job already finished; set loeschen to delete it)",
                       0, std::move(extra));
  }
  const InnerAnswer answer = Inner(outer, "DELETE", "/v1/jobs/" + id);
  if (answer.status >= 400)
    return HttpFailure(answer);
  const std::optional<json::Value> reply = JsonOf(answer);
  if (!reply.has_value())
    return UnexpectedAnswer(answer);
  json::Value structured = json::Value::object();
  structured["auftrag_id"] = id;
  const json::Value* deleted = reply->find("deleted");
  if (deleted != nullptr && deleted->as_bool()) {
    structured["status"] = status;
    structured["geloescht"] = true;
  } else {
    structured["status"] = reply->member_str("status").empty()
                               ? status
                               : reply->member_str("status");
    structured["geloescht"] = false;
  }
  return ToolResult(std::move(structured));
}

json::Value McpService::RunAblageLesen(const json::Value& args,
                                       const HttpRequest& outer) const {
  const std::string id = ArgSegment(args, "auftrag_id", true);
  std::string name = ArgSegment(args, "datei", false);
  const bool inhalt = ArgBool(args, "inhalt").value_or(false);
  const std::size_t limit = std::min(
      options_.inline_limit,
      static_cast<std::size_t>(
          ArgInt(args, "max_bytes", 1, 1LL << 40)
              .value_or(static_cast<long long>(options_.inline_limit))));
  // The job's file list names the first media file, type and size; the
  // gate answers 404 for another user's job.
  const InnerAnswer current = Inner(outer, "GET", "/v1/jobs/" + id);
  if (current.status >= 400)
    return HttpFailure(current);
  const std::optional<json::Value> view = JsonOf(current);
  if (!view.has_value() || view->member_str("id").empty())
    return UnexpectedAnswer(current);
  const json::Value files = FilesOf(*view);
  const auto media_kind = [](std::string_view type) -> std::string {
    if (type.starts_with("image/"))
      return "image";
    if (type.starts_with("audio/"))
      return "audio";
    if (type.starts_with("video/"))
      return "video";
    return "";
  };
  std::string content_type;
  long long bytes = -1;
  for (const json::Value& file : files.items()) {
    const std::string file_name = file.member_str("name");
    if (name.empty()) {
      if (media_kind(file.member_str("content_type")).empty())
        continue;
      name = file_name;
    } else if (file_name != name) {
      continue;
    }
    content_type = file.member_str("content_type");
    bytes = NumberOf(file, "bytes");
    break;
  }
  if (name.empty()) {
    json::Value extra = json::Value::object();
    extra["auftrag_id"] = id;
    extra["status"] = view->member_str("status");
    return ToolFailure(404, "file_not_found",
                       "Auftrag " + id +
                           " hat keine Bild-, Ton- oder "
                           "Videodatei (status " +
                           view->member_str("status") +
                           "; job has no media file yet)",
                       0, std::move(extra));
  }
  const std::string path = "/v1/jobs/" + id + "/files/" + name;
  const std::string link = options_.self_name + path;
  const std::string kind = media_kind(content_type);
  const bool inline_kind = kind == "image" || kind == "audio";
  // Fetch when the content is wanted and may fit, or when the list did
  // not know the file (then its answer gives type and size).
  const bool fetch =
      (inhalt && inline_kind &&
       (bytes < 0 || static_cast<std::size_t>(bytes) <= limit)) ||
      bytes < 0;
  std::string data;
  bool embedded = false;
  if (fetch) {
    // Never more than the inline cap ([router] mcp-inline-mb): a larger
    // file stops in the body callback and is answered as a link.
    const InnerAnswer file = Inner(outer, "GET", path, {}, {}, {}, limit);
    if (file.status >= 400)
      return HttpFailure(file);
    if (content_type.empty())
      content_type = file.content_type;
    bytes = file.truncated ? -1 : static_cast<long long>(file.body.size());
    if (inhalt && !file.truncated && !media_kind(content_type).empty() &&
        media_kind(content_type) != "video" && file.body.size() <= limit) {
      data = comfy::Base64Encode(file.body);
      embedded = true;
    }
  }
  json::Value structured = json::Value::object();
  structured["auftrag_id"] = id;
  structured["name"] = name;
  structured["url"] = link;
  structured["content_type"] = content_type;
  if (bytes >= 0)
    structured["bytes"] = bytes;
  structured["eingebettet"] = embedded;
  json::Value block = json::Value::object();
  if (embedded) {
    block["type"] = media_kind(content_type);  // image | audio
    block["data"] = std::move(data);
    block["mimeType"] = content_type;
  } else {
    block["type"] = "resource_link";
    block["uri"] = link;
    block["name"] = name;
    if (!content_type.empty())
      block["mimeType"] = content_type;
    if (bytes >= 0)
      block["size"] = bytes;
  }
  std::vector<json::Value> extra;
  extra.push_back(std::move(block));
  return ToolResult(std::move(structured), std::move(extra));
}

// --- media job tools (Commit 3) -------------------------------------------

McpService::Media McpService::ReadMedia(const HttpRequest& outer,
                                        const std::string& value,
                                        const std::string& field,
                                        std::size_t limit,
                                        const std::string& too_large) const {
  const auto refuse = [&field, &too_large]() {
    return InvalidParams(too_large.empty()
                             ? field +
                                   " is larger than 20 MB (use a smaller or "
                                   "shorter file)"
                             : too_large);
  };
  Media media;
  if (IsAblagePath(value)) {
    // Through the gate: another user's job is 404, a missing file too.
    // Read at most `limit`: a longer answer stops in the body callback.
    InnerAnswer file = Inner(outer, "GET", value, {}, {}, {}, limit);
    if (file.status >= 400) {
      media.failure = HttpFailure(file);
      return media;
    }
    if (file.truncated)
      throw refuse();
    media.bytes = std::move(file.body);
    media.content_type =
        file.content_type.empty()
            ? std::string("application/octet-stream")
            : file.content_type.substr(0, file.content_type.find(';'));
    media.name = value.substr(value.rfind('/') + 1);
  } else {
    // A data URL's size from its base64 text (3 bytes per 4 characters,
    // padding aside) before it is decoded.
    if (const auto comma = value.find(',');
        value.starts_with("data:") && comma != std::string::npos &&
        (value.size() - comma - 1) / 4 * 3 > limit + 2)
      throw refuse();
    auto data = ParseDataUrl(value);
    if (!data.has_value())
      throw InvalidParams(field +
                          " must be /v1/jobs/<id>/files/<name> or a base64 "
                          "data: URL");
    media.bytes = std::move(data->first);
    media.content_type = std::move(data->second);
  }
  if (media.bytes.empty())
    throw InvalidParams(field + " is an empty file");
  if (media.bytes.size() > limit)
    throw refuse();
  return media;
}

json::Value McpService::SubmitJob(
    const HttpRequest& outer, const std::string& path, const json::Value& body,
    const std::string& raw_body, const std::string& content_type,
    const std::string& model, std::optional<long long> vorrang,
    json::Value metadata) const {
  json::Value request = json::Value::object();
  request["method"] = "POST";
  request["path"] = path;
  if (!raw_body.empty()) {
    request["body_base64"] = comfy::Base64Encode(raw_body);
    request["content_type"] = content_type;
  } else {
    request["body"] = body;
  }
  json::Value submit = json::Value::object();
  submit["request"] = std::move(request);
  if (vorrang.has_value() && *vorrang > 0)
    submit["priority"] = *vorrang;
  submit["metadata"] = std::move(metadata);
  std::vector<std::pair<std::string, std::string>> extra;
  if (vorrang.has_value())
    extra.emplace_back("X-Gufo-Priority", std::to_string(*vorrang));
  const InnerAnswer answer =
      Inner(outer, "POST", "/v1/jobs", {}, submit.dump(), std::move(extra));
  if (answer.status >= 400)
    return HttpFailure(answer);
  const std::optional<json::Value> view = JsonOf(answer);
  if (!view.has_value() || view->member_str("id").empty())
    return UnexpectedAnswer(answer);
  const std::string id = view->member_str("id");
  json::Value structured = json::Value::object();
  structured["auftrag_id"] = id;
  structured["status"] = view->member_str("status").empty()
                             ? std::string("queued")
                             : view->member_str("status");
  structured["url"] = "/v1/jobs/" + id;
  std::string modell;
  if (const json::Value* request_view = view->find("request"))
    modell = request_view->member_str("model");
  structured["modell"] = modell.empty() ? model : modell;
  if (const json::Value* position = view->find("position");
      position != nullptr && position->is_number())
    structured["position"] = static_cast<long long>(position->as_double());
  if (const json::Value* flag = view->find("progress_estimated");
      flag != nullptr && flag->is_bool())
    structured["geschaetzt"] = flag->as_bool();
  // The text mirror names the next steps for a client without
  // structured content.
  json::Value content = json::Value::array();
  content.push_back(TextBlock("Auftrag " + id + " angenommen (Status " +
                              structured.member_str("status") +
                              "), Stand mit auftrag_status, Ergebnis mit "
                              "ablage_lesen. Job accepted.\n" +
                              structured.dump()));
  json::Value result = json::Value::object();
  result["content"] = std::move(content);
  result["structuredContent"] = std::move(structured);
  return result;
}

json::Value McpService::RunBildErzeugen(const json::Value& args,
                                        const HttpRequest& outer) const {
  // pages/bild/index.html: POST /v1/jobs around /v1/images/generations
  // {model, prompt, size, steps?, seed, response_format b64_json, loras?,
  // gufo {negative_prompt?}} (negative_prompt is the Qwen-Image "gufo"
  // extension, src/models/qwen_image_21/request.cpp).
  const std::string prompt = ArgString(args, "prompt", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("bild_erzeugen");
  const std::string negativ = ArgString(args, "negativ", false);
  const std::string size = SizeArg(args, 32, 4LL << 20);
  const auto schritte = ArgInt(args, "schritte", 1, 100);
  const auto seed = ArgInt(args, "seed", 0, 4294967295LL);
  const auto anzahl = ArgInt(args, "anzahl", 1, 4);
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);
  json::Value body = json::Value::object();
  body["model"] = model;
  body["prompt"] = prompt;
  if (!size.empty())
    body["size"] = size;
  if (schritte.has_value())
    body["steps"] = *schritte;
  if (seed.has_value())
    body["seed"] = *seed;
  if (anzahl.has_value() && *anzahl > 1)
    body["n"] = *anzahl;
  body["response_format"] = "b64_json";
  if (const json::Value* lora = Arg(args, "lora")) {
    if (!lora->is_array())
      throw InvalidParams("arguments.lora must be an array of {name, staerke}");
    json::Value loras = json::Value::array();
    for (const json::Value& item : lora->items()) {
      if (!item.is_object() || item.member_str("name").empty())
        throw InvalidParams("arguments.lora[] needs a name");
      json::Value entry = json::Value::object();
      entry["name"] = item.member_str("name");
      const json::Value* staerke = item.find("staerke");
      if (staerke != nullptr && !staerke->is_null() && !staerke->is_number())
        throw InvalidParams("arguments.lora[].staerke must be a number");
      entry["scale"] = staerke != nullptr && staerke->is_number()
                           ? staerke->as_double()
                           : 1.0;
      loras.push_back(std::move(entry));
    }
    if (loras.size() > 0)
      body["loras"] = std::move(loras);
  }
  if (!Trim(negativ).empty()) {
    json::Value gufo = json::Value::object();
    gufo["negative_prompt"] = negativ;
    body["gufo"] = std::move(gufo);
  }
  json::Value metadata = MetadataFor(
      "bild", args, TitelArg(args, model + " · " + Short(prompt, 60)), model);
  metadata["prompt"] = Short(prompt, 4000);
  if (!size.empty())
    metadata["groesse"] = size;
  if (schritte.has_value())
    metadata["schritte"] = *schritte;
  return SubmitJob(outer, "/v1/images/generations", body, {}, {}, model,
                   vorrang, std::move(metadata));
}

json::Value McpService::RunBildBearbeiten(const json::Value& args,
                                          const HttpRequest& outer) const {
  // pages/bild/index.html (editing): multipart /v1/images/edits with the
  // parts model, prompt, size, steps?, seed, response_format, image[]
  // (references), init_image + mask (+ gufo.strength) for a start image
  // with a mask or a partial strength, loras (JSON), gufo.negative_prompt.
  const std::string prompt = ArgString(args, "prompt", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("bild_bearbeiten");
  const json::Value* bilder = Arg(args, "bilder");
  if (bilder == nullptr || !bilder->is_array() || bilder->size() == 0)
    throw InvalidParams(
        "arguments.bilder must be a non-empty array of strings");
  if (bilder->size() > 10)
    throw InvalidParams("arguments.bilder takes at most 10 images");
  const std::string maske = ArgString(args, "maske", false);
  // The image worker takes gufo.strength 0.01-1 (qwen_image_21/request.cpp);
  // 0 was offered here and failed as a job (2.2.29).
  const auto staerke = ArgNumber(args, "staerke", 0.01);
  if (staerke.has_value() && *staerke > 1.0)
    throw InvalidParams("arguments.staerke must be between 0.01 and 1");
  const std::string negativ = ArgString(args, "negativ", false);
  const std::string size = SizeArg(args, 32, 4LL << 20);
  const auto schritte = ArgInt(args, "schritte", 1, 100);
  const auto seed = ArgInt(args, "seed", 0, 4294967295LL);
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);

  std::vector<Media> images;
  std::size_t total = 0;
  std::size_t index = 0;
  for (const json::Value& bild : bilder->items()) {
    const std::string where =
        "arguments.bilder[" + std::to_string(index++) + "]";
    if (!bild.is_string())
      throw InvalidParams(where + " must be a string");
    Media media = ReadMedia(outer, bild.str(), where);
    if (media.failure.has_value())
      return std::move(*media.failure);
    total += media.bytes.size();
    images.push_back(std::move(media));
  }
  std::optional<Media> mask;
  if (!maske.empty()) {
    Media media = ReadMedia(outer, maske, "arguments.maske");
    if (media.failure.has_value())
      return std::move(*media.failure);
    total += media.bytes.size();
    mask = std::move(media);
  }
  if (total > kEditBytesLimit)
    throw InvalidParams("arguments.bilder (with maske) exceed 20 MB together");

  // The first image is the start image when a mask or a partial strength
  // applies to it (the page sends init_image then), else a reference.
  const bool init = mask.has_value() || (staerke.has_value() && *staerke < 1.0);
  std::vector<comfy::MultipartPart> parts;
  const auto field = [&parts](std::string name, std::string value) {
    comfy::MultipartPart part;
    part.name = std::move(name);
    part.data = std::move(value);
    parts.push_back(std::move(part));
  };
  const auto file = [&parts](std::string name, const Media& media,
                             std::string_view fallback) {
    comfy::MultipartPart part;
    part.name = std::move(name);
    part.filename = FileNameOf(media, fallback);
    part.content_type = media.content_type;
    part.data = media.bytes;
    parts.push_back(std::move(part));
  };
  field("model", model);
  field("prompt", prompt);
  if (!size.empty())
    field("size", size);
  else if (init)
    field("size", "auto");  // the start image's size (as the page sends it)
  if (schritte.has_value())
    field("steps", std::to_string(*schritte));
  if (seed.has_value())
    field("seed", std::to_string(*seed));
  field("response_format", "b64_json");
  for (std::size_t i = 0; i < images.size(); ++i) {
    if (i == 0 && init)
      file("init_image", images[i], "start");
    else
      file("image[]", images[i], "bild-" + std::to_string(i + 1));
  }
  if (mask.has_value())
    file("mask", *mask, "maske");
  if (staerke.has_value() && *staerke < 1.0)
    field("gufo.strength", std::to_string(*staerke));
  if (!Trim(negativ).empty())
    field("gufo.negative_prompt", negativ);
  const std::string boundary = "gufo-mcp-" + auth::RandomHex(12);
  const std::string raw = comfy::BuildMultipart(parts, boundary);
  json::Value metadata = MetadataFor(
      "bild", args, TitelArg(args, model + " · " + Short(prompt, 60)), model);
  metadata["prompt"] = Short(prompt, 4000);
  metadata["bilder"] = static_cast<long long>(images.size());
  if (mask.has_value())
    metadata["maske"] = true;
  return SubmitJob(outer, "/v1/images/edits", json::Value(), raw,
                   "multipart/form-data; boundary=" + boundary, model, vorrang,
                   std::move(metadata));
}

json::Value McpService::RunVideoErzeugen(const json::Value& args,
                                         const HttpRequest& outer) const {
  // pages/video/index.html anfrageBauen(): one JSON body per model family
  // around POST /v1/videos: H3 {model, prompt, seconds, size 512x512,
  // gufo {preset, seed}, first_frame?, last_frame?, audio_reference?};
  // WAN 2.2 {model, prompt, seconds, size, gufo {steps, seed, guidance?,
  // negative_prompt?}, first_frame?}; Uni3C {model, prompt, seconds, size
  // 832x480, gufo {steps 4, seed}, first_frame}; InfiniteTalk {model,
  // prompt, size 832x480, gufo {steps 4, seed, talk {audio [data url]}},
  // first_frame} (the length comes from the audio); LongCat-Video-Avatar
  // the same with gufo.steps 1..8 (default 4).
  const std::string prompt = ArgString(args, "prompt", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("video_erzeugen");
  const bool fun_camera = model == "wan2.2-fun-camera-5b";
  const bool fastwan = model.starts_with("fastwan");
  const bool wan = (model.starts_with("wan2.2") && !fun_camera) || fastwan;
  const bool cam = model == "wan2.1-uni3c" || fun_camera;
  const bool longcat = model == "longcat-avatar-1.6";
  const bool talk = model == "wan2.1-infinitetalk-14b" || longcat;
  const bool h3 = !wan && !cam && !talk;
  const std::string startbild = ArgString(args, "startbild", false);
  const std::string endbild = ArgString(args, "endbild", false);
  const std::string ton = ArgString(args, "ton", false);
  const auto sekunden = ArgNumber(args, "sekunden", 1.0);
  const std::string size = SizeArg(args, 16, 0);
  const auto schritte = ArgInt(args, "schritte", 1, 200);
  const std::string qualitaet =
      ArgEnum(args, "qualitaet", {"genau", "schnell", "schnellste"}, "genau");
  const auto guidance = ArgNumber(args, "guidance", 0.0);
  const std::string negativ = ArgString(args, "negativ", false);
  const auto seed = ArgInt(args, "seed", 0, 4294967295LL);
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);
  const std::string kamera = ArgEnum(
      args, "kamera",
      {"static", "orbit_left", "orbit_right", "dolly_in", "dolly_out",
       "zoom_in", "zoom_out", "pan_left", "pan_right", "tilt_up", "tilt_down",
       "truck_left", "truck_right", "crane_up", "crane_down"},
      "static");
  if (kamera != "static" && !cam)
    throw InvalidParams("arguments.kamera: only camera models take a move");
  // The limits the pages state (de.ini [faehigkeiten]).
  if (!endbild.empty() && !h3)
    throw InvalidParams(
        "arguments.endbild: only minimax-h3 takes an end frame");
  if (!ton.empty() && (wan || cam))
    throw InvalidParams("arguments.ton: " + model + " takes no audio");
  if ((cam || talk) && startbild.empty())
    throw InvalidParams("arguments.startbild is required for " + model);
  if (talk && ton.empty())
    throw InvalidParams("arguments.ton is required for " + model);
  if (sekunden.has_value()) {
    if ((wan || cam) && *sekunden > 5.0)
      throw InvalidParams("arguments.sekunden: " + model + " takes at most 5");
    if (h3 && *sekunden > 14.375)
      throw InvalidParams("arguments.sekunden: minimax-h3 takes at most 14");
  }

  json::Value gufo = json::Value::object();
  json::Value body = json::Value::object();
  body["model"] = model;
  body["prompt"] = prompt;
  if (h3) {
    body["seconds"] = sekunden.value_or(5.0);
    body["size"] = size.empty() ? std::string("512x512") : size;
    gufo["preset"] = qualitaet == "schnell"      ? "fast"
                     : qualitaet == "schnellste" ? "aggressive"
                                                 : "exact";
  } else if (wan) {
    body["seconds"] = sekunden.value_or(5.0);
    body["size"] = size.empty() ? std::string("480x480") : size;
    // FastWan: the server picks 3 steps without guidance when left open.
    if (schritte.has_value() || !fastwan)
      gufo["steps"] = schritte.value_or(20);
    if (guidance.has_value())
      gufo["guidance"] = *guidance;
    if (!Trim(negativ).empty())
      gufo["negative_prompt"] = negativ;
  } else if (cam) {
    body["seconds"] = sekunden.value_or(5.0);
    body["size"] = "832x480";
    gufo["steps"] = fun_camera ? schritte.value_or(30) : 4;
    if (kamera != "static")
      gufo["camera"] = json::parse(R"({"type":")" + kamera + R"("})");
  } else if (longcat) {
    body["size"] = "832x480";
    gufo["steps"] = std::min<long long>(schritte.value_or(4), 8);
  } else {
    body["size"] = "832x480";
    gufo["steps"] = 4;
  }
  if (seed.has_value())
    gufo["seed"] = *seed;
  if (!startbild.empty()) {
    Media media = ReadMedia(outer, startbild, "arguments.startbild");
    if (media.failure.has_value())
      return std::move(*media.failure);
    body["first_frame"] = DataUrlOf(media);
  }
  if (!endbild.empty()) {
    Media media = ReadMedia(outer, endbild, "arguments.endbild");
    if (media.failure.has_value())
      return std::move(*media.failure);
    body["last_frame"] = DataUrlOf(media);
  }
  if (!ton.empty()) {
    Media media = ReadMedia(outer, ton, "arguments.ton");
    if (media.failure.has_value())
      return std::move(*media.failure);
    if (talk) {
      json::Value audio = json::Value::array();
      audio.push_back(DataUrlOf(media));
      json::Value talk_ext = json::Value::object();
      talk_ext["audio"] = std::move(audio);
      gufo["talk"] = std::move(talk_ext);
    } else {
      body["audio_reference"] = DataUrlOf(media);
    }
  }
  body["gufo"] = std::move(gufo);
  json::Value metadata = MetadataFor(
      "video", args, TitelArg(args, model + " · " + Short(prompt, 60)), model);
  metadata["prompt"] = Short(prompt, 4000);
  if (body.find("seconds") != nullptr)
    metadata["dauer"] = *body.find("seconds");
  metadata["groesse"] = body.member_str("size");
  metadata["startbild"] = !startbild.empty();
  metadata["endbild"] = !endbild.empty();
  metadata["ton"] = !ton.empty();
  if (h3)
    metadata["qualitaet"] = (*body.find("gufo")).member_str("preset");
  return SubmitJob(outer, "/v1/videos", body, {}, {}, model, vorrang,
                   std::move(metadata));
}

json::Value McpService::RunStimme(const json::Value& args,
                                  const HttpRequest& outer) const {
  // pages/stimme/index.html: POST /v1/audio/speech {model, input, seed,
  // voice, language?, instructions?, speed?, reference_audio (raw base64),
  // reference_text?, response_format} (server.md "POST /v1/audio/speech").
  const std::string text = ArgString(args, "text", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("stimme");
  std::string stimme = ArgString(args, "stimme", false);
  const std::string sprache = ArgString(args, "sprache", false);
  // 2.2.29: /v1/audio/speech answers 400 to any speed but 1.0 and to any
  // response_format but wav/pcm (audio_tts_api.cpp), so the tool no longer
  // offers tempo or mp3; a call that still sends them fails here, before a
  // job is queued, instead of as a failed job.
  const auto tempo = ArgNumber(args, "tempo", 0.0);
  if (tempo.has_value() && *tempo != 1.0)
    throw InvalidParams("arguments.tempo: speech runs at speed 1 only");
  const std::string beschreibung = ArgString(args, "beschreibung", false);
  const std::string probe = ArgString(args, "probe", false);
  const std::string wortlaut = ArgString(args, "wortlaut", false);
  const std::string format = ArgEnum(args, "format", {"wav"}, "wav");
  const auto seed = ArgInt(args, "seed", 0, 4294967295LL);
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);
  if (model == "fish-drama-3" && !probe.empty() && Trim(wortlaut).empty())
    throw InvalidParams(
        "arguments.wortlaut is required with a probe for fish-drama-3");
  if (model == "qwen3-tts-voicedesign" && Trim(beschreibung).empty())
    throw InvalidParams(
        "arguments.beschreibung is required for qwen3-tts-voicedesign");
  json::Value body = json::Value::object();
  body["model"] = model;
  body["input"] = text;
  if (model == "qwen3-tts-voicedesign")
    stimme = "voice-design";
  else if (stimme.empty() && !probe.empty())
    stimme = "voice-clone";
  if (!stimme.empty())
    body["voice"] = stimme;
  if (!sprache.empty())
    body["language"] = sprache;
  if (!Trim(beschreibung).empty())
    body["instructions"] = beschreibung;
  if (seed.has_value())
    body["seed"] = *seed;
  if (!probe.empty()) {
    Media media = ReadMedia(outer, probe, "arguments.probe");
    if (media.failure.has_value())
      return std::move(*media.failure);
    body["reference_audio"] = comfy::Base64Encode(media.bytes);
    if (!Trim(wortlaut).empty())
      body["reference_text"] = wortlaut;
  }
  body["response_format"] = format;
  json::Value metadata = MetadataFor(
      "stimme", args,
      TitelArg(args, model + " · " + (stimme.empty() ? "default" : stimme) +
                         " · " + Short(text, 40)),
      model);
  metadata["prompt"] = Short(text, 4000);
  metadata["stimme"] = stimme.empty() ? std::string("default") : stimme;
  metadata["sprache"] = sprache.empty() ? std::string("auto") : sprache;
  return SubmitJob(outer, "/v1/audio/speech", body, {}, {}, model, vorrang,
                   std::move(metadata));
}

json::Value McpService::RunMusik(const json::Value& args,
                                 const HttpRequest& outer) const {
  // pages/musik/index.html: POST /v1/audio/music {model, prompt, lyrics,
  // seed, task text2music, duration, response_format, bitrate_kbps?}
  // (server.md "POST /v1/audio/music").
  const std::string stil = ArgString(args, "stil", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("musik");
  std::string liedtext = ArgString(args, "liedtext", false);
  if (Trim(liedtext).empty())
    liedtext = "[Instrumental]";
  const auto sekunden = ArgNumber(args, "sekunden", 1.0);
  if (sekunden.has_value() && *sekunden > 600.0)
    throw InvalidParams("arguments.sekunden must be between 1 and 600");
  const std::string format = ArgEnum(args, "format", {"wav", "mp3"}, "wav");
  const auto seed = ArgInt(args, "seed", 0, 4294967295LL);
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);
  json::Value body = json::Value::object();
  body["model"] = model;
  body["prompt"] = stil;
  body["lyrics"] = liedtext;
  body["task"] = "text2music";
  body["duration"] = sekunden.value_or(30.0);
  if (seed.has_value())
    body["seed"] = *seed;
  body["response_format"] = format;
  if (format != "wav")
    body["bitrate_kbps"] = 192;
  json::Value metadata = MetadataFor(
      "musik", args,
      TitelArg(args,
               std::to_string(static_cast<long long>(sekunden.value_or(30.0))) +
                   " s · " + Short(stil, 60)),
      model);
  metadata["prompt"] = Short(stil, 4000);
  metadata["liedtext"] = Short(liedtext, 4000);
  metadata["dauer"] = *body.find("duration");
  metadata["format"] = format;
  return SubmitJob(outer, "/v1/audio/music", body, {}, {}, model, vorrang,
                   std::move(metadata));
}

json::Value McpService::RunObjekt3d(const json::Value& args,
                                    const HttpRequest& outer) const {
  // pages/objekt/index.html: POST /v1/3d/generations {model, image (data
  // URL) or images (TRELLIS.2 views), steps, seed, resolution, max_faces,
  // preview, texture?/guidance?, multi_mode?}
  // (server.md "POST /v1/3d/generations").
  const std::string bild = ArgString(args, "bild", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("objekt_3d");
  const auto schritte = ArgInt(args, "schritte", 1, 200);
  const auto guidance = ArgNumber(args, "guidance", 1.0);
  if (guidance.has_value() && *guidance > 15.0)
    throw InvalidParams("arguments.guidance must be between 1 and 15");
  const auto seed = ArgInt(args, "seed", 0, 4294967295LL);
  const auto aufloesung = ArgInt(args, "aufloesung", 256, 2048);
  if (aufloesung.has_value() && *aufloesung != 256 && *aufloesung != 384 &&
      *aufloesung != 512 && *aufloesung != 1024 && *aufloesung != 1536 &&
      *aufloesung != 2048)
    throw InvalidParams(
        "arguments.aufloesung must be 256, 384, 512, 1024, 1536 or 2048");
  // TRELLIS.2 texture: metallic_scale (kein_metall = 0, metall = 0..1).
  const auto kein_metall = ArgBool(args, "kein_metall");
  const auto metall = ArgNumber(args, "metall", 0.0);
  if (metall.has_value() && *metall > 1.0)
    throw InvalidParams("arguments.metall must be between 0 and 1");
  if (metall.has_value() && kein_metall.has_value())
    throw InvalidParams("arguments: kein_metall or metall, not both");
  std::optional<double> metallic_scale = metall;
  if (kein_metall.value_or(false))
    metallic_scale = 0.0;
  // Hunyuan3D-2mv: the views by side (object generation worker).
  const bool werk = IsShapeOnObjectGeneration(model);
  static constexpr std::pair<const char*, const char*> kMvSeiten[] = {
      {"ansicht_links", "view_left"},
      {"ansicht_rechts", "view_right"},
      {"ansicht_hinten", "view_back"}};
  for (const auto& [arg, field] : kMvSeiten) {
    (void)field;
    if (!ArgString(args, arg, false).empty() && !werk)
      throw InvalidParams(std::string("arguments.") + arg +
                          " is for hunyuan3d-2mv only");
  }
  // TRELLIS.2: further views of the same object (the worker checks the
  // model's limit and answers 400 for models with one image).
  const json::Value* weitere = Arg(args, "weitere_ansichten");
  if (weitere != nullptr && !weitere->is_null() && !weitere->is_array())
    throw InvalidParams("arguments.weitere_ansichten must be an array of strings");
  if (weitere != nullptr && weitere->is_array() && weitere->size() > 3)
    throw InvalidParams("arguments.weitere_ansichten takes at most 3 images");
  if (weitere != nullptr && weitere->is_array())
    for (const json::Value& ansicht : weitere->items())
      if (!ansicht.is_string() || ansicht.str().empty())
        throw InvalidParams(
            "arguments.weitere_ansichten must be an array of strings");
  const std::string multi_modus = ArgString(args, "multi_modus", false);
  if (!multi_modus.empty() && multi_modus != "stochastic" &&
      multi_modus != "multidiffusion")
    throw InvalidParams(
        "arguments.multi_modus must be stochastic or multidiffusion");
  const auto max_dreiecke = ArgInt(args, "max_dreiecke", 0, 100000000LL);
  const auto textur = ArgBool(args, "textur");
  const auto druckfertig = ArgBool(args, "druckfertig");
  const auto augenhoehe = ArgNumber(args, "druck_augenhoehe_mm", 1.0);
  const auto hoehe = ArgNumber(args, "druck_hoehe_mm", 1.0);
  if ((augenhoehe.has_value() && *augenhoehe > 2000.0) ||
      (hoehe.has_value() && *hoehe > 2000.0))
    throw InvalidParams("arguments.druck_*_mm must be between 1 and 2000");
  if (augenhoehe.has_value() && hoehe.has_value())
    throw InvalidParams(
        "arguments: druck_augenhoehe_mm or druck_hoehe_mm, not both");
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);
  if (werk) {
    // The object generation route takes no further fields at the top
    // (400): no preview, no print pass, no TRELLIS.2 options.
    if (weitere != nullptr && weitere->is_array() && weitere->size() > 0)
      throw InvalidParams(
          "arguments.weitere_ansichten: hunyuan3d-2mv takes "
          "ansicht_links / ansicht_rechts / ansicht_hinten");
    if (!multi_modus.empty() || textur.has_value() ||
        metallic_scale.has_value())
      throw InvalidParams(
          "arguments: multi_modus, textur, kein_metall and metall are for "
          "trellis2 only");
    if (druckfertig.value_or(false))
      throw InvalidParams(
          "arguments.druckfertig is not available for hunyuan3d-2mv");
  }
  Media media = ReadMedia(outer, bild, "arguments.bild");
  if (media.failure.has_value())
    return std::move(*media.failure);
  json::Value body = json::Value::object();
  body["model"] = model;
  if (werk) {
    // POST /v1/3d/generations in the object-generation shape (server.md
    // "Two request shapes for 3D"): image, steps, seed, guidance,
    // response_format at the top, everything else under gufo.
    body["image"] = DataUrlOf(media);
    body["response_format"] = "glb";
    if (schritte.has_value())
      body["steps"] = *schritte;
    if (seed.has_value())
      body["seed"] = *seed;
    if (guidance.has_value())
      body["guidance"] = *guidance;
    json::Value gufo = json::Value::object();
    if (aufloesung.has_value())
      gufo["resolution"] = *aufloesung;
    if (max_dreiecke.has_value())
      gufo["max_faces"] = *max_dreiecke;
    for (const auto& [arg, field] : kMvSeiten) {
      const std::string seite = ArgString(args, arg, false);
      if (seite.empty())
        continue;
      Media view = ReadMedia(outer, seite, std::string("arguments.") + arg);
      if (view.failure.has_value())
        return std::move(*view.failure);
      gufo[field] = DataUrlOf(view);
    }
    if (!gufo.empty())
      body["gufo"] = std::move(gufo);
    json::Value metadata = MetadataFor(
        "objekt", args,
        TitelArg(args,
                 "Objekt · " + (media.name.empty() ? model : media.name)),
        model);
    if (!media.name.empty())
      metadata["quelle_datei"] = media.name;
    if (schritte.has_value())
      metadata["schritte"] = *schritte;
    return SubmitJob(outer, "/v1/3d/generations", body, {}, {}, model,
                     vorrang, std::move(metadata));
  }
  if (weitere != nullptr && weitere->is_array() && weitere->size() > 0) {
    json::Value images = json::Value::array();
    images.push_back(DataUrlOf(media));
    std::size_t index = 0;
    for (const json::Value& ansicht : weitere->items()) {
      const std::string where =
          "arguments.weitere_ansichten[" + std::to_string(index++) + "]";
      if (!ansicht.is_string())
        throw InvalidParams(where + " must be a string");
      Media more = ReadMedia(outer, ansicht.str(), where);
      if (more.failure.has_value())
        return std::move(*more.failure);
      images.push_back(DataUrlOf(more));
    }
    body["images"] = std::move(images);
  } else {
    body["image"] = DataUrlOf(media);
  }
  if (!multi_modus.empty())
    body["multi_mode"] = multi_modus;
  if (schritte.has_value())
    body["steps"] = *schritte;
  if (seed.has_value())
    body["seed"] = *seed;
  if (aufloesung.has_value())
    body["resolution"] = *aufloesung;
  if (max_dreiecke.has_value())
    body["max_faces"] = *max_dreiecke;
  if (guidance.has_value())
    body["guidance"] = *guidance;
  if (textur.has_value())
    body["texture"] = *textur;
  if (metallic_scale.has_value())
    body["metallic_scale"] = *metallic_scale;
  if (druckfertig.value_or(false)) {
    body["print_ready"] = true;
    if (hoehe.has_value())
      body["print_height_mm"] = *hoehe;
    else if (augenhoehe.has_value())
      body["print_eye_height_mm"] = *augenhoehe;
  }
  body["preview"] = true;
  json::Value metadata = MetadataFor(
      "objekt", args,
      TitelArg(args, "Objekt · " + (media.name.empty() ? model : media.name)),
      model);
  if (!media.name.empty())
    metadata["quelle_datei"] = media.name;
  if (schritte.has_value())
    metadata["schritte"] = *schritte;
  return SubmitJob(outer, "/v1/3d/generations", body, {}, {}, model, vorrang,
                   std::move(metadata));
}

json::Value McpService::RunTranskribieren(const json::Value& args,
                                          const HttpRequest& outer) const {
  // pages/transkript: multipart /v1/audio/transcriptions with the parts
  // model, file, language?, response_format.
  const std::string datei = ArgString(args, "datei", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("transkribieren");
  const std::string sprache = ArgString(args, "sprache", false);
  if (sprache.size() > 16)
    throw InvalidParams("arguments.sprache must be a language code");
  std::string format = ArgString(args, "format", false);
  if (format.empty())
    format = "json";
  if (format != "json" && format != "text" && format != "verbose_json" &&
      format != "srt" && format != "vtt")
    throw InvalidParams(
        "arguments.format must be json, text, verbose_json, srt or vtt");
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);
  Media media = ReadMedia(outer, datei, "arguments.datei");
  if (media.failure.has_value())
    return std::move(*media.failure);
  std::vector<comfy::MultipartPart> parts;
  const auto field = [&parts](std::string name, std::string value) {
    comfy::MultipartPart part;
    part.name = std::move(name);
    part.data = std::move(value);
    parts.push_back(std::move(part));
  };
  field("model", model);
  if (!Trim(sprache).empty())
    field("language", std::string(Trim(sprache)));
  field("response_format", format);
  {
    comfy::MultipartPart part;
    part.name = "file";
    part.filename = FileNameOf(media, "audio");
    part.content_type = media.content_type;
    part.data = media.bytes;
    parts.push_back(std::move(part));
  }
  const std::string boundary = "gufo-mcp-" + auth::RandomHex(12);
  const std::string raw = comfy::BuildMultipart(parts, boundary);
  json::Value metadata = MetadataFor(
      "transkript", args,
      TitelArg(args, "Transkript · " + (media.name.empty() ? model : media.name)),
      model);
  if (!media.name.empty())
    metadata["quelle_datei"] = media.name;
  return SubmitJob(outer, "/v1/audio/transcriptions", json::Value(), raw,
                   "multipart/form-data; boundary=" + boundary, model, vorrang,
                   std::move(metadata));
}

json::Value McpService::RunRig(const json::Value& args,
                               const HttpRequest& outer) const {
  // POST /v1/3d/rig {model, mesh (data URL), seed, gufo: {skeleton_class,
  // rigid_head, full_hands, rigid_head_mode, fix_head_joint, fix_stray_bones,
  // retry_implausible}} on the object generation worker (server.md).
  const std::string netz = ArgString(args, "netz", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("rig");
  const std::string skelett = ArgString(args, "skelett", false);
  if (!skelett.empty() && skelett != "articulationxl" && skelett != "vroid")
    throw InvalidParams("arguments.skelett must be articulationxl or vroid");
  const auto kopf_starr = ArgBool(args, "kopf_starr");
  // The worker enforces the complete hands only for a class with a fixed
  // joint list; refused here so that no job is queued for it.
  const auto volle_haende = ArgBool(args, "volle_haende");
  if (volle_haende.value_or(false) && skelett != "vroid")
    throw InvalidParams("arguments.volle_haende needs skelett vroid");
  // 2.2.34: left out, the worker decides (its defaults depend on the class).
  const std::string kopf_art = ArgString(args, "kopf_art", false);
  if (!kopf_art.empty() && kopf_art != "height" && kopf_art != "connected")
    throw InvalidParams("arguments.kopf_art must be height or connected");
  const auto kopfgelenk = ArgBool(args, "kopfgelenk_korrigieren");
  const auto streuknochen = ArgBool(args, "streuknochen_korrigieren");
  const auto wiederholungen = ArgInt(args, "wiederholungen", 0, 10);
  const auto seed = ArgInt(args, "seed", 0, 4294967295LL);
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);
  Media media = ReadMedia(outer, netz, "arguments.netz");
  if (media.failure.has_value())
    return std::move(*media.failure);
  json::Value body = json::Value::object();
  body["model"] = model;
  body["mesh"] = DataUrlOf(media);
  if (seed.has_value())
    body["seed"] = *seed;
  json::Value gufo = json::Value::object();
  if (!skelett.empty())
    gufo["skeleton_class"] = skelett;
  if (kopf_starr.has_value())
    gufo["rigid_head"] = *kopf_starr;
  if (volle_haende.has_value())
    gufo["full_hands"] = *volle_haende;
  if (!kopf_art.empty())
    gufo["rigid_head_mode"] = kopf_art;
  if (kopfgelenk.has_value())
    gufo["fix_head_joint"] = *kopfgelenk;
  if (streuknochen.has_value())
    gufo["fix_stray_bones"] = *streuknochen;
  if (wiederholungen.has_value())
    gufo["retry_implausible"] = *wiederholungen;
  if (!gufo.empty())
    body["gufo"] = std::move(gufo);
  json::Value metadata = MetadataFor(
      "objekt", args,
      TitelArg(args, "Rig · " + (media.name.empty() ? model : media.name)),
      model);
  if (!media.name.empty())
    metadata["quelle_datei"] = media.name;
  return SubmitJob(outer, "/v1/3d/rig", body, {}, {}, model, vorrang,
                   std::move(metadata));
}

json::Value McpService::RunBemalen(const json::Value& args,
                                   const HttpRequest& outer) const {
  // POST /v1/3d/paint {model, mesh (data URL), images [data URL, ...], seed,
  // steps, guidance, gufo: {views, resolution, super_resolution, pbr}}.
  const std::string netz = ArgString(args, "netz", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("bemalen");
  const json::Value* bilder = Arg(args, "bilder");
  if (bilder == nullptr || !bilder->is_array() || bilder->empty() ||
      bilder->size() > 4)
    throw InvalidParams("arguments.bilder must be an array of 1 to 4 images");
  for (const json::Value& bild : bilder->items())
    if (!bild.is_string() || bild.str().empty())
      throw InvalidParams("arguments.bilder must be an array of strings");
  const auto schritte = ArgInt(args, "schritte", 1, 100);
  const auto guidance = ArgNumber(args, "guidance", 1.0);
  if (guidance.has_value() && *guidance > 15.0)
    throw InvalidParams("arguments.guidance must be between 1 and 15");
  const auto ansichten = ArgInt(args, "ansichten", 6, 9);
  const auto aufloesung = ArgInt(args, "aufloesung", 512, 768);
  if (aufloesung.has_value() && *aufloesung != 512 && *aufloesung != 768)
    throw InvalidParams("arguments.aufloesung must be 512 or 768");
  const auto hochskalieren = ArgBool(args, "hochskalieren");
  const auto pbr = ArgBool(args, "pbr");
  const auto seed = ArgInt(args, "seed", 0, 4294967295LL);
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);
  Media media = ReadMedia(outer, netz, "arguments.netz");
  if (media.failure.has_value())
    return std::move(*media.failure);
  json::Value images = json::Value::array();
  std::size_t index = 0;
  for (const json::Value& bild : bilder->items()) {
    const std::string where =
        "arguments.bilder[" + std::to_string(index++) + "]";
    Media image = ReadMedia(outer, bild.str(), where);
    if (image.failure.has_value())
      return std::move(*image.failure);
    images.push_back(DataUrlOf(image));
  }
  json::Value body = json::Value::object();
  body["model"] = model;
  body["mesh"] = DataUrlOf(media);
  body["images"] = std::move(images);
  if (seed.has_value())
    body["seed"] = *seed;
  if (schritte.has_value())
    body["steps"] = *schritte;
  if (guidance.has_value())
    body["guidance"] = *guidance;
  json::Value gufo = json::Value::object();
  if (ansichten.has_value())
    gufo["views"] = *ansichten;
  if (aufloesung.has_value())
    gufo["resolution"] = *aufloesung;
  if (hochskalieren.has_value())
    gufo["super_resolution"] = *hochskalieren;
  if (pbr.has_value())
    gufo["pbr"] = *pbr;
  if (!gufo.empty())
    body["gufo"] = std::move(gufo);
  json::Value metadata = MetadataFor(
      "objekt", args,
      TitelArg(args, "Bemalen · " + (media.name.empty() ? model : media.name)),
      model);
  if (!media.name.empty())
    metadata["quelle_datei"] = media.name;
  if (schritte.has_value())
    metadata["schritte"] = *schritte;
  return SubmitJob(outer, "/v1/3d/paint", body, {}, {}, model, vorrang,
                   std::move(metadata));
}

json::Value McpService::RunHochskalieren(const json::Value& args,
                                         const HttpRequest& outer) const {
  // pages/hochskalieren/index.html: image -> POST /v1/images/upscale
  // {model, variant general|wdn|anime, image (data URL), scale, output,
  // response_format b64_json, quality 92 for jpg}; video -> POST
  // /v1/videos/upscale {model, variant, video (data URL), scale, keep_audio,
  // async true} (docs/models/realesrgan/README.md).
  const std::string datei = ArgString(args, "datei", true);
  std::string model = ArgString(args, "model", false);
  if (model.empty())
    model = DefaultModel("hochskalieren");
  const long long faktor = ArgInt(args, "faktor", 2, 4).value_or(2);
  if (faktor != 2 && faktor != 4)
    throw InvalidParams("arguments.faktor must be 2 or 4");
  const std::string variante = ArgEnum(
      args, "variante", {"allgemein", "entrauscht", "anime"}, "allgemein");
  const std::string ausgabe = ArgEnum(args, "ausgabe", {"png", "jpg"}, "png");
  const auto vorrang = ArgInt(args, "vorrang", 0, 9);
  Media media = ReadMedia(outer, datei, "arguments.datei");
  if (media.failure.has_value())
    return std::move(*media.failure);
  const bool video = IsVideoMedia(media);
  json::Value body = json::Value::object();
  body["model"] = model;
  body["variant"] = variante == "entrauscht" ? "wdn"
                    : variante == "anime"    ? "anime"
                                             : "general";
  body["scale"] = faktor;
  if (video) {
    body["video"] = DataUrlOf(media);
    body["keep_audio"] = true;
    body["async"] = true;
  } else {
    body["image"] = DataUrlOf(media);
    body["output"] = ausgabe;
    body["response_format"] = "b64_json";
    if (ausgabe == "jpg")
      body["quality"] = 92;
  }
  const std::string name =
      media.name.empty() ? (video ? "video" : "bild") : media.name;
  json::Value metadata = MetadataFor(
      "hochskalieren", args,
      TitelArg(args, name + " · " + std::to_string(faktor) + "× · " + variante),
      model);
  metadata["variante"] = body.member_str("variant");
  metadata["faktor"] = faktor;
  metadata["quelle_datei"] = name;
  return SubmitJob(outer, video ? "/v1/videos/upscale" : "/v1/images/upscale",
                   body, {}, {}, model, vorrang, std::move(metadata));
}

json::Value McpService::Call(std::string_view name, const json::Value& args,
                             const auth::Identity& who,
                             const HttpRequest& outer) {
  const Tool* tool = FindTool(name, who);
  if (tool == nullptr) {
    if (options_.gate != nullptr)
      options_.gate->Log(outer, who, "mcp:" + std::string(name) + ":unbekannt");
    json::Value out = json::Value::object();
    out["error"] =
        RpcError(kInvalidParams, "Unknown tool: " + std::string(name));
    return out;
  }
  // The model for the log line: the call's or the tool's default.
  std::string model;
  if (const json::Value* given = args.find("model");
      given != nullptr && given->is_string())
    model = given->str();
  else
    model = DefaultModel(tool->name);
  const auto log = [&](std::string_view result) {
    if (options_.gate != nullptr)
      options_.gate->Log(
          outer, who, "mcp:" + tool->name + ":" + std::string(result), model);
  };
  json::Value result;
  try {
    if (tool->name == "modelle")
      result = RunModelle(args, who, outer);
    else if (tool->name == "chat")
      result = RunChat(args, outer);
    else if (tool->name == "auftrag_status")
      result = RunAuftragStatus(args, outer);
    else if (tool->name == "auftrag_liste")
      result = RunAuftragListe(args, outer);
    else if (tool->name == "auftrag_abbrechen")
      result = RunAuftragAbbrechen(args, outer);
    else if (tool->name == "ablage_lesen")
      result = RunAblageLesen(args, outer);
    else if (tool->name == "bild_erzeugen")
      result = RunBildErzeugen(args, outer);
    else if (tool->name == "bild_bearbeiten")
      result = RunBildBearbeiten(args, outer);
    else if (tool->name == "video_erzeugen")
      result = RunVideoErzeugen(args, outer);
    else if (tool->name == "stimme")
      result = RunStimme(args, outer);
    else if (tool->name == "musik")
      result = RunMusik(args, outer);
    else if (tool->name == "objekt_3d")
      result = RunObjekt3d(args, outer);
    else if (tool->name == "rig")
      result = RunRig(args, outer);
    else if (tool->name == "transkribieren")
      result = RunTranskribieren(args, outer);
    else if (tool->name == "bemalen")
      result = RunBemalen(args, outer);
    else if (tool->name == "hochskalieren")
      result = RunHochskalieren(args, outer);
    else {
      log("nicht_umgesetzt");
      return ToolError("Werkzeug '" + tool->name +
                       "' ist nicht umgesetzt. Tool not implemented.");
    }
  } catch (const InvalidParams& error) {
    log("abgelehnt:invalid_params");
    json::Value out = json::Value::object();
    out["error"] = RpcError(kInvalidParams, error.what());
    return out;
  }
  if (IsError(result)) {
    log("abgelehnt:" + FailureCodeOf(result));
  } else {
    log("ok");
  }
  return result;
}

HttpResponse McpService::Rpc(const HttpRequest& req,
                             const auth::Identity& who) {
  const json::Value null_id;
  json::Value message;
  try {
    message = json::parse(req.body);
  } catch (const std::exception& error) {
    return ErrorResponse(
        400, null_id,
        RpcError(kParseError, std::string("Parse error: ") + error.what()));
  }
  if (message.is_array())
    return ErrorResponse(400, null_id,
                         RpcError(kInvalidRequest,
                                  "batch requests are not supported: one "
                                  "JSON-RPC message per POST"));
  if (!message.is_object())
    return ErrorResponse(
        400, null_id,
        RpcError(kInvalidRequest, "a JSON-RPC request object is required"));
  json::Value id;
  bool has_id = false;
  if (const json::Value* given = message.find("id");
      given != nullptr && !given->is_null()) {
    if (!given->is_string() && !given->is_number())
      return ErrorResponse(
          400, null_id,
          RpcError(kInvalidRequest, "id must be a string or a number"));
    id = *given;
    has_id = true;
  }
  if (message.member_str("jsonrpc") != "2.0")
    return ErrorResponse(400, id,
                         RpcError(kInvalidRequest, "jsonrpc must be \"2.0\""));
  const json::Value* method = message.find("method");
  if (method == nullptr) {
    // A JSON-RPC response from the client (we never ask it anything):
    // accepted and dropped, as the transport says.
    if (message.contains("result") || message.contains("error"))
      return HttpResponse{.status = 202, .reason = "Accepted"};
    return ErrorResponse(400, id,
                         RpcError(kInvalidRequest, "method is required"));
  }
  if (!method->is_string())
    return ErrorResponse(400, id,
                         RpcError(kInvalidRequest, "method must be a string"));
  if (!has_id) {
    // A notification (notifications/initialized, notifications/cancelled,
    // ...): nothing to answer.
    return HttpResponse{.status = 202, .reason = "Accepted"};
  }
  const json::Value empty = json::Value::object();
  const json::Value* params = message.find("params");
  if (params == nullptr || params->is_null())
    params = &empty;
  if (!params->is_object())
    return ErrorResponse(200, id,
                         RpcError(kInvalidParams, "params must be an object"));
  const std::string& name = method->str();

  // Modern era (2026-07-28). Versioning -> Protocol Version Negotiation:
  // "There is no negotiation handshake. Every request declares the
  // protocol version it is using in its _meta field. On HTTP, this is
  // also carried in the MCP-Protocol-Version header." Streamable HTTP ->
  // Protocol Version Header: "The header value MUST match the
  // io.modelcontextprotocol/protocolVersion field carried in the request
  // body's _meta. If the values do not match, the server MUST reject the
  // request with 400 Bad Request and a HeaderMismatch JSON-RPC error."
  // Versioning -> Backward Compatibility: "A dual-era server selects its
  // behavior from how the client opens: A request carrying modern
  // per-request _meta is served statelessly according to this revision.
  // An initialize request selects legacy semantics." A request without
  // `_meta` is legacy (the header alone was checked by Handle).
  // Deviation: `io.modelcontextprotocol/clientCapabilities` (required by
  // Base Protocol -> _meta) is not demanded, the endpoint never needs a
  // client capability; a modern request without it is served, not -32602.
  bool modern = false;
  std::string client;
  if (const json::Value* meta = params->find("_meta");
      meta != nullptr && meta->is_object()) {
    if (const json::Value* given = meta->find(kMetaProtocolVersion);
        given != nullptr && !given->is_null()) {
      if (!given->is_string())
        return ErrorResponse(
            400, id,
            RpcError(kInvalidParams, std::string("params._meta[\"") +
                                         kMetaProtocolVersion +
                                         "\"] must be a string"));
      const std::string& requested = given->str();
      if (!IsProtocolVersion(requested))
        return UnsupportedVersion(id, requested);
      const std::string header =
          std::string(Trim(req.header("MCP-Protocol-Version")));
      if (!header.empty() && header != requested)
        return HeaderMismatch(id, "MCP-Protocol-Version", header, requested);
      modern = IsModernProtocolVersion(requested);
    }
    if (const json::Value* info = meta->find(kMetaClientInfo);
        info != nullptr && info->is_object()) {
      client = info->member_str("name");
      if (!info->member_str("version").empty())
        client += "/" + info->member_str("version");
    }
  }
  // Streamable HTTP -> Server Validation: the mirrored headers Mcp-Method
  // and Mcp-Name must match the body when sent (-32020). Deviation: a
  // request without them is served (legacy clients and the dual-era
  // probe send none).
  if (const std::string mirrored = HeaderValue(req.header("Mcp-Method"));
      !mirrored.empty() && mirrored != name)
    return HeaderMismatch(id, "Mcp-Method", mirrored, name);
  if (name == "tools/call") {
    if (const std::string mirrored = HeaderValue(req.header("Mcp-Name"));
        !mirrored.empty() && mirrored != params->member_str("name"))
      return HeaderMismatch(id, "Mcp-Name", mirrored,
                            params->member_str("name"));
  }
  // The era-selecting calls, once per client start.
  if (name == "server/discover" || name == "initialize")
    Logger::Info("router", "event=mcp_client method=" + name +
                               " era=" + (modern ? "modern" : "legacy") +
                               " client=\"" + client + "\" user=" + who.name);

  // Base Protocol -> Result Responses (2026-07-28): "The result MUST
  // include a resultType field"; _meta -> Per-response protocol fields:
  // "Servers SHOULD include io.modelcontextprotocol/serverInfo in every
  // result's _meta". Legacy results stay as they were.
  const auto finish = [&](json::Value result) {
    if (modern) {
      if (!result.contains("resultType"))
        result["resultType"] = "complete";
      if (!result.contains("_meta"))
        result["_meta"] = json::Value::object();
      result["_meta"][kMetaServerInfo] = ServerInfo();
    }
    return ResultResponse(id, std::move(result));
  };
  try {
    if (name == "server/discover")
      return finish(Discover(who));
    if (name == "initialize")
      return finish(Initialize(*params));
    if (name == "ping")
      return finish(json::Value::object());
    if (name == "tools/list") {
      json::Value result = json::Value::object();
      result["tools"] = ToolsFor(who);
      if (modern) {
        // CacheableResult (Changelog, Minor changes 5): the list is per
        // user (areas), so private; 5 minutes.
        result["ttlMs"] = 300000;
        result["cacheScope"] = "private";
      }
      return finish(std::move(result));
    }
    if (name == "tools/call") {
      const std::string tool = params->member_str("name");
      if (tool.empty())
        return ErrorResponse(
            200, id, RpcError(kInvalidParams, "params.name is required"));
      const json::Value* args = params->find("arguments");
      if (args == nullptr || args->is_null())
        args = &empty;
      if (!args->is_object())
        return ErrorResponse(
            200, id,
            RpcError(kInvalidParams, "params.arguments must be an object"));
      json::Value out = Call(tool, *args, who, req);
      if (const json::Value* error = out.find("error");
          error != nullptr && error->is_object())
        return ErrorResponse(200, id, *error);
      return finish(std::move(out));
    }
    // Streamable HTTP -> Protocol Version Header (2026-07-28): "If the
    // server does not implement the requested RPC method, it MUST respond
    // with 404 Not Found and a JSON-RPC error with code -32601"; legacy
    // requests get the 200 of the older transports.
    return ErrorResponse(
        modern ? 404 : 200, id,
        RpcError(kMethodNotFound, "Method not found: " + name));
  } catch (const std::exception& error) {
    Logger::Warn("router", "event=mcp_error method=" + name + " detail=\"" +
                               error.what() + "\"");
    return ErrorResponse(200, id, RpcError(kInternalError, "Internal error"));
  }
}

std::optional<HttpResponse> McpService::Handle(const HttpRequest& req) {
  if (req.path != kPath)
    return std::nullopt;
  if (!options_.enabled)
    return HttpError(404, "Not Found",
                     "MCP endpoint is off ([router] mcp = off)", "not_found");
  if (req.method != "POST")
    return HttpError(405, "Method Not Allowed",
                     "POST one JSON-RPC message; no server stream, no "
                     "sessions (GET and DELETE are not offered)",
                     "method_not_allowed", {{"Allow", "POST"}});
  if (!Lower(req.header("Content-Type")).starts_with("application/json"))
    return HttpError(415, "Unsupported Media Type",
                     "the MCP endpoint takes application/json",
                     "json_required");
  const std::string accept = Lower(req.header("Accept"));
  if (!accept.empty() && accept.find("application/json") == std::string::npos &&
      accept.find("*/*") == std::string::npos)
    return HttpError(406, "Not Acceptable",
                     "the MCP endpoint answers application/json",
                     "not_acceptable");
  // A missing header counts as 2025-03-26 (allowed by 2025-06-18 and by
  // 2026-07-28 Streamable HTTP -> Protocol Version Header for servers that
  // support clients before 2025-06-18); an unknown one is 400 with the
  // modern -32022 and the supported list, so a dual-era client retries
  // with one of them instead of falling back blindly.
  const std::string version =
      std::string(Trim(req.header("MCP-Protocol-Version")));
  if (!version.empty() && !IsProtocolVersion(version))
    return UnsupportedVersion(json::Value(), version);
  const auth::Identity who =
      options_.gate != nullptr ? options_.gate->Identify(req) : AdminIdentity();
  // DNS-rebinding guard of the spec: an Origin must be this router's own
  // (or listed in csrf-allow-origins) for every identity, tokens included;
  // MCP clients send none, browsers always do.
  if (options_.gate != nullptr) {
    if (auto refusal = options_.gate->CsrfCheck(req)) {
      options_.gate->Log(req, who, "abgelehnt:csrf_rejected");
      return std::move(*refusal);
    }
  }
  return Rpc(req, who);
}

}  // namespace gufo::router::mcp
