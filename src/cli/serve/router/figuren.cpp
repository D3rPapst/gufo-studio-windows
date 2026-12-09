// POST /v1/figuren: figure check for film keyframes (see figuren.hpp).
// Written with AI assistance (Claude Code).
#include "src/cli/serve/router/figuren.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>

#include <map>
#include <mutex>

#include "src/cli/serve/router/comfy_graph.hpp"
#include "src/cli/serve/router/rgba_image.hpp"
#include "src/cli/serve/router/figuren_ccip.hpp"
#include "src/cli/serve/router/remote.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/image.hpp"
#include "ccip/ccip.hpp"

namespace gufo::router::figuren {
namespace {

using server::HttpRequest;
using server::HttpResponse;
using RgbaImage = image::RgbaImage;

constexpr int kFrameSide = 1344;
constexpr int kHeadSide = 768;
constexpr int kMaxTokens = 6000;
constexpr int kCostumeTokens = 14000;
constexpr double kDefaultThreshold = 0.6;
constexpr std::size_t kMaxReferences = 32;

HttpResponse JsonResponse(int status, std::string reason, std::string body) {
  HttpResponse response;
  response.status = status;
  response.reason = std::move(reason);
  response.body = std::move(body);
  response.headers = {{"Content-Type", "application/json"}};
  return response;
}

HttpResponse Error(int status, std::string reason, std::string message,
                   std::string code) {
  json::Value detail = json::Value::object();
  detail["message"] = std::move(message);
  detail["type"] = status >= 500 ? "server_error" : "invalid_request_error";
  detail["code"] = std::move(code);
  json::Value body = json::Value::object();
  body["error"] = std::move(detail);
  return JsonResponse(status, std::move(reason), body.dump());
}

/// A chat the router answered with an error: relayed to the client as is
/// (404 unknown model, 503 busy or memory guard, ...).
struct UpstreamError {
  int status{502};
  std::string body;
  std::string content_type;
};

/// The model answered without the JSON a step needs.
struct AnswerError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

bool StartsWith(std::string_view text, std::string_view prefix) {
  return text.substr(0, prefix.size()) == prefix;
}

/// Python float(): numbers, numeric strings and booleans.
std::optional<double> AsNumber(const json::Value& value) {
  if (value.is_number())
    return value.as_double();
  if (value.is_bool())
    return value.as_bool() ? 1.0 : 0.0;
  if (value.is_string()) {
    const std::string& text = value.str();
    const char* begin = text.c_str();
    char* end = nullptr;
    const double parsed = std::strtod(begin, &end);
    if (end == begin)
      return std::nullopt;
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r')
      ++end;
    if (*end != '\0' || !std::isfinite(parsed))
      return std::nullopt;
    return parsed;
  }
  return std::nullopt;
}

/// Python truthiness of a JSON value (`i.get("ok", True)` and the like).
bool Truthy(const json::Value& value) {
  if (value.is_null())
    return false;
  if (value.is_bool())
    return value.as_bool();
  if (value.is_number())
    return value.as_double() != 0;
  if (value.is_string())
    return !value.str().empty();
  return !value.empty();
}

/// A member's truthiness, `fallback` when it is missing.
bool MemberTruthy(const json::Value& object, const std::string& key,
                  bool fallback) {
  const json::Value* value = object.find(key);
  return value == nullptr ? fallback : Truthy(*value);
}

/// Python str() of a member for messages: strings as they are, a missing
/// member as None, other values as JSON.
std::string MemberText(const json::Value& object, const std::string& key) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null())
    return "None";
  return value->is_string() ? value->str() : value->dump();
}

/// A list of strings from a model answer: strings kept, other entries as
/// JSON text, a lone string as a one-element list.
json::Value StringList(const json::Value* value) {
  json::Value out = json::Value::array();
  if (value == nullptr)
    return out;
  if (value->is_string()) {
    out.push_back(value->str());
  } else if (value->is_array()) {
    for (const json::Value& entry : value->items())
      out.push_back(entry.is_string() ? entry.str() : entry.dump());
  }
  return out;
}

/// Lowercase for ASCII and the German capital umlauts (UTF-8).
std::string LowerText(std::string_view text) {
  std::string out(text);
  for (std::size_t i = 0; i < out.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(out[i]);
    if (c >= 'A' && c <= 'Z') {
      out[i] = static_cast<char>(c - 'A' + 'a');
    } else if (c == 0xC3 && i + 1 < out.size()) {
      const unsigned char next = static_cast<unsigned char>(out[i + 1]);
      if (next == 0x84 || next == 0x96 || next == 0x9C)  // capital umlauts
        out[i + 1] = static_cast<char>(next + 0x20);
      ++i;
    }
  }
  return out;
}

/// Uppercased (ASCII; German sharp s as SS) letters A-Z only.
std::string BadgeLetters(std::string_view badge) {
  std::string out;
  for (std::size_t i = 0; i < badge.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(badge[i]);
    if (c == 0xC3 && i + 1 < badge.size() &&
        static_cast<unsigned char>(badge[i + 1]) == 0x9F) {
      out += "SS";
      ++i;
    } else if (c >= 'a' && c <= 'z') {
      out.push_back(static_cast<char>(c - 'a' + 'A'));
    } else if (c >= 'A' && c <= 'Z') {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

std::string UpperAscii(std::string_view text) {
  std::string out(text);
  for (char& c : out)
    if (c >= 'a' && c <= 'z')
      c = static_cast<char>(c - 'a' + 'A');
  return out;
}

/// The first `count` UTF-8 code points.
std::string_view FirstCodePoints(std::string_view text, std::size_t count) {
  std::size_t i = 0;
  for (std::size_t n = 0; n < count && i < text.size(); ++n) {
    ++i;
    while (i < text.size() &&
           (static_cast<unsigned char>(text[i]) & 0xC0) == 0x80)
      ++i;
  }
  return text.substr(0, i);
}

std::string Trim(std::string_view text) {
  const auto space = [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == '\v';
  };
  while (!text.empty() && space(text.front()))
    text.remove_prefix(1);
  while (!text.empty() && space(text.back()))
    text.remove_suffix(1);
  return std::string(text);
}

json::Value BoxJson(const Box& box) {
  json::Value out = json::Value::array();
  for (const int v : box)
    out.push_back(v);
  return out;
}

// ---- Images ----

RgbaImage ReadImage(const std::string& input, const char* what) {
  // Raw base64 is wrapped as a data URL; the decoder tells PNG, JPEG and
  // WebP apart by their bytes.
  const std::string url = StartsWith(input, "data:") ||
                                  StartsWith(input, "https://")
                              ? input
                              : "data:image/png;base64," + input;
  core::ImageReadBudget budget;
  core::Image rgb;
  try {
    const std::vector<std::uint8_t> bytes = core::ReadImageUrl(url, budget);
    rgb = core::DecodeImage(bytes);
  } catch (const std::exception& error) {
    throw std::invalid_argument(std::string(what) + ": " + error.what());
  }
  RgbaImage image;
  image.width = static_cast<int>(rgb.width);
  image.height = static_cast<int>(rgb.height);
  const std::size_t pixels = static_cast<std::size_t>(rgb.width) * rgb.height;
  image.rgba.resize(pixels * 4);
  for (std::size_t i = 0; i < pixels; ++i) {
    image.rgba[i * 4] = rgb.pixels[i * 3];
    image.rgba[i * 4 + 1] = rgb.pixels[i * 3 + 1];
    image.rgba[i * 4 + 2] = rgb.pixels[i * 3 + 2];
    image.rgba[i * 4 + 3] = 255;
  }
  return image;
}

RgbaImage Crop(const RgbaImage& image, const Box& rect) {
  RgbaImage out;
  out.width = rect[2] - rect[0];
  out.height = rect[3] - rect[1];
  out.rgba.resize(static_cast<std::size_t>(out.width) * out.height * 4);
  for (int y = 0; y < out.height; ++y) {
    const auto* row = image.rgba.data() +
                      (static_cast<std::size_t>(rect[1] + y) * image.width +
                       rect[0]) *
                          4;
    std::copy(row, row + static_cast<std::size_t>(out.width) * 4,
              out.rgba.data() + static_cast<std::size_t>(y) * out.width * 4);
  }
  return out;
}

/// figuren.py data_url: at most `max_side` (Lanczos like Pillow), PNG.
std::string DataUrl(const RgbaImage& image, int max_side) {
  const auto [width, height] = FitSize(image.width, image.height, max_side);
  const std::vector<std::uint8_t> png = ::gufo::router::image::EncodePng(
      width == image.width && height == image.height
          ? image
          : ::gufo::router::image::ResizeImage(image, width, height));
  return "data:image/png;base64," +
         comfy::Base64Encode(std::string_view(
             reinterpret_cast<const char*>(png.data()), png.size()));
}

json::Value ImagePart(std::string url) {
  json::Value image_url = json::Value::object();
  image_url["url"] = std::move(url);
  json::Value part = json::Value::object();
  part["type"] = "image_url";
  part["image_url"] = std::move(image_url);
  return part;
}

json::Value TextPart(std::string text) {
  json::Value part = json::Value::object();
  part["type"] = "text";
  part["text"] = std::move(text);
  return part;
}

// ---- Model calls ----

struct Reference {
  std::string name;
  RgbaImage head;
  std::string profile;
  std::optional<RgbaImage> front;
};

struct CostumeVerdict {
  bool ok{true};
  json::Value differences = json::Value::array();
  json::Value items = json::Value::array();
  json::Value contradictions = json::Value::array();
};

struct Verdict {
  double similarity{0};
  json::Value differences = json::Value::array();
};

class Session {
public:
  Session(const comfy::Fetch& fetch, std::string model)
      : fetch_(fetch), model_(std::move(model)) {}

  /// One chat through the router's own API; throws UpstreamError on a non-2xx
  /// answer.
  std::string Ask(json::Value content, bool think, int max_tokens = kMaxTokens,
                  double temperature = 0) const {
    json::Value message = json::Value::object();
    message["role"] = "user";
    message["content"] = std::move(content);
    json::Value messages = json::Value::array();
    messages.push_back(std::move(message));
    json::Value body = json::Value::object();
    body["model"] = model_;
    body["messages"] = std::move(messages);
    body["max_tokens"] = max_tokens;
    if (temperature == 0)
      body["temperature"] = 0;
    else
      body["temperature"] = temperature;
    if (!think) {
      json::Value kwargs = json::Value::object();
      kwargs["enable_thinking"] = false;
      body["chat_template_kwargs"] = std::move(kwargs);
    }
    HttpRequest request;
    request.method = "POST";
    request.path = "/v1/chat/completions";
    request.body = body.dump();
    request.headers.emplace_back("Content-Type", "application/json");
    const comfy::FetchResult answer = fetch_(request);
    if (answer.status < 200 || answer.status >= 300)
      throw UpstreamError{answer.status == 0 ? 502 : answer.status,
                          answer.body, answer.content_type};
    json::Value parsed;
    try {
      parsed = json::parse(answer.body);
    } catch (const std::exception&) {
      throw AnswerError("chat answer is not JSON");
    }
    const json::Value* choices = parsed.find("choices");
    if (choices == nullptr || !choices->is_array() || choices->empty())
      throw AnswerError("chat answer has no choices");
    const json::Value* message_out = choices->items()[0].find("message");
    if (message_out == nullptr)
      throw AnswerError("chat answer has no message");
    const json::Value* text = message_out->find("content");
    return text != nullptr && text->is_string() ? text->str() : std::string();
  }

  /// figuren.py ask_json: Ask() + JsonFrom(); on unparsable JSON one repair
  /// pass, then one new request at temperature 0.3 (so the answer can differ,
  /// same thinking and max_tokens) parsed with repair, before AnswerError.
  json::Value AskJson(const json::Value& content, bool want_array, bool think,
                      int max_tokens = kMaxTokens) const {
    std::string answer = Ask(content, think, max_tokens);
    if (auto value = JsonFrom(answer, want_array))
      return std::move(*value);
    if (auto value = JsonFrom(RepairJson(answer), want_array))
      return std::move(*value);
    answer = Ask(content, think, max_tokens, 0.3);
    if (auto value = JsonFrom(answer, want_array))
      return std::move(*value);
    const std::string repaired = RepairJson(answer);
    if (auto value = JsonFrom(repaired, want_array))
      return std::move(*value);
    throw AnswerError("no JSON in answer: " + Tail(StripThinking(repaired)));
  }

  std::vector<Person> FindPeople(const RgbaImage& frame) const {
    const std::string prompt =
        "List every person visible in this film frame. For each person give "
        "the bounding box of the whole visible person, the bounding box of "
        "the head (hair to chin), and the text of a name badge if one is "
        "readable on the person or on the desk directly in front of them. "
        "Coordinates are relative from 0 to 1000 (x0, y0, x1, y1). Answer "
        "only with JSON: [{\"person_box\": [x0,y0,x1,y1], \"head_box\": "
        "[x0,y0,x1,y1], \"badge\": \"NAME or empty\"}], ordered from left to "
        "right.";
    json::Value content = json::Value::array();
    content.push_back(ImagePart(DataUrl(frame, kFrameSide)));
    content.push_back(TextPart(prompt));
    const json::Value people = AskJson(content, true, false);
    std::vector<Person> out;
    for (const json::Value& entry : people.items()) {
      const json::Value* body = entry.find("person_box");
      const json::Value* head = entry.find("head_box");
      if (body == nullptr || head == nullptr)
        continue;
      const auto box = ToPixels(*body, frame.width, frame.height);
      const auto kopf = ToPixels(*head, frame.width, frame.height);
      if (!box.has_value() || !kopf.has_value())
        continue;
      Person person;
      person.box = *box;
      person.kopf_box = *kopf;
      const json::Value* badge = entry.find("badge");
      if (badge != nullptr && badge->is_string())
        person.schild = Trim(badge->str());
      out.push_back(std::move(person));
    }
    return out;
  }

  Verdict Compare(const RgbaImage& frame, const Box& kopf_box,
                  const Reference& reference, bool think) const {
    const RgbaImage head =
        Crop(frame, HeadCrop(kopf_box, frame.width, frame.height));
    std::string prompt =
        "Image 1 is the reference head of the film character " +
        reference.name +
        ". Image 2 is a head from a new film frame that should show the same "
        "character in the same drawing style.";
    if (!reference.profile.empty())
      prompt += " The character's profile: " + reference.profile + ".";
    prompt +=
        " Compare only identity features: face shape, jaw, nose, eyes and "
        "brows, hair colour and style, beard or stubble, glasses or "
        "sunglasses, skin tone, apparent age, build of neck and shoulders. "
        "Ignore expression, pose, light and framing. Answer only with JSON: "
        "{\"aehnlichkeit\": 0-10 (10 = clearly the same character), "
        "\"abweichungen\": [\"short German phrase per clear difference\"]}.";
    json::Value content = json::Value::array();
    content.push_back(ImagePart(DataUrl(reference.head, kHeadSide)));
    content.push_back(ImagePart(DataUrl(head, kHeadSide)));
    content.push_back(TextPart(std::move(prompt)));
    const std::optional<json::Value> result = AskJson(content, false, think);
    Verdict verdict;
    double score = 0;
    if (const json::Value* value = result->find("aehnlichkeit")) {
      const auto number = AsNumber(*value);
      if (!number.has_value())
        throw AnswerError("aehnlichkeit is not a number");
      score = *number;
    }
    verdict.similarity = std::nearbyint(score / 10 * 100) / 100;
    if (const json::Value* diff = result->find("abweichungen")) {
      if (diff->is_array())
        verdict.differences = *diff;
      else if (diff->is_string())
        verdict.differences.push_back(diff->str());
    }
    return verdict;
  }

  /// figuren.py compare_costume: front reference vs the head-to-belt crop,
  /// thinking on, then the colour-family rule for shirt and tie.
  CostumeVerdict CompareCostume(const RgbaImage& frame, const Person& person,
                                const Reference& reference) const {
    const RgbaImage torso = Crop(
        frame, TorsoCrop(person.box, person.kopf_box, frame.width,
                         frame.height));
    std::string prompt =
        "Image 1 is the front reference of the film character " +
        reference.name +
        ". Image 2 shows the same character (head to belt) in a new film "
        "frame.";
    if (!reference.profile.empty())
      prompt += " The text the reference image was generated from: " +
                reference.profile;
    prompt +=
        " Check only these costume items: shirt, tie, glasses or sunglasses "
        "(frame and lens tint). For each item write the colour shown in the "
        "reference image 1 (soll; image 1 decides, the text only helps to "
        "name it) and the colour you see in image 2 (ist), as plain colour "
        "words. If the text clearly contradicts image 1 for an item, also add "
        "it to widersprueche (German, e.g. Brille: Text dunkel, Referenz "
        "gruen getoent). Decide per item: wrong if the hue or colour family "
        "differs (grey vs brown/beige, white vs beige/cream/tan/yellow, pale "
        "blue vs white, green tint vs plain dark/black lenses, glasses "
        "present vs absent); NOT wrong for a lighter or darker shade of the "
        "same hue (blue vs navy, dark red vs red) or for warm/cool lighting "
        "that shifts all colours of the picture alike. Ignore face, hair, "
        "pose, trousers and background. Answer only with JSON: {\"items\": "
        "[{\"teil\": \"Hemd\", \"soll\": \"...\", \"ist\": \"...\", "
        "\"ok\": true}], \"widersprueche\": [], \"kostuem_ok\": "
        "true/false, \"abweichungen\": [\"short German phrase like Hemd "
        "hellbraun statt hellgrau\"]}.";
    json::Value content = json::Value::array();
    content.push_back(ImagePart(DataUrl(*reference.front, kHeadSide)));
    content.push_back(ImagePart(DataUrl(torso, kHeadSide)));
    content.push_back(TextPart(std::move(prompt)));
    const std::optional<json::Value> result =
        AskJson(content, false, true, kCostumeTokens);
    CostumeVerdict verdict;
    const json::Value* items = result->find("items");
    verdict.items = CheckCostumeItems(
        items != nullptr && items->is_array() ? *items : json::Value::array());
    if (!verdict.items.empty()) {
      for (const json::Value& item : verdict.items.items())
        verdict.ok = verdict.ok && MemberTruthy(item, "ok", true);
    } else {
      verdict.ok = MemberTruthy(*result, "kostuem_ok", true);
    }
    if (!verdict.ok) {
      verdict.differences = StringList(result->find("abweichungen"));
      if (verdict.differences.empty()) {
        for (const json::Value& item : verdict.items.items())
          if (!MemberTruthy(item, "ok", true))
            verdict.differences.push_back(MemberText(item, "teil") + " " +
                                          MemberText(item, "ist") + " statt " +
                                          MemberText(item, "soll"));
      }
    }
    verdict.contradictions = StringList(result->find("widersprueche"));
    return verdict;
  }

private:
  static std::string Tail(const std::string& text) {
    return text.size() <= 300 ? text : text.substr(text.size() - 300);
  }

  const comfy::Fetch& fetch_;
  std::string model_;
};

struct Request {
  RgbaImage frame;
  std::vector<Reference> references;
  double threshold{kDefaultThreshold};
  bool costume_only{false};
  std::string model;
};

Request ParseRequest(const std::string& text, const std::string& default_model) {
  json::Value body;
  try {
    body = json::parse(text);
  } catch (const std::exception& error) {
    throw std::invalid_argument(std::string("invalid JSON body: ") +
                                error.what());
  }
  if (!body.is_object())
    throw std::invalid_argument("body must be a JSON object");
  Request request;
  const json::Value* bild = body.find("bild");
  if (bild == nullptr || !bild->is_string() || bild->str().empty())
    throw std::invalid_argument("bild (data URL or base64 image) is required");
  const json::Value* refs = body.find("referenzen");
  if (refs == nullptr || !refs->is_array() || refs->empty())
    throw std::invalid_argument(
        "referenzen must be a non-empty list of {name, kopf}");
  if (refs->size() > kMaxReferences)
    throw std::invalid_argument("too many referenzen");
  const json::Value* profiles = body.find("steckbrief");
  if (profiles != nullptr && !profiles->is_null() && !profiles->is_object())
    throw std::invalid_argument("steckbrief must be an object {name: text}");
  if (const json::Value* only = body.find("nur_kostuem");
      only != nullptr && !only->is_null()) {
    if (!only->is_bool())
      throw std::invalid_argument("nur_kostuem must be true or false");
    request.costume_only = only->as_bool();
  }
  std::set<std::string> seen;
  for (const json::Value& entry : refs->items()) {
    const json::Value* name = entry.find("name");
    const json::Value* kopf = entry.find("kopf");
    const bool has_kopf =
        kopf != nullptr && kopf->is_string() && !kopf->str().empty();
    // With nur_kostuem the head reference is not used and may be left out.
    const bool kopf_optional =
        request.costume_only && (kopf == nullptr || kopf->is_null());
    if (name == nullptr || !name->is_string() || name->str().empty() ||
        (!has_kopf && !kopf_optional))
      throw std::invalid_argument(
          "every referenz needs a name and a kopf image");
    if (!seen.insert(name->str()).second)
      throw std::invalid_argument("duplicate referenz name: " + name->str());
    Reference reference;
    reference.name = name->str();
    if (has_kopf)
      reference.head = ReadImage(kopf->str(), "kopf");
    if (const json::Value* front = entry.find("front");
        front != nullptr && !front->is_null()) {
      if (!front->is_string() || front->str().empty())
        throw std::invalid_argument("front must be a data URL or base64 image");
      reference.front = ReadImage(front->str(), "front");
    }
    if (profiles != nullptr && profiles->is_object()) {
      if (const json::Value* profile = profiles->find(reference.name);
          profile != nullptr && profile->is_string())
        reference.profile = profile->str();
    }
    request.references.push_back(std::move(reference));
  }
  if (const json::Value* threshold = body.find("schwelle");
      threshold != nullptr && !threshold->is_null()) {
    if (!threshold->is_number())
      throw std::invalid_argument("schwelle must be a number");
    request.threshold = threshold->as_double();
  }
  request.model = default_model;
  if (const json::Value* model = body.find("modell");
      model != nullptr && !model->is_null()) {
    if (!model->is_string() || model->str().empty())
      throw std::invalid_argument("modell must be a model id");
    request.model = model->str();
  }
  request.frame = ReadImage(bild->str(), "bild");
  return request;
}

// ---- "verfahren": "ccip" ----

namespace ccip = models::ccip;

constexpr std::size_t kMaxCcipImagesPerFigure = 64;
constexpr std::size_t kMaxCcipGallery = 512;
constexpr std::size_t kMaxCcipCacheEntries = 4096;
constexpr int kCcipFeatureTokens = 300;
constexpr int kCcipFeatureSide = 512;
constexpr double kHeadGrow = 1.6;

struct CcipFigureInput {
  std::string name;
  /// kopf, front, bilder (image strings, decoded only on a cache miss).
  std::vector<std::string> images;
  std::string profile;
};

struct CcipRequest {
  std::string frame;
  std::vector<CcipFigureInput> figures;
  /// (figure index, image string)
  std::vector<std::pair<std::size_t, std::string>> gallery;
  double cap{kCcipCap};
  double margin{kCcipMargin};
  std::string model;
};

const std::string& ImageString(const json::Value* value, const std::string& what) {
  if (value == nullptr || !value->is_string() || value->str().empty())
    throw std::invalid_argument(what + " must be a data URL or base64 image");
  return value->str();
}

double OptionalNumber(const json::Value& body, const std::string& key,
                      double fallback) {
  const json::Value* value = body.find(key);
  if (value == nullptr || value->is_null())
    return fallback;
  if (!value->is_number() || !std::isfinite(value->as_double()) ||
      value->as_double() < 0)
    throw std::invalid_argument(key + " must be a number >= 0");
  return value->as_double();
}

CcipRequest ParseCcipRequest(const json::Value& body,
                             const std::string& default_model) {
  CcipRequest request;
  request.frame = ImageString(body.find("bild"), "bild");
  const json::Value* refs = body.find("referenzen");
  if (refs == nullptr || !refs->is_array() || refs->empty())
    throw std::invalid_argument(
        "referenzen must be a non-empty list of {name, kopf}");
  if (refs->size() > kMaxReferences)
    throw std::invalid_argument("too many referenzen");
  const json::Value* profiles = body.find("steckbrief");
  if (profiles != nullptr && !profiles->is_null() && !profiles->is_object())
    throw std::invalid_argument("steckbrief must be an object {name: text}");
  std::set<std::string> seen;
  for (const json::Value& entry : refs->items()) {
    const json::Value* name = entry.find("name");
    if (name == nullptr || !name->is_string() || name->str().empty())
      throw std::invalid_argument("every referenz needs a name and a kopf image");
    if (!seen.insert(name->str()).second)
      throw std::invalid_argument("duplicate referenz name: " + name->str());
    CcipFigureInput figure;
    figure.name = name->str();
    figure.images.push_back(ImageString(entry.find("kopf"), "kopf of " + figure.name));
    if (const json::Value* front = entry.find("front");
        front != nullptr && !front->is_null())
      figure.images.push_back(ImageString(front, "front of " + figure.name));
    if (const json::Value* more = entry.find("bilder");
        more != nullptr && !more->is_null()) {
      if (!more->is_array())
        throw std::invalid_argument("bilder of " + figure.name +
                                    " must be a list of images");
      for (const json::Value& image : more->items())
        figure.images.push_back(ImageString(&image, "bilder of " + figure.name));
    }
    if (figure.images.size() > kMaxCcipImagesPerFigure)
      throw std::invalid_argument("too many images for " + figure.name);
    if (profiles != nullptr && profiles->is_object()) {
      if (const json::Value* profile = profiles->find(figure.name);
          profile != nullptr && profile->is_string())
        figure.profile = Trim(profile->str());
    }
    request.figures.push_back(std::move(figure));
  }
  if (const json::Value* gallery = body.find("galerie");
      gallery != nullptr && !gallery->is_null()) {
    if (!gallery->is_array())
      throw std::invalid_argument("galerie must be a list of {name, bild}");
    if (gallery->size() > kMaxCcipGallery)
      throw std::invalid_argument("too many galerie entries");
    for (const json::Value& entry : gallery->items()) {
      const json::Value* name = entry.find("name");
      if (name == nullptr || !name->is_string())
        throw std::invalid_argument("every galerie entry needs a name and a bild");
      const auto it = std::find_if(
          request.figures.begin(), request.figures.end(),
          [&name](const CcipFigureInput& f) { return f.name == name->str(); });
      if (it == request.figures.end())
        throw std::invalid_argument("galerie name is not a referenz: " +
                                    name->str());
      request.gallery.emplace_back(
          static_cast<std::size_t>(it - request.figures.begin()),
          ImageString(entry.find("bild"), "galerie bild of " + name->str()));
    }
  }
  request.cap = OptionalNumber(body, "ccip_cap", kCcipCap);
  request.margin = OptionalNumber(body, "ccip_abstand", kCcipMargin);
  request.model = default_model;
  if (const json::Value* model = body.find("modell");
      model != nullptr && !model->is_null()) {
    if (!model->is_string() || model->str().empty())
      throw std::invalid_argument("modell must be a model id");
    request.model = model->str();
  }
  return request;
}

/// RGB8 like PIL convert("RGB") (alpha dropped, see core/image.cpp).
ccip::RgbImage ReadRgb(const std::string& input, const std::string& what) {
  const std::string url = StartsWith(input, "data:") ||
                                  StartsWith(input, "https://")
                              ? input
                              : "data:image/png;base64," + input;
  core::ImageReadBudget budget;
  core::Image rgb;
  try {
    rgb = core::DecodeImage(core::ReadImageUrl(url, budget));
  } catch (const std::exception& error) {
    throw std::invalid_argument(what + ": " + error.what());
  }
  ccip::RgbImage image;
  image.width = static_cast<int>(rgb.width);
  image.height = static_cast<int>(rgb.height);
  image.rgb = std::move(rgb.pixels);
  return image;
}

RgbaImage ToRgba(const ccip::RgbImage& image) {
  RgbaImage out;
  out.width = image.width;
  out.height = image.height;
  const std::size_t pixels = static_cast<std::size_t>(image.width) * image.height;
  out.rgba.resize(pixels * 4);
  for (std::size_t i = 0; i < pixels; ++i) {
    out.rgba[i * 4] = image.rgb[i * 3];
    out.rgba[i * 4 + 1] = image.rgb[i * 3 + 1];
    out.rgba[i * 4 + 2] = image.rgb[i * 3 + 2];
    out.rgba[i * 4 + 3] = 255;
  }
  return out;
}

std::string HashText(std::string_view text) {
  return crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

double Round(double value, double scale) {
  return std::round(value * scale) / scale;
}

/// Head crop of a face box (ccip_ref.head_crop), at least one pixel.
Box HeadBox(const ccip::Face& face, int width, int height) {
  const auto b = ccip::HeadCropBox(face.box, width, height, kHeadGrow);
  Box box{b[0], b[1], b[2], b[3]};
  box[0] = std::clamp(box[0], 0, std::max(0, width - 1));
  box[1] = std::clamp(box[1], 0, std::max(0, height - 1));
  box[2] = std::clamp(box[2], box[0] + 1, width);
  box[3] = std::clamp(box[3], box[1] + 1, height);
  return box;
}

ccip::RgbImage CropRgb(const ccip::RgbImage& image, const Box& box) {
  return ccip::Crop(image, box[0], box[1], box[2], box[3]);
}

/// Asks the 27B for the feature JSON; an answer without JSON reads as no
/// features (nothing is dropped then).
json::Value AskFeatures(const Session& session, json::Value content) {
  const std::string answer =
      session.Ask(std::move(content), false, kCcipFeatureTokens);
  if (auto value = JsonFrom(answer, false))
    return std::move(*value);
  if (auto value = JsonFrom(RepairJson(answer), false))
    return std::move(*value);
  return json::Value::object();
}

HttpResponse RelayUpstream(const UpstreamError& error) {
  HttpResponse response;
  response.status = error.status;
  response.reason = error.status == 404   ? "Not Found"
                    : error.status == 503 ? "Service Unavailable"
                                          : "Upstream Error";
  response.body = error.body;
  response.headers = {
      {"Content-Type", error.content_type.empty() ? "application/json"
                                                  : error.content_type}};
  return response;
}

}  // namespace

/// Models and caches of "verfahren": "ccip", shared by all requests.
struct CcipState {
  std::mutex load_mutex;
  std::unique_ptr<ccip::CcipModel> model;
  std::unique_ptr<ccip::FaceDetector> detector;
  /// CPU work (detection, embeddings) and the embedding cache.
  std::mutex compute_mutex;
  std::map<std::string, std::vector<std::vector<float>>> embeddings;
  std::mutex features_mutex;
  std::map<std::string, json::Value> figure_features;  // by SHA-256 of text

  bool Ensure(const Options& options, std::string* error) {
    std::lock_guard<std::mutex> lock(load_mutex);
    if (model != nullptr && detector != nullptr)
      return true;
    if (options.ccip_model_dir.empty() || options.ccip_face_dir.empty()) {
      *error = "CCIP is not configured: start the router with "
               "--ccip-model-dir and --ccip-face-dir";
      return false;
    }
    const std::filesystem::path need[] = {
        options.ccip_model_dir / "ccip_caformer.safetensors",
        options.ccip_model_dir / "ccip_caformer.json",
        options.ccip_face_dir / "face_yolov8n.safetensors",
        options.ccip_face_dir / "face_yolov8n.json"};
    for (const auto& path : need) {
      std::error_code ec;
      if (!std::filesystem::is_regular_file(path, ec)) {
        *error = "CCIP model file missing: " + path.string() +
                 " (convert with src/models/ccip/reference/convert_weights.py)";
        return false;
      }
    }
    std::string load_error;
    auto loaded_model = ccip::CcipModel::Load(options.ccip_model_dir, &load_error);
    if (loaded_model == nullptr) {
      *error = "CCIP model: " + load_error;
      return false;
    }
    auto loaded_detector = ccip::FaceDetector::Load(options.ccip_face_dir, &load_error);
    if (loaded_detector == nullptr) {
      *error = "face detector: " + load_error;
      return false;
    }
    model = std::move(loaded_model);
    detector = std::move(loaded_detector);
    return true;
  }

  /// Embeddings of one reference (whole image and centre-face head crop) or
  /// gallery image (centre-face head crop, else whole), cached by SHA-256 of
  /// the image string. compute_mutex held.
  const std::vector<std::vector<float>>& ImageEmbeddings(const std::string& image,
                                                         bool reference,
                                                         const std::string& what) {
    const std::string key = (reference ? "ref:" : "gal:") + HashText(image);
    if (const auto it = embeddings.find(key); it != embeddings.end())
      return it->second;
    const ccip::RgbImage rgb = ReadRgb(image, what);
    const std::vector<ccip::Face> faces = detector->Detect(rgb);
    const int centre = ccip::CentreFace(faces, rgb.width, rgb.height);
    std::vector<std::vector<float>> out;
    if (reference || centre < 0)
      out.push_back(model->Embed(rgb));
    if (centre >= 0)
      out.push_back(model->Embed(CropRgb(
          rgb, HeadBox(faces[static_cast<std::size_t>(centre)], rgb.width,
                       rgb.height))));
    if (embeddings.size() >= kMaxCcipCacheEntries)
      embeddings.clear();
    return embeddings.emplace(key, std::move(out)).first->second;
  }

  /// Steckbrief features, read once per text.
  json::Value FigureFeatures(const Session& session, const std::string& text) {
    if (text.empty())
      return json::Value::object();
    const std::string key = HashText(text);
    {
      std::lock_guard<std::mutex> lock(features_mutex);
      if (const auto it = figure_features.find(key); it != figure_features.end())
        return it->second;
    }
    json::Value content = json::Value::array();
    content.push_back(TextPart(CcipFigurePrompt(text)));
    json::Value features = AskFeatures(session, std::move(content));
    std::lock_guard<std::mutex> lock(features_mutex);
    figure_features[key] = features;
    return features;
  }
};

std::string StripThinking(std::string_view text) {
  constexpr std::string_view kOpen = "<think>";
  constexpr std::string_view kClose = "</think>";
  std::string out;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const auto open = text.find(kOpen, pos);
    if (open == std::string_view::npos) {
      out.append(text.substr(pos));
      break;
    }
    const auto close = text.find(kClose, open + kOpen.size());
    if (close == std::string_view::npos) {
      // re.sub leaves an unclosed block alone.
      out.append(text.substr(pos));
      break;
    }
    out.append(text.substr(pos, open - pos));
    pos = close + kClose.size();
  }
  // A closing tag without its opener: everything before it is thinking.
  if (const auto lone = out.rfind(kClose);
      lone != std::string::npos && out.find(kOpen) == std::string::npos)
    out.erase(0, lone + kClose.size());
  return out;
}

std::optional<json::Value> JsonFrom(std::string_view raw, bool want_array) {
  const std::string text = StripThinking(raw);
  const char opener = want_array ? '[' : '{';
  const char closer = want_array ? ']' : '}';
  const auto end = text.rfind(closer);
  if (end == std::string::npos || end == 0)
    return std::nullopt;
  auto start = text.rfind(opener, end - 1);
  while (start != std::string::npos) {
    try {
      json::Value value =
          json::parse(std::string_view(text).substr(start, end + 1 - start));
      if (want_array ? value.is_array() : value.is_object())
        return value;
    } catch (const std::exception&) {
      // Not a complete value from here; try the next opener to the left.
    }
    if (start == 0)
      break;
    start = text.rfind(opener, start - 1);
  }
  return std::nullopt;
}

namespace {

/// Python str.isspace() for one code point (what \s matches in a str pattern).
bool IsPySpace(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 ||
         c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
         c == 0x3000;
}

/// The code point starting at byte `pos` (invalid UTF-8: the byte itself).
char32_t CodePointAt(std::string_view text, std::size_t pos) {
  const unsigned char lead = static_cast<unsigned char>(text[pos]);
  int extra = 0;
  char32_t cp = lead;
  if (lead >= 0xF0 && lead < 0xF8) {
    extra = 3;
    cp = lead & 0x07;
  } else if (lead >= 0xE0) {
    extra = 2;
    cp = lead & 0x0F;
  } else if (lead >= 0xC0) {
    extra = 1;
    cp = lead & 0x1F;
  } else {
    return lead;
  }
  if (pos + extra >= text.size())
    return lead;
  for (int k = 1; k <= extra; ++k) {
    const unsigned char next = static_cast<unsigned char>(text[pos + k]);
    if ((next & 0xC0) != 0x80)
      return lead;
    cp = (cp << 6) | (next & 0x3F);
  }
  return cp;
}

/// The code point that ends right before byte `pos`, nullopt at the start.
std::optional<char32_t> CodePointBefore(std::string_view text,
                                        std::size_t pos) {
  if (pos == 0)
    return std::nullopt;
  std::size_t start = pos - 1;
  while (start > 0 && pos - start < 4 &&
         (static_cast<unsigned char>(text[start]) & 0xC0) == 0x80)
    --start;
  return CodePointAt(text.substr(0, pos), start);
}

bool IsDigit(char c) { return c >= '0' && c <= '9'; }

/// Lookbehind [\[,:\s] of repair_json.
bool OpensNumber(std::string_view text, std::size_t pos) {
  const auto before = CodePointBefore(text, pos);
  return before.has_value() && (*before == '[' || *before == ',' ||
                                *before == ':' || IsPySpace(*before));
}

}  // namespace

std::string RepairJson(std::string_view input) {
  // Three re.sub passes in figuren.py order; each scans left to right over
  // the previous result, and a match consumes its digit.
  // (1) (?<=[\[,:\s])(-?)\.(\d) -> \1 0.\2
  std::string first;
  first.reserve(input.size() + 8);
  for (std::size_t i = 0; i < input.size();) {
    if (OpensNumber(input, i)) {
      const std::size_t dot = input[i] == '-' ? i + 1 : i;
      if (dot + 1 < input.size() && input[dot] == '.' &&
          IsDigit(input[dot + 1])) {
        if (dot != i)
          first.push_back('-');
        first += "0.";
        first.push_back(input[dot + 1]);
        i = dot + 2;
        continue;
      }
    }
    first.push_back(input[i++]);
  }
  // (2) (\d)\.(?=[\s,\]}]) -> \1
  std::string second;
  second.reserve(first.size());
  for (std::size_t i = 0; i < first.size();) {
    if (IsDigit(first[i]) && i + 2 < first.size() && first[i + 1] == '.') {
      const char32_t next = CodePointAt(first, i + 2);
      if (next == ',' || next == ']' || next == '}' || IsPySpace(next)) {
        second.push_back(first[i]);
        i += 2;
        continue;
      }
    }
    second.push_back(first[i++]);
  }
  // (3) (?<=[\[,:\s])\+(\d) -> \1
  std::string out;
  out.reserve(second.size());
  for (std::size_t i = 0; i < second.size();) {
    if (second[i] == '+' && i + 1 < second.size() && IsDigit(second[i + 1]) &&
        OpensNumber(second, i)) {
      out.push_back(second[i + 1]);
      i += 2;
      continue;
    }
    out.push_back(second[i++]);
  }
  return out;
}

std::optional<Box> ToPixels(const json::Value& box, int width, int height) {
  if (!box.is_array() || box.size() != 4)
    return std::nullopt;
  std::array<double, 4> v{};
  for (std::size_t i = 0; i < 4; ++i) {
    const auto number = AsNumber(box.items()[i]);
    if (!number.has_value())
      return std::nullopt;
    v[i] = *number;
  }
  const double largest = *std::max_element(v.begin(), v.end());
  if (largest > 2) {
    // 0..1000 box with one value written as a fraction (lauf_170: .948).
    for (double& value : v)
      if (value > 0 && value < 1)
        value *= 1000;
  } else if (largest <= 1) {
    // Whole box given as 0..1 fractions.
    for (double& value : v)
      value *= 1000;
  }
  const auto scale = [](double value, int size) {
    return static_cast<int>(std::nearbyint(value * size / 1000));
  };
  return Box{scale(v[0], width), scale(v[1], height), scale(v[2], width),
             scale(v[3], height)};
}

Box HeadCrop(const Box& head, int width, int height) {
  const auto floor_div3 = [](int value) {
    return value >= 0 ? value / 3 : -((-value + 2) / 3);
  };
  const int pad_x = floor_div3(head[2] - head[0]);
  const int pad_y = floor_div3(head[3] - head[1]);
  const int x0 = std::clamp(head[0] - pad_x, 0, std::max(0, width - 1));
  const int y0 = std::clamp(head[1] - pad_y, 0, std::max(0, height - 1));
  const int x1 = std::clamp(head[2] + pad_x, x0 + 1, std::max(x0 + 1, width));
  const int y1 = std::clamp(head[3] + pad_y, y0 + 1, std::max(y0 + 1, height));
  return Box{x0, y0, x1, y1};
}

Box TorsoCrop(const Box& box, const Box& kopf_box, int width, int height) {
  const int head_height = kopf_box[3] - kopf_box[1];
  const int bottom =
      std::min(box[3], kopf_box[3] + static_cast<int>(head_height * 3.2));
  const int x0 = std::clamp(std::max(0, box[0]), 0, std::max(0, width - 1));
  const int y0 =
      std::clamp(std::max(0, kopf_box[1]), 0, std::max(0, height - 1));
  const int x1 =
      std::clamp(std::min(width, box[2]), x0 + 1, std::max(x0 + 1, width));
  const int y1 = std::clamp(std::min(height, std::max(bottom, kopf_box[3] + 8)),
                            y0 + 1, std::max(y0 + 1, height));
  return Box{x0, y0, x1, y1};
}

std::optional<std::string> ColourFamily(std::string_view text) {
  // figuren.py FAMILIEN, in its order (the first family that matches wins).
  static const std::vector<std::pair<std::string, std::vector<std::string>>>
      kFamilies = {
          {"weiss", {"weiss", "wei\xc3\x9f", "white"}},
          {"creme",
           {"creme", "cream", "beige", "elfenbein", "ivory", "ocker", "tan"}},
          {"grau", {"grau", "grey", "gray", "silber"}},
          {"braun", {"braun", "brown", "hellbraun", "khaki"}},
          {"blau", {"blau", "blue", "navy", "marine"}},
          {"gruen", {"gruen", "gr\xc3\xbcn", "green", "oliv"}},
          {"rot", {"rot", "red", "bordeaux", "weinrot"}},
          {"gelb", {"gelb", "yellow", "gold"}},
          {"schwarz", {"schwarz", "black", "dunkel", "dark"}},
          {"rosa", {"rosa", "pink"}},
      };
  const std::string lower = LowerText(text);
  for (const auto& [family, words] : kFamilies)
    for (const std::string& word : words)
      if (lower.find(word) != std::string::npos)
        return family;
  return std::nullopt;
}

json::Value CheckCostumeItems(const json::Value& items) {
  json::Value out = json::Value::array();
  for (const json::Value& entry : items.items()) {
    if (!entry.is_object())
      continue;
    json::Value item = entry;
    const json::Value* teil = item.find("teil");
    const std::string part = LowerText(
        teil == nullptr      ? std::string()
        : teil->is_string() ? teil->str()
                            : teil->dump());
    if (StartsWith(part, "hemd") || StartsWith(part, "shirt") ||
        StartsWith(part, "krawatte") || StartsWith(part, "tie")) {
      const auto family_of = [&item](const char* key) {
        const json::Value* value = item.find(key);
        return value != nullptr && value->is_string()
                   ? ColourFamily(value->str())
                   : std::nullopt;
      };
      const auto wanted = family_of("soll");
      const auto seen = family_of("ist");
      if (wanted && seen && *wanted != *seen &&
          MemberTruthy(item, "ok", true)) {
        item["ok"] = false;
        item["regel"] = "Farbfamilie " + *wanted + " != " + *seen;
      }
    }
    out.push_back(std::move(item));
  }
  return out;
}

std::pair<int, int> FitSize(int width, int height, int max_side) {
  const int longer = std::max(width, height);
  if (longer <= max_side || longer <= 0)
    return {width, height};
  const double scale = static_cast<double>(max_side) / longer;
  return {std::max(1, static_cast<int>(std::lround(width * scale))),
          std::max(1, static_cast<int>(std::lround(height * scale)))};
}

std::vector<Assignment> Assign(const std::vector<Person>& people,
                               const std::vector<std::string>& names) {
  std::vector<std::size_t> order(people.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [&people](std::size_t a, std::size_t b) {
                     return people[a].box[0] < people[b].box[0];
                   });
  std::vector<Assignment> out;
  std::vector<std::string> free = names;
  std::vector<bool> taken(people.size(), false);
  for (const std::size_t index : order) {
    const std::string badge = BadgeLetters(people[index].schild);
    if (badge.empty())
      continue;
    const std::string_view badge3 = FirstCodePoints(badge, 3);
    for (auto it = free.begin(); it != free.end(); ++it) {
      const std::string upper = UpperAscii(*it);
      const std::string_view name3 = FirstCodePoints(upper, 3);
      if (StartsWith(badge, name3) || StartsWith(upper, badge3)) {
        out.push_back({*it, index, true});
        taken[index] = true;
        free.erase(it);
        break;
      }
    }
  }
  std::size_t next = 0;
  for (const std::size_t index : order) {
    if (taken[index])
      continue;
    if (next >= free.size())
      break;
    out.push_back({free[next++], index, false});
  }
  return out;
}

FigurenService::FigurenService(Options options)
    : options_(std::move(options)), ccip_(std::make_shared<CcipState>()) {
  if (options_.queue == nullptr)
    options_.queue = std::make_shared<cpu::CpuQueue>(4);
}

FigurenService::~FigurenService() = default;

std::optional<HttpResponse> FigurenService::HandleCcip(
    const HttpRequest& request, const json::Value& body,
    std::chrono::steady_clock::time_point started) const {
  CcipRequest parsed;
  try {
    parsed = ParseCcipRequest(body, options_.default_model);
  } catch (const std::exception& error) {
    return Error(400, "Bad Request", error.what(), "invalid_request");
  }
  if (!request.header(kForwardedHeader).empty() && options_.partner_model_ok &&
      !options_.partner_model_ok(parsed.model))
    return Error(503, "Service Unavailable",
                 "model '" + parsed.model +
                     "' takes no work from the partner on this router",
                 "model_drained");
  std::string unavailable;
  const bool ready = ccip_->Ensure(options_, &unavailable);
  // Pool (cpu_pool.hpp): the partner first when this machine is busy or
  // has no models; the body goes unchanged (every image is inline).
  cpu::CpuQueue& queue = *options_.queue;
  const cpu::Route route =
      cpu::Decide(request, static_cast<bool>(options_.relay), !queue.Idle(), !ready);
  if (route == cpu::Route::kTryPartner || route == cpu::Route::kPartnerOnly) {
    const bool force = route == cpu::Route::kPartnerOnly;
    std::optional<HttpResponse> answer;
    if (options_.relay)
      answer = options_.relay(cpu::RelayRequest(request, request.body, force));
    if (answer.has_value() && (force || cpu::PartnerAnswered(*answer))) {
      answer->headers.emplace_back(cpu::kRanOnHeader, "partner");
      return std::move(*answer);
    }
    if (force)
      return Error(503, "Service Unavailable", "no pool partner can run it",
                   "remote_unavailable");
  }
  if (!ready)
    return Error(503, "Service Unavailable", unavailable, "ccip_unavailable");
  if (route == cpu::Route::kLocalIfIdle && !queue.Idle())
    return cpu::Busy("CCIP");
  struct Head {
    ccip::Face face;
    Box kopf{};
    ccip::RgbImage crop;
    std::vector<CcipCandidate> diffs;  // reference order
  };
  std::vector<Head> heads;
  // The CPU part waits its turn in the shared queue; the 27B questions
  // below run after it.
  switch (queue.Enter(request.is_cancelled)) {
    case cpu::CpuQueue::Result::kOk:
      break;
    case cpu::CpuQueue::Result::kFull:
      return cpu::Busy("CCIP");
    case cpu::CpuQueue::Result::kCancelled:
      return Error(499, "Client Closed Request", "cancelled while waiting", "cancelled");
  }
  std::optional<cpu::CpuQueue::Turn> turn;
  turn.emplace(queue);
  try {
    // CPU work: detection, head embeddings, reference/gallery embeddings.
    std::lock_guard<std::mutex> lock(ccip_->compute_mutex);
    ccip::SetCpuThreads(options_.ccip_threads);
    const ccip::RgbImage frame = ReadRgb(parsed.frame, "bild");
    std::vector<ccip::Face> faces = ccip_->detector->Detect(frame);
    std::stable_sort(faces.begin(), faces.end(),
                     [](const ccip::Face& a, const ccip::Face& b) {
                       return a.box[0] < b.box[0];
                     });
    std::vector<std::vector<float>> vectors;
    for (const ccip::Face& face : faces) {
      Head head;
      head.face = face;
      head.kopf = HeadBox(face, frame.width, frame.height);
      head.crop = CropRgb(frame, head.kopf);
      vectors.push_back(ccip_->model->Embed(head.crop));
      heads.push_back(std::move(head));
    }
    if (!heads.empty()) {
      // Per figure: references (whole + head) and its gallery crops.
      std::vector<std::vector<std::vector<float>>> owned(parsed.figures.size());
      for (std::size_t f = 0; f < parsed.figures.size(); ++f) {
        const CcipFigureInput& figure = parsed.figures[f];
        for (std::size_t i = 0; i < figure.images.size(); ++i) {
          for (const auto& v : ccip_->ImageEmbeddings(
                   figure.images[i], true,
                   "referenz " + figure.name + " bild " + std::to_string(i)))
            owned[f].push_back(v);
        }
      }
      for (std::size_t g = 0; g < parsed.gallery.size(); ++g) {
        const auto& [f, image] = parsed.gallery[g];
        for (const auto& v : ccip_->ImageEmbeddings(
                 image, false, "galerie " + std::to_string(g)))
          owned[f].push_back(v);
      }
      for (std::size_t h = 0; h < heads.size(); ++h) {
        for (std::size_t f = 0; f < parsed.figures.size(); ++f) {
          double best = -1.0;
          for (const auto& r : owned[f]) {
            double dot = 0;
            for (std::size_t k = 0; k < r.size() && k < vectors[h].size(); ++k)
              dot += static_cast<double>(r[k]) * vectors[h][k];
            best = std::max(best, dot);
          }
          heads[h].diffs.push_back(
              {parsed.figures[f].name, std::clamp((1.0 - best) / 2.0, 0.0, 1.0)});
        }
      }
    }
  } catch (const std::invalid_argument& error) {
    return Error(400, "Bad Request", error.what(), "invalid_request");
  } catch (const std::exception& error) {
    return Error(500, "Internal Server Error", error.what(), "figuren_failed");
  }
  turn.reset();
  try {
    const Session session(options_.fetch, parsed.model);
    // Figures with a Steckbrief can be checked against read features.
    std::map<std::string, json::Value> has_profile;
    for (const CcipFigureInput& figure : parsed.figures) {
      if (!figure.profile.empty()) {
        json::Value marker = json::Value::object();
        marker["steckbrief"] = true;
        has_profile[figure.name] = std::move(marker);
      }
    }
    std::map<std::string, json::Value> figure_features;
    json::Value figures_out = json::Value::array();
    for (Head& head : heads) {
      const std::vector<CcipCandidate> sorted = SortCandidates(head.diffs);
      std::optional<json::Value> seen;
      if (CcipNeedsFeatures(sorted, has_profile, parsed.cap)) {
        for (std::size_t i = 0; i < sorted.size() && i < kCcipTop; ++i) {
          const std::string& name = sorted[i].name;
          if (figure_features.count(name) != 0)
            continue;
          const auto it = std::find_if(
              parsed.figures.begin(), parsed.figures.end(),
              [&name](const CcipFigureInput& f) { return f.name == name; });
          figure_features[name] = ccip_->FigureFeatures(session, it->profile);
        }
        json::Value content = json::Value::array();
        content.push_back(
            ImagePart(DataUrl(ToRgba(head.crop), kCcipFeatureSide)));
        content.push_back(TextPart(CcipCropPrompt()));
        seen = AskFeatures(session, std::move(content));
      }
      const CcipDecision decision =
          DecideCcip(sorted, figure_features, seen ? &*seen : nullptr,
                     parsed.cap, parsed.margin);
      json::Value person = json::Value::object();
      person["name"] = decision.name;
      person["box"] = BoxJson({static_cast<int>(std::lround(head.face.box[0])),
                               static_cast<int>(std::lround(head.face.box[1])),
                               static_cast<int>(std::lround(head.face.box[2])),
                               static_cast<int>(std::lround(head.face.box[3]))});
      person["kopf_box"] = BoxJson(head.kopf);
      person["gesicht"] = Round(head.face.score, 1000);
      person["beste"] = decision.beste;
      person["zweitbeste"] = decision.zweitbeste;
      person["abstand"] = Round(decision.abstand, 10000);
      json::Value diff = json::Value::object();
      for (const CcipCandidate& c : head.diffs)
        diff[c.name] = Round(c.diff, 10000);
      person["diff"] = std::move(diff);
      json::Value top = json::Value::array();
      for (const CcipCandidate& c : decision.top)
        top.push_back(c.name);
      person["kandidaten"] = std::move(top);
      json::Value kept = json::Value::array();
      for (const CcipCandidate& c : decision.kept)
        kept.push_back(c.name);
      person["passend"] = std::move(kept);
      person["merkmale"] = seen ? *seen : json::Value(nullptr);
      person["llm_gefragt"] = seen.has_value();
      person["begruendung"] = decision.begruendung;
      figures_out.push_back(std::move(person));
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
            .count();
    json::Value out = json::Value::object();
    out["verfahren"] = "ccip";
    out["figuren"] = std::move(figures_out);
    out["sekunden"] = std::round(seconds * 10) / 10;
    return JsonResponse(200, "OK", out.dump());
  } catch (const UpstreamError& error) {
    return RelayUpstream(error);
  } catch (const AnswerError& error) {
    return Error(502, "Bad Gateway", error.what(), "model_answer_invalid");
  } catch (const std::exception& error) {
    return Error(500, "Internal Server Error", error.what(), "figuren_failed");
  }
}

std::optional<HttpResponse> FigurenService::Handle(
    const HttpRequest& request) const {
  if (request.path != "/v1/figuren")
    return std::nullopt;
  if (request.method != "POST")
    return Error(405, "Method Not Allowed", "use POST", "method_not_allowed");
  const auto started = std::chrono::steady_clock::now();
  // "verfahren": "ccip" is opt-in; without it (or with "llm") the request
  // takes the unchanged path below.
  {
    json::Value peek;
    bool is_object = false;
    try {
      peek = json::parse(request.body);
      is_object = peek.is_object();
    } catch (const std::exception&) {
      // ParseRequest below reports the invalid body as before.
    }
    if (is_object) {
      if (const json::Value* method = peek.find("verfahren");
          method != nullptr && !method->is_null()) {
        if (method->is_string() && method->str() == "ccip")
          return HandleCcip(request, peek, started);
        if (!method->is_string() || method->str() != "llm")
          return Error(400, "Bad Request",
                       "verfahren must be \"ccip\" or \"llm\"",
                       "invalid_request");
      }
    }
  }
  Request parsed;
  try {
    parsed = ParseRequest(request.body, options_.default_model);
  } catch (const std::exception& error) {
    return Error(400, "Bad Request", error.what(), "invalid_request");
  }
  const Session session(options_.fetch, parsed.model);
  try {
    // (1) people, thinking off; (2) assignment.
    const std::vector<Person> people = session.FindPeople(parsed.frame);
    std::vector<std::string> names;
    for (const Reference& reference : parsed.references)
      names.push_back(reference.name);
    const std::vector<Assignment> assigned = Assign(people, names);
    const auto reference_of = [&parsed](const std::string& name) {
      return std::find_if(parsed.references.begin(), parsed.references.end(),
                          [&name](const Reference& r) { return r.name == name; });
    };
    // (3) quick compare for every figure, thinking off (skipped with
    // nur_kostuem).
    std::vector<Verdict> quick;
    if (!parsed.costume_only)
      for (const Assignment& a : assigned)
        quick.push_back(session.Compare(parsed.frame,
                                        people[a.person].kopf_box,
                                        *reference_of(a.name), false));
    // (4) below the threshold: again with thinking; that verdict counts.
    std::vector<json::Value> figures;
    for (std::size_t i = 0; i < assigned.size(); ++i) {
      const Assignment& a = assigned[i];
      const Person& person = people[a.person];
      json::Value figure = json::Value::object();
      figure["name"] = a.name;
      figure["box"] = BoxJson(person.box);
      figure["kopf_box"] = BoxJson(person.kopf_box);
      figure["schild"] = person.schild;
      figure["zuordnung"] = a.by_badge ? "schild" : "reihenfolge";
      if (parsed.costume_only) {
        figures.push_back(std::move(figure));
        continue;
      }
      Verdict verdict = std::move(quick[i]);
      const bool recheck = verdict.similarity < parsed.threshold;
      if (recheck) {
        figure["schnell"] = verdict.similarity;
        verdict = session.Compare(parsed.frame, person.kopf_box,
                                  *reference_of(a.name), true);
      }
      figure["aehnlichkeit"] = verdict.similarity;
      figure["abweichungen"] = std::move(verdict.differences);
      figure["nachgeprueft"] = recheck;
      figures.push_back(std::move(figure));
    }
    // (5) costume for every figure with a front reference, thinking on.
    json::Value figures_out = json::Value::array();
    for (std::size_t i = 0; i < assigned.size(); ++i) {
      const Reference& reference = *reference_of(assigned[i].name);
      json::Value& figure = figures[i];
      if (reference.front.has_value()) {
        CostumeVerdict costume = session.CompareCostume(
            parsed.frame, people[assigned[i].person], reference);
        figure["kostuem_ok"] = costume.ok;
        figure["kostuem_abweichungen"] = std::move(costume.differences);
        figure["kostuem_teile"] = std::move(costume.items);
        figure["steckbrief_widerspricht_referenz"] =
            std::move(costume.contradictions);
      }
      figures_out.push_back(std::move(figure));
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      started)
            .count();
    json::Value body = json::Value::object();
    body["figuren"] = std::move(figures_out);
    body["sekunden"] = std::round(seconds * 10) / 10;
    return JsonResponse(200, "OK", body.dump());
  } catch (const UpstreamError& error) {
    return RelayUpstream(error);
  } catch (const AnswerError& error) {
    return Error(502, "Bad Gateway", error.what(), "model_answer_invalid");
  } catch (const std::exception& error) {
    return Error(500, "Internal Server Error", error.what(), "figuren_failed");
  }
}

}  // namespace gufo::router::figuren
