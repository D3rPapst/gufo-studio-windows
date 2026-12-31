#include "src/cli/serve/router/auth.hpp"

#include <openssl/evp.h>
#include <openssl/rand.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <span>
#include <sstream>
#include <system_error>
#include <utility>

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/router/comfy_graph.hpp"
#include "src/cli/serve/router/pool.hpp"
#include "src/cli/serve/router/strings.hpp"
#include "src/core/crypto/sha256.hpp"

namespace gufo::router::auth {
namespace {

using server::HttpRequest;
using server::HttpResponse;
using server::Logger;

bool Contains(const std::vector<std::string>& list, std::string_view item) {
  return std::find(list.begin(), list.end(), item) != list.end();
}

/// Civil date (proleptic Gregorian, UTC) of unix seconds; Howard
/// Hinnant's days-to-civil, so no locale or time zone library is needed.
struct Civil {
  int year, month, day, hour, minute, second;
};

Civil CivilOf(long long t) {
  long long days = t / 86400;
  long long rem = t % 86400;
  if (rem < 0) {
    rem += 86400;
    --days;
  }
  const long long z = days + 719468;
  const long long era = (z >= 0 ? z : z - 146096) / 146097;
  const long long doe = z - era * 146097;
  const long long yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const long long y = yoe + era * 400;
  const long long doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const long long mp = (5 * doy + 2) / 153;
  const long long d = doy - (153 * mp + 2) / 5 + 1;
  const long long m = mp < 10 ? mp + 3 : mp - 9;
  Civil out;
  out.year = static_cast<int>(m <= 2 ? y + 1 : y);
  out.month = static_cast<int>(m);
  out.day = static_cast<int>(d);
  out.hour = static_cast<int>(rem / 3600);
  out.minute = static_cast<int>(rem % 3600 / 60);
  out.second = static_cast<int>(rem % 60);
  return out;
}

std::string DayOf(long long t) {
  const Civil c = CivilOf(t);
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", c.year, c.month, c.day);
  return buf;
}

std::string IsoOf(long long t) {
  const Civil c = CivilOf(t);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ", c.year,
                c.month, c.day, c.hour, c.minute, c.second);
  return buf;
}

long long NumberOf(const json::Value& object, const std::string& key,
                   long long def = 0) {
  const json::Value* v = object.find(key);
  return v != nullptr && v->is_number()
             ? static_cast<long long>(v->as_double())
             : def;
}

std::vector<std::string> StringsOf(const json::Value& object,
                                   const std::string& key) {
  std::vector<std::string> out;
  const json::Value* v = object.find(key);
  if (v == nullptr || !v->is_array())
    return out;
  for (const json::Value& item : v->items())
    if (item.is_string() && !item.str().empty())
      out.push_back(item.str());
  return out;
}

json::Value ArrayOf(const std::vector<std::string>& list) {
  json::Value out = json::Value::array();
  for (const std::string& item : list)
    out.push_back(item);
  return out;
}

std::string UrlEncode(std::string_view text) {
  std::string out;
  for (const unsigned char c : text) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' ||
        c == '/') {
      out += static_cast<char>(c);
    } else {
      char buf[4];
      std::snprintf(buf, sizeof(buf), "%%%02X", c);
      out += buf;
    }
  }
  return out;
}

std::string CookieValue(const HttpRequest& req, std::string_view name) {
  const std::string header = req.header("Cookie");
  std::size_t begin = 0;
  while (begin < header.size()) {
    const auto end = std::min(header.find(';', begin), header.size());
    const std::string_view pair = Trim(std::string_view(header).substr(
        begin, end - begin));
    const auto eq = pair.find('=');
    if (eq != std::string_view::npos && Trim(pair.substr(0, eq)) == name)
      return std::string(Trim(pair.substr(eq + 1)));
    begin = end + 1;
  }
  return "";
}

std::string BearerOf(const HttpRequest& req) {
  const std::string header = req.header("Authorization");
  constexpr std::string_view kBearer = "Bearer ";
  if (header.size() <= kBearer.size())
    return "";
  for (std::size_t i = 0; i < kBearer.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(header[i])) !=
        std::tolower(static_cast<unsigned char>(kBearer[i])))
      return "";
  }
  return std::string(Trim(std::string_view(header).substr(kBearer.size())));
}

std::string MultipartBoundary(const HttpRequest& req) {
  const std::string type = req.header("Content-Type");
  const std::string lower = Lower(type);
  if (lower.find("multipart/form-data") == std::string::npos)
    return "";
  const auto at = lower.find("boundary=");
  if (at == std::string::npos)
    return "";
  std::string_view value = std::string_view(type).substr(at + 9);
  if (const auto semi = value.find(';'); semi != std::string_view::npos)
    value = value.substr(0, semi);
  value = Trim(value);
  if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
    value = value.substr(1, value.size() - 2);
  return std::string(value);
}

void CollectStrings(const json::Value& value, bool all, int depth,
                    std::vector<std::string>* out) {
  if (depth > 32)
    return;
  if (value.is_object()) {
    for (const auto& [key, member] : value.members()) {
      const bool prompt_key = key == "prompt" || key == "negative_prompt" ||
                              key == "negativ_prompt" ||
                              key == "negativer_prompt";
      if (member.is_string()) {
        if (all || prompt_key)
          out->push_back(member.str());
      } else {
        CollectStrings(member, all, depth + 1, out);
      }
    }
  } else if (value.is_array()) {
    for (const json::Value& item : value.items()) {
      if (item.is_string()) {
        if (all)
          out->push_back(item.str());
      } else {
        CollectStrings(item, all, depth + 1, out);
      }
    }
  }
}

HttpResponse Json(int status, std::string_view reason, const json::Value& body,
                  std::vector<std::pair<std::string, std::string>> headers = {}) {
  headers.emplace_back("Content-Type", "application/json");
  headers.emplace_back("Cache-Control", "no-store");
  return HttpResponse{.status = status,
                      .reason = std::string(reason),
                      .body = body.dump(),
                      .headers = std::move(headers)};
}

HttpResponse JsonOk(const json::Value& body) { return Json(200, "OK", body); }

HttpResponse NotFound() {
  return AuthError(404, "Not Found", "no route for this path", "not_found");
}

std::string SessionCookie(std::string_view id, long long max_age) {
  std::string out = std::string(kSessionCookie) + "=" + std::string(id) +
                    "; Path=/; HttpOnly; SameSite=Lax; Max-Age=" +
                    std::to_string(max_age);
  return out;
}

std::string RequestAddress(const HttpRequest& req) {
  return req.client_id.empty() ? std::string("?") : req.client_id;
}

/// The headers that carry an identity the gate (or the partner) sets:
/// never from a client.
bool IsIdentityHeader(std::string_view name) {
  return EqualsIgnoreCase(name, kUserHeader) ||
         EqualsIgnoreCase(name, kRightsHeader) ||
         EqualsIgnoreCase(name, kInternalHeader) ||
         EqualsIgnoreCase(name, kPoolKeyHeader);
}

void DropIdentityHeaders(HttpRequest* req) {
  std::erase_if(req->headers, [](const auto& header) {
    return IsIdentityHeader(header.first);
  });
}

const char* kDefaultFilterWords =
    "# Wortsperre fuer Bild- und Video-Prompts (gufo 2.0.3): ein Wort je "
    "Zeile,\n"
    "# Gross-/Kleinschreibung egal, * am Ende = auch Wortformen (nackt* "
    "trifft nackte).\n"
    "# Gilt fuer Nutzer mit filter = an; admin ist frei. Zeilen mit # sind "
    "Kommentare.\n"
    "# Word filter for image and video prompts: one word per line, "
    "case-insensitive,\n"
    "# trailing * = any word form. Applies to users with filter = on.\n"
    "nackt*\n"
    "nude*\n"
    "naked\n"
    "nsfw\n"
    "porn*\n"
    "sex*\n"
    "erotik*\n"
    "erotic*\n"
    "hentai\n"
    "xxx\n"
    "blut*\n"
    "blood*\n"
    "gore\n"
    "gewalt*\n"
    "violen*\n"
    "waffe*\n"
    "weapon*\n"
    "toet*\n"
    "töt*\n"
    "kill*\n"
    "leiche*\n"
    "corpse*\n"
    "drogen\n"
    "drugs\n"
    "nazi*\n"
    "hakenkreuz\n"
    "swastika\n";

}  // namespace

// ---------------------------------------------------------------------------
// Small helpers

const char* ModeName(Mode mode) {
  switch (mode) {
    case Mode::kLan:
      return "lan";
    case Mode::kAll:
      return "all";
    default:
      return "off";
  }
}

bool ParseMode(std::string_view text, Mode* out) {
  const std::string value = Lower(Trim(text));
  if (value == "off")
    *out = Mode::kOff;
  else if (value == "lan")
    *out = Mode::kLan;
  else if (value == "all")
    *out = Mode::kAll;
  else
    return false;
  return true;
}

bool ParseLoopbackPolicy(std::string_view text, LoopbackPolicy* out) {
  const std::string value = Lower(Trim(text));
  if (value == "admin")
    *out = LoopbackPolicy::kAdmin;
  else if (value == "login")
    *out = LoopbackPolicy::kLogin;
  else
    return false;
  return true;
}

bool IsArea(std::string_view area) {
  for (const std::string_view known : kAreas)
    if (known == area)
      return true;
  return false;
}

bool IsRole(std::string_view role) {
  for (const char* known : kRoles)
    if (role == known)
      return true;
  return false;
}

bool IsValidName(std::string_view name) {
  if (name.empty() || name.size() > 32)
    return false;
  for (const unsigned char c : name) {
    if (!(std::islower(c) || std::isdigit(c) || c == '.' || c == '_' ||
          c == '-'))
      return false;
  }
  return true;
}

bool IsReservedName(std::string_view name) {
  return name == "lokal" || name == "partner";
}

bool IsLoopback(std::string_view address) {
  return address == "::1" || address == "[::1]" ||
         address.starts_with("127.") || address.starts_with("::ffff:127.");
}

long long NowUnix() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

namespace {
long long NowUnixMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}
}  // namespace

std::string HexOf(std::string_view bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (const unsigned char c : bytes) {
    out += kDigits[c >> 4];
    out += kDigits[c & 15];
  }
  return out;
}

std::string BytesOfHex(std::string_view hex) {
  std::string out;
  if (hex.size() % 2 != 0)
    return out;
  const auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
      return c - 'A' + 10;
    return -1;
  };
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
    const int hi = nibble(hex[i]);
    const int lo = nibble(hex[i + 1]);
    if (hi < 0 || lo < 0)
      return {};
    out += static_cast<char>(hi * 16 + lo);
  }
  return out;
}

std::string RandomHex(std::size_t bytes) {
  std::string raw(bytes, '\0');
  if (RAND_bytes(reinterpret_cast<unsigned char*>(raw.data()),
                 static_cast<int>(bytes)) != 1) {
    // OpenSSL's generator refused (never seen on Windows or Linux); the
    // caller must not get a predictable value.
    return {};
  }
  return HexOf(raw);
}

std::string Sha256Hex(std::string_view text) {
  return crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

std::string Pbkdf2Hex(std::string_view password, std::string_view salt,
                      long long rounds) {
  unsigned char out[32];
  if (rounds <= 0 || rounds > 10000000)
    return {};
  if (PKCS5_PBKDF2_HMAC(password.data(), static_cast<int>(password.size()),
                        reinterpret_cast<const unsigned char*>(salt.data()),
                        static_cast<int>(salt.size()),
                        static_cast<int>(rounds), EVP_sha256(), sizeof(out),
                        out) != 1)
    return {};
  return HexOf(std::string_view(reinterpret_cast<const char*>(out), sizeof(out)));
}

bool ConstantTimeEquals(std::string_view a, std::string_view b) {
  if (a.size() != b.size())
    return false;
  unsigned char diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  return diff == 0;
}

std::string MaskEmail(std::string_view email) {
  if (email.empty())
    return {};
  const auto at = email.rfind('@');
  if (at == std::string_view::npos || at == 0)
    return std::string(email.substr(0, 1)) + "***";
  return std::string(email.substr(0, 1)) + "***" +
         std::string(email.substr(at));
}

std::string NormalizePeer(std::string_view address) {
  std::string out = Lower(Trim(address));
  if (out.size() >= 2 && out.front() == '[' && out.back() == ']')
    out = out.substr(1, out.size() - 2);
  if (out.starts_with("::ffff:") && out.find('.') != std::string::npos)
    out.erase(0, 7);
  for (const unsigned char c : out)
    if (!(std::isxdigit(c) || c == '.' || c == ':' || c == '%'))
      return {};
  return out;
}

bool IsProxyHeaderName(std::string_view name) {
  if (name.empty() || name.size() > 64)
    return false;
  for (const unsigned char c : name)
    if (!(std::isalnum(c) || c == '-' || c == '_'))
      return false;
  for (const char* taken :
       {kUserHeader, kRightsHeader, kInternalHeader, kPoolKeyHeader,
        "Authorization", "Cookie", "Host", "Origin", "Content-Type",
        "Content-Length", "X-Gufo-Pool", "X-Gufo-Job", "X-Forwarded-Proto",
        "Sec-Fetch-Site"})
    if (EqualsIgnoreCase(name, taken))
      return false;
  return true;
}

void Settings::ConfigureProxyLogin(const ProxyLogin& config,
                                   std::vector<std::string>* warnings) {
  proxy_login = false;
  proxy_login_requested = config.on;
  proxy_login_key.clear();
  if (!config.user_header.empty())
    proxy_login_user_header = config.user_header;
  if (!config.email_header.empty())
    proxy_login_email_header = config.email_header;
  if (!config.key_header.empty())
    proxy_login_key_header = config.key_header;
  proxy_login_logout_url = config.logout_url;
  proxy_login_admins = config.admins;
  proxy_login_provider_name = config.provider_name;
  proxy_login_auto_create = false;
  const auto auto_off = [&](const std::string& why) {
    if (warnings != nullptr)
      warnings->push_back("proxy-login-auto-create is off: " + why);
  };
  proxy_login_peers.clear();
  bool bad_peer = false;
  for (const std::string& part :
       Split(config.peers.empty() ? "127.0.0.1,::1" : config.peers, ',')) {
    const std::string peer = NormalizePeer(part);
    if (peer.empty())
      bad_peer = true;
    else if (!Contains(proxy_login_peers, peer))
      proxy_login_peers.push_back(peer);
  }
  if (!config.on) {
    if (config.auto_create)
      auto_off("it needs proxy-login = on");
    return;
  }
  const auto off = [&](const std::string& why) {
    if (warnings != nullptr)
      warnings->push_back("proxy-login is off: " + why);
    if (config.auto_create)
      auto_off("proxy login is off");
  };
  if (mode == Mode::kOff)
    return off("auth = off has no accounts to sign in to (set auth = lan or "
               "all)");
  if (!IsProxyHeaderName(proxy_login_user_header) ||
      !IsProxyHeaderName(proxy_login_email_header) ||
      !IsProxyHeaderName(proxy_login_key_header))
    return off("a proxy-login-*-header name is not a usable header name");
  if (EqualsIgnoreCase(proxy_login_user_header, proxy_login_email_header) ||
      EqualsIgnoreCase(proxy_login_user_header, proxy_login_key_header) ||
      EqualsIgnoreCase(proxy_login_email_header, proxy_login_key_header))
    return off("the user, email and key headers must be three different "
               "headers");
  if (bad_peer || proxy_login_peers.empty())
    return off("proxy-login-peers takes IP addresses (127.0.0.1,::1,...)");
  if (config.key.empty())
    return off("the proxy key is not set (proxy-login-key-env / "
               "proxy-login-key-file)");
  if (config.key.size() < kProxyKeyMinLength)
    return off("the proxy key is shorter than " +
               std::to_string(kProxyKeyMinLength) + " characters");
  proxy_login_key = config.key;
  proxy_login = true;
  if (!config.auto_create)
    return;
  // An automatic account is a plain user: never an admin (the proxy's
  // word alone would make one) and no service account (no browser login).
  const std::string role =
      config.auto_role.empty() ? "nutzer" : Lower(Trim(config.auto_role));
  if (role != "nutzer")
    return auto_off("proxy-login-auto-role takes nutzer (an automatic "
                    "account is never an admin and no service account)");
  Rights rights;
  for (const std::string& part :
       Split(config.auto_areas.empty() ? "text" : config.auto_areas, ',')) {
    const std::string area = Lower(part);
    if (!IsArea(area))
      return auto_off("proxy-login-auto-areas names an unknown area '" +
                      area + "'");
    if (!Contains(rights.bereiche, area))
      rights.bereiche.push_back(area);
  }
  // An empty list would mean "every area".
  if (rights.bereiche.empty())
    return auto_off("proxy-login-auto-areas names no area");
  rights.modelle = Split(config.auto_models, ',');
  rights.filter = true;
  rights.tageslimit = std::max<long long>(0, config.auto_daily_limit);
  rights.pool = config.auto_pool;
  proxy_login_auto_role = role;
  proxy_login_auto_rights = std::move(rights);
  proxy_login_auto_per_hour = std::max<long long>(0, config.auto_per_hour);
  proxy_login_auto_per_day = std::max<long long>(0, config.auto_per_day);
  proxy_login_auto_create = true;
}

HttpResponse AuthError(int status, std::string_view reason,
                       std::string_view message, std::string_view code) {
  json::Value detail = json::Value::object();
  detail["message"] = std::string(message);
  detail["type"] = status == 401   ? "authentication_error"
                   : status == 403 ? "permission_error"
                   : status == 429 ? "rate_limit_error"
                                   : "invalid_request_error";
  detail["code"] = std::string(code);
  json::Value body = json::Value::object();
  body["error"] = std::move(detail);
  return Json(status, reason, body);
}

// ---------------------------------------------------------------------------
// Rights

bool Rights::AllowsArea(std::string_view area) const {
  if (area.empty() || bereiche.empty())
    return true;
  // "bild|video": either side is enough (previews of both kinds).
  std::size_t begin = 0;
  while (begin <= area.size()) {
    const auto end = std::min(area.find('|', begin), area.size());
    if (Contains(bereiche, area.substr(begin, end - begin)))
      return true;
    begin = end + 1;
  }
  return false;
}

bool Rights::AllowsModel(std::string_view model) const {
  return model.empty() || modelle.empty() || Contains(modelle, model);
}

bool Rights::FilterOn(std::string_view role) const {
  if (filter.has_value())
    return *filter;
  return role != "admin";
}

std::string Rights::Encode() const {
  std::string out = "bereiche=" + Join(bereiche, ',') +
                    ";modelle=" + Join(modelle, ',') + ";filter=";
  out += filter.has_value() ? (*filter ? "an" : "aus") : "rolle";
  out += ";tageslimit=" + std::to_string(tageslimit);
  out += std::string(";pool=") + (pool ? "an" : "aus");
  return out;
}

Rights Rights::Decode(std::string_view text) {
  Rights out;
  for (const std::string& pair : Split(text, ';')) {
    const auto eq = pair.find('=');
    if (eq == std::string::npos)
      continue;
    const std::string key = pair.substr(0, eq);
    const std::string value = pair.substr(eq + 1);
    if (key == "bereiche") {
      for (const std::string& area : Split(value, ','))
        if (IsArea(area))
          out.bereiche.push_back(area);
    } else if (key == "modelle") {
      out.modelle = Split(value, ',');
    } else if (key == "filter") {
      if (value == "an")
        out.filter = true;
      else if (value == "aus")
        out.filter = false;
    } else if (key == "tageslimit") {
      try {
        out.tageslimit = std::stoll(value);
      } catch (const std::exception&) {
        out.tageslimit = 0;
      }
    } else if (key == "pool") {
      out.pool = value != "aus";
    }
  }
  return out;
}

json::Value Rights::ToJson() const {
  json::Value out = json::Value::object();
  out["bereiche"] = ArrayOf(bereiche);
  out["modelle"] = ArrayOf(modelle);
  out["filter"] = filter.has_value() ? json::Value(*filter) : json::Value();
  out["tageslimit"] = tageslimit;
  out["pool"] = pool;
  return out;
}

Rights Rights::FromJson(const json::Value& value) {
  Rights out;
  if (!value.is_object())
    return out;
  for (const std::string& area : StringsOf(value, "bereiche"))
    if (IsArea(area))
      out.bereiche.push_back(area);
  out.modelle = StringsOf(value, "modelle");
  if (const json::Value* f = value.find("filter"); f != nullptr && f->is_bool())
    out.filter = f->as_bool();
  out.tageslimit = std::max<long long>(0, NumberOf(value, "tageslimit", 0));
  if (const json::Value* p = value.find("pool"); p != nullptr && p->is_bool())
    out.pool = p->as_bool();
  return out;
}

json::Value User::PublicJson() const {
  json::Value out = json::Value::object();
  out["name"] = name;
  out["rolle"] = rolle;
  out["rechte"] = rechte.ToJson();
  json::Value tokens = json::Value::array();
  for (const Token& t : token) {
    json::Value item = json::Value::object();
    item["name"] = t.name;
    item["erstellt"] = t.erstellt;
    item["ablauf"] = t.ablauf;
    item["zuletzt"] = t.zuletzt;
    tokens.push_back(std::move(item));
  }
  out["token"] = std::move(tokens);
  out["erstellt"] = erstellt;
  out["letzte_anmeldung"] = letzte_anmeldung;
  out["gesperrt"] = gesperrt;
  out["passwort"] = !hash_hex.empty();
  // Linked outside sign-ins: that there is one, since when and the masked
  // address; never the identifier.
  json::Value links = json::Value::array();
  for (const ExternalLink& link : verknuepfungen) {
    if (link.geloest)
      continue;
    json::Value item = json::Value::object();
    item["anbieter"] = link.anbieter;
    item["email"] = MaskEmail(link.email);
    item["seit"] = link.seit;
    links.push_back(std::move(item));
  }
  out["verknuepft"] = !links.items().empty();
  out["extern"] = std::move(links);
  // Made by the router itself for a sign-in the proxy named.
  out["automatisch"] = automatic();
  if (automatic()) {
    out["automatisch_seit"] = auto_seit;
    out["automatisch_partner"] = auto_partner;
  }
  return out;
}

const ExternalLink* User::ActiveLink(std::string_view anbieter) const {
  for (const ExternalLink& link : verknuepfungen)
    if (!link.geloest && link.anbieter == anbieter)
      return &link;
  return nullptr;
}

// ---------------------------------------------------------------------------
// UserStore

UserStore::UserStore(std::filesystem::path file, long long rounds)
    : file_(std::move(file)), rounds_(rounds) {}

bool UserStore::exists() const {
  std::error_code ec;
  return std::filesystem::is_regular_file(file_, ec);
}

bool UserStore::Load(std::string* error) {
  std::ifstream in(file_, std::ios::binary);
  if (!in) {
    if (!exists()) {
      const std::lock_guard<std::mutex> lock(mutex_);
      users_.clear();
      return true;
    }
    *error = "cannot read users file " + file_.string();
    return false;
  }
  std::string text((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  if (text.starts_with("\xEF\xBB\xBF"))
    text.erase(0, 3);
  json::Value doc;
  try {
    doc = json::parse(text);
  } catch (const std::exception& e) {
    *error = "users file " + file_.string() + " does not parse: " + e.what();
    return false;
  }
  return FromJson(doc, error);
}

bool UserStore::FromJson(const json::Value& doc, std::string* error) {
  if (!doc.is_object()) {
    *error = "users file: expected a JSON object";
    return false;
  }
  const json::Value* list = doc.find("nutzer");
  if (list == nullptr)
    list = doc.find("users");
  std::vector<User> users;
  if (list != nullptr && list->is_array()) {
    for (const json::Value& item : list->items()) {
      if (!item.is_object())
        continue;
      User user;
      user.name = Lower(item.member_str("name"));
      if (!IsValidName(user.name)) {
        *error = "users file: bad user name '" + user.name + "'";
        return false;
      }
      user.rolle = item.member_str("rolle", "nutzer");
      if (!IsRole(user.rolle))
        user.rolle = "nutzer";
      if (const json::Value* pw = item.find("passwort");
          pw != nullptr && pw->is_object()) {
        user.salt_hex = pw->member_str("salz");
        user.hash_hex = pw->member_str("hash");
        user.runden = NumberOf(*pw, "runden", kPasswordRounds);
      }
      if (const json::Value* r = item.find("rechte"); r != nullptr)
        user.rechte = Rights::FromJson(*r);
      if (const json::Value* tokens = item.find("token");
          tokens != nullptr && tokens->is_array()) {
        for (const json::Value& t : tokens->items()) {
          if (!t.is_object())
            continue;
          Token token;
          token.name = t.member_str("name");
          token.hash = t.member_str("hash");
          token.erstellt = NumberOf(t, "erstellt");
          token.ablauf = NumberOf(t, "ablauf");
          token.zuletzt = NumberOf(t, "zuletzt");
          if (!token.hash.empty())
            user.token.push_back(std::move(token));
        }
      }
      if (const json::Value* sessions = item.find("sitzungen");
          sessions != nullptr && sessions->is_array()) {
        for (const json::Value& s : sessions->items()) {
          if (!s.is_object())
            continue;
          RememberedSession session;
          session.hash = s.member_str("hash");
          session.ablauf = NumberOf(s, "ablauf");
          if (!session.hash.empty())
            user.sitzungen.push_back(std::move(session));
        }
      }
      if (const json::Value* links = item.find("extern");
          links != nullptr && links->is_array()) {
        for (const json::Value& l : links->items()) {
          if (!l.is_object())
            continue;
          ExternalLink link;
          link.anbieter = l.member_str("anbieter", kProxyProvider);
          link.kennung = l.member_str("kennung");
          link.email = l.member_str("email");
          link.seit = NumberOf(l, "seit");
          link.geaendert_ms = NumberOf(l, "geaendert_ms");
          if (const json::Value* g = l.find("geloest");
              g != nullptr && g->is_bool())
            link.geloest = g->as_bool();
          if (link.geloest) {
            link.kennung.clear();
            link.email.clear();
          }
          if ((link.kennung.empty() && !link.geloest) || link.anbieter.empty())
            continue;
          // One identifier, one account (a hand-edited file): the first
          // account in the file keeps it.
          const auto same = [&link](const ExternalLink& other) {
            return !link.geloest && !other.geloest &&
                   other.anbieter == link.anbieter &&
                   other.kennung == link.kennung;
          };
          const auto holds = [&same](const User& other) {
            return std::any_of(other.verknuepfungen.begin(),
                               other.verknuepfungen.end(), same);
          };
          const bool provider_taken = std::any_of(
              user.verknuepfungen.begin(), user.verknuepfungen.end(),
              [&link](const ExternalLink& other) {
                return other.anbieter == link.anbieter;
              });
          if (provider_taken ||
              std::any_of(users.begin(), users.end(), holds)) {
            Logger::Warn("router", "event=users_file_link_dropped name=" +
                                       user.name + " reason=duplicate");
            continue;
          }
          user.verknuepfungen.push_back(std::move(link));
        }
      }
      user.erstellt = NumberOf(item, "erstellt");
      user.letzte_anmeldung = NumberOf(item, "letzte_anmeldung");
      if (const json::Value* g = item.find("gesperrt");
          g != nullptr && g->is_bool())
        user.gesperrt = g->as_bool();
      if (const json::Value* a = item.find("auto");
          a != nullptr && a->is_object()) {
        user.auto_seit = std::max<long long>(0, NumberOf(*a, "seit"));
        if (const json::Value* p = a->find("partner");
            p != nullptr && p->is_bool())
          user.auto_partner = p->as_bool();
      }
      users.push_back(std::move(user));
    }
  }
  std::vector<AutoRecord> autos;
  if (const json::Value* made = doc.find("auto_angelegt");
      made != nullptr && made->is_array()) {
    for (const json::Value& item : made->items()) {
      if (!item.is_object())
        continue;
      AutoRecord record;
      record.hash = Lower(item.member_str("kennung_sha256"));
      record.name = Lower(item.member_str("name"));
      record.zeit = NumberOf(item, "zeit");
      if (const json::Value* p = item.find("partner");
          p != nullptr && p->is_bool())
        record.partner = p->as_bool();
      const bool hex = record.hash.size() == 64 &&
                       std::all_of(record.hash.begin(), record.hash.end(),
                                   [](unsigned char c) {
                                     return std::isxdigit(c) != 0;
                                   });
      if (hex && autos.size() < kProxyAutoMaxRecords)
        autos.push_back(std::move(record));
    }
  }
  // A reserved name (the router itself, the partner; a file from before
  // the names were reserved) is blocked, unless no other admin would be
  // left: then the first such admin stays, so the file still opens the
  // door (the name clashes only with the placeholders' owner rules).
  const auto working_admin = [](const User& u) {
    return u.admin() && !u.gesperrt && !u.hash_hex.empty();
  };
  bool admin_left = std::any_of(users.begin(), users.end(), [&](const User& u) {
    return !IsReservedName(u.name) && working_admin(u);
  });
  for (User& user : users) {
    if (!IsReservedName(user.name))
      continue;
    const bool keep = !admin_left && working_admin(user);
    if (keep)
      admin_left = true;
    else
      user.gesperrt = true;
    Logger::Warn("router", "event=users_file_reserved_name name=" +
                               user.name +
                               (keep ? " action=kept" : " action=blocked"));
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  users_ = std::move(users);
  auto_ = std::move(autos);
  return true;
}

namespace {
json::Value DocumentOf(const std::vector<User>& users,
                       const std::vector<AutoRecord>& autos) {
  json::Value doc = json::Value::object();
  doc["version"] = 1;
  json::Value list = json::Value::array();
  for (const User& user : users) {
    json::Value item = json::Value::object();
    item["name"] = user.name;
    item["rolle"] = user.rolle;
    json::Value pw = json::Value::object();
    pw["algo"] = "pbkdf2-sha256";
    pw["runden"] = user.runden;
    pw["salz"] = user.salt_hex;
    pw["hash"] = user.hash_hex;
    item["passwort"] = std::move(pw);
    item["rechte"] = user.rechte.ToJson();
    json::Value tokens = json::Value::array();
    for (const Token& t : user.token) {
      json::Value tok = json::Value::object();
      tok["name"] = t.name;
      tok["hash"] = t.hash;
      tok["erstellt"] = t.erstellt;
      tok["ablauf"] = t.ablauf;
      tok["zuletzt"] = t.zuletzt;
      tokens.push_back(std::move(tok));
    }
    item["token"] = std::move(tokens);
    json::Value sessions = json::Value::array();
    for (const RememberedSession& s : user.sitzungen) {
      json::Value ses = json::Value::object();
      ses["hash"] = s.hash;
      ses["ablauf"] = s.ablauf;
      sessions.push_back(std::move(ses));
    }
    item["sitzungen"] = std::move(sessions);
    // Written only when there is a link, so the file of a router without
    // proxy login stays what older builds wrote.
    if (!user.verknuepfungen.empty()) {
      json::Value links = json::Value::array();
      for (const ExternalLink& l : user.verknuepfungen) {
        json::Value link = json::Value::object();
        link["anbieter"] = l.anbieter;
        link["kennung"] = l.kennung;
        link["email"] = l.email;
        link["seit"] = l.seit;
        link["geaendert_ms"] = l.geaendert_ms;
        if (l.geloest)
          link["geloest"] = true;
        links.push_back(std::move(link));
      }
      item["extern"] = std::move(links);
    }
    item["erstellt"] = user.erstellt;
    item["letzte_anmeldung"] = user.letzte_anmeldung;
    item["gesperrt"] = user.gesperrt;
    // Written only for an automatic account (see "extern" above).
    if (user.automatic()) {
      json::Value made = json::Value::object();
      made["seit"] = user.auto_seit;
      made["partner"] = user.auto_partner;
      item["auto"] = std::move(made);
    }
    list.push_back(std::move(item));
  }
  doc["nutzer"] = std::move(list);
  if (!autos.empty()) {
    json::Value made = json::Value::array();
    for (const AutoRecord& record : autos) {
      json::Value item = json::Value::object();
      item["kennung_sha256"] = record.hash;
      item["name"] = record.name;
      item["zeit"] = record.zeit;
      if (record.partner)
        item["partner"] = true;
      made.push_back(std::move(item));
    }
    doc["auto_angelegt"] = std::move(made);
  }
  return doc;
}
}  // namespace

json::Value UserStore::ToJson() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return DocumentOf(users_, auto_);
}

bool UserStore::SaveLocked(std::string* error) const {
  const json::Value doc = DocumentOf(users_, auto_);
  std::error_code ec;
  std::filesystem::create_directories(file_.parent_path(), ec);
  const std::filesystem::path tmp = file_.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      *error = "cannot write " + tmp.string();
      return false;
    }
    out << doc.tojson() << '\n';
    if (!out) {
      *error = "write failed: " + tmp.string();
      return false;
    }
  }
  std::filesystem::rename(tmp, file_, ec);
  if (ec) {
    *error = "cannot replace " + file_.string() + ": " + ec.message();
    std::filesystem::remove(tmp, ec);
    return false;
  }
  return true;
}

bool UserStore::Save(std::string* error) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return SaveLocked(error);
}

bool UserStore::Relocate(std::filesystem::path file, std::string* error) {
  // Loaded into a store of its own first: a file that does not parse
  // leaves this store (its users and its file) as it was, so a later
  // admin creation cannot overwrite a users file that failed to load.
  UserStore fresh(file, rounds_);
  if (!fresh.Load(error))
    return false;
  std::vector<User> users = fresh.List();
  const std::lock_guard<std::mutex> lock(mutex_);
  file_ = std::move(file);
  users_ = std::move(users);
  auto_ = std::move(fresh.auto_);
  return true;
}

bool UserStore::Create(User user, std::string_view password,
                       std::string* error) {
  user.name = Lower(user.name);
  if (!IsValidName(user.name)) {
    *error = "bad user name (1-32 of a-z 0-9 . _ -)";
    return false;
  }
  if (IsReservedName(user.name)) {
    *error = "the name is reserved (lokal, partner)";
    return false;
  }
  if (!IsRole(user.rolle)) {
    *error = "bad role (admin|nutzer|dienst)";
    return false;
  }
  if (password.size() < 4) {
    *error = "password too short (at least 4 characters)";
    return false;
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  if (FindLocked(user.name) != nullptr) {
    *error = "user exists";
    return false;
  }
  SetPasswordLocked(&user, password);
  if (user.hash_hex.empty()) {
    *error = "password hashing failed";
    return false;
  }
  if (user.erstellt == 0)
    user.erstellt = NowUnix();
  users_.push_back(std::move(user));
  if (!SaveLocked(error)) {
    users_.pop_back();
    return false;
  }
  return true;
}

bool UserStore::empty() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return users_.empty();
}

bool UserStore::HasAdmin() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const User& user : users_)
    if (user.admin() && !user.gesperrt && !user.hash_hex.empty())
      return true;
  return false;
}

std::vector<User> UserStore::List() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return users_;
}

User* UserStore::FindLocked(std::string_view name) {
  for (User& user : users_)
    if (user.name == name)
      return &user;
  return nullptr;
}

const User* UserStore::FindLocked(std::string_view name) const {
  for (const User& user : users_)
    if (user.name == name)
      return &user;
  return nullptr;
}

std::optional<User> UserStore::Find(std::string_view name) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (const User* user = FindLocked(name))
    return *user;
  return std::nullopt;
}

void UserStore::SetPasswordLocked(User* user, std::string_view password) const {
  const std::string salt = BytesOfHex(RandomHex(16));
  user->salt_hex = HexOf(salt);
  user->runden = rounds_;
  user->hash_hex = Pbkdf2Hex(password, salt, rounds_);
}

bool UserStore::Put(User user, std::string* error) {
  user.name = Lower(user.name);
  if (!IsValidName(user.name)) {
    *error = "bad user name (1-32 of a-z 0-9 . _ -)";
    return false;
  }
  if (IsReservedName(user.name)) {
    *error = "the name is reserved (lokal, partner)";
    return false;
  }
  if (!IsRole(user.rolle)) {
    *error = "bad role (admin|nutzer|dienst)";
    return false;
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  if (User* existing = FindLocked(user.name)) {
    *existing = std::move(user);
  } else {
    if (user.erstellt == 0)
      user.erstellt = NowUnix();
    users_.push_back(std::move(user));
  }
  return SaveLocked(error);
}

bool UserStore::Remove(std::string_view name, std::string* error) {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto it = std::find_if(users_.begin(), users_.end(),
                               [&](const User& u) { return u.name == name; });
  if (it == users_.end()) {
    *error = "unknown user";
    return false;
  }
  users_.erase(it);
  return SaveLocked(error);
}

bool UserStore::SetPassword(std::string_view name, std::string_view password,
                            std::string* error) {
  if (password.size() < 4) {
    *error = "password too short (at least 4 characters)";
    return false;
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  User* user = FindLocked(name);
  if (user == nullptr) {
    *error = "unknown user";
    return false;
  }
  SetPasswordLocked(user, password);
  if (user->hash_hex.empty()) {
    *error = "password hashing failed";
    return false;
  }
  // A new password ends every remembered session.
  user->sitzungen.clear();
  return SaveLocked(error);
}

std::optional<User> UserStore::Verify(std::string_view name,
                                      std::string_view password) const {
  User copy;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    const User* user = FindLocked(Lower(name));
    if (user == nullptr || user->gesperrt || user->hash_hex.empty())
      return std::nullopt;
    copy = *user;
  }
  // The slow hash runs without the lock.
  const std::string hash =
      Pbkdf2Hex(password, BytesOfHex(copy.salt_hex), copy.runden);
  if (hash.empty() || !ConstantTimeEquals(hash, copy.hash_hex))
    return std::nullopt;
  return copy;
}

std::string UserStore::CreateToken(std::string_view name,
                                   std::string_view token_name, long long ablauf,
                                   std::string* error) {
  if (!IsValidName(token_name)) {
    *error = "bad token name (1-32 of a-z 0-9 . _ -)";
    return {};
  }
  const std::string random = RandomHex(32);
  if (random.empty()) {
    *error = "random generator failed";
    return {};
  }
  const std::string plaintext = std::string(kTokenPrefix) + random;
  const std::lock_guard<std::mutex> lock(mutex_);
  User* user = FindLocked(name);
  if (user == nullptr) {
    *error = "unknown user";
    return {};
  }
  for (const Token& t : user->token) {
    if (t.name == token_name) {
      *error = "a token of that name exists; revoke it first";
      return {};
    }
  }
  Token token;
  token.name = std::string(token_name);
  token.hash = Sha256Hex(plaintext);
  token.erstellt = NowUnix();
  token.ablauf = ablauf;
  user->token.push_back(std::move(token));
  if (!SaveLocked(error))
    return {};
  return plaintext;
}

bool UserStore::RevokeToken(std::string_view name, std::string_view token_name,
                            std::string* error) {
  const std::lock_guard<std::mutex> lock(mutex_);
  User* user = FindLocked(name);
  if (user == nullptr) {
    *error = "unknown user";
    return false;
  }
  const auto it =
      std::find_if(user->token.begin(), user->token.end(),
                   [&](const Token& t) { return t.name == token_name; });
  if (it == user->token.end()) {
    *error = "unknown token";
    return false;
  }
  user->token.erase(it);
  return SaveLocked(error);
}

std::optional<User> UserStore::FindByToken(std::string_view token) {
  if (!token.starts_with(kTokenPrefix))
    return std::nullopt;
  const std::string hash = Sha256Hex(token);
  const long long now = NowUnix();
  const std::lock_guard<std::mutex> lock(mutex_);
  for (User& user : users_) {
    for (Token& t : user.token) {
      if (!ConstantTimeEquals(t.hash, hash))
        continue;
      if (user.gesperrt || (t.ablauf > 0 && t.ablauf < now))
        return std::nullopt;
      // The last use is noted in memory only; the file is written on the
      // next change (a token check must never cost a disk write).
      t.zuletzt = now;
      return user;
    }
  }
  return std::nullopt;
}

bool UserStore::RememberSession(std::string_view name,
                                std::string_view session_id, long long ablauf,
                                std::string* error) {
  const long long now = NowUnix();
  const std::lock_guard<std::mutex> lock(mutex_);
  User* user = FindLocked(name);
  if (user == nullptr) {
    *error = "unknown user";
    return false;
  }
  // Expired ones go with the write.
  std::erase_if(user->sitzungen, [now](const RememberedSession& s) {
    return s.ablauf > 0 && s.ablauf < now;
  });
  user->sitzungen.push_back({Sha256Hex(session_id), ablauf});
  return SaveLocked(error);
}

std::optional<User> UserStore::FindBySession(std::string_view session_id,
                                             long long* ablauf) const {
  const std::string hash = Sha256Hex(session_id);
  const long long now = NowUnix();
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const User& user : users_) {
    for (const RememberedSession& s : user.sitzungen) {
      if (!ConstantTimeEquals(s.hash, hash))
        continue;
      if (user.gesperrt || (s.ablauf > 0 && s.ablauf < now))
        return std::nullopt;
      if (ablauf != nullptr)
        *ablauf = s.ablauf;
      return user;
    }
  }
  return std::nullopt;
}

void UserStore::ForgetSession(std::string_view session_id) {
  const std::string hash = Sha256Hex(session_id);
  const std::lock_guard<std::mutex> lock(mutex_);
  bool changed = false;
  for (User& user : users_) {
    const auto before = user.sitzungen.size();
    std::erase_if(user.sitzungen, [&](const RememberedSession& s) {
      return ConstantTimeEquals(s.hash, hash);
    });
    changed = changed || before != user.sitzungen.size();
  }
  std::string error;
  if (changed && !SaveLocked(&error))
    Logger::Warn("router", "event=users_file_write_failed reason=" + error);
}

void UserStore::NoteLogin(std::string_view name) {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (User* user = FindLocked(name)) {
    user->letzte_anmeldung = NowUnix();
    std::string error;
    if (!SaveLocked(&error))
      Logger::Warn("router", "event=users_file_write_failed reason=" + error);
  }
}

bool UserStore::Link(std::string_view name, ExternalLink link,
                     std::string* error, std::string* code) {
  const auto fail = [&](const char* why, const char* message) {
    if (code != nullptr)
      *code = why;
    *error = message;
    return false;
  };
  if (link.kennung.empty() || link.anbieter.empty())
    return fail("invalid_identity", "empty identifier");
  const std::lock_guard<std::mutex> lock(mutex_);
  User* user = FindLocked(name);
  if (user == nullptr)
    return fail("user_not_found", "unknown user");
  for (const User& other : users_) {
    if (other.name == user->name)
      continue;
    for (const ExternalLink& l : other.verknuepfungen)
      if (!l.geloest && l.anbieter == link.anbieter &&
          l.kennung == link.kennung)
        return fail("link_taken",
                    "the identifier is linked to another account");
  }
  const std::vector<ExternalLink> before = user->verknuepfungen;
  link.geloest = false;
  if (link.geaendert_ms == 0)
    link.geaendert_ms = NowUnixMs();
  bool found = false;
  for (ExternalLink& l : user->verknuepfungen) {
    if (l.anbieter != link.anbieter)
      continue;
    found = true;
    // Newer than whatever was there, so the partner takes it.
    link.geaendert_ms = std::max(link.geaendert_ms, l.geaendert_ms + 1);
    if (l.geloest) {
      if (link.seit == 0)
        link.seit = NowUnix();
      l = link;  // a new link over the tombstone
    } else if (l.kennung != link.kennung) {
      return fail("already_linked",
                  "the account is linked to another identifier; remove "
                  "that link first");
    } else if (l.email != link.email) {
      l.email = link.email;  // the same identifier again: the address
      l.geaendert_ms = link.geaendert_ms;
    } else {
      return true;  // nothing to change
    }
    break;
  }
  if (!found) {
    if (link.seit == 0)
      link.seit = NowUnix();
    user->verknuepfungen.push_back(std::move(link));
  }
  if (!SaveLocked(error)) {
    user->verknuepfungen = before;
    if (code != nullptr)
      *code = "users_file";
    return false;
  }
  return true;
}

bool UserStore::Unlink(std::string_view name, std::string_view anbieter,
                       std::string* error, std::string* code) {
  const auto fail = [&](const char* why, const char* message) {
    if (code != nullptr)
      *code = why;
    *error = message;
    return false;
  };
  const std::lock_guard<std::mutex> lock(mutex_);
  User* user = FindLocked(name);
  if (user == nullptr)
    return fail("user_not_found", "unknown user");
  const std::vector<ExternalLink> before = user->verknuepfungen;
  bool removed = false;
  for (ExternalLink& l : user->verknuepfungen) {
    if (l.geloest || l.anbieter != anbieter)
      continue;
    // The tombstone stays, so the partner's copy does not bring the link
    // back; it holds neither identifier nor address.
    l.geloest = true;
    l.kennung.clear();
    l.email.clear();
    l.seit = 0;
    l.geaendert_ms = std::max(NowUnixMs(), l.geaendert_ms + 1);
    removed = true;
  }
  if (!removed)
    return fail("not_linked", "the account is not linked");
  if (!SaveLocked(error)) {
    user->verknuepfungen = before;
    if (code != nullptr)
      *code = "users_file";
    return false;
  }
  return true;
}

std::optional<User> UserStore::FindByLink(std::string_view anbieter,
                                          std::string_view kennung) const {
  if (kennung.empty())
    return std::nullopt;
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const User& user : users_)
    for (const ExternalLink& l : user.verknuepfungen)
      if (!l.geloest && l.anbieter == anbieter && l.kennung == kennung)
        return user;
  return std::nullopt;
}

// Automatic accounts (proxy-login-auto-create)

std::string UserStore::AutoNameOf(std::string_view email,
                                  std::string_view kennung) {
  std::string_view source = Trim(email).empty() ? Trim(kennung) : Trim(email);
  source = source.substr(0, source.find('@'));
  source = source.substr(0, source.find('+'));
  std::string name;
  bool letter = false;
  for (const unsigned char raw : source) {
    const unsigned char c =
        static_cast<unsigned char>(std::tolower(raw < 0x80 ? raw : '-'));
    const bool plain = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    letter = letter || (c >= 'a' && c <= 'z');
    if (plain) {
      name.push_back(static_cast<char>(c));
    } else if (!name.empty() && name.back() != '.' && name.back() != '_' &&
               name.back() != '-') {
      // One separator between two runs of letters and digits.
      name.push_back(c == '.' || c == '_' ? static_cast<char>(c) : '-');
    }
    if (name.size() >= 24)
      break;
  }
  while (!name.empty() &&
         (name.back() == '.' || name.back() == '_' || name.back() == '-'))
    name.pop_back();
  // A bare number (a subject id without an address) reads as nothing, and
  // no visitor's address names the router or an administrator.
  if (name.empty() || !letter || IsReservedName(name) || name == "admin" ||
      name == "administrator" || name == "root" || name == "system")
    return "gast";
  return name;
}

std::string UserStore::AutoHashOf(std::string_view anbieter,
                                  std::string_view kennung) {
  return Sha256Hex(std::string(anbieter) + ":" + std::string(kennung));
}

const User* UserStore::HolderLocked(std::string_view anbieter,
                                    std::string_view kennung) const {
  for (const User& user : users_)
    for (const ExternalLink& l : user.verknuepfungen)
      if (!l.geloest && l.anbieter == anbieter && l.kennung == kennung)
        return &user;
  return nullptr;
}

std::string UserStore::AutoRefusalLocked(std::string_view anbieter,
                                         std::string_view kennung,
                                         const AutoPolicy& policy) const {
  if (HolderLocked(anbieter, kennung) != nullptr)
    return "linked";
  const std::string hash = AutoHashOf(anbieter, kennung);
  long long hour = 0;
  long long day = 0;
  for (const AutoRecord& record : auto_) {
    if (record.hash == hash)
      return "removed";
    if (record.partner)
      continue;
    if (record.zeit > policy.now - 3600)
      ++hour;
    if (record.zeit > policy.now - 86400)
      ++day;
  }
  if (auto_.size() >= kProxyAutoMaxRecords)
    return "limit_total";
  if (policy.per_hour > 0 && hour >= policy.per_hour)
    return "limit_hour";
  if (policy.per_day > 0 && day >= policy.per_day)
    return "limit_day";
  return {};
}

std::string UserStore::AutoRefusal(std::string_view anbieter,
                                   std::string_view kennung,
                                   const AutoPolicy& policy) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return AutoRefusalLocked(anbieter, kennung, policy);
}

std::string UserStore::FreeNameLocked(std::string_view wanted) const {
  // A name an automatic account held before stays taken: chats and jobs
  // are kept by account name, and a new person must not find another's.
  const auto taken = [this](const std::string& name) {
    if (IsReservedName(name) || FindLocked(name) != nullptr)
      return true;
    return std::any_of(auto_.begin(), auto_.end(),
                       [&name](const AutoRecord& r) { return r.name == name; });
  };
  std::string base(wanted.substr(0, 24));
  if (!IsValidName(base))
    base = "gast";
  if (!taken(base))
    return base;
  for (std::size_t n = 2; n < 100000; ++n) {
    const std::string name = base + "-" + std::to_string(n);
    if (!taken(name))
      return name;
  }
  return {};
}

std::optional<User> UserStore::CreateLinked(std::string_view wanted,
                                            ExternalLink link,
                                            const AutoPolicy& policy,
                                            std::string* code,
                                            std::string* error) {
  if (link.kennung.empty() || link.anbieter.empty()) {
    *code = "invalid_identity";
    *error = "empty identifier";
    return std::nullopt;
  }
  // Whatever the caller configured: never an admin, never a service
  // account, never "every area".
  if (policy.rolle != "nutzer" || policy.rechte.bereiche.empty()) {
    *code = "invalid_policy";
    *error = "automatic accounts take the role nutzer and named areas";
    return std::nullopt;
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  // Two first requests of one browser arrive together: the second finds
  // the account the first made.
  if (const User* holder = HolderLocked(link.anbieter, link.kennung)) {
    *code = "linked";
    return *holder;
  }
  if (const std::string refusal =
          AutoRefusalLocked(link.anbieter, link.kennung, policy);
      !refusal.empty()) {
    *code = refusal;
    *error = "no automatic account: " + refusal;
    return std::nullopt;
  }
  User user;
  user.name = FreeNameLocked(wanted);
  if (user.name.empty()) {
    *code = "limit_total";
    *error = "no free account name";
    return std::nullopt;
  }
  user.rolle = policy.rolle;
  user.rechte = policy.rechte;
  user.erstellt = policy.now;
  user.auto_seit = policy.now;
  link.geloest = false;
  if (link.seit == 0)
    link.seit = policy.now;
  if (link.geaendert_ms == 0)
    link.geaendert_ms = NowUnixMs();
  auto_.push_back(
      {AutoHashOf(link.anbieter, link.kennung), user.name, policy.now, false});
  user.verknuepfungen.push_back(std::move(link));
  users_.push_back(user);
  if (!SaveLocked(error)) {
    users_.pop_back();
    auto_.pop_back();
    *code = "users_file";
    return std::nullopt;
  }
  *code = "created";
  return user;
}

std::vector<AutoRecord> UserStore::AutoRemoved() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::string> live;
  for (const User& user : users_)
    for (const ExternalLink& l : user.verknuepfungen)
      if (!l.geloest)
        live.push_back(AutoHashOf(l.anbieter, l.kennung));
  std::vector<AutoRecord> out;
  for (const AutoRecord& record : auto_)
    if (!Contains(live, record.hash))
      out.push_back(record);
  return out;
}

bool UserStore::AutoRelease(std::string_view name, std::string* error) {
  const std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::string> live;
  for (const User& user : users_)
    for (const ExternalLink& l : user.verknuepfungen)
      if (!l.geloest)
        live.push_back(AutoHashOf(l.anbieter, l.kennung));
  const std::vector<AutoRecord> before = auto_;
  std::erase_if(auto_, [&](const AutoRecord& record) {
    return record.name == name && !Contains(live, record.hash);
  });
  if (auto_.size() == before.size()) {
    *error = "no removed automatic account of that name";
    return false;
  }
  if (!SaveLocked(error)) {
    auto_ = before;
    return false;
  }
  return true;
}

long long UserStore::AutoCount(long long since) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return std::count_if(auto_.begin(), auto_.end(),
                       [since](const AutoRecord& record) {
                         return !record.partner && record.zeit > since;
                       });
}

std::vector<LinkRecord> UserStore::LinkRecords(std::string_view name) const {
  std::vector<LinkRecord> out;
  const std::lock_guard<std::mutex> lock(mutex_);
  for (const User& user : users_) {
    if (!name.empty() && user.name != name)
      continue;
    for (const ExternalLink& l : user.verknuepfungen)
      out.push_back({user.name, l, user.automatic()});
  }
  return out;
}

bool UserStore::LinkNewer(const ExternalLink& a, const ExternalLink& b) {
  if (a.geaendert_ms != b.geaendert_ms)
    return a.geaendert_ms > b.geaendert_ms;
  if (a.geloest != b.geloest)
    return a.geloest;
  return a.kennung > b.kennung;
}

bool UserStore::MergeLinks(const std::vector<LinkRecord>& incoming,
                           std::vector<LinkRecord>* changed,
                           std::vector<std::string>* unknown,
                           std::string* error, const AutoPolicy* policy,
                           std::vector<LinkRecord>* created) {
  const std::lock_guard<std::mutex> lock(mutex_);
  const std::vector<User> before = users_;
  const std::vector<AutoRecord> autos_before = auto_;
  std::vector<LinkRecord> done;
  std::vector<LinkRecord> made;
  const auto miss = [unknown](const std::string& name) {
    if (unknown != nullptr && !Contains(*unknown, name))
      unknown->push_back(name);
  };
  for (const LinkRecord& record : incoming) {
    ExternalLink link = record.link;
    if (link.anbieter.empty() || (!link.geloest && link.kennung.empty()))
      continue;
    if (link.geloest) {
      link.kennung.clear();
      link.email.clear();
      link.seit = 0;
    }
    User* user = FindLocked(Lower(record.name));
    if (user == nullptr) {
      // An account is never created from the partner's word, except the
      // partner's automatic account while automatic accounts are on here
      // as well: the same name, this router's own role and rights. Not
      // for an identifier that holds an account here, and not for one
      // whose automatic account was removed here.
      const std::string name = Lower(record.name);
      const bool create =
          policy != nullptr && record.auto_konto && !link.geloest &&
          policy->rolle == "nutzer" && !policy->rechte.bereiche.empty() &&
          IsValidName(name) && !IsReservedName(name) &&
          auto_.size() < kProxyAutoMaxRecords &&
          HolderLocked(link.anbieter, link.kennung) == nullptr &&
          std::none_of(auto_.begin(), auto_.end(),
                       [&](const AutoRecord& r) {
                         return r.name == name ||
                                r.hash ==
                                    AutoHashOf(link.anbieter, link.kennung);
                       });
      if (!create) {
        miss(record.name);
        continue;
      }
      User fresh;
      fresh.name = name;
      fresh.rolle = policy->rolle;
      fresh.rechte = policy->rechte;
      fresh.erstellt = policy->now;
      fresh.auto_seit = policy->now;
      fresh.auto_partner = true;
      fresh.verknuepfungen.push_back(link);
      auto_.push_back(
          {AutoHashOf(link.anbieter, link.kennung), name, policy->now, true});
      users_.push_back(std::move(fresh));
      done.push_back({name, link, true});
      made.push_back({name, link, true});
      continue;
    }
    // An automatic account's name comes from the visitor's address: its
    // entry says nothing about a hand-made account of the same name, and
    // the other way round.
    if (record.auto_konto != user->automatic()) {
      miss(record.name);
      continue;
    }
    ExternalLink* own = nullptr;
    for (ExternalLink& l : user->verknuepfungen)
      if (l.anbieter == link.anbieter)
        own = &l;
    if (own != nullptr && !LinkNewer(link, *own))
      continue;
    if (!link.geloest) {
      // The identifier belongs to one account: the newer link gets it.
      ExternalLink* holder = nullptr;
      std::string holder_name;
      for (User& other : users_) {
        if (other.name == user->name)
          continue;
        for (ExternalLink& l : other.verknuepfungen)
          if (!l.geloest && l.anbieter == link.anbieter &&
              l.kennung == link.kennung) {
            holder = &l;
            holder_name = other.name;
          }
      }
      if (holder != nullptr) {
        if (!LinkNewer(link, *holder)) {
          Logger::Warn("router", "event=link_sync_conflict name=" +
                                     user->name + " holder=" + holder_name +
                                     " action=kept_holder");
          continue;
        }
        holder->geloest = true;
        holder->kennung.clear();
        holder->email.clear();
        holder->seit = 0;
        holder->geaendert_ms = link.geaendert_ms;
        done.push_back({holder_name, *holder, false});
        Logger::Warn("router", "event=link_sync_conflict name=" + user->name +
                                   " holder=" + holder_name +
                                   " action=moved");
      }
    }
    if (own != nullptr)
      *own = link;
    else
      user->verknuepfungen.push_back(link);
    done.push_back({user->name, link, user->automatic()});
  }
  if (!done.empty() && !SaveLocked(error)) {
    users_ = before;
    auto_ = autos_before;
    return false;
  }
  if (changed != nullptr)
    *changed = std::move(done);
  if (created != nullptr)
    *created = std::move(made);
  return true;
}

json::Value UserStore::LinkRecordsJson(const std::vector<LinkRecord>& records) {
  json::Value list = json::Value::array();
  for (const LinkRecord& record : records) {
    json::Value item = json::Value::object();
    item["name"] = record.name;
    item["anbieter"] = record.link.anbieter;
    item["kennung"] = record.link.kennung;
    item["email"] = record.link.email;
    item["seit"] = record.link.seit;
    item["geaendert_ms"] = record.link.geaendert_ms;
    item["geloest"] = record.link.geloest;
    if (record.auto_konto)
      item["auto"] = true;
    list.push_back(std::move(item));
  }
  return list;
}

std::vector<LinkRecord> UserStore::LinkRecordsFromJson(
    const json::Value& value) {
  std::vector<LinkRecord> out;
  if (!value.is_array())
    return out;
  const auto printable = [](std::string_view text) {
    return std::none_of(text.begin(), text.end(), [](unsigned char c) {
      return c < 0x20 || c == 0x7f;
    });
  };
  for (const json::Value& item : value.items()) {
    if (!item.is_object())
      continue;
    LinkRecord record;
    record.name = Lower(item.member_str("name"));
    record.link.anbieter = item.member_str("anbieter");
    record.link.kennung = item.member_str("kennung");
    record.link.email = item.member_str("email");
    record.link.seit = NumberOf(item, "seit");
    record.link.geaendert_ms = NumberOf(item, "geaendert_ms");
    if (const json::Value* g = item.find("geloest");
        g != nullptr && g->is_bool())
      record.link.geloest = g->as_bool();
    if (const json::Value* a = item.find("auto");
        a != nullptr && a->is_bool())
      record.auto_konto = a->as_bool();
    if (!IsValidName(record.name) || !IsValidName(record.link.anbieter) ||
        record.link.kennung.size() > kProxyIdMaxLength ||
        record.link.email.size() > kProxyEmailMaxLength ||
        !printable(record.link.kennung) || !printable(record.link.email) ||
        (!record.link.geloest && record.link.kennung.empty()) ||
        record.link.geaendert_ms < 0)
      continue;
    out.push_back(std::move(record));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Identity, pool secret

const char* Identity::SourceName() const {
  switch (source) {
    case Source::kOff:
      return "off";
    case Source::kLoopback:
      return "loopback";
    case Source::kInternal:
      return "internal";
    case Source::kPool:
      return "pool";
    case Source::kBearer:
      return "bearer";
    case Source::kCookie:
      return "cookie";
    case Source::kProxy:
      return "proxy";
    default:
      return "none";
  }
}

namespace {
std::mutex pool_secret_mutex;
std::string pool_secret_value;
}  // namespace

void SetPoolSecret(std::string secret) {
  const std::lock_guard<std::mutex> lock(pool_secret_mutex);
  pool_secret_value = std::move(secret);
}

const std::string& PoolSecret() {
  const std::lock_guard<std::mutex> lock(pool_secret_mutex);
  return pool_secret_value;
}

// ---------------------------------------------------------------------------
// Classify

std::string PageArea(std::string_view path) {
  std::string_view rel = path;
  if (rel.starts_with('/'))
    rel.remove_prefix(1);
  const auto slash = rel.find('/');
  const auto query = rel.find('?');
  const std::string page(rel.substr(0, std::min(slash, query)));
  static const std::map<std::string, std::string> kPages = {
      {"bild", "bild"},          {"picture", "bild"},
      {"hochskalieren", "bild"}, {"schritte", "bild"},
      {"steps", "bild"},         {"video", "video"},
      {"lipsync", "video"},      {"objekt", "3d"},
      {"object", "3d"},          {"stimme", "stimme"},
      {"voice", "stimme"},       {"stimmwandel", "stimme"},
      {"transkript", "stimme"},  {"transcript", "stimme"},
      {"hoertest", "stimme"},    {"musik", "musik"},
      {"music", "musik"},        {"ablage", "ablage"},
      {"ergebnisse", "ablage"},  {"chat", "text"},
      {"speicher", "status"},    {"memory", "status"},
      {"pool", "status"},        {"status", "status"},
      {"nacht", "status"},       {"night", "status"},
      // 2.2.15: the pages of 2.2.12 and later, as gemeinsam/anmeldung.js
      // BEREICH names them (the API they call: /v1/vision/* bild,
      // /v1/audio/foley musik, /v1/chat/completions text).
      {"freistellen", "bild"},   {"pruefen", "bild"},
      {"geraeusche", "musik"},   {"audio-beschreiben", "text"},
      {"describe-audio", "text"},
      // 2.2.22: /v1/audio/isolate is stimme.
      {"stimme-freistellen", "stimme"},
      {"isolate-voice", "stimme"}};
  const auto it = kPages.find(page);
  return it == kPages.end() ? std::string() : it->second;
}

Route Classify(const HttpRequest& req) {
  const std::string& p = req.path;
  const std::string& m = req.method;
  const bool get = m == "GET" || m == "HEAD";
  const bool post = m == "POST";
  Route route;
  const auto set = [&route](Route::Kind kind, std::string area = {},
                            int counts = 0, bool filtered = false) {
    route.kind = kind;
    route.area = std::move(area);
    route.counts = counts;
    route.filtered = filtered;
    return route;
  };
  if (get && (p == "/health" || p == "/healthz" || p == "/v1/health" ||
              p == "/ready" || p == "/readyz" || p == "/v1/ready"))
    return set(Route::Kind::kFree);
  if (post && p == "/login")
    return set(Route::Kind::kLogin);
  if (post && p == "/logout")
    return set(Route::Kind::kLogout);
  if (get && p == "/router/me")
    return set(Route::Kind::kMe);
  if (post && p == "/router/me/passwort")
    return set(Route::Kind::kPasswort);
  if (p == "/router/me/chats" || p.starts_with("/router/me/chats/"))
    return set(Route::Kind::kMeChats);
  if (p == "/router/me/verknuepfung")
    return set(Route::Kind::kMeLink);
  if (p == "/router/me/loeschen")
    return set(Route::Kind::kMeDelete);
  if (p == "/router/pool/konto-loeschen")
    return set(Route::Kind::kDeleteSync);
  if (p == "/router/pool/verknuepfungen")
    return set(Route::Kind::kLinkSync);
  if (p == "/router/verknuepfung/aufloesen")
    return set(Route::Kind::kLinkResolve);
  if (p == "/router/filter" || p == "/router/filter/pruefen")
    return set(Route::Kind::kFilter);
  if (p == "/router/pool/filter")
    return set(Route::Kind::kFilterSync);
  if (p == "/router/users" || p.starts_with("/router/users/") ||
      p == "/router/zugriff")
    return set(Route::Kind::kUsers);
  if (p == "/verwaltung" || p.starts_with("/verwaltung/") ||
      p == "/einrichtung" || p.starts_with("/einrichtung/"))
    return set(Route::Kind::kAdminPage);
  if (p.starts_with("/router/setup/"))
    return set(Route::Kind::kSetup);
  if (get && (p == "/login" || p.starts_with("/login/") ||
              p.starts_with("/gemeinsam/") || p == "/favicon.ico" ||
              p == "/favicon.svg"))
    return set(Route::Kind::kFree);
  if (p == "/v1/jobs" || p.starts_with("/v1/jobs/") ||
      p == "/router/partner/jobs")
    return set(Route::Kind::kJobs, "ablage");
  // POST /router/pool/drain (2.1.8): admin or loopback, never the partner.
  if (post && (p == "/models/load" || p == "/models/unload" ||
               p == "/router/placement" || p == "/router/pool/pull" ||
               p == "/router/pool/drain"))
    return set(Route::Kind::kAdminControl);
  if (p == "/router/status" || p == "/router/capabilities" ||
      p == "/router/pool/drain" ||
      p == "/router/partner/status" || p == "/router/partner/capabilities" ||
      p == "/router/placement" || p == "/v1/models" || p == "/models" ||
      p == "/v1/metrics" || p == "/metrics" || p == "/v1/names" ||
      p.starts_with("/v1/names/") || (get && p == "/v1/systemone"))
    return set(Route::Kind::kAnyUser);
  // Generation endpoints by prefix.
  struct Prefix {
    const char* prefix;
    const char* area;
    int counts;
    bool filtered;
  };
  static constexpr Prefix kWork[] = {
      // Chats are filtered on their user texts since 2.0.5 (HitChat).
      // Since 2.1.8 (owner decision e47) the daily limit counts media only:
      // image, video, music, 3D, speech, upscale and the media jobs
      // wrapping them. Chat and text (completions, responses, messages,
      // embeddings, decisions, the MCP chat) and speech recognition are
      // free.
      {"/v1/chat/completions", "text", 0, true},
      {"/v1/completions", "text", 0, true},
      {"/v1/responses", "text", 0, true},
      {"/v1/messages", "text", 0, true},
      // The translation layer (2.2.30); its model call is checked again as
      // an inner chat.
      {"/v1/translate", "text", 0, false},
      {"/v1/embeddings", "text", 0, false},
      {"/embeddings", "text", 0, false},
      {"/embedding", "text", 0, false},
      {"/completion", "text", 0, false},
      {"/apply-template", "text", 0, false},
      {"/v1/rerank", "text", 0, false},
      {"/v1/reranking", "text", 0, false},
      {"/v1/realtime", "text", 0, false},
      {"/v1/figuren", "text", 0, false},
      // Decision models (gufo serve decision): POST loads the JSON "model",
      // so area and model list apply as for a chat (not counted, 2.1.8).
      {"/v1/systemone", "text", 0, false},
      // GETs that load the model named by ?model= (router IsModelQueryGet
      // and the introspection paths): the model's area and model list.
      {"/props", "text", 0, false},
      {"/v1/slots", "text", 0, false},
      {"/slots", "text", 0, false},
      {"/sdapi/v1/loras", "bild", 0, false},
      // Image recognition (imgutils detectors, CPU): not a generation.
      {"/v1/vision/", "bild", 0, false},
      {"/v1/images/", "bild", 1, true},
      {"/v1/images", "bild", 1, true},
      {"/v1/previews/", "bild|video", 0, false},
      {"/v1/videos", "video", 2, true},
      // Speech and music are filtered on their texts since 2.1.8 (e48).
      {"/v1/audio/speech", "stimme", 1, true},
      // Speech recognition is no generation: not counted (2.1.8).
      {"/v1/audio/transcriptions", "stimme", 0, false},
      {"/v1/audio/convert", "stimme", 1, false},
      {"/v1/audio/voices", "stimme", 0, false},
      {"/v1/audio/separate", "stimme", 1, false},
      {"/v1/audio/isolate", "stimme", 1, false},
      {"/v1/audio/music", "musik", 1, true},
      {"/v1/audio/foley", "musik", 1, false},
      {"/v1/3d/", "3d", 1, false},
      // ComfyUI adapter: graphs make images and videos; counted and
      // filtered like an image request.
      {"/prompt", "bild", 1, true},
      {"/upload/", "bild", 0, false},
      {"/history", "bild", 0, false},
      {"/view", "bild", 0, false},
      {"/queue", "bild", 0, false},
      {"/ws", "bild", 0, false},
      {"/object_info", "bild", 0, false},
      {"/system_stats", "bild", 0, false},
      {"/interrupt", "bild", 0, false},
  };
  for (const Prefix& entry : kWork) {
    const std::string_view prefix = entry.prefix;
    if (p == prefix || (p.starts_with(prefix) &&
                        (prefix.ends_with('/') || p[prefix.size()] == '/' ||
                         p[prefix.size()] == '?'))) {
      return set(Route::Kind::kWork, entry.area, post ? entry.counts : 0,
                 entry.filtered && post);
    }
  }
  // Ollama-compatible routes (ollama.hpp): GET /api/version is free (a
  // connectivity probe, no model data); the others need any signed-in
  // caller, as /v1/models. A chat is checked again as the inner
  // /v1/chat/completions it turns into (area text, filter, model list), so
  // the outer request is no kWork (it would be filtered and logged twice).
  // Before the page rule: GET /api/tags is no page.
  if (get && p == "/api/version")
    return set(Route::Kind::kFree);
  if (p == "/api/tags" || p == "/api/ps" || p == "/api/show" ||
      p == "/api/chat" || p == "/api/generate")
    return set(Route::Kind::kAnyUser);
  // The MCP endpoint (2.1), any method: before the page rule, so GET /mcp
  // is no page (302 to the login) and POST /mcp no open kOther.
  if (p == "/mcp")
    return set(Route::Kind::kMcp);
  if (get && !p.starts_with("/v1/") && !p.starts_with("/router/") &&
      !p.starts_with("/models"))
    return set(Route::Kind::kPage, PageArea(p));
  return set(Route::Kind::kOther);
}

// ---------------------------------------------------------------------------
// Word filter

std::vector<std::string> PromptTexts(const HttpRequest& req, bool all_strings) {
  std::vector<std::string> out;
  if (req.body.empty())
    return out;
  if (IsJsonBody(req)) {
    try {
      CollectStrings(json::parse(req.body), all_strings, 0, &out);
    } catch (const std::exception&) {
      // Not JSON after all: the worker will refuse it.
    }
    return out;
  }
  const std::string boundary = MultipartBoundary(req);
  if (boundary.empty())
    return out;
  const std::string marker = "--" + boundary;
  std::size_t pos = req.body.find(marker);
  while (pos != std::string::npos) {
    pos += marker.size();
    if (req.body.compare(pos, 2, "--") == 0)
      break;
    const auto head_end = req.body.find("\r\n\r\n", pos);
    if (head_end == std::string::npos)
      break;
    const std::string head = Lower(req.body.substr(pos, head_end - pos));
    const auto next = req.body.find(marker, head_end);
    const std::size_t body_begin = head_end + 4;
    const std::size_t body_end =
        next == std::string::npos ? req.body.size() : next;
    const bool is_file = head.find("filename=") != std::string::npos;
    const bool prompt = head.find("name=\"prompt\"") != std::string::npos ||
                        head.find("name=\"negative_prompt\"") !=
                            std::string::npos;
    if (!is_file && (all_strings || prompt) && body_end >= body_begin) {
      std::string text = req.body.substr(body_begin, body_end - body_begin);
      while (!text.empty() && (text.back() == '\n' || text.back() == '\r'))
        text.pop_back();
      out.push_back(std::move(text));
    }
    pos = next;
  }
  return out;
}

WordFilter::WordFilter(std::filesystem::path file)
    : file_(std::move(file)), json_(file_.parent_path() / "filter.json") {}

void WordFilter::EnsureDefaults() {
  std::error_code ec;
  if (std::filesystem::is_regular_file(file_, ec) ||
      std::filesystem::is_regular_file(json_, ec))
    return;
  std::filesystem::create_directories(file_.parent_path(), ec);
  std::ofstream out(file_, std::ios::binary | std::ios::trunc);
  if (out)
    out << kDefaultFilterWords;
}

void WordFilter::SetSelf(std::string name) {
  const std::lock_guard<std::mutex> lock(mutex_);
  self_ = std::move(name);
}

std::string WordFilter::self() {
  const std::lock_guard<std::mutex> lock(mutex_);
  return self_;
}

void WordFilter::SetClockMs(std::function<long long()> now_ms) {
  const std::lock_guard<std::mutex> lock(mutex_);
  now_ms_ = std::move(now_ms);
}

void WordFilter::SetOnChange(OnChange on_change) {
  const std::lock_guard<std::mutex> lock(mutex_);
  on_change_ = std::move(on_change);
}

long long WordFilter::NowMs() const {
  if (now_ms_)
    return now_ms_();
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

bool WordFilter::NormalizeWord(std::string_view text, std::string* key,
                               std::string* why) {
  const std::string_view word = Trim(text);
  if (word.empty()) {
    *why = "leere Zeile (empty line)";
    return false;
  }
  if (word.size() > kFilterMaxWordBytes) {
    *why = "zu lang, höchstens " + std::to_string(kFilterMaxWordBytes) +
           " Byte (too long)";
    return false;
  }
  for (const char c : word) {
    const auto u = static_cast<unsigned char>(c);
    if (u < 0x20 || u == 0x7F) {
      *why = "Steuerzeichen (control character)";
      return false;
    }
    if (c == ' ') {
      *why = "ein Wort je Zeile, kein Leerzeichen (one word per line)";
      return false;
    }
  }
  if (word.front() == '#' || word.front() == ';') {
    *why = "Kommentar, kein Wort (a comment, not a word)";
    return false;
  }
  const auto star = word.find('*');
  if (star != std::string_view::npos &&
      (star + 1 != word.size() || word.size() == 1)) {
    *why = "* nur am Ende eines Wortes (* only at the end of a word)";
    return false;
  }
  *key = LowerUtf8(word);
  return true;
}

bool WordFilter::Newer(const Entry& a, const Entry& b) {
  if (a.geaendert_ms != b.geaendert_ms)
    return a.geaendert_ms > b.geaendert_ms;
  if (a.von != b.von)
    return a.von > b.von;
  return !a.aktiv && b.aktiv;
}

json::Value WordFilter::EntriesJson(const Entries& entries) {
  json::Value out = json::Value::object();
  for (const auto& [word, entry] : entries) {
    json::Value item = json::Value::object();
    item["aktiv"] = entry.aktiv;
    item["geaendert_ms"] = entry.geaendert_ms;
    item["von"] = entry.von;
    out[word] = std::move(item);
  }
  return out;
}

bool WordFilter::EntriesFromJson(const json::Value& value, Entries* out,
                                 std::string* error) {
  if (!value.is_object()) {
    *error = "eintraege must be an object";
    return false;
  }
  if (value.size() > kFilterMaxEntries) {
    *error = "more than " + std::to_string(kFilterMaxEntries) + " entries";
    return false;
  }
  for (const auto& [word, item] : value.members()) {
    if (!item.is_object()) {
      *error = "entry " + word + " must be an object";
      return false;
    }
    Entry entry;
    const json::Value* aktiv = item.find("aktiv");
    entry.aktiv = aktiv == nullptr || !aktiv->is_bool() || aktiv->as_bool();
    entry.geaendert_ms =
        static_cast<long long>(item.member_double("geaendert_ms", 0.0));
    entry.von = item.member_str("von").substr(0, 200);
    (*out)[word] = std::move(entry);
  }
  return true;
}

void WordFilter::ImportTextLocked(bool initial, Entries* changed) {
  std::ifstream in(file_, std::ios::binary);
  std::vector<std::string> comments;
  std::vector<std::string> words;
  std::string line;
  bool first = true;
  while (std::getline(in, line)) {
    if (first) {
      first = false;
      if (line.starts_with("\xEF\xBB\xBF"))
        line.erase(0, 3);
    }
    const std::string_view trimmed = Trim(line);
    if (trimmed.empty())
      continue;
    if (trimmed.front() == '#' || trimmed.front() == ';') {
      comments.emplace_back(trimmed);
      continue;
    }
    std::string key;
    std::string why;
    if (NormalizeWord(trimmed, &key, &why))
      words.push_back(std::move(key));
  }
  comments_ = std::move(comments);
  if (initial) {
    for (const std::string& word : words)
      entries_[word] = Entry{true, 0, ""};
    return;
  }
  const long long now = NowMs();
  for (auto& [word, entry] : entries_) {
    if (entry.aktiv &&
        std::find(words.begin(), words.end(), word) == words.end()) {
      entry = Entry{false, now, self_};
      if (changed != nullptr)
        (*changed)[word] = entry;
    }
  }
  for (const std::string& word : words) {
    auto it = entries_.find(word);
    if (it == entries_.end() || !it->second.aktiv) {
      entries_[word] = Entry{true, now, self_};
      if (changed != nullptr)
        (*changed)[word] = entries_[word];
    }
  }
}

void WordFilter::RebuildLocked() {
  words_.clear();
  for (const auto& [word, entry] : entries_)
    if (entry.aktiv)
      words_.push_back(word);
}

void WordFilter::CapLocked() {
  // Tombstones beyond kFilterMaxEntries go, the oldest first (a word
  // deleted that long ago could come back from an old partner list).
  while (entries_.size() > kFilterMaxEntries) {
    auto oldest = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it)
      if (!it->second.aktiv &&
          (oldest == entries_.end() ||
           it->second.geaendert_ms < oldest->second.geaendert_ms))
        oldest = it;
    if (oldest == entries_.end())
      break;
    entries_.erase(oldest);
  }
}

bool WordFilter::SaveLocked(bool backup, bool export_text, std::string* error) {
  std::error_code ec;
  std::filesystem::create_directories(json_.parent_path(), ec);
  if (backup && std::filesystem::is_regular_file(json_, ec)) {
    const long long now = NowMs();
    std::string stamp = IsoOf(now / 1000);
    std::replace(stamp.begin(), stamp.end(), ':', '-');
    char ms[8];
    std::snprintf(ms, sizeof(ms), "-%03lld", now % 1000);
    std::filesystem::path copy = json_;
    copy += ".bak-" + stamp + ms;
    std::filesystem::copy_file(json_, copy,
                               std::filesystem::copy_options::overwrite_existing,
                               ec);
    std::vector<std::filesystem::path> backups;
    const std::string prefix = json_.filename().string() + ".bak-";
    for (const auto& item :
         std::filesystem::directory_iterator(json_.parent_path(), ec))
      if (item.path().filename().string().starts_with(prefix))
        backups.push_back(item.path());
    std::sort(backups.begin(), backups.end());
    while (backups.size() > kFilterKeepBackups) {
      std::filesystem::remove(backups.front(), ec);
      backups.erase(backups.begin());
    }
  }
  json::Value doc = json::Value::object();
  doc["version"] = 1;
  doc["rechner"] = self_;
  doc["eintraege"] = EntriesJson(entries_);
  doc["kommentare"] = ArrayOf(comments_);
  const auto write = [error](const std::filesystem::path& file,
                             const std::string& text) {
    std::error_code wec;
    const std::filesystem::path tmp = file.string() + ".tmp";
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out) {
        *error = "cannot write " + tmp.string();
        return false;
      }
      out << text;
      if (!out) {
        *error = "write failed: " + tmp.string();
        return false;
      }
    }
    std::filesystem::rename(tmp, file, wec);
    if (wec) {
      *error = "cannot replace " + file.string() + ": " + wec.message();
      std::filesystem::remove(tmp, wec);
      return false;
    }
    return true;
  };
  if (!write(json_, doc.tojson() + "\n"))
    return false;
  if (export_text) {
    // The text file mirrors the active words for older routers and for
    // reading; its comments stay.
    std::string text;
    for (const std::string& comment : comments_)
      text += comment + "\n";
    if (comments_.empty())
      text +=
          "# Wortsperre (gufo 2.1.8): wird aus filter.json geschrieben, "
          "pflegen unter /verwaltung/.\n";
    for (const auto& [word, entry] : entries_)
      if (entry.aktiv)
        text += word + "\n";
    if (!write(file_, text))
      return false;
    const auto stamp = std::filesystem::last_write_time(file_, ec);
    text_known_ = !ec;
    if (!ec)
      text_at_ = stamp;
  }
  return true;
}

void WordFilter::Reload() {
  std::error_code ec;
  if (!loaded_) {
    loaded_ = true;
    bool have_json = false;
    if (std::filesystem::is_regular_file(json_, ec)) {
      std::ifstream in(json_, std::ios::binary);
      const std::string text((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
      try {
        const json::Value doc = json::parse(text);
        Entries entries;
        std::string error;
        const json::Value* list = doc.find("eintraege");
        if (list != nullptr && EntriesFromJson(*list, &entries, &error)) {
          entries_.clear();
          for (auto& [word, entry] : entries) {
            std::string key;
            std::string why;
            if (NormalizeWord(word, &key, &why) && key == word)
              entries_[word] = std::move(entry);
          }
          comments_ = StringsOf(doc, "kommentare");
          have_json = true;
        } else {
          Logger::Warn("router", "event=filter_json_invalid file=" +
                                     json_.string() + " reason=\"" + error +
                                     "\"");
        }
      } catch (const std::exception& e) {
        Logger::Warn("router", "event=filter_json_invalid file=" +
                                   json_.string() + " reason=\"" + e.what() +
                                   "\"");
      }
    }
    const auto text_stamp = std::filesystem::last_write_time(file_, ec);
    const bool have_text = !ec;
    if (have_json) {
      // A text file written after filter.json (an edit while the router
      // was down) is taken over as this machine's change.
      const auto json_stamp = std::filesystem::last_write_time(json_, ec);
      if (have_text && !ec && text_stamp > json_stamp) {
        Entries changed;
        ImportTextLocked(false, &changed);
        if (!changed.empty()) {
          std::string error;
          if (!SaveLocked(false, false, &error))
            Logger::Warn("router", "event=filter_save_failed reason=\"" +
                                       error + "\"");
          if (on_change_)
            on_change_(changed);
        }
      }
    } else if (have_text) {
      ImportTextLocked(true, nullptr);
      std::string error;
      if (!SaveLocked(false, false, &error))
        Logger::Warn("router",
                     "event=filter_save_failed reason=\"" + error + "\"");
    }
    text_known_ = have_text;
    if (have_text)
      text_at_ = text_stamp;
    RebuildLocked();
    return;
  }
  const auto stamp = std::filesystem::last_write_time(file_, ec);
  if (ec) {
    text_known_ = false;  // the mirror is gone; filter.json still holds
    return;
  }
  if (text_known_ && stamp == text_at_)
    return;
  text_known_ = true;
  text_at_ = stamp;
  Entries changed;
  ImportTextLocked(false, &changed);
  if (changed.empty())
    return;
  CapLocked();
  std::string error;
  if (!SaveLocked(false, false, &error))
    Logger::Warn("router", "event=filter_save_failed reason=\"" + error + "\"");
  RebuildLocked();
  if (on_change_)
    on_change_(changed);
}

std::size_t WordFilter::size() {
  const std::lock_guard<std::mutex> lock(mutex_);
  Reload();
  return words_.size();
}

WordFilter::Entries WordFilter::All() {
  const std::lock_guard<std::mutex> lock(mutex_);
  Reload();
  return entries_;
}

std::vector<std::string> WordFilter::Comments() {
  const std::lock_guard<std::mutex> lock(mutex_);
  Reload();
  return comments_;
}

bool WordFilter::Replace(const std::vector<std::string>& words,
                         Entries* changed, std::string* error) {
  std::vector<std::string> keys;
  std::size_t line = 0;
  for (const std::string& text : words) {
    ++line;
    const std::string_view trimmed = Trim(text);
    if (trimmed.empty() || trimmed.front() == '#')
      continue;
    std::string key;
    std::string why;
    if (!NormalizeWord(trimmed, &key, &why)) {
      *error = "Zeile " + std::to_string(line) + " (" +
               std::string(trimmed.substr(0, 40)) + "): " + why;
      return false;
    }
    if (std::find(keys.begin(), keys.end(), key) == keys.end())
      keys.push_back(std::move(key));
  }
  if (keys.size() > kFilterMaxWords) {
    *error = "höchstens " + std::to_string(kFilterMaxWords) +
             " Wörter (at most " + std::to_string(kFilterMaxWords) +
             " words), hier " + std::to_string(keys.size());
    return false;
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  Reload();
  const long long now = NowMs();
  Entries local;
  for (auto& [word, entry] : entries_) {
    if (entry.aktiv && std::find(keys.begin(), keys.end(), word) == keys.end()) {
      entry = Entry{false, now, self_};
      local[word] = entry;
    }
  }
  for (const std::string& word : keys) {
    auto it = entries_.find(word);
    if (it == entries_.end() || !it->second.aktiv) {
      entries_[word] = Entry{true, now, self_};
      local[word] = entries_[word];
    }
  }
  if (local.empty())
    return true;
  CapLocked();
  if (!SaveLocked(true, true, error))
    return false;
  RebuildLocked();
  if (on_change_)
    on_change_(local);
  if (changed != nullptr)
    *changed = std::move(local);
  return true;
}

bool WordFilter::Merge(const Entries& incoming, Entries* changed,
                       std::string* error) {
  const std::lock_guard<std::mutex> lock(mutex_);
  Reload();
  Entries taken;
  for (const auto& [word, entry] : incoming) {
    std::string key;
    std::string why;
    if (!NormalizeWord(word, &key, &why) || key != word)
      continue;
    const auto it = entries_.find(word);
    if (it == entries_.end() || Newer(entry, it->second)) {
      entries_[word] = entry;
      taken[word] = entry;
    }
  }
  if (taken.empty())
    return true;
  CapLocked();
  if (!SaveLocked(false, true, error))
    return false;
  RebuildLocked();
  if (changed != nullptr)
    *changed = std::move(taken);
  return true;
}

namespace {
bool IsWordChar(unsigned char c) {
  return std::isalnum(c) || c >= 0x80 || c == '_';
}
}  // namespace

std::string LowerUtf8(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    // U+00C0..U+00DE (except U+00D7, the multiplication sign) are the
    // Latin-1 capitals; their small letters sit 0x20 higher: C3 80..9E ->
    // C3 A0..BE.
    if (c == 0xC3 && i + 1 < text.size()) {
      const unsigned char d = static_cast<unsigned char>(text[i + 1]);
      if (d >= 0x80 && d <= 0x9E && d != 0x97) {
        out += static_cast<char>(0xC3);
        out += static_cast<char>(d + 0x20);
        ++i;
        continue;
      }
    }
    out += static_cast<char>(std::tolower(c));
  }
  return out;
}

std::string WordFilter::HitText(std::string_view text) {
  const std::lock_guard<std::mutex> lock(mutex_);
  Reload();
  if (words_.empty() || text.empty())
    return {};
  const std::string lower = LowerUtf8(text);
  for (const std::string& entry : words_) {
    std::string_view word = entry;
    const bool stem = word.ends_with('*');
    if (stem)
      word.remove_suffix(1);
    if (word.empty())
      continue;
    std::size_t at = lower.find(word);
    while (at != std::string::npos) {
      const bool start_ok =
          at == 0 || !IsWordChar(static_cast<unsigned char>(lower[at - 1]));
      const std::size_t after = at + word.size();
      const bool end_ok =
          stem || after >= lower.size() ||
          !IsWordChar(static_cast<unsigned char>(lower[after]));
      if (start_ok && end_ok)
        return entry;
      at = lower.find(word, at + 1);
    }
  }
  return {};
}

std::string WordFilter::HitFields(const HttpRequest& req,
                                  std::initializer_list<const char*> keys) {
  if (req.body.empty() || !IsJsonBody(req))
    return {};
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception&) {
    return {};  // the worker refuses what is not JSON
  }
  for (const char* key : keys) {
    const json::Value* value = body.find(key);
    if (value == nullptr)
      continue;
    if (value->is_string()) {
      if (const std::string word = HitText(value->str()); !word.empty())
        return word;
    } else if (value->is_array()) {
      for (const json::Value& item : value->items())
        if (item.is_string())
          if (const std::string word = HitText(item.str()); !word.empty())
            return word;
    }
  }
  return {};
}

std::string WordFilter::HitJson(const json::Value& body) {
  std::vector<std::string> texts;
  CollectStrings(body, /*all=*/true, 0, &texts);
  for (const std::string& text : texts)
    if (const std::string word = HitText(text); !word.empty())
      return word;
  return {};
}

std::string WordFilter::Hit(const HttpRequest& req, bool comfy) {
  for (const std::string& text : PromptTexts(req, comfy)) {
    if (const std::string word = HitText(text); !word.empty())
      return word;
  }
  return {};
}

namespace {

/// The texts a chat request carries from the user (2.0.5): `prompt` (a
/// string or strings: completions), the `messages` (chat completions,
/// Anthropic messages) and `input` items (responses), each a string or
/// parts with a `text`, plus `system` and `instructions` (Anthropic and
/// responses system prompts). Of `messages` and `input` the last user
/// turn is read, and every system and developer item (2.1: a system
/// prompt is the caller's text too, else the filter were a role away);
/// earlier user turns are not: a refused question the page keeps in the
/// history must not block the conversation for good. Assistant turns are
/// the model's own words.
void CollectChatTexts(const json::Value& body, std::vector<std::string>* out) {
  const auto content = [out](const json::Value& value) {
    if (value.is_string()) {
      out->push_back(value.str());
      return;
    }
    if (!value.is_array())
      return;
    for (const json::Value& part : value.items()) {
      if (part.is_string()) {
        out->push_back(part.str());
      } else if (part.is_object()) {
        if (const json::Value* text = part.find("text");
            text != nullptr && text->is_string())
          out->push_back(text->str());
      }
    }
  };
  if (const json::Value* prompt = body.find("prompt"))
    content(*prompt);
  // Anthropic `system` (string or blocks) and responses `instructions`.
  for (const char* key : {"system", "instructions"})
    if (const json::Value* text = body.find(key))
      content(*text);
  for (const char* key : {"messages", "input"}) {
    const json::Value* list = body.find(key);
    if (list == nullptr)
      continue;
    if (list->is_string()) {
      out->push_back(list->str());
      continue;
    }
    if (!list->is_array())
      continue;
    const json::Value* last = nullptr;
    for (const json::Value& item : list->items()) {
      if (item.is_string()) {
        last = &item;
        continue;
      }
      if (!item.is_object())
        continue;
      const std::string role = item.member_str("role", "user");
      if (role == "user") {
        last = &item;
      } else if (role == "system" || role == "developer") {
        if (const json::Value* c = item.find("content"))
          content(*c);
      }
    }
    if (last == nullptr)
      continue;
    if (last->is_string())
      out->push_back(last->str());
    else if (const json::Value* c = last->find("content"))
      content(*c);
  }
}

}  // namespace

std::string WordFilter::HitChat(const HttpRequest& req) {
  if (req.body.empty() || !IsJsonBody(req))
    return {};
  std::vector<std::string> texts;
  try {
    CollectChatTexts(json::parse(req.body), &texts);
  } catch (const std::exception&) {
    return {};  // the worker refuses what is not JSON
  }
  for (const std::string& text : texts)
    if (const std::string word = HitText(text); !word.empty())
      return word;
  return {};
}

// ---------------------------------------------------------------------------
// Gate

Gate::Gate(Settings settings, std::shared_ptr<UserStore> store, Hooks hooks)
    : settings_(std::move(settings)),
      store_(std::move(store)),
      hooks_(std::move(hooks)),
      filter_(store_->dir() / "filter-woerter.txt"),
      chats_(store_->dir() / "chats"),
      internal_key_(RandomHex(32)) {
  // Proxy login needs accounts and a key of full length, however the
  // settings were filled.
  if (settings_.mode == Mode::kOff ||
      settings_.proxy_login_key.size() < kProxyKeyMinLength ||
      settings_.proxy_login_peers.empty())
    settings_.proxy_login = false;
  // Automatic accounts need proxy login and are plain users with named
  // areas, however the settings were filled.
  if (!settings_.proxy_login || settings_.proxy_login_auto_role != "nutzer" ||
      settings_.proxy_login_auto_rights.bereiche.empty())
    settings_.proxy_login_auto_create = false;
  if (settings_.mode != Mode::kOff)
    filter_.EnsureDefaults();
  // A change of this machine's word list goes to the partner at once.
  filter_.SetOnChange([this](const WordFilter::Entries& changed) {
    QueueFilterPush(changed);
  });
  // The day of the last line decides when the log rotates next.
  std::ifstream in(log_file(), std::ios::binary);
  std::string line;
  std::string last;
  while (std::getline(in, line))
    if (line.size() >= 10)
      last = line.substr(0, 10);
  log_day_ = last;
}

std::filesystem::path Gate::log_file() const {
  return store_->dir() / "zugriff.log";
}

bool Gate::SetupPending() const { return !store_->HasAdmin(); }

bool Gate::Blocked(std::string_view address, long long* retry_after) {
  const long long now = Now();
  const std::lock_guard<std::mutex> lock(mutex_);
  auto it = failures_.find(std::string(address));
  if (it == failures_.end())
    return false;
  std::deque<long long>& times = it->second;
  while (!times.empty() && times.front() < now - 60)
    times.pop_front();
  if (times.size() < static_cast<std::size_t>(kFailuresPerMinute)) {
    if (times.empty())
      failures_.erase(it);
    return false;
  }
  const long long until = times.back() + kFailureBlock.count();
  if (until <= now) {
    failures_.erase(it);
    return false;
  }
  *retry_after = until - now;
  return true;
}

void Gate::NoteFailure(std::string_view address) {
  const long long now = Now();
  const std::lock_guard<std::mutex> lock(mutex_);
  std::deque<long long>& times = failures_[std::string(address)];
  times.push_back(now);
  while (times.size() > 32)
    times.pop_front();
}

void Gate::ClearFailures(std::string_view address) {
  const std::lock_guard<std::mutex> lock(mutex_);
  failures_.erase(std::string(address));
}

std::string Gate::NewSession(const User& user, bool remember, bool proxy,
                             std::string_view proxy_id) {
  if (proxy)
    remember = false;  // the proxy signs in again; nothing goes to the file
  const std::string id = "s" + RandomHex(24);
  const long long ttl =
      remember ? kRememberTtl.count() : kSessionTtl.count();
  const long long ablauf = Now() + ttl;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    // Expired sessions go with every new one.
    const long long now = Now();
    for (auto it = sessions_.begin(); it != sessions_.end();) {
      if (it->second.ablauf < now)
        it = sessions_.erase(it);
      else
        ++it;
    }
    sessions_[id] = SessionInfo{
        user.name, ablauf, remember, proxy,
        proxy && !proxy_id.empty() ? Sha256Hex(proxy_id) : std::string()};
  }
  if (remember) {
    std::string error;
    if (!store_->RememberSession(user.name, id, ablauf, &error))
      Logger::Warn("router", "event=session_remember_failed reason=" + error);
  }
  return id;
}

void Gate::EndSession(std::string_view id) {
  bool remembered = false;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(std::string(id));
    if (it != sessions_.end()) {
      remembered = it->second.remembered;
      sessions_.erase(it);
    } else {
      remembered = true;  // maybe from a previous router run
    }
  }
  if (remembered)
    store_->ForgetSession(id);
}

void Gate::EndSessionsOf(std::string_view name, std::string_view keep) {
  const std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = sessions_.begin(); it != sessions_.end();) {
    if (it->second.name == name && it->first != keep)
      it = sessions_.erase(it);
    else
      ++it;
  }
}

void Gate::EndProxySessionsOf(std::string_view name) {
  const std::lock_guard<std::mutex> lock(mutex_);
  std::erase_if(sessions_, [&](const auto& entry) {
    return entry.second.proxy && entry.second.name == name;
  });
}

std::optional<Identity> Gate::SessionIdentity(std::string_view id) {
  if (id.empty())
    return std::nullopt;
  std::string name;
  bool proxy = false;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(std::string(id));
    if (it != sessions_.end()) {
      if (it->second.ablauf < Now()) {
        sessions_.erase(it);
        return std::nullopt;
      }
      name = it->second.name;
      proxy = it->second.proxy;
    }
  }
  std::optional<User> user;
  if (!name.empty()) {
    user = store_->Find(name);
    if (user.has_value() && user->gesperrt)
      user.reset();
    // A session the proxy login issued ends when the account became an
    // admin the proxy login leaves out.
    if (user.has_value() && proxy && ProxyAdminExempt(*user)) {
      user.reset();
      const std::lock_guard<std::mutex> lock(mutex_);
      sessions_.erase(std::string(id));
    }
  } else {
    // A remembered session from before a restart: cache it in memory with
    // the expiry the file holds.
    long long ablauf = 0;
    user = store_->FindBySession(id, &ablauf);
    if (user.has_value() && ablauf > 0 && ablauf < Now())
      user.reset();
    if (user.has_value()) {
      const std::lock_guard<std::mutex> lock(mutex_);
      sessions_[std::string(id)] =
          SessionInfo{user->name, ablauf, true, false, {}};
    }
  }
  if (!user.has_value())
    return std::nullopt;
  Identity who;
  who.source = Identity::Source::kCookie;
  who.name = user->name;
  who.rolle = user->rolle;
  who.rechte = user->rechte;
  who.proxy_session = proxy;
  return who;
}

Gate::ProxySessionMatch Gate::MatchProxySession(std::string_view id,
                                               const HttpRequest& req) {
  const ProxyClaim claim = ProxyClaimOf(req);
  if (!claim.valid())
    return ProxySessionMatch::kAbsent;
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto it = sessions_.find(std::string(id));
  return it != sessions_.end() && it->second.proxy &&
                 it->second.proxy_id == Sha256Hex(claim.kennung)
             ? ProxySessionMatch::kSame
             : ProxySessionMatch::kOther;
}

bool Gate::ProxyAdminExempt(const User& user) const {
  return user.rolle == "admin" && !settings_.proxy_login_admins;
}

bool Gate::ProxySignsIn(const User& user) const {
  return !user.gesperrt && user.rolle != "dienst" && !ProxyAdminExempt(user);
}

ProxyClaim Gate::ProxyClaimOf(const HttpRequest& req) const {
  ProxyClaim claim;
  if (!settings_.proxy_login)
    return claim;
  if (!Contains(settings_.proxy_login_peers, NormalizePeer(req.client_id)))
    return claim;
  // Each header exactly once: a second copy means the proxy did not strip
  // what the client sent, and then nothing here can be believed.
  int keys = 0;
  int users = 0;
  int emails = 0;
  std::string_view key;
  std::string_view user;
  std::string_view email;
  for (const auto& [name, value] : req.headers) {
    if (EqualsIgnoreCase(name, settings_.proxy_login_key_header)) {
      ++keys;
      key = value;
    } else if (EqualsIgnoreCase(name, settings_.proxy_login_user_header)) {
      ++users;
      user = value;
    } else if (EqualsIgnoreCase(name, settings_.proxy_login_email_header)) {
      ++emails;
      email = value;
    }
  }
  if (keys != 1 || users > 1 || emails > 1)
    return claim;
  // Compared as hashes: constant time whatever the lengths are.
  if (!ConstantTimeEquals(Sha256Hex(key), Sha256Hex(settings_.proxy_login_key)))
    return claim;
  claim.keyed = true;
  const auto printable = [](std::string_view text) {
    return std::none_of(text.begin(), text.end(), [](unsigned char c) {
      return c < 0x20 || c == 0x7f;
    });
  };
  user = Trim(user);
  if (user.empty() || user.size() > kProxyIdMaxLength || !printable(user))
    return claim;
  claim.kennung = std::string(user);
  email = Trim(email);
  if (email.size() <= kProxyEmailMaxLength && printable(email))
    claim.email = std::string(email);
  return claim;
}

Identity Gate::Identify(const HttpRequest& req) {
  const std::string address = RequestAddress(req);
  const bool loopback = IsLoopback(address);
  // The router's own calls (jobs runner, figure check, ComfyUI adapter):
  // a 256-bit secret of this process, whatever address they arrive from
  // (self_fetch connects to --host, which may be the LAN address).
  {
    const std::string internal = req.header(kInternalHeader);
    if (!internal.empty() && !internal_key_.empty() &&
        ConstantTimeEquals(internal, internal_key_)) {
      Identity who;
      who.source = Identity::Source::kInternal;
      who.rolle = "admin";
      who.name = "lokal";
      who.placeholder = true;
      const std::string job = req.header("X-Gufo-Job");
      if (!job.empty() && hooks_.job_owner) {
        if (const auto owner = hooks_.job_owner(job);
            owner.has_value() && !owner->empty()) {
          who.name = *owner;
          who.placeholder = false;  // the job's owner is a real user
        }
      }
      return who;
    }
  }
  // The partner router with the shared pool secret.
  if (const std::string key = req.header(kPoolKeyHeader); !key.empty()) {
    if (!settings_.pool_secret.empty() &&
        ConstantTimeEquals(key, settings_.pool_secret)) {
      Identity who;
      who.source = Identity::Source::kPool;
      const std::string user = Lower(req.header(kUserHeader));
      if (!IsValidName(user)) {
        // The partner router itself (probe, capabilities, pull, the
        // queue it reads for the shared order): trusted for work and
        // jobs, nothing is filtered for it, but no admin (the pool
        // secret opens no users API and no model control).
        who.name = "partner";
        who.rolle = "partner";
        who.placeholder = true;
        return who;
      }
      // A relayed request for one of the partner's users: its rights as
      // the entry router checked them, the own-jobs rule applies here.
      who.name = user;
      who.rolle = "nutzer";
      const std::string rights = req.header(kRightsHeader);
      who.rechte = Rights::Decode(rights);
      for (const std::string& pair : Split(rights, ';'))
        if (pair.starts_with("rolle=") && IsRole(pair.substr(6)))
          who.rolle = pair.substr(6);
      return who;
    }
    // A wrong key never falls back to loopback or a cookie.
    return Identity{};
  }
  // Bearer token. From loopback a value without the gufo_ prefix (an
  // SDK's placeholder such as LLAMA_API_KEY) counts as no header at all:
  // the machine's own programs stay admin, the log notes it.
  const std::string bearer = BearerOf(req);
  const bool bearer_ignored =
      !bearer.empty() && loopback && !bearer.starts_with(kTokenPrefix);
  if (!bearer.empty() && !bearer_ignored) {
    if (const auto user = store_->FindByToken(bearer); user.has_value()) {
      Identity who;
      who.source = Identity::Source::kBearer;
      who.name = user->name;
      who.rolle = user->rolle;
      who.rechte = user->rechte;
      return who;
    }
    // An unknown token is a refusal (401 invalid_token), except with
    // auth = off, where a client's stray key (an SDK default) is ignored.
    if (settings_.mode != Mode::kOff)
      return Identity{};
  }
  // Session cookie. A session the proxy login issued belongs to the
  // sign-in it was issued for and counts only while the proxy vouches for
  // that sign-in on the request itself: when the proxy names another
  // person now (an account switch at the sign-in service in the same
  // browser), the session ends and the headers decide below; on a request
  // that did not come through the proxy (the cookie taken straight to the
  // router's port) it is nothing, so access withdrawn at the sign-in
  // service ends at once. A password session stays what it was.
  if (const std::string cookie = CookieValue(req, kSessionCookie);
      !cookie.empty()) {
    if (const auto who = SessionIdentity(cookie); who.has_value()) {
      if (!who->proxy_session)
        return *who;
      const ProxySessionMatch match = MatchProxySession(cookie, req);
      if (match == ProxySessionMatch::kSame)
        return *who;
      if (match == ProxySessionMatch::kOther) {
        EndSession(cookie);
        Logger::Info("router",
                     "event=proxy_session_ended user=" + who->name +
                         " reason=other_identity");
      }
    }
  }
  // Proxy login (2.2.33): no session, but the trusted sign-in proxy names
  // a linked account. A blocked account stays blocked, a service account
  // has no browser login, and an admin needs the gufo password or a token
  // unless proxy-login-admins = on.
  const ProxyClaim claim = ProxyClaimOf(req);
  if (claim.valid()) {
    if (const auto user = store_->FindByLink(kProxyProvider, claim.kennung);
        user.has_value() && ProxySignsIn(*user)) {
      Identity who;
      who.source = Identity::Source::kProxy;
      who.name = user->name;
      who.rolle = user->rolle;
      who.rechte = user->rechte;
      return who;
    }
  }
  // A request the sign-in proxy forwarded comes from somewhere else: it is
  // never the machine itself, even when the proxy runs on it.
  if (loopback && !claim.keyed && settings_.mode == Mode::kLan &&
      settings_.loopback == LoopbackPolicy::kAdmin) {
    Identity who;
    who.source = Identity::Source::kLoopback;
    who.name = "lokal";
    who.rolle = "admin";
    who.placeholder = true;
    who.bearer_ignored = bearer_ignored;
    return who;
  }
  if (settings_.mode == Mode::kOff) {
    Identity who;
    who.source = Identity::Source::kOff;
    who.name = "lokal";
    who.rolle = "admin";
    who.placeholder = true;
    who.bearer_ignored = bearer_ignored;
    return who;
  }
  return Identity{};
}

bool Gate::CountDaily(const Identity& who, int weight, long long limit) {
  const std::string day = DayOf(Now());
  const std::lock_guard<std::mutex> lock(mutex_);
  auto& entry = daily_[who.name];
  if (entry.first != day) {
    entry.first = day;
    entry.second = 0;
  }
  if (limit > 0 && entry.second + weight > limit)
    return false;
  entry.second += weight;
  return true;
}

namespace {
struct OwnerTable {
  std::map<std::string, Gate::OwnerEntry>* owners;
  std::size_t limit;
  unsigned long long* generation;
  long long* purged_at;
};

/// Over `limit` entries: the expired ones go, then confirmed owners older
/// than an hour; tried at most once a minute. Reservations in flight and
/// fresh owners always stay, so the table may exceed the limit (logged).
void PurgeOwnersLocked(const OwnerTable& table, long long now) {
  if (table.owners->size() < table.limit || now - *table.purged_at < 60)
    return;
  *table.purged_at = now;
  for (auto it = table.owners->begin(); it != table.owners->end();) {
    const Gate::OwnerEntry& entry = it->second;
    const bool expired = entry.at < now - 86400;
    const bool stale = !entry.reserved && entry.in_flight <= 0 &&
                       entry.at < now - 3600;
    it = expired || stale ? table.owners->erase(it) : std::next(it);
  }
  if (table.owners->size() >= table.limit)
    Logger::Warn("router", "event=owner_table_full size=" +
                               std::to_string(table.owners->size()) +
                               " limit=" + std::to_string(table.limit));
}

/// Takes (`reserved`: for a request in flight) or confirms `key` for
/// `name`, one lookup; 0 when another user holds it live, else the
/// generation of the holding (a release names it).
unsigned long long TakeOwnerLocked(const OwnerTable& table, std::string_view key,
                                   std::string_view name, long long now,
                                   bool reserved) {
  if (const auto it = table.owners->find(std::string(key));
      it != table.owners->end()) {
    Gate::OwnerEntry& entry = it->second;
    const bool live = entry.at >= now - 86400;
    if (live && entry.name != name)
      return 0;  // the first owner keeps it
    if (!reserved) {
      // Confirmed: the holding ends, releases of it are no-ops.
      entry = {std::string(name), now, false, 0, ++*table.generation};
    } else if (entry.reserved && entry.name == name) {
      // One more request of the same user (expired or not: its earlier
      // requests may still release, so the count goes on).
      ++entry.in_flight;
      entry.at = now;
    } else if (!live) {
      // Another user's expired entry: taken afresh, the old holding is
      // stale (its releases name the old generation).
      entry = {std::string(name), now, true, 1, ++*table.generation};
    }  // else: confirmed for this user already, nothing to reserve
    return entry.generation;
  }
  PurgeOwnersLocked(table, now);
  const unsigned long long generation = ++*table.generation;
  (*table.owners)[std::string(key)] = {std::string(name), now, reserved,
                                       reserved ? 1 : 0, generation};
  return generation;
}
}  // namespace

bool Gate::RememberOwner(std::string_view key, std::string_view name) {
  if (key.empty() || name.empty())
    return true;
  const long long now = Now();
  const std::lock_guard<std::mutex> lock(mutex_);
  return TakeOwnerLocked({&owners_, owner_limit_, &owner_generation_,
                          &owner_purged_at_},
                         key, name, now, /*reserved=*/false) != 0;
}

unsigned long long Gate::ReserveOwner(std::string_view key,
                                      std::string_view name) {
  if (key.empty() || name.empty())
    return 0;
  const long long now = Now();
  const std::lock_guard<std::mutex> lock(mutex_);
  return TakeOwnerLocked({&owners_, owner_limit_, &owner_generation_,
                          &owner_purged_at_},
                         key, name, now, /*reserved=*/true);
}

void Gate::ReleaseOwner(std::string_view key, std::string_view name,
                        unsigned long long generation) {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto it = owners_.find(std::string(key));
  if (it == owners_.end() || !it->second.reserved ||
      it->second.name != name || it->second.generation != generation)
    return;  // confirmed by an answer, not this user's, or taken afresh
  if (--it->second.in_flight <= 0)
    owners_.erase(it);
}

std::optional<HttpResponse> Gate::ReservePrompt(
    const Identity& who, const json::Value& body, std::string* key,
    unsigned long long* generation) {
  key->clear();
  *generation = 0;
  const json::Value* id = body.find("prompt_id");
  if (id == nullptr || !id->is_string() || id->str().empty())
    return std::nullopt;
  const std::string wanted = "prompt:" + id->str();
  // A placeholder (the router itself, loopback as admin, the partner)
  // owns nothing: it only must not take a user's id.
  if (who.placeholder) {
    if (OwnerOf(wanted).has_value())
      return AuthError(409, "Conflict", "prompt_id belongs to another user",
                       "prompt_id_taken");
    return std::nullopt;
  }
  *generation = ReserveOwner(wanted, who.name);
  if (*generation == 0)
    return AuthError(409, "Conflict", "prompt_id belongs to another user",
                     "prompt_id_taken");
  *key = wanted;
  return std::nullopt;
}

std::optional<std::string> Gate::OwnerOf(std::string_view key) {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto it = owners_.find(std::string(key));
  if (it == owners_.end() || it->second.at < Now() - 86400)
    return std::nullopt;
  return it->second.name;
}

std::string Gate::NormalizeOrigin(std::string_view text) {
  std::string origin = Lower(Trim(text));
  while (!origin.empty() && origin.back() == '/')
    origin.pop_back();
  if (origin.empty())
    return origin;
  std::string scheme = "http";  // what a browser means without one
  if (const auto at = origin.find("://"); at != std::string::npos) {
    scheme = origin.substr(0, at);
    origin.erase(0, at + 3);
  }
  if (const auto slash = origin.find('/'); slash != std::string::npos)
    origin.resize(slash);
  // The default port of the scheme is what a browser leaves out.
  const std::string_view default_port =
      scheme == "https" ? ":443" : scheme == "http" ? ":80" : "";
  if (!default_port.empty() && origin.ends_with(default_port) &&
      origin.size() > default_port.size())
    origin.resize(origin.size() - default_port.size());
  return scheme + "://" + origin;
}

void Settings::AllowOrigins(const std::vector<std::string>& origins) {
  csrf_allow_origins.clear();
  for (const std::string& origin : origins) {
    const std::string normal = Gate::NormalizeOrigin(origin);
    if (!normal.empty() && !Contains(csrf_allow_origins, normal))
      csrf_allow_origins.push_back(normal);
  }
}

std::optional<HttpResponse> Gate::CsrfCheck(const HttpRequest& req) const {
  if (Lower(req.header("Sec-Fetch-Site")) == "cross-site")
    return AuthError(403, "Forbidden",
                     "cross-site request refused (Sec-Fetch-Site)",
                     "csrf_rejected");
  const std::string raw = req.header("Origin");
  if (raw.empty() || Lower(raw) == "null")
    return std::nullopt;
  const std::string origin = NormalizeOrigin(raw);
  if (Contains(settings_.csrf_allow_origins, origin))
    return std::nullopt;
  // Exactly this router (scheme, host and port): the pages on another
  // port of this machine (8096, 8090) are other sites and need
  // csrf-allow-origins. The router speaks http; behind a TLS proxy the
  // proxy says so (X-Forwarded-Proto) and sends Host: host:443.
  std::string scheme = "http";
  std::string origin_host = origin;
  if (const auto at = origin_host.find("://"); at != std::string::npos) {
    scheme = origin_host.substr(0, at);
    origin_host.erase(0, at + 3);
  }
  std::string own_scheme = Lower(Trim(req.header("X-Forwarded-Proto")));
  if (const auto comma = own_scheme.find(','); comma != std::string::npos)
    own_scheme.resize(comma);
  if (own_scheme.empty())
    own_scheme = "http";
  if (scheme != own_scheme)
    return AuthError(403, "Forbidden",
                     "cross-site request refused (Origin " + origin +
                         " uses another scheme than this router)",
                     "csrf_rejected");
  std::string host = NormalizeOrigin(scheme + "://" + req.header("Host"));
  if (const auto at = host.find("://"); at != std::string::npos)
    host.erase(0, at + 3);
  if (host.empty() || origin_host != host)
    return AuthError(403, "Forbidden",
                     "cross-site request refused (Origin " + origin +
                         " is not this router; csrf-allow-origins lists "
                         "other pages and proxies)",
                     "csrf_rejected");
  return std::nullopt;
}

std::optional<HttpResponse> Gate::CsrfRefusal(const HttpRequest& req,
                                              const Identity& who) const {
  if (req.method == "GET" || req.method == "HEAD" ||
      (who.source != Identity::Source::kCookie &&
       who.source != Identity::Source::kProxy &&
       who.source != Identity::Source::kLoopback))
    return std::nullopt;
  return CsrfCheck(req);
}

long long Gate::DailyCount(std::string_view name) {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto it = daily_.find(std::string(name));
  return it == daily_.end() ? 0 : it->second.second;
}

namespace {

HttpResponse Forbidden(std::string_view message, std::string_view code) {
  return AuthError(403, "Forbidden", message, code);
}

HttpResponse LoginRedirect(const HttpRequest& req) {
  std::string back = req.path;
  if (!req.query.empty())
    back += "?" + req.query;
  return HttpResponse{.status = 302,
                      .reason = "Found",
                      .headers = {{"Location",
                                   "/login/?zurueck=" + UrlEncode(back)},
                                  {"Cache-Control", "no-store"}}};
}

HttpResponse ForbiddenPage(std::string_view area) {
  const std::string html =
      "<!doctype html><html lang=\"de\"><meta charset=\"utf-8\">"
      "<meta name=\"viewport\" content=\"width=device-width, "
      "initial-scale=1\"><title>gufo</title>"
      "<body style=\"font:16px system-ui;padding:24px;max-width:600px\">"
      "<h1 style=\"font-size:20px\">Nicht freigegeben / not enabled</h1>"
      "<p>Der Bereich <b>" +
      std::string(area) +
      "</b> ist f&uuml;r diesen Nutzer nicht freigegeben. / The area <b>" +
      std::string(area) +
      "</b> is not enabled for this user.</p>"
      "<p><a href=\"/start/\">Zur Startseite / Home</a></p></body></html>";
  return HttpResponse{.status = 403,
                      .reason = "Forbidden",
                      .body = html,
                      .headers = {{"Content-Type", "text/html; charset=utf-8"},
                                  {"Cache-Control", "no-store"}}};
}

std::string AreaMessage(std::string_view area) {
  return "Bereich " + std::string(area) +
         " ist für diesen Nutzer nicht freigegeben (area " +
         std::string(area) + " is not enabled for this user)";
}

/// The job id of /v1/jobs/{id}[/...] ("" for the collection).
std::string JobIdOf(const std::string& path) {
  constexpr std::string_view kPrefix = "/v1/jobs/";
  if (!path.starts_with(kPrefix))
    return "";
  std::string id = path.substr(kPrefix.size());
  if (const auto slash = id.find('/'); slash != std::string::npos)
    id.resize(slash);
  if (const auto q = id.find('?'); q != std::string::npos)
    id.resize(q);
  return id;
}

}  // namespace

std::optional<HttpResponse> Gate::Refuse(const HttpRequest& req,
                                         const Route& route,
                                         const Identity& who,
                                         const json::Value* body) {
  if (route.kind == Route::Kind::kFree)
    return std::nullopt;
  // A pool key that did not match: 401 whatever else the request carries,
  // so the partner marks this router unreachable instead of running work
  // under a cookie or as loopback.
  if (!req.header(kPoolKeyHeader).empty() &&
      who.source != Identity::Source::kPool) {
    return AuthError(401, "Unauthorized",
                     "pool key missing or wrong (pool-secret-env)",
                     "pool_key_invalid");
  }
  if (route.kind == Route::Kind::kLogin || route.kind == Route::Kind::kLogout ||
      route.kind == Route::Kind::kMe || route.kind == Route::Kind::kPasswort ||
      route.kind == Route::Kind::kMeChats ||
      route.kind == Route::Kind::kMeLink ||
      route.kind == Route::Kind::kMeDelete ||
      route.kind == Route::Kind::kLinkSync ||
      route.kind == Route::Kind::kDeleteSync ||
      route.kind == Route::Kind::kLinkResolve)
    return std::nullopt;
  if (!who.authenticated()) {
    const std::string bearer = BearerOf(req);
    if (!bearer.empty() &&
        !(IsLoopback(RequestAddress(req)) && !bearer.starts_with(kTokenPrefix)))
      return AuthError(401, "Unauthorized", "unknown or expired API token",
                       "invalid_token");
    if (route.kind == Route::Kind::kPage || route.kind == Route::Kind::kAdminPage)
      return LoginRedirect(req);
    return AuthError(401, "Unauthorized",
                     SetupPending()
                         ? "login required; no admin user yet (create one "
                           "from the machine itself)"
                         : "login required (cookie gufo_sitzung or "
                           "Authorization: Bearer gufo_...)",
                     SetupPending() ? "no_admin" : "not_authenticated");
  }
  // /mcp (2.1): a token of any role, loopback as admin and the router's
  // own calls; never a browser session (a page could otherwise drive the
  // tools through a cookie) and nothing for the partner router, which has
  // its own front. Area rights apply per tool inside the MCP code.
  if (route.kind == Route::Kind::kMcp) {
    if (who.source == Identity::Source::kPool)
      return NotFound();
    if (who.source == Identity::Source::kCookie ||
        who.source == Identity::Source::kProxy)
      return Forbidden("/mcp nur mit API-Token (Authorization: Bearer "
                       "gufo_...) oder von der Maschine selbst, nicht mit "
                       "einer Browser-Sitzung (MCP takes a bearer token, "
                       "not a cookie session)",
                       "mcp_token_required");
    return std::nullopt;
  }
  // The partner's relayed job requests run for the user the entry router
  // named: its rights were checked there, but which jobs are its own only
  // this router knows (the owner check below applies).
  const bool pool_user = who.relayed_user();
  if (who.partner_router()) {
    // The partner router: work, jobs, pull, status, never model control
    // or bulk delete (it is no admin here).
    if (route.kind == Route::Kind::kAdminControl &&
        req.path != "/router/pool/pull")
      return Forbidden("nur admin: Modelle laden/entladen, Platzierung "
                       "(admin only; the partner router may only pull)",
                       "forbidden");
    if (route.kind == Route::Kind::kJobs && req.method == "DELETE" &&
        req.path == "/v1/jobs")
      return Forbidden("Sammel-Löschen nur admin (bulk delete is admin "
                       "only)",
                       "forbidden");
    return std::nullopt;
  }
  if (who.admin() ||
      (who.trusted() && !(pool_user && route.kind == Route::Kind::kJobs)))
    return std::nullopt;
  switch (route.kind) {
    case Route::Kind::kAdminControl:
      return Forbidden("nur admin: Modelle laden/entladen, Platzierung, "
                       "Pool-Abholen (admin only)",
                       "forbidden");
    case Route::Kind::kUsers:
    case Route::Kind::kAdminPage:
    case Route::Kind::kSetup:
      return NotFound();
    case Route::Kind::kPage:
      if (!who.rechte.AllowsArea(route.area))
        return ForbiddenPage(route.area);
      return std::nullopt;
    case Route::Kind::kAnyUser:
    case Route::Kind::kOther:
    case Route::Kind::kMcp:  // answered above
      return std::nullopt;
    case Route::Kind::kJobs: {
      if (!pool_user && !who.rechte.AllowsArea("ablage"))
        return Forbidden(AreaMessage("ablage"), "forbidden");
      if (req.method == "DELETE" && req.path == "/v1/jobs")
        return Forbidden("Sammel-Löschen nur admin (bulk delete is admin "
                         "only)",
                         "forbidden");
      if (req.method == "POST" && req.path == "/v1/jobs") {
        if (pool_user)
          return std::nullopt;  // checked by the entry router
        // The wrapped request is checked like a direct one: a JSON body
        // or a base64 body (multipart edits, upscale) with its type.
        HttpRequest inner;
        inner.method = "POST";
        inner.client_id = req.client_id;
        json::Value parsed;
        if (body == nullptr) {
          try {
            parsed = json::parse(req.body);
          } catch (const std::exception&) {
            return std::nullopt;  // the job API answers the parse error
          }
          body = &parsed;
        }
        // A webhook (2.0.5) is for admin and service accounts: the router
        // would call any address of --jobs-webhook-allow for a user.
        if (const json::Value* webhook = body->find("webhook_url");
            webhook != nullptr && !webhook->is_null() && who.rolle != "dienst")
          return Forbidden("Webhook nur für admin und dienst (webhook_url "
                           "is admin/dienst only)",
                           "webhook_not_allowed");
        const json::Value* request = body->find("request");
        if (request != nullptr && request->is_object()) {
          inner.path = request->member_str("path");
          if (const json::Value* b = request->find("body");
              b != nullptr && !b->is_null()) {
            inner.body = b->dump();
            inner.headers.emplace_back("Content-Type", "application/json");
          } else if (const json::Value* raw = request->find("body_base64");
                     raw != nullptr && raw->is_string()) {
            auto decoded = comfy::Base64Decode(raw->str());
            if (!decoded.has_value())
              return std::nullopt;  // the job API answers invalid_request
            inner.body = std::move(*decoded);
            inner.headers.emplace_back("Content-Type",
                                       request->member_str("content_type"));
          }
        }
        if (inner.path.empty())
          return std::nullopt;
        Route inner_route = Classify(inner);
        if (inner_route.kind != Route::Kind::kWork)
          return std::nullopt;
        return Refuse(inner, inner_route, who);
      }
      const std::string job_id = JobIdOf(req.path);
      if (!job_id.empty() && hooks_.job_owner) {
        if (const auto owner = hooks_.job_owner(job_id);
            owner.has_value() && *owner != who.name)
          return NotFound();
      }
      return std::nullopt;
    }
    case Route::Kind::kWork: {
      if (req.method == "GET" && req.path == "/view" && hooks_.comfy_file_prompt) {
        // A ComfyUI result file (2.0.5): the prompt that made it names
        // the owner, like /history; a file of nobody's prompt is open.
        if (const auto prompt = hooks_.comfy_file_prompt(
                req.query_param("filename"), req.query_param("subfolder"),
                req.query_param("type"))) {
          const auto owner = OwnerOf("prompt:" + *prompt);
          if (!owner.has_value() || *owner != who.name)
            return NotFound();
        }
      }
      int counts = route.counts;
      std::optional<std::vector<WorkItem>> items;
      if (req.method == "POST" && req.path == "/prompt" && hooks_.comfy_plan &&
          body != nullptr) {
        // A ComfyUI graph (parsed once by Serve): every task it resolves
        // to is checked like a direct request (area, model), the daily
        // limit counts them all (videos twice). A graph that does not
        // build gets the plain checks below (area bild, every string
        // through the filter) and the adapter's error; nothing is counted
        // for it.
        items = hooks_.comfy_plan(req, *body);
        if (!items.has_value())
          counts = 0;
      }
      if (items.has_value()) {
        counts = 0;
        // Every string of the graph through the filter: the texts the plan
        // names (prompts, speech, lyrics ...) are among them, so one pass
        // over the parsed body covers each task.
        if (who.rechte.FilterOn(who.rolle)) {
          if (const std::string word = filter_.HitJson(*body); !word.empty()) {
            Log(req, who, "abgelehnt:content_filtered");
            return AuthError(400, "Bad Request",
                             "Der Prompt enthält ein gesperrtes Wort (the "
                             "prompt contains a blocked word)",
                             "content_filtered");
          }
        }
        for (const WorkItem& item : *items) {
          if (!who.rechte.AllowsArea(item.area))
            return Forbidden(AreaMessage(item.area), "forbidden");
          if (!who.rechte.AllowsModel(item.model))
            return Forbidden("Modell " + item.model +
                                 " ist für diesen Nutzer nicht freigegeben "
                                 "(model " +
                                 item.model + " is not enabled for this user)",
                             "model_forbidden");
          counts += item.counts;
        }
        if (counts > 0 && who.rechte.tageslimit > 0 &&
            !CountDaily(who, counts, who.rechte.tageslimit))
          return AuthError(429, "Too Many Requests",
                           "Tageslimit von " +
                               std::to_string(who.rechte.tageslimit) +
                               " Aufträgen erreicht (daily limit reached)",
                           "daily_limit");
        return std::nullopt;
      }
      if (!who.rechte.AllowsArea(route.area))
        return Forbidden(AreaMessage(route.area), "forbidden");
      // Things of other users the job store does not know: a direct video
      // job (/v1/videos/<id>[/content]), the job files a concat names, a
      // ComfyUI prompt's history entry (POST /history deletes).
      if (req.path.starts_with("/v1/videos/") && req.method != "POST") {
        std::string id = req.path.substr(std::string("/v1/videos/").size());
        if (const auto slash = id.find('/'); slash != std::string::npos)
          id.resize(slash);
        if (const auto owner = OwnerOf("video:" + id);
            owner.has_value() && *owner != who.name)
          return NotFound();
      }
      if (req.method == "POST" &&
          (req.path == "/v1/videos/concat" || req.path == "/history")) {
        try {
          const json::Value body = json::parse(req.body);
          const json::Value* list =
              body.find(req.path == "/history" ? "delete" : "videos");
          if (list != nullptr && list->is_array()) {
            for (const json::Value& item : list->items()) {
              if (!item.is_string())
                continue;
              std::optional<std::string> owner;
              if (req.path == "/history") {
                owner = OwnerOf("prompt:" + item.str());
              } else if (const auto at = item.str().find("/v1/jobs/");
                         at != std::string::npos && hooks_.job_owner) {
                std::string id = item.str().substr(at + 9);
                if (const auto slash = id.find('/'); slash != std::string::npos)
                  id.resize(slash);
                owner = hooks_.job_owner(id);
              }
              if (owner.has_value() && *owner != who.name)
                return NotFound();
            }
          }
        } catch (const std::exception&) {
          // The adapter / concat answers the parse error.
        }
      }
      std::string model;
      if (hooks_.model_of)
        model = hooks_.model_of(req);
      if (!who.rechte.AllowsModel(model))
        return Forbidden("Modell " + model +
                             " ist für diesen Nutzer nicht freigegeben "
                             "(model " +
                             model + " is not enabled for this user)",
                         "model_forbidden");
      if (route.filtered && who.rechte.FilterOn(who.rolle)) {
        std::string word;
        if (route.area == "text")
          word = filter_.HitChat(req);
        else if (req.path == "/v1/audio/music")
          word = filter_.HitFields(
              req, {"tags", "prompt", "style", "caption", "lyrics"});
        else if (req.path == "/v1/audio/speech")
          word = filter_.HitFields(req, {"input", "instructions"});
        else
          word = filter_.Hit(req, req.path == "/prompt");
        if (!word.empty()) {
          Log(req, who, "abgelehnt:content_filtered", model);
          return AuthError(400, "Bad Request",
                           "Der Prompt enthält ein gesperrtes Wort (the "
                           "prompt contains a blocked word)",
                           "content_filtered");
        }
      }
      if (counts > 0 && who.rechte.tageslimit > 0 &&
          !CountDaily(who, counts, who.rechte.tageslimit)) {
        return AuthError(429, "Too Many Requests",
                         "Tageslimit von " +
                             std::to_string(who.rechte.tageslimit) +
                             " Aufträgen erreicht (daily limit reached)",
                         "daily_limit");
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

void Gate::DropProxyHeaders(HttpRequest* req) const {
  if (!settings_.proxy_login_requested)
    return;
  std::erase_if(req->headers, [this](const auto& header) {
    return EqualsIgnoreCase(header.first, settings_.proxy_login_key_header) ||
           EqualsIgnoreCase(header.first, settings_.proxy_login_user_header) ||
           EqualsIgnoreCase(header.first, settings_.proxy_login_email_header);
  });
}

void Gate::Rewrite(HttpRequest* req, const Identity& who) {
  DropIdentityHeaders(req);
  DropProxyHeaders(req);
  if (who.partner_router() || who.placeholder)
    return;  // no user to name: a job it submits has no owner
  req->headers.emplace_back(kUserHeader, who.name);
  req->headers.emplace_back(kRightsHeader,
                            "rolle=" + who.rolle + ";" + who.rechte.Encode());
  if (!who.trusted() && !who.admin() && !who.rechte.pool) {
    // The job API keeps the pin on the job (pin_local), the pool decision
    // keeps a direct request here.
    std::erase_if(req->headers, [](const auto& header) {
      return EqualsIgnoreCase(header.first, "X-Gufo-Pool");
    });
    req->headers.emplace_back("X-Gufo-Pool", "local");
  }
  // The job API stamps metadata.nutzer from kUserHeader itself (no second
  // parse and no re-serialisation of a submit body here).
}

void Gate::After(const HttpRequest& req, const Route& route,
                 const Identity& who, HttpResponse* response) {
  const bool pool_user = who.relayed_user();
  // A reserved prompt id is confirmed below by the answer that carries
  // it; Serve releases what was not confirmed.
  // Owners of ComfyUI prompts and direct video jobs come from the answer
  // (never for a placeholder: the router itself, loopback, the partner).
  if (req.method == "POST" && response->status < 300 && !who.placeholder &&
      route.kind == Route::Kind::kWork) {
    if (req.path == "/prompt" && !response->streaming_body) {
      try {
        const std::string id = json::parse(response->body).member_str("prompt_id");
        RememberOwner("prompt:" + id, who.name);
      } catch (const std::exception&) {
      }
    } else if (req.path == "/v1/videos") {
      const std::string name = who.name;
      const auto record = [this, name](const std::string& body) {
        try {
          const std::string id = json::parse(body).member_str("id");
          RememberOwner("video:" + id, name);
        } catch (const std::exception&) {
        }
      };
      if (response->streaming_body) {
        // The worker's answer streams through: read the id on the way.
        auto inner = std::move(response->streaming_body);
        response->streaming_body =
            [inner, record](const HttpResponse::BodyWriter& write) {
              std::string seen;
              inner([&](std::string_view chunk) {
                if (seen.size() < 65536)
                  seen.append(chunk);
                return write(chunk);
              });
              record(seen);
            };
      } else {
        record(response->body);
      }
    }
    return;
  }
  const bool restricted = !who.admin() && !(who.trusted() && !pool_user);
  if (restricted && req.method == "GET" &&
      route.kind == Route::Kind::kAnyUser && response->status == 200 &&
      !response->streaming_body) {
    if (req.path == "/v1/models" || req.path == "/models")
      HideModelArgs(response);
    else if (req.path == "/router/status" ||
             req.path == "/router/partner/status")
      HideOthersJobs(who, response);
    return;
  }
  if (restricted && req.method == "GET" && route.kind == Route::Kind::kWork &&
      (req.path == "/history" || req.path.starts_with("/history/")) &&
      response->status == 200 && !response->streaming_body) {
    // ComfyUI history: an object keyed by prompt id; a user sees its own.
    try {
      const json::Value history = json::parse(response->body);
      if (history.is_object()) {
        json::Value kept = json::Value::object();
        for (const auto& [id, entry] : history.members()) {
          const auto owner = OwnerOf("prompt:" + id);
          if (owner.has_value() && *owner == who.name)
            kept[id] = entry;
        }
        response->body = kept.dump();
      }
    } catch (const std::exception&) {
    }
    return;
  }
  if (route.kind != Route::Kind::kJobs || !restricted || req.method != "GET" ||
      response->status != 200 || response->streaming_body)
    return;
  if (req.path == "/v1/jobs" || req.path == "/router/partner/jobs") {
    try {
      json::Value body = json::parse(response->body);
      const json::Value* data = body.find("data");
      if (data == nullptr || !data->is_array())
        return;
      json::Value kept = json::Value::array();
      for (const json::Value& job : data->items()) {
        const json::Value* metadata = job.find("metadata");
        if (metadata != nullptr &&
            metadata->member_str("nutzer") == who.name)
          kept.push_back(job);
      }
      body["data"] = std::move(kept);
      response->body = body.dump();
    } catch (const std::exception&) {
    }
    return;
  }
  const std::string job_id = JobIdOf(req.path);
  if (job_id.empty() || req.path != "/v1/jobs/" + job_id)
    return;
  // A job known here was checked before the call; this covers the
  // partner's jobs (relayed reads), whose owner only the answer names.
  if (hooks_.job_owner && hooks_.job_owner(job_id).has_value())
    return;
  try {
    const json::Value job = json::parse(response->body);
    const json::Value* metadata = job.find("metadata");
    if (metadata == nullptr || metadata->member_str("nutzer") != who.name)
      *response = NotFound();
  } catch (const std::exception&) {
  }
}

void Gate::HideModelArgs(HttpResponse* response) {
  try {
    const json::Value body = json::parse(response->body);
    const json::Value* data = body.find("data");
    if (data == nullptr || !data->is_array())
      return;
    json::Value out = json::Value::object();
    for (const auto& [key, value] : body.members()) {
      if (key != "data")
        out.append_member(key, value);
    }
    json::Value kept = json::Value::array();
    for (const json::Value& model : data->items()) {
      if (!model.is_object()) {
        kept.push_back(model);
        continue;
      }
      json::Value copy = json::Value::object();
      for (const auto& [key, value] : model.members()) {
        if (key == "status" && value.is_object()) {
          json::Value state = json::Value::object();
          for (const auto& [k, v] : value.members())
            if (k != "args" && k != "command" && k != "env" &&
                k != "env_unset")
              state.append_member(k, v);
          copy.append_member(key, std::move(state));
        } else {
          copy.append_member(key, value);
        }
      }
      kept.push_back(std::move(copy));
    }
    out["data"] = std::move(kept);
    response->body = out.dump();
  } catch (const std::exception&) {
  }
}

void Gate::HideOthersJobs(const Identity& who, HttpResponse* response) {
  const auto mine = [this, &who](const std::string& id) {
    if (hooks_.job_owner) {
      if (const auto owner = hooks_.job_owner(id);
          owner.has_value() && *owner == who.name)
        return true;
    }
    const auto video = OwnerOf("video:" + id);
    return video.has_value() && *video == who.name;
  };
  try {
    const json::Value body = json::parse(response->body);
    if (!body.is_object())
      return;
    json::Value out = json::Value::object();
    for (const auto& [key, value] : body.members()) {
      if (key == "pool_queue" && value.is_object()) {
        json::Value queue = json::Value::object();
        for (const auto& [k, v] : value.members()) {
          if ((k == "pulling" || k == "pushed_active") && v.is_array()) {
            json::Value ids = json::Value::array();
            for (const json::Value& id : v.items())
              if (id.is_string() && mine(id.str()))
                ids.push_back(id);
            queue.append_member(k, std::move(ids));
          } else {
            queue.append_member(k, v);
          }
        }
        out.append_member(key, std::move(queue));
      } else if (key == "remote" && value.is_object()) {
        json::Value remote = json::Value::object();
        for (const auto& [k, v] : value.members()) {
          if (k == "jobs" && v.is_object()) {
            json::Value jobs = json::Value::object();
            for (const auto& [id, job] : v.members())
              if (mine(id))
                jobs.append_member(id, job);
            remote.append_member(k, std::move(jobs));
          } else {
            remote.append_member(k, v);
          }
        }
        out.append_member(key, std::move(remote));
      } else if (key == "async_jobs" && value.is_object()) {
        json::Value jobs = json::Value::object();
        for (const auto& [id, job] : value.members())
          if (mine(id))
            jobs.append_member(id, job);
        out.append_member(key, std::move(jobs));
      } else {
        out.append_member(key, value);
      }
    }
    response->body = out.dump();
  } catch (const std::exception&) {
  }
}

json::Value Gate::MeJson(const Identity& who) const {
  json::Value out = json::Value::object();
  out["auth"] = ModeName(settings_.mode);
  out["name"] = who.name;
  out["rolle"] = who.rolle;
  out["quelle"] = who.SourceName();
  json::Value areas = json::Value::array();
  if (who.admin() || who.rechte.bereiche.empty()) {
    for (const std::string_view area : kAreas)
      areas.push_back(std::string(area));
  } else {
    areas = ArrayOf(who.rechte.bereiche);
  }
  out["bereiche"] = std::move(areas);
  out["modelle"] = ArrayOf(who.rechte.modelle);
  out["filter"] = who.rechte.FilterOn(who.rolle);
  out["tageslimit"] = who.rechte.tageslimit;
  out["pool"] = who.rechte.pool;
  out["verwaltung"] = who.admin() && who.source != Identity::Source::kOff;
  out["setup"] = SetupPending();
  // The router knows /router/setup/* (2.1): a 404 there means "hidden
  // from this caller", not "router too old".
  out["setup_api"] = true;
  return out;
}

json::Value Gate::ProxyLoginJson(const HttpRequest& req,
                                 const Identity& who) const {
  json::Value out = json::Value::object();
  out["aktiv"] = settings_.proxy_login;
  if (!settings_.proxy_login)
    return out;
  const ProxyClaim claim = ProxyClaimOf(req);
  const bool account =
      !who.placeholder && (who.source == Identity::Source::kCookie ||
                           who.source == Identity::Source::kBearer ||
                           who.source == Identity::Source::kProxy);
  bool linked = false;
  if (account) {
    if (const auto user = store_->Find(who.name); user.has_value()) {
      if (const ExternalLink* link = user->ActiveLink()) {
        linked = true;
        out["email"] = MaskEmail(link->email);
        out["seit"] = link->seit;
      }
      // The router made this account itself; `passwort` says whether an
      // admin has given it a password since.
      if (user->automatic()) {
        out["automatisch"] = true;
        out["passwort"] = !user->hash_hex.empty();
      }
    }
  }
  out["verknuepft"] = linked;
  // Whether a sign-in without an account gets one made.
  out["auto"] = settings_.proxy_login_auto_create;
  // What the pages call the sign-in service (proxy-login-provider-name).
  if (!settings_.proxy_login_provider_name.empty())
    out["anbieter_name"] = settings_.proxy_login_provider_name;
  // Whether a linked admin is signed in at all (proxy-login-admins).
  out["admins"] = settings_.proxy_login_admins;
  // This request came through the sign-in proxy with a signed-in person.
  out["kopfzeilen"] = claim.valid();
  const bool proxy_session =
      who.source == Identity::Source::kProxy || who.proxy_session;
  out["sitzung"] = proxy_session;
  if (claim.valid()) {
    out["kopfzeilen_email"] = MaskEmail(claim.email);
    const auto owner = store_->FindByLink(kProxyProvider, claim.kennung);
    out["kopfzeilen_konto"] = !owner.has_value()
                                  ? "frei"
                                  : account && owner->name == who.name
                                        ? "eigenes"
                                        : "anderes";
    // The identity belongs to an admin the proxy login leaves out: the
    // login page says that admins sign in with the gufo password.
    if (owner.has_value() && !owner->gesperrt && ProxyAdminExempt(*owner))
      out["admin_ausgenommen"] = true;
    // Why this sign-in got no automatic account: "entfernt" (it had one
    // that was deleted or unlinked) or "limit" (too many new accounts).
    if (!owner.has_value() && settings_.proxy_login_auto_create) {
      const std::string refusal = store_->AutoRefusal(
          kProxyProvider, claim.kennung, AutoPolicyNow());
      if (refusal == "removed")
        out["auto_status"] = "entfernt";
      else if (refusal.starts_with("limit"))
        out["auto_status"] = "limit";
    }
  }
  if ((claim.valid() || proxy_session) &&
      !settings_.proxy_login_logout_url.empty())
    out["abmelden_url"] = settings_.proxy_login_logout_url;
  return out;
}

HttpResponse Gate::LinkApi(const HttpRequest& req, const Identity& who) {
  if (req.method != "POST" && req.method != "DELETE")
    return AuthError(405, "Method Not Allowed",
                     "POST links, DELETE removes the link",
                     "method_not_allowed");
  if (!settings_.proxy_login)
    return AuthError(404, "Not Found",
                     "Anmeldung über einen Anmelde-Proxy ist nicht "
                     "eingerichtet (proxy login is off)",
                     "proxy_login_off");
  // Headers alone never link: without a gufo login the sign-in proxy's
  // word would be enough to take over any account.
  if (!who.authenticated())
    return AuthError(401, "Unauthorized",
                     "erst mit gufo-Passwort anmelden (sign in with the gufo "
                     "password first)",
                     "not_authenticated");
  if (who.placeholder || (who.source != Identity::Source::kCookie &&
                          who.source != Identity::Source::kBearer &&
                          who.source != Identity::Source::kProxy))
    return Forbidden("kein Nutzerkonto (lokal/Partner haben keine "
                     "Verknüpfung; no account to link)",
                     "no_account");
  std::string error;
  std::string code;
  if (req.method == "DELETE") {
    if (!store_->Unlink(who.name, kProxyProvider, &error, &code)) {
      if (code == "not_linked")
        return AuthError(404, "Not Found",
                         "das Konto ist nicht verknüpft (not linked)",
                         "not_linked");
      return AuthError(500, "Internal Server Error", error, "users_file");
    }
    // Sessions the proxy login issued end with the link.
    EndProxySessionsOf(who.name);
    QueueLinkPush(who.name);
    Log(req, who, "verknuepfung_geloest");
    const bool ended =
        who.source == Identity::Source::kProxy || who.proxy_session;
    json::Value body = json::Value::object();
    body["ok"] = true;
    body["verknuepft"] = false;
    body["abgemeldet"] = ended;
    if (ended && !settings_.proxy_login_logout_url.empty())
      body["weiter"] = settings_.proxy_login_logout_url;
    if (ended)
      return Json(200, "OK", body, {{"Set-Cookie", SessionCookie("", 0)}});
    return JsonOk(body);
  }
  // Linking takes a login with the account's own password or token: a
  // session the proxy login issued cannot add or move a link.
  if (who.source == Identity::Source::kProxy || who.proxy_session)
    return Forbidden("Verknüpfen nur nach Anmeldung mit gufo-Passwort oder "
                     "Token (linking needs a password or token login)",
                     "link_needs_login");
  if (who.rolle == "dienst")
    return Forbidden("Dienstkonten haben keine Browser-Anmeldung (service "
                     "accounts have no browser login)",
                     "link_not_allowed");
  const ProxyClaim claim = ProxyClaimOf(req);
  if (!claim.valid())
    return AuthError(400, "Bad Request",
                     "diese Anfrage kommt nicht angemeldet über den "
                     "Anmelde-Proxy (no trusted proxy headers on this "
                     "request)",
                     "proxy_headers_missing");
  ExternalLink link;
  link.anbieter = kProxyProvider;
  link.kennung = claim.kennung;
  link.email = claim.email;
  link.seit = Now();
  link.geaendert_ms = NowMs();
  if (!store_->Link(who.name, std::move(link), &error, &code)) {
    if (code == "link_taken")
      return AuthError(409, "Conflict",
                       "dieses Anmelde-Konto ist schon mit einem anderen "
                       "gufo-Konto verknüpft (linked to another account)",
                       "link_taken");
    if (code == "already_linked")
      return AuthError(409, "Conflict",
                       "das gufo-Konto ist schon mit einem anderen "
                       "Anmelde-Konto verknüpft; erst lösen (already linked; "
                       "remove the link first)",
                       "already_linked");
    if (code == "user_not_found")
      return AuthError(404, "Not Found", error, "user_not_found");
    return AuthError(500, "Internal Server Error", error, "users_file");
  }
  QueueLinkPush(who.name);
  Log(req, who, "verknuepft");
  Logger::Info("router", "event=proxy_login_linked user=" + who.name +
                             " id=" + Sha256Hex(claim.kennung).substr(0, 8));
  json::Value body = json::Value::object();
  body["ok"] = true;
  body["verknuepft"] = true;
  body["email"] = MaskEmail(claim.email);
  // Linked, but the proxy login will not sign this admin in.
  if (const auto user = store_->Find(who.name);
      user.has_value() && ProxyAdminExempt(*user))
    body["admin_ausgenommen"] = true;
  return JsonOk(body);
}

HttpResponse Gate::Login(const HttpRequest& req) {
  const std::string address = RequestAddress(req);
  long long retry_after = 0;
  if (Blocked(address, &retry_after)) {
    HttpResponse r = AuthError(429, "Too Many Requests",
                               "zu viele Fehlversuche, bitte " +
                                   std::to_string(retry_after) +
                                   " s warten (too many failed logins)",
                               "too_many_attempts");
    r.headers.emplace_back("Retry-After", std::to_string(retry_after));
    return r;
  }
  std::string name;
  std::string password;
  bool remember = false;
  try {
    const json::Value body = json::parse(req.body.empty() ? "{}" : req.body);
    name = Lower(Trim(body.member_str("name")));
    password = body.member_str("passwort", body.member_str("password"));
    if (const json::Value* b = body.find("bleiben"); b != nullptr && b->is_bool())
      remember = b->as_bool();
    if (const json::Value* b = body.find("remember");
        b != nullptr && b->is_bool())
      remember = b->as_bool();
  } catch (const std::exception&) {
    return AuthError(400, "Bad Request",
                     "JSON {\"name\", \"passwort\", \"bleiben\"} expected",
                     "invalid_request");
  }
  if (name.empty() || password.empty())
    return AuthError(400, "Bad Request", "name and passwort are required",
                     "invalid_request");
  const auto user = store_->Verify(name, password);
  if (!user.has_value()) {
    NoteFailure(address);
    Identity who;
    who.name = name;
    Log(req, who, "login_fehlgeschlagen");
    json::Value body = json::Value::object();
    json::Value detail = json::Value::object();
    detail["message"] =
        "Name oder Passwort falsch (wrong name or password)";
    detail["type"] = "authentication_error";
    detail["code"] = "login_failed";
    body["error"] = std::move(detail);
    body["setup"] = SetupPending();
    return Json(401, "Unauthorized", body);
  }
  if (user->rolle == "dienst") {
    Identity who;
    who.name = name;
    Log(req, who, "login_dienst_abgelehnt");
    return Forbidden("Dienstkonten melden sich nur mit Token an (service "
                     "accounts use a token)",
                     "login_not_allowed");
  }
  ClearFailures(address);
  const std::string id = NewSession(*user, remember);
  store_->NoteLogin(user->name);
  Identity who;
  who.source = Identity::Source::kCookie;
  who.name = user->name;
  who.rolle = user->rolle;
  who.rechte = user->rechte;
  Log(req, who, remember ? "login_ok_bleiben" : "login_ok");
  json::Value body = MeJson(who);
  body["ok"] = true;
  return Json(200, "OK", body,
              {{"Set-Cookie",
                SessionCookie(id, remember ? kRememberTtl.count()
                                           : kSessionTtl.count())}});
}

HttpResponse Gate::ChangePassword(const HttpRequest& req,
                                  const Identity& who) {
  if (!who.authenticated())
    return AuthError(401, "Unauthorized", "login required",
                     "not_authenticated");
  if (who.placeholder || who.source == Identity::Source::kPool ||
      who.source == Identity::Source::kInternal)
    return Forbidden("kein Nutzerkonto (lokal/Partner haben kein Passwort; "
                     "no account to change)",
                     "no_account");
  if (who.rolle == "dienst")
    return Forbidden("Dienstkonten haben kein Passwort, nur Token (service "
                     "accounts use tokens)",
                     "password_change_not_allowed");
  const std::string address = RequestAddress(req);
  long long retry_after = 0;
  if (Blocked(address, &retry_after)) {
    HttpResponse r = AuthError(429, "Too Many Requests",
                               "zu viele Fehlversuche, bitte " +
                                   std::to_string(retry_after) +
                                   " s warten (too many failed attempts)",
                               "too_many_attempts");
    r.headers.emplace_back("Retry-After", std::to_string(retry_after));
    return r;
  }
  std::string old_password;
  std::string new_password;
  try {
    const json::Value body = json::parse(req.body.empty() ? "{}" : req.body);
    old_password = body.member_str("alt", body.member_str("old"));
    new_password = body.member_str("neu", body.member_str("new"));
  } catch (const std::exception&) {
    return AuthError(400, "Bad Request", "JSON {\"alt\", \"neu\"} expected",
                     "invalid_request");
  }
  if (old_password.empty() || new_password.empty())
    return AuthError(400, "Bad Request", "alt and neu are required",
                     "invalid_request");
  if (!store_->Verify(who.name, old_password).has_value()) {
    NoteFailure(address);
    Log(req, who, "passwort_alt_falsch");
    return Forbidden("Altes Passwort falsch (wrong current password)",
                     "wrong_password");
  }
  std::string error;
  if (!store_->SetPassword(who.name, new_password, &error))
    return AuthError(400, "Bad Request", error, "invalid_password");
  ClearFailures(address);
  // Every other session of the account ends; this one stays (a
  // remembered one is written again, SetPassword cleared them).
  const std::string current = CookieValue(req, kSessionCookie);
  EndSessionsOf(who.name, current);
  if (!current.empty()) {
    bool remembered = false;
    long long ablauf = 0;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (const auto it = sessions_.find(current); it != sessions_.end()) {
        remembered = it->second.remembered;
        ablauf = it->second.ablauf;
      }
    }
    if (remembered &&
        !store_->RememberSession(who.name, current, ablauf, &error))
      Logger::Warn("router", "event=session_remember_failed reason=" + error);
  }
  Log(req, who, "passwort_geaendert");
  json::Value body = json::Value::object();
  body["ok"] = true;
  body["name"] = who.name;
  return JsonOk(body);
}

HttpResponse Gate::Logout(const HttpRequest& req, const Identity& who) {
  const std::string id = CookieValue(req, kSessionCookie);
  if (!id.empty())
    EndSession(id);
  if (who.authenticated())
    Log(req, who, "logout");
  json::Value body = json::Value::object();
  body["ok"] = true;
  // A proxy login would sign the browser in again at once: the page goes
  // on to the proxy's own sign-out. Also for a password session of a
  // person the proxy would sign in on the next page.
  if (settings_.proxy_login && !settings_.proxy_login_logout_url.empty()) {
    bool via_proxy =
        who.source == Identity::Source::kProxy || who.proxy_session;
    if (!via_proxy) {
      if (const ProxyClaim claim = ProxyClaimOf(req); claim.valid()) {
        // Only when the proxy login would sign that account in again.
        const auto owner = store_->FindByLink(kProxyProvider, claim.kennung);
        via_proxy = owner.has_value() && ProxySignsIn(*owner);
      }
    }
    if (via_proxy)
      body["weiter"] = settings_.proxy_login_logout_url;
  }
  return Json(200, "OK", body, {{"Set-Cookie", SessionCookie("", 0)}});
}

HttpResponse Gate::UsersApi(const HttpRequest& req, const Identity& who) {
  const std::string& p = req.path;
  if (p == "/router/zugriff") {
    if (req.method != "GET")
      return AuthError(405, "Method Not Allowed", "GET only",
                       "method_not_allowed");
    std::size_t n = 200;
    try {
      if (const std::string q = req.query_param("n"); !q.empty())
        n = std::clamp<std::size_t>(std::stoull(q), 1, 5000);
    } catch (const std::exception&) {
    }
    json::Value body = json::Value::object();
    body["zeilen"] = ArrayOf(LogTail(n));
    body["datei"] = log_file().string();
    return JsonOk(body);
  }
  if (p == "/router/users") {
    if (req.method == "GET") {
      json::Value body = json::Value::object();
      json::Value list = json::Value::array();
      for (const User& user : store_->List())
        list.push_back(user.PublicJson());
      body["users"] = std::move(list);
      body["datei"] = store_->path().string();
      body["auth"] = ModeName(settings_.mode);
      body["filter_woerter"] = static_cast<long long>(filter_.size());
      body["setup"] = SetupPending();
      // Proxy login (2.2.33): whether it is on here, and how the link
      // exchange with the pool partner stands.
      body["proxy_login"] = settings_.proxy_login;
      body["proxy_login_admins"] = settings_.proxy_login_admins;
      if (!settings_.proxy_login_provider_name.empty())
        body["proxy_login_anbieter_name"] =
            settings_.proxy_login_provider_name;
      body["verknuepfung_abgleich"] = LinkSyncStatus();
      body["konto_loeschung"] = DeleteSyncStatus();
      // Automatic accounts: the setting, what a new account gets, how many
      // were made lately and the sign-ins whose account is gone (no new
      // one is made for them until an admin allows it).
      json::Value made = json::Value::object();
      made["aktiv"] = settings_.proxy_login_auto_create;
      if (settings_.proxy_login_auto_create) {
        made["rolle"] = settings_.proxy_login_auto_role;
        made["rechte"] = settings_.proxy_login_auto_rights.ToJson();
        made["pro_stunde"] = settings_.proxy_login_auto_per_hour;
        made["pro_tag"] = settings_.proxy_login_auto_per_day;
        made["warteschlange"] =
            (store_->dir() / kProxyAutoQueueFile).string();
      }
      made["angelegt_stunde"] = store_->AutoCount(Now() - 3600);
      made["angelegt_tag"] = store_->AutoCount(Now() - 86400);
      json::Value gone = json::Value::array();
      for (const AutoRecord& record : store_->AutoRemoved()) {
        json::Value item = json::Value::object();
        item["name"] = record.name;
        item["angelegt"] = record.zeit;
        item["partner"] = record.partner;
        item["konto"] = store_->Find(record.name).has_value();
        gone.push_back(std::move(item));
      }
      made["entfernt"] = std::move(gone);
      body["proxy_login_auto"] = std::move(made);
      return JsonOk(body);
    }
    if (req.method == "POST") {
      json::Value body;
      try {
        body = json::parse(req.body);
      } catch (const std::exception& e) {
        return AuthError(400, "Bad Request", std::string("bad JSON: ") + e.what(),
                         "invalid_request");
      }
      User user;
      user.name = Lower(Trim(body.member_str("name")));
      user.rolle = body.member_str("rolle", "nutzer");
      if (!IsValidName(user.name))
        return AuthError(400, "Bad Request",
                         "bad user name (1-32 of a-z 0-9 . _ -)",
                         "invalid_name");
      if (IsReservedName(user.name))
        return AuthError(400, "Bad Request",
                         "the name is reserved (lokal = the router itself, "
                         "partner = the partner router)",
                         "name_reserved");
      if (!IsRole(user.rolle))
        return AuthError(400, "Bad Request", "rolle takes admin|nutzer|dienst",
                         "invalid_role");
      if (store_->Find(user.name).has_value())
        return AuthError(409, "Conflict", "user exists", "user_exists");
      if (const json::Value* r = body.find("rechte"); r != nullptr)
        user.rechte = Rights::FromJson(*r);
      user.erstellt = Now();
      const std::string password = body.member_str("passwort");
      if (user.rolle != "dienst" && password.size() < 4)
        return AuthError(400, "Bad Request",
                         "passwort: at least 4 characters", "invalid_password");
      std::string error;
      if (!store_->Put(user, &error))
        return AuthError(500, "Internal Server Error", error, "users_file");
      if (!password.empty() && !store_->SetPassword(user.name, password, &error))
        return AuthError(500, "Internal Server Error", error, "users_file");
      Log(req, who, "nutzer_angelegt:" + user.name);
      return Json(201, "Created", store_->Find(user.name)->PublicJson());
    }
    return AuthError(405, "Method Not Allowed", "GET or POST",
                     "method_not_allowed");
  }
  // /router/users/<name>[/tokens[/<token>]]
  constexpr std::string_view kPrefix = "/router/users/";
  const std::string rest = p.substr(kPrefix.size());
  const auto slash = rest.find('/');
  const std::string name = Lower(rest.substr(0, slash));
  const std::string tail = slash == std::string::npos ? "" : rest.substr(slash);
  std::string error;
  if (tail == "/autosperre") {
    // The sign-in whose automatic account `name` was deleted or unlinked
    // may get a new account with its next visit. The account itself need
    // not exist any more.
    if (req.method != "DELETE")
      return AuthError(405, "Method Not Allowed",
                       "DELETE allows a new automatic account",
                       "method_not_allowed");
    if (!store_->AutoRelease(name, &error))
      return AuthError(404, "Not Found", error, "not_removed");
    Log(req, who, "auto_wieder_erlaubt:" + name);
    json::Value out = json::Value::object();
    out["ok"] = true;
    out["name"] = name;
    return JsonOk(out);
  }
  auto user = store_->Find(name);
  if (!user.has_value())
    return AuthError(404, "Not Found", "unknown user", "user_not_found");
  if (tail.empty()) {
    if (req.method == "GET")
      return JsonOk(user->PublicJson());
    if (req.method == "PUT" || req.method == "PATCH") {
      json::Value body;
      try {
        body = json::parse(req.body);
      } catch (const std::exception& e) {
        return AuthError(400, "Bad Request", std::string("bad JSON: ") + e.what(),
                         "invalid_request");
      }
      if (const std::string rolle = body.member_str("rolle"); !rolle.empty()) {
        if (!IsRole(rolle))
          return AuthError(400, "Bad Request", "rolle takes admin|nutzer|dienst",
                           "invalid_role");
        user->rolle = rolle;
      }
      if (const json::Value* r = body.find("rechte"); r != nullptr)
        user->rechte = Rights::FromJson(*r);
      if (const json::Value* g = body.find("gesperrt");
          g != nullptr && g->is_bool())
        user->gesperrt = g->as_bool();
      if (!store_->Put(*user, &error))
        return AuthError(500, "Internal Server Error", error, "users_file");
      if (const std::string password = body.member_str("passwort");
          !password.empty()) {
        if (!store_->SetPassword(name, password, &error))
          return AuthError(400, "Bad Request", error, "invalid_password");
        // Whoever held the old password is out, in memory as well.
        EndSessionsOf(name);
      }
      if (user->gesperrt)
        EndSessionsOf(name);
      Log(req, who, "nutzer_geaendert:" + name);
      return JsonOk(store_->Find(name)->PublicJson());
    }
    if (req.method == "DELETE") {
      if (req.query_param("loeschen") == "1" ||
          req.query_param("delete") == "1") {
        // An automatic account takes its link along: the partner gets the
        // tombstone, so the sign-in ends there too, and no new account is
        // made for it (UserStore::AutoRemoved).
        std::vector<LinkRecord> farewell;
        if (user->automatic() && user->ActiveLink() != nullptr) {
          std::string code;
          if (store_->Unlink(name, kProxyProvider, &error, &code))
            farewell = store_->LinkRecords(name);
          error.clear();
        }
        if (!store_->Remove(name, &error))
          return AuthError(500, "Internal Server Error", error, "users_file");
        if (!farewell.empty()) {
          EndSessionsOf(name);
          QueueLinkRecords(std::move(farewell));
        }
        Log(req, who, "nutzer_geloescht:" + name);
        json::Value body = json::Value::object();
        body["ok"] = true;
        body["geloescht"] = name;
        return JsonOk(body);
      }
      user->gesperrt = true;
      if (!store_->Put(*user, &error))
        return AuthError(500, "Internal Server Error", error, "users_file");
      EndSessionsOf(name);
      Log(req, who, "nutzer_gesperrt:" + name);
      return JsonOk(store_->Find(name)->PublicJson());
    }
    return AuthError(405, "Method Not Allowed", "GET, PUT or DELETE",
                     "method_not_allowed");
  }
  if (tail == "/verknuepfung") {
    // An admin sees only "linked, masked address" (PublicJson) and may
    // remove the link; linking is the account's own step.
    if (req.method != "DELETE")
      return AuthError(405, "Method Not Allowed", "DELETE removes the link",
                       "method_not_allowed");
    std::string code;
    if (!store_->Unlink(name, kProxyProvider, &error, &code)) {
      if (code == "not_linked")
        return AuthError(404, "Not Found", "the account is not linked",
                         "not_linked");
      return AuthError(500, "Internal Server Error", error, "users_file");
    }
    EndProxySessionsOf(name);
    QueueLinkPush(name);
    Log(req, who, "verknuepfung_geloest:" + name);
    return JsonOk(store_->Find(name)->PublicJson());
  }
  if (tail == "/tokens" || tail == "/tokens/") {
    if (req.method != "POST")
      return AuthError(405, "Method Not Allowed", "POST creates a token",
                       "method_not_allowed");
    json::Value body;
    try {
      body = json::parse(req.body.empty() ? "{}" : req.body);
    } catch (const std::exception& e) {
      return AuthError(400, "Bad Request", std::string("bad JSON: ") + e.what(),
                       "invalid_request");
    }
    const std::string token_name = Lower(Trim(body.member_str("name")));
    const long long days = NumberOf(body, "tage", 0);
    const long long ablauf = days > 0 ? Now() + days * 86400 : 0;
    const std::string token =
        store_->CreateToken(name, token_name, ablauf, &error);
    if (token.empty())
      return AuthError(400, "Bad Request", error, "invalid_token_request");
    Log(req, who, "token_erzeugt:" + name + "/" + token_name);
    json::Value out = json::Value::object();
    out["token"] = token;
    out["name"] = token_name;
    out["nutzer"] = name;
    out["ablauf"] = ablauf;
    out["hinweis"] =
        "Nur einmal sichtbar; im Router liegt nur der Hash (shown once).";
    return Json(201, "Created", out);
  }
  if (tail.starts_with("/tokens/")) {
    if (req.method != "DELETE")
      return AuthError(405, "Method Not Allowed", "DELETE revokes a token",
                       "method_not_allowed");
    const std::string token_name = tail.substr(8);
    if (!store_->RevokeToken(name, token_name, &error))
      return AuthError(404, "Not Found", error, "token_not_found");
    Log(req, who, "token_widerrufen:" + name + "/" + token_name);
    json::Value out = json::Value::object();
    out["ok"] = true;
    return JsonOk(out);
  }
  return NotFound();
}

json::Value Gate::FilterListJson() {
  const WordFilter::Entries entries = filter_.All();
  json::Value list = json::Value::array();
  json::Value words = json::Value::array();
  long long deleted = 0;
  for (const auto& [word, entry] : entries) {
    json::Value item = json::Value::object();
    item["wort"] = word;
    item["aktiv"] = entry.aktiv;
    item["geaendert_ms"] = entry.geaendert_ms;
    item["von"] = entry.von;
    list.push_back(std::move(item));
    if (entry.aktiv)
      words.push_back(word);
    else
      ++deleted;
  }
  json::Value out = json::Value::object();
  out["woerter"] = std::move(words);
  out["eintraege"] = std::move(list);
  out["geloescht"] = deleted;
  out["kommentare"] = ArrayOf(filter_.Comments());
  out["max"] = static_cast<long long>(kFilterMaxWords);
  out["rechner"] = filter_.self();
  out["datei"] = filter_.json_file().string();
  out["abgleich"] = FilterSyncStatus();
  return out;
}

HttpResponse Gate::FilterApi(const HttpRequest& req, const Identity& who) {
  if (who.source == Identity::Source::kPool)
    return NotFound();
  const bool loopback_ok = IsLoopback(RequestAddress(req)) &&
                           !ProxyClaimOf(req).keyed &&
                           settings_.mode != Mode::kAll &&
                           settings_.loopback == LoopbackPolicy::kAdmin;
  const bool admin_ok = who.authenticated() && who.admin() &&
                        who.source != Identity::Source::kOff;
  if (!loopback_ok && !admin_ok) {
    if (!who.authenticated())
      return AuthError(401, "Unauthorized", "login required",
                       "not_authenticated");
    return Forbidden("nur admin: Wortliste (admin only: word list)",
                     "forbidden");
  }
  if (req.method != "GET" && req.method != "HEAD" &&
      !Lower(req.header("Content-Type")).starts_with("application/json"))
    return AuthError(415, "Unsupported Media Type",
                     "the word list API takes application/json",
                     "json_required");
  json::Value body;
  if (req.method == "PUT" || req.method == "POST") {
    try {
      body = json::parse(req.body.empty() ? "{}" : req.body);
    } catch (const std::exception&) {
      body = json::Value();
    }
    if (!body.is_object())
      return AuthError(400, "Bad Request", "a JSON object expected",
                       "invalid_request");
  }
  if (req.path == "/router/filter/pruefen") {
    if (req.method != "POST")
      return AuthError(405, "Method Not Allowed", "POST {\"text\"}",
                       "method_not_allowed");
    const std::string text = body.member_str("text");
    if (text.size() > 65536)
      return AuthError(400, "Bad Request", "text longer than 64 KB",
                       "invalid_request");
    const std::string word = filter_.HitText(text);
    json::Value out = json::Value::object();
    out["gesperrt"] = !word.empty();
    out["wort"] = word;
    return JsonOk(out);
  }
  if (req.method == "GET" || req.method == "HEAD")
    return JsonOk(FilterListJson());
  if (req.method != "PUT")
    return AuthError(405, "Method Not Allowed", "GET or PUT",
                     "method_not_allowed");
  std::vector<std::string> words;
  if (const json::Value* list = body.find("woerter");
      list != nullptr && list->is_array()) {
    for (const json::Value& item : list->items()) {
      if (!item.is_string())
        return AuthError(400, "Bad Request", "woerter: strings only",
                         "invalid_request");
      words.push_back(item.str());
    }
  } else if (const json::Value* text = body.find("text");
             text != nullptr && text->is_string()) {
    words = Split(text->str(), '\n');
  } else {
    return AuthError(400, "Bad Request",
                     "{\"woerter\": [...]} or {\"text\": \"...\"} expected",
                     "invalid_request");
  }
  if (words.size() > 4 * kFilterMaxWords)
    return AuthError(400, "Bad Request",
                     "höchstens " + std::to_string(kFilterMaxWords) +
                         " Wörter (at most " +
                         std::to_string(kFilterMaxWords) + " words)",
                     "invalid_word");
  WordFilter::Entries changed;
  std::string error;
  if (!filter_.Replace(words, &changed, &error))
    return AuthError(400, "Bad Request", error, "invalid_word");
  long long added = 0;
  long long removed = 0;
  for (const auto& [word, entry] : changed)
    (entry.aktiv ? added : removed) += 1;
  Log(req, who,
      "filter_geaendert:+" + std::to_string(added) + "-" +
          std::to_string(removed));
  json::Value out = FilterListJson();
  out["ok"] = true;
  out["neu"] = added;
  out["entfernt"] = removed;
  return JsonOk(out);
}

HttpResponse Gate::FilterSyncEndpoint(const HttpRequest& req,
                                      const Identity& who) {
  if (!who.partner_router())
    return NotFound();
  if (req.method != "POST")
    return AuthError(405, "Method Not Allowed", "POST", "method_not_allowed");
  WordFilter::Entries incoming;
  bool full = false;
  std::string from;
  std::string error;
  try {
    const json::Value body = json::parse(req.body);
    const json::Value* list = body.find("eintraege");
    if (list == nullptr ||
        !WordFilter::EntriesFromJson(*list, &incoming, &error)) {
      return AuthError(400, "Bad Request",
                       error.empty() ? "eintraege missing" : error,
                       "invalid_request");
    }
    if (const json::Value* v = body.find("voll"); v != nullptr && v->is_bool())
      full = v->as_bool();
    from = body.member_str("rechner");
  } catch (const std::exception&) {
    return AuthError(400, "Bad Request", "JSON expected", "invalid_request");
  }
  WordFilter::Entries changed;
  if (!filter_.Merge(incoming, &changed, &error))
    return AuthError(500, "Internal Server Error", error, "filter_store_failed");
  // A push is answered with the entries of its words that are newer here
  // (a change of this machine that crossed it), so both agree at once.
  WordFilter::Entries answer;
  {
    const WordFilter::Entries mine = filter_.All();
    if (full) {
      answer = mine;
    } else {
      for (const auto& [word, entry] : incoming) {
        const auto it = mine.find(word);
        if (it != mine.end() && WordFilter::Newer(it->second, entry))
          answer[word] = it->second;
      }
    }
  }
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    sync_.last_ok_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
    sync_.last_error.clear();
  }
  if (!changed.empty()) {
    Log(req, who, "filter_abgleich:" + std::to_string(changed.size()));
    Logger::Info("router", "event=filter_sync_received from=" + from +
                               " changed=" + std::to_string(changed.size()) +
                               (full ? " full=1" : ""));
  }
  json::Value out = json::Value::object();
  out["ok"] = true;
  out["rechner"] = filter_.self();
  out["uebernommen"] = static_cast<long long>(changed.size());
  out["eintraege"] = WordFilter::EntriesJson(answer);
  return JsonOk(out);
}

void Gate::SetFilterPartner(std::string partner_name, FilterCall call) {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  sync_.partner = std::move(partner_name);
  sync_.call = std::move(call);
}

void Gate::RequestFilterSync() {
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    if (!sync_.call)
      return;
    sync_.want_full = true;
  }
  sync_cv_.notify_all();
}

void Gate::QueueFilterPush(const WordFilter::Entries& changed) {
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    if (!sync_.call)
      return;
    for (const auto& [word, entry] : changed)
      sync_.push[word] = entry;
  }
  sync_cv_.notify_all();
}

bool Gate::FilterSyncOpen() {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  return sync_.open;
}

bool Gate::SyncFilterOnce() {
  FilterCall call;
  bool full = false;
  WordFilter::Entries push;
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    call = sync_.call;
    full = sync_.want_full;
    sync_.want_full = false;
    push.swap(sync_.push);
  }
  if (!call || (!full && push.empty()))
    return true;
  json::Value body = json::Value::object();
  body["rechner"] = filter_.self();
  body["voll"] = full;
  // A full exchange sends everything, the partner answers with its merged
  // list; a push sends the changed entries only.
  body["eintraege"] = WordFilter::EntriesJson(full ? filter_.All() : push);
  const FilterReply reply = call(body.dump());
  const long long now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
  std::string error;
  WordFilter::Entries incoming;
  if (reply.status == 200) {
    try {
      const json::Value answer = json::parse(reply.body);
      const json::Value* list = answer.find("eintraege");
      if (list == nullptr)
        error = "answer without eintraege";
      else
        (void)WordFilter::EntriesFromJson(*list, &incoming, &error);
    } catch (const std::exception& e) {
      error = std::string("answer is no JSON: ") + e.what();
    }
  } else if (reply.status != 200) {
    error = reply.status == 0 ? "nicht erreichbar (unreachable): " + reply.error
                              : "HTTP " + std::to_string(reply.status) +
                                    (reply.status == 404
                                         ? " (Partner ohne Abgleich, älter "
                                           "als 2.1.8?)"
                                         : "");
  }
  if (error.empty() && !incoming.empty()) {
    WordFilter::Entries changed;
    if (!filter_.Merge(incoming, &changed, &error))
      error = "merge: " + error;
    else if (!changed.empty())
      Logger::Info("router", "event=filter_sync_merged changed=" +
                                 std::to_string(changed.size()));
  }
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  sync_.last_try_ms = now;
  if (!error.empty()) {
    sync_.last_error = error;
    // Not reached: a full exchange is owed when the partner is back. An
    // answer that refuses is not retried until the next start or return.
    if (reply.status == 0)
      sync_.open = true;
    Logger::Warn("router", "event=filter_sync_failed partner=" +
                               sync_.partner + " reason=\"" + error + "\"");
    return false;
  }
  sync_.last_ok_ms = now;
  sync_.last_error.clear();
  if (full)
    sync_.open = false;
  return true;
}

void Gate::FilterSyncLoop() {
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(sync_mutex_);
      sync_cv_.wait(lock, [this] {
        return sync_.stopping || sync_.want_full || !sync_.push.empty() ||
               link_sync_.want_full || !link_sync_.push.empty() ||
               delete_sync_.want;
      });
      if (sync_.stopping)
        return;
    }
    (void)SyncFilterOnce();
    (void)SyncLinksOnce();
    (void)SyncDeletesOnce();
  }
}

// ---------------------------------------------------------------------------
// Link exchange with the pool partner (2.2.33)

long long Gate::NowMs() const { return now_ ? now_() * 1000 : NowUnixMs(); }

void Gate::SetLinkPartner(std::string partner_name, FilterCall call) {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  link_sync_.partner = std::move(partner_name);
  link_sync_.call = std::move(call);
}

void Gate::RequestLinkSync() {
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    if (!link_sync_.call || link_sync_.unsupported)
      return;
    link_sync_.want_full = true;
  }
  sync_cv_.notify_all();
}

void Gate::QueueLinkPush(std::string_view name) {
  QueueLinkRecords(store_->LinkRecords(name));
}

void Gate::QueueLinkRecords(std::vector<LinkRecord> records) {
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    if (!link_sync_.call || link_sync_.unsupported)
      return;
    for (LinkRecord& record : records) {
      std::erase_if(link_sync_.push, [&record](const LinkRecord& queued) {
        return queued.name == record.name &&
               queued.link.anbieter == record.link.anbieter;
      });
      link_sync_.push.push_back(std::move(record));
    }
  }
  sync_cv_.notify_all();
}

bool Gate::LinkSyncDue() {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  if (!link_sync_.call || link_sync_.unsupported)
    return false;
  return link_sync_.open ||
         NowUnixMs() - link_sync_.last_full_ms >=
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 kLinkSyncInterval)
                 .count();
}

bool Gate::MergePartnerLinks(const std::vector<LinkRecord>& incoming,
                             std::size_t* changed, std::size_t* unknown,
                             std::string* error) {
  std::vector<LinkRecord> done;
  std::vector<std::string> missing;
  std::vector<LinkRecord> made;
  const UserStore::AutoPolicy policy = AutoPolicyNow();
  if (!store_->MergeLinks(incoming, &done, &missing, error,
                          settings_.proxy_login_auto_create ? &policy : nullptr,
                          &made))
    return false;
  // The partner's automatic accounts, made here with this router's rights.
  for (const LinkRecord& record : made)
    if (const auto user = store_->Find(record.name); user.has_value())
      AnnounceAutoUser(*user, record.link.email, record.link.kennung, true);
  // A link that went or moved ends the sessions the proxy login issued.
  for (const LinkRecord& record : done)
    EndProxySessionsOf(record.name);
  bool news = false;
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    news = missing.size() != link_sync_.unknown;
    link_sync_.unknown = missing.size();
  }
  // Names only, and only when the picture changed: never an identifier.
  if (news && !missing.empty()) {
    std::string names;
    for (const std::string& name : missing)
      names += (names.empty() ? "" : ",") + name;
    Logger::Info("router", "event=link_sync_unknown_accounts count=" +
                               std::to_string(missing.size()) + " names=" +
                               names.substr(0, 400) +
                               " hint=\"no such account here, or an "
                               "automatic account met a hand-made one of "
                               "the same name; links are not taken for "
                               "it\"");
  }
  *changed = done.size();
  *unknown = missing.size();
  return true;
}

HttpResponse Gate::LinkSyncEndpoint(const HttpRequest& req,
                                    const Identity& who) {
  if (!who.partner_router() || settings_.mode == Mode::kOff)
    return NotFound();
  if (req.method != "POST")
    return AuthError(405, "Method Not Allowed", "POST", "method_not_allowed");
  std::vector<LinkRecord> incoming;
  bool full = false;
  std::string from;
  try {
    const json::Value body = json::parse(req.body);
    const json::Value* list = body.find("eintraege");
    if (list == nullptr || !list->is_array())
      return AuthError(400, "Bad Request", "eintraege missing",
                       "invalid_request");
    incoming = UserStore::LinkRecordsFromJson(*list);
    if (const json::Value* v = body.find("voll"); v != nullptr && v->is_bool())
      full = v->as_bool();
    from = body.member_str("rechner");
    if (const json::Value* a = body.find("auto");
        a != nullptr && a->is_bool() && a->as_bool()) {
      const std::lock_guard<std::mutex> lock(sync_mutex_);
      link_sync_.partner_auto = true;
    }
  } catch (const std::exception&) {
    return AuthError(400, "Bad Request", "JSON expected", "invalid_request");
  }
  std::size_t changed = 0;
  std::size_t unknown = 0;
  std::string error;
  if (!MergePartnerLinks(incoming, &changed, &unknown, &error))
    return AuthError(500, "Internal Server Error", error, "users_file");
  // A full exchange is answered with everything here; a push with the
  // entries of its accounts that are newer here (a change that crossed).
  std::vector<LinkRecord> answer;
  const std::vector<LinkRecord> mine = store_->LinkRecords();
  if (full) {
    answer = mine;
  } else {
    for (const LinkRecord& theirs : incoming)
      for (const LinkRecord& own : mine)
        if (own.name == theirs.name &&
            own.link.anbieter == theirs.link.anbieter &&
            UserStore::LinkNewer(own.link, theirs.link))
          answer.push_back(own);
  }
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    link_sync_.last_ok_ms = NowUnixMs();
    link_sync_.last_error.clear();
    // Entries of automatic accounts only for a partner that knows them.
    if (!link_sync_.partner_auto)
      std::erase_if(answer,
                    [](const LinkRecord& r) { return r.auto_konto; });
  }
  if (changed != 0) {
    Log(req, who, "verknuepfung_abgleich:" + std::to_string(changed));
    Logger::Info("router", "event=link_sync_received from=" + from +
                               " changed=" + std::to_string(changed) +
                               (full ? " full=1" : ""));
  }
  json::Value out = json::Value::object();
  out["ok"] = true;
  out["uebernommen"] = static_cast<long long>(changed);
  out["unbekannt"] = static_cast<long long>(unknown);
  out["eintraege"] = UserStore::LinkRecordsJson(answer);
  out["auto"] = true;  // this build knows entries of automatic accounts
  return JsonOk(out);
}

bool Gate::SyncLinksOnce() {
  FilterCall call;
  bool full = false;
  bool partner_auto = false;
  std::vector<LinkRecord> push;
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    call = link_sync_.call;
    full = link_sync_.want_full;
    link_sync_.want_full = false;
    push.swap(link_sync_.push);
    partner_auto = link_sync_.partner_auto;
    if (link_sync_.unsupported)
      return true;
  }
  if (!call || settings_.mode == Mode::kOff || (!full && push.empty()))
    return true;
  std::vector<LinkRecord> records = full ? store_->LinkRecords() : push;
  // Entries of automatic accounts stay here until the partner has said it
  // knows them (its answer below does); an older build would attach them
  // to a hand-made account of the same name.
  bool withheld = false;
  if (!partner_auto)
    withheld = std::erase_if(records, [](const LinkRecord& r) {
                 return r.auto_konto;
               }) != 0;
  json::Value body = json::Value::object();
  body["rechner"] = filter_.self();
  body["voll"] = full;
  body["auto"] = true;
  body["eintraege"] = UserStore::LinkRecordsJson(records);
  const FilterReply reply = call(body.dump());
  const long long now = NowUnixMs();
  std::string error;
  std::vector<LinkRecord> incoming;
  if (reply.status == 200) {
    try {
      const json::Value answer = json::parse(reply.body);
      const json::Value* list = answer.find("eintraege");
      if (list == nullptr)
        error = "answer without eintraege";
      else
        incoming = UserStore::LinkRecordsFromJson(*list);
      if (const json::Value* a = answer.find("auto");
          a != nullptr && a->is_bool() && a->as_bool() && !partner_auto) {
        // Learned now: what was withheld goes with a full exchange.
        const std::lock_guard<std::mutex> lock(sync_mutex_);
        link_sync_.partner_auto = true;
        if (withheld)
          link_sync_.want_full = true;
      }
    } catch (const std::exception& e) {
      error = std::string("answer is no JSON: ") + e.what();
    }
  } else {
    error = reply.status == 0 ? "nicht erreichbar (unreachable): " + reply.error
                              : "HTTP " + std::to_string(reply.status) +
                                    (reply.status == 404
                                         ? " (Partner ohne Abgleich, älter "
                                           "als 2.2.33, oder auth = off)"
                                         : "");
  }
  if (error.empty() && !incoming.empty()) {
    std::size_t changed = 0;
    std::size_t unknown = 0;
    if (!MergePartnerLinks(incoming, &changed, &unknown, &error))
      error = "merge: " + error;
    else if (changed != 0)
      Logger::Info("router",
                   "event=link_sync_merged changed=" + std::to_string(changed));
  }
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  link_sync_.last_try_ms = now;
  if (!error.empty()) {
    link_sync_.last_error = error;
    // Not reached: a full exchange is owed when the partner is back. A
    // partner without the endpoint is not asked again until the next start.
    if (reply.status == 0)
      link_sync_.open = true;
    if (reply.status == 404)
      link_sync_.unsupported = true;
    Logger::Warn("router", "event=link_sync_failed partner=" +
                               link_sync_.partner + " reason=\"" + error +
                               "\"");
    return false;
  }
  link_sync_.last_ok_ms = now;
  link_sync_.last_error.clear();
  if (full) {
    link_sync_.open = false;
    link_sync_.last_full_ms = now;
  }
  return true;
}

json::Value Gate::LinkSyncStatus() {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  json::Value out = json::Value::object();
  out["partner"] =
      link_sync_.call ? json::Value(link_sync_.partner) : json::Value();
  out["offen"] = link_sync_.open;
  out["partner_ohne_abgleich"] = link_sync_.unsupported;
  out["partner_kennt_auto"] = link_sync_.partner_auto;
  out["zuletzt_ok_ms"] = link_sync_.last_ok_ms;
  out["zuletzt_versuch_ms"] = link_sync_.last_try_ms;
  out["fehler"] = link_sync_.last_error;
  out["unbekannt"] = static_cast<long long>(link_sync_.unknown);
  return out;
}

// POST /router/verknuepfung/aufloesen {"kennung"}: which account the
// sign-in proxy's identifier is linked to. For a program on this machine
// (a chat server behind the same sign-in proxy) that would otherwise keep
// a list of its own. Never for a request a proxy forwarded for someone.
HttpResponse Gate::ResolveLinkEndpoint(const HttpRequest& req) {
  if (settings_.mode == Mode::kOff)
    return NotFound();
  for (const char* forwarded :
       {"X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto",
        "Forwarded", "X-Real-IP", "Via"})
    if (!req.header(forwarded).empty())
      return NotFound();
  if (!IsLoopback(RequestAddress(req)) && !ProxyClaimOf(req).keyed)
    return NotFound();
  if (req.method != "POST")
    return AuthError(405, "Method Not Allowed", "POST", "method_not_allowed");
  // No browser page: JSON only, and never cross-site.
  if (!Lower(req.header("Content-Type")).starts_with("application/json"))
    return AuthError(415, "Unsupported Media Type",
                     "application/json expected", "json_required");
  if (auto refusal = CsrfCheck(req))
    return std::move(*refusal);
  std::string kennung;
  std::string anbieter;
  try {
    const json::Value body = json::parse(req.body);
    kennung = std::string(Trim(body.member_str("kennung")));
    anbieter = body.member_str("anbieter", kProxyProvider);
  } catch (const std::exception&) {
    return AuthError(400, "Bad Request", "JSON {\"kennung\"} expected",
                     "invalid_request");
  }
  if (kennung.empty() || kennung.size() > kProxyIdMaxLength)
    return AuthError(400, "Bad Request", "kennung is required",
                     "invalid_request");
  // Nothing of this is logged: the identifier stays out of every log.
  json::Value out = json::Value::object();
  const auto user = store_->FindByLink(anbieter, kennung);
  // An admin the proxy login leaves out is answered as not linked, without
  // the name: a caller that reads only linked/name/gesperrt must not let
  // the admin in by the proxy's word. admin_ausgenommen says why.
  if (user.has_value() && ProxyAdminExempt(*user)) {
    out["linked"] = false;
    out["admin_ausgenommen"] = true;
    return JsonOk(out);
  }
  out["linked"] = user.has_value();
  if (user.has_value()) {
    out["name"] = user->name;
    out["rolle"] = user->rolle;
    out["gesperrt"] = user->gesperrt;
    // Whether the proxy login would sign this account in.
    out["anmeldung"] = ProxySignsIn(*user);
  }
  return JsonOk(out);
}

// ---------------------------------------------------------------------------
// Account deletion (2.2.35)

namespace {

/// The access log line of an account deletion: the account name only, no
/// address (the request's sender is left out).
HttpRequest WithoutAddress(const HttpRequest& req) {
  HttpRequest copy;
  copy.method = req.method;
  copy.path = req.path;
  copy.client_id = "-";
  return copy;
}

}  // namespace

bool Gate::PurgeAccount(const std::string& name, bool account,
                        long long created_before, json::Value* counts,
                        std::string* error) {
  json::Value out = json::Value::object();
  // The users file may move (setup assistant): the chats move with it.
  chats_.SetRoot(store_->dir() / "chats");
  if (account) {
    // The link goes first and travels as a tombstone: the sign-in ends on
    // the partner as well.
    std::vector<LinkRecord> farewell;
    if (const auto user = store_->Find(name);
        user.has_value() && user->ActiveLink() != nullptr) {
      std::string code;
      std::string unlink_error;
      if (store_->Unlink(name, kProxyProvider, &unlink_error, &code))
        farewell = store_->LinkRecords(name);
    }
    if (!store_->Remove(name, error))
      return false;
    EndSessionsOf(name);
    if (!farewell.empty())
      QueueLinkRecords(std::move(farewell));
  }
  out["chats"] = static_cast<long long>(chats_.RemoveAll(name));
  {
    std::error_code ec;
    std::filesystem::remove_all(store_->dir() / "chats" / name, ec);
  }
  // Owners the gate remembers (ComfyUI prompts, direct videos) and the
  // daily count: nothing of the name stays in memory.
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    std::erase_if(owners_, [&name](const auto& entry) {
      return entry.second.name == name;
    });
    daily_.erase(name);
  }
  // The notifier's queue file holds the whole address of an automatic
  // account: its lines go (temporary file + rename).
  {
    const std::filesystem::path file = store_->dir() / kProxyAutoQueueFile;
    const std::lock_guard<std::mutex> lock(auto_queue_mutex_);
    std::ifstream in(file, std::ios::binary);
    if (in) {
      std::string kept;
      std::string line;
      long long dropped = 0;
      while (std::getline(in, line)) {
        std::string text = line;
        if (!text.empty() && text.back() == '\r')
          text.pop_back();
        bool mine = false;
        try {
          mine = json::parse(text).member_str("name") == name;
        } catch (const std::exception&) {
        }
        if (mine)
          ++dropped;
        else
          kept += line + "\n";
      }
      in.close();
      if (dropped != 0) {
        const std::filesystem::path temp = file.string() + ".tmp";
        std::ofstream outf(temp, std::ios::binary | std::ios::trunc);
        outf << kept;
        outf.close();
        std::error_code ec;
        if (outf)
          std::filesystem::rename(temp, file, ec);
        if (!outf || ec) {
          std::filesystem::remove(temp, ec);
          Logger::Warn("router", "event=account_delete_queue_file_failed "
                                 "user=" + name);
        }
      }
    }
  }
  if (hooks_.purge_user) {
    const json::Value more = hooks_.purge_user(name, created_before);
    if (more.is_object())
      for (const auto& [key, value] : more.members())
        out[key] = value;
  }
  *counts = std::move(out);
  return true;
}

HttpResponse Gate::DeleteAccountApi(const HttpRequest& req,
                                    const Identity& who) {
  if (req.method != "POST")
    return AuthError(405, "Method Not Allowed", "POST", "method_not_allowed");
  if (!who.authenticated())
    return AuthError(401, "Unauthorized", "login required",
                     "not_authenticated");
  if (who.placeholder || who.source == Identity::Source::kPool ||
      who.source == Identity::Source::kInternal ||
      who.source == Identity::Source::kOff ||
      who.source == Identity::Source::kLoopback)
    return Forbidden("kein Nutzerkonto (lokal/Partner; no account to delete)",
                     "no_account");
  if (who.rolle == "dienst")
    return Forbidden("Dienstkonten löscht der Admin (service accounts are "
                     "deleted by an admin)",
                     "account_delete_not_allowed");
  const auto user = store_->Find(who.name);
  if (!user.has_value())
    return Forbidden("kein Nutzerkonto (no account to delete)", "no_account");
  const std::string address = RequestAddress(req);
  long long retry_after = 0;
  if (Blocked(address, &retry_after)) {
    HttpResponse r = AuthError(429, "Too Many Requests",
                               "zu viele Fehlversuche, bitte " +
                                   std::to_string(retry_after) +
                                   " s warten (too many failed attempts)",
                               "too_many_attempts");
    r.headers.emplace_back("Retry-After", std::to_string(retry_after));
    return r;
  }
  std::string confirmation;
  std::string password;
  try {
    const json::Value body = json::parse(req.body.empty() ? "{}" : req.body);
    if (!body.is_object())
      throw std::runtime_error("object expected");
    confirmation = std::string(Trim(body.member_str("bestaetigung")));
    password = body.member_str("passwort");
  } catch (const std::exception&) {
    return AuthError(400, "Bad Request",
                     "JSON {\"bestaetigung\", \"passwort\"} expected",
                     "invalid_request");
  }
  // The account's name typed again: a click alone deletes nothing.
  if (Lower(confirmation) != user->name)
    return AuthError(400, "Bad Request",
                     "Bitte den eigenen Nutzernamen zur Bestätigung eingeben "
                     "(type your user name to confirm)",
                     "confirmation_mismatch");
  // An account with a password proves it once more.
  if (!user->hash_hex.empty()) {
    if (password.empty() || !store_->Verify(user->name, password).has_value()) {
      NoteFailure(address);
      Log(WithoutAddress(req), who, "konto_loeschen_passwort_falsch");
      return Forbidden("Passwort falsch (wrong password)", "wrong_password");
    }
  }
  // The last admin stays: nobody could look after the router otherwise.
  if (user->admin()) {
    bool other = false;
    for (const User& u : store_->List())
      if (u.name != user->name && u.admin() && !u.gesperrt &&
          !u.hash_hex.empty())
        other = true;
    if (!other)
      return AuthError(409, "Conflict",
                       "Das letzte Admin-Konto kann sich nicht selbst löschen "
                       "(the last admin account cannot delete itself)",
                       "last_admin");
  }
  ClearFailures(address);
  // Where the page goes afterwards: the sign-in proxy would sign the
  // browser in again, so its own sign-out comes first.
  const bool via_proxy =
      who.source == Identity::Source::kProxy || who.proxy_session ||
      (user->ActiveLink() != nullptr && ProxyClaimOf(req).valid());
  const long long when_ms = NowMs();
  json::Value counts;
  std::string error;
  if (!PurgeAccount(user->name, true, 0, &counts, &error)) {
    Logger::Warn("router", "event=account_delete_failed user=" + user->name +
                               " reason=users_file");
    return AuthError(500, "Internal Server Error",
                     "Konto nicht gelöscht (users file)", "users_file");
  }
  // The partner: tried once now, else remembered and sent again later.
  std::string partner_state = "kein_partner";
  FilterCall call;
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    call = delete_sync_.call;
  }
  if (call) {
    PendingDelete pending;
    pending.name = user->name;
    pending.auto_konto = user->automatic();
    pending.seit_ms = when_ms;
    {
      const std::lock_guard<std::mutex> lock(sync_mutex_);
      LoadDeletesLocked();
      std::erase_if(delete_sync_.pending, [&](const PendingDelete& p) {
        return p.name == pending.name;
      });
      delete_sync_.pending.push_back(pending);
      SaveDeletesLocked();
    }
    partner_state = SyncDeletesOnce() ? "erledigt" : "offen";
  }
  Log(WithoutAddress(req), who, "konto_selbst_geloescht");
  Logger::Info("router", "event=account_deleted user=" + user->name +
                             " by=self chats=" +
                             std::to_string(NumberOf(counts, "chats", 0)) +
                             " partner=" + partner_state);
  json::Value body = json::Value::object();
  body["ok"] = true;
  body["geloescht"] = user->name;
  body["entfernt"] = std::move(counts);
  body["partner"] = partner_state;
  if (via_proxy && settings_.proxy_login &&
      !settings_.proxy_login_logout_url.empty())
    body["weiter"] = settings_.proxy_login_logout_url;
  return Json(200, "OK", body, {{"Set-Cookie", SessionCookie("", 0)}});
}

HttpResponse Gate::DeleteSyncEndpoint(const HttpRequest& req,
                                      const Identity& who) {
  if (!who.partner_router() || settings_.mode == Mode::kOff)
    return NotFound();
  if (req.method != "POST")
    return AuthError(405, "Method Not Allowed", "POST", "method_not_allowed");
  json::Value results = json::Value::array();
  std::vector<std::pair<std::string, std::string>> done;
  try {
    const json::Value body = json::parse(req.body);
    const json::Value* list = body.find("konten");
    if (list == nullptr || !list->is_array())
      return AuthError(400, "Bad Request", "konten missing",
                       "invalid_request");
    for (const json::Value& item : list->items()) {
      if (!item.is_object())
        continue;
      const std::string name = item.member_str("name");
      if (!IsValidName(name) || IsReservedName(name))
        continue;
      bool auto_konto = false;
      if (const json::Value* a = item.find("auto");
          a != nullptr && a->is_bool())
        auto_konto = a->as_bool();
      const long long seit_ms = NumberOf(item, "seit_ms", 0);
      // Only what existed when the account was deleted on the partner: an
      // account or job made here later under the same name stays.
      const long long before = seit_ms > 0 ? seit_ms / 1000 : 0;
      std::string state;
      json::Value counts = json::Value::object();
      const auto user = store_->Find(name);
      if (user.has_value()) {
        if (user->automatic() != auto_konto) {
          // An automatic account's name proves nothing about a hand-made
          // one of the same name (and the other way round).
          state = "anderes";
        } else if (user->admin()) {
          state = "admin_behalten";
        } else if (before > 0 && user->erstellt > before) {
          state = "neuer";
        } else {
          std::string error;
          if (!PurgeAccount(name, true, before, &counts, &error))
            return AuthError(500, "Internal Server Error", error,
                             "users_file");
          state = "geloescht";
        }
      } else {
        // No account of that name here: what the partner's relays left
        // under it (jobs, ComfyUI history).
        std::string error;
        (void)PurgeAccount(name, false, before, &counts, &error);
        state = "kein_konto";
      }
      json::Value result = json::Value::object();
      result["name"] = name;
      result["konto"] = state;
      result["entfernt"] = std::move(counts);
      results.push_back(std::move(result));
      done.emplace_back(name, state);
    }
  } catch (const std::exception&) {
    return AuthError(400, "Bad Request", "JSON expected", "invalid_request");
  }
  for (const auto& [name, state] : done) {
    Log(WithoutAddress(req), who, "konto_geloescht_partner:" + name + ":" +
                                      state);
    Logger::Info("router", "event=account_deleted user=" + name +
                               " by=partner state=" + state);
  }
  json::Value out = json::Value::object();
  out["ok"] = true;
  out["konten"] = std::move(results);
  return JsonOk(out);
}

void Gate::LoadDeletesLocked() {
  if (delete_sync_.loaded)
    return;
  delete_sync_.loaded = true;
  const std::filesystem::path file = store_->dir() / kAccountDeleteQueueFile;
  std::ifstream in(file, std::ios::binary);
  if (!in)
    return;
  try {
    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    const json::Value doc = json::parse(text);
    if (const json::Value* list = doc.find("offen");
        list != nullptr && list->is_array()) {
      for (const json::Value& item : list->items()) {
        if (!item.is_object())
          continue;
        PendingDelete pending;
        pending.name = item.member_str("name");
        if (!IsValidName(pending.name))
          continue;
        if (const json::Value* a = item.find("auto");
            a != nullptr && a->is_bool())
          pending.auto_konto = a->as_bool();
        pending.seit_ms = NumberOf(item, "seit_ms", 0);
        delete_sync_.pending.push_back(std::move(pending));
      }
    }
  } catch (const std::exception& e) {
    Logger::Warn("router", std::string("event=account_delete_queue_unreadable "
                                       "file=") +
                               file.string() + " error=\"" + e.what() + "\"");
  }
}

void Gate::SaveDeletesLocked() {
  const std::filesystem::path file = store_->dir() / kAccountDeleteQueueFile;
  std::error_code ec;
  if (delete_sync_.pending.empty()) {
    std::filesystem::remove(file, ec);
    return;
  }
  json::Value list = json::Value::array();
  for (const PendingDelete& pending : delete_sync_.pending) {
    json::Value item = json::Value::object();
    item["name"] = pending.name;
    item["auto"] = pending.auto_konto;
    item["seit_ms"] = pending.seit_ms;
    list.push_back(std::move(item));
  }
  json::Value doc = json::Value::object();
  doc["version"] = 1LL;
  doc["offen"] = std::move(list);
  std::filesystem::create_directories(file.parent_path(), ec);
  const std::filesystem::path temp = file.string() + ".tmp";
  {
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    out << doc.dump() << '\n';
    if (!out) {
      Logger::Warn("router", "event=account_delete_queue_write_failed file=" +
                                 file.string());
      return;
    }
  }
  std::filesystem::rename(temp, file, ec);
  if (ec)
    Logger::Warn("router", "event=account_delete_queue_write_failed file=" +
                               file.string() + " error=" + ec.message());
}

void Gate::SetDeletePartner(std::string partner_name, FilterCall call) {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  delete_sync_.partner = std::move(partner_name);
  delete_sync_.call = std::move(call);
  LoadDeletesLocked();
}

void Gate::RequestDeleteSync() {
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    if (!delete_sync_.call)
      return;
    LoadDeletesLocked();
    if (delete_sync_.pending.empty())
      return;
    delete_sync_.want = true;
  }
  sync_cv_.notify_all();
}

bool Gate::DeleteSyncOpen() {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  LoadDeletesLocked();
  return delete_sync_.call && !delete_sync_.pending.empty();
}

bool Gate::SyncDeletesOnce() {
  FilterCall call;
  std::vector<PendingDelete> pending;
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    delete_sync_.want = false;
    LoadDeletesLocked();
    call = delete_sync_.call;
    pending = delete_sync_.pending;
  }
  if (!call || pending.empty())
    return true;
  if (settings_.mode == Mode::kOff)
    return false;
  json::Value list = json::Value::array();
  for (const PendingDelete& p : pending) {
    json::Value item = json::Value::object();
    item["name"] = p.name;
    item["auto"] = p.auto_konto;
    item["seit_ms"] = p.seit_ms;
    list.push_back(std::move(item));
  }
  json::Value body = json::Value::object();
  body["rechner"] = filter_.self();
  body["konten"] = std::move(list);
  const FilterReply reply = call(body.dump());
  const long long now = NowUnixMs();
  std::string error;
  std::vector<std::string> confirmed;
  if (reply.status == 200) {
    try {
      const json::Value answer = json::parse(reply.body);
      if (const json::Value* done = answer.find("konten");
          done != nullptr && done->is_array())
        for (const json::Value& item : done->items())
          if (item.is_object())
            confirmed.push_back(item.member_str("name"));
    } catch (const std::exception& e) {
      error = std::string("answer is no JSON: ") + e.what();
    }
  } else {
    error = reply.status == 0 ? "nicht erreichbar (unreachable): " + reply.error
                              : "HTTP " + std::to_string(reply.status) +
                                    (reply.status == 404
                                         ? " (Partner ohne Kontolöschung, "
                                           "älter als 2.2.35, oder auth = off)"
                                         : "");
  }
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  delete_sync_.last_try_ms = now;
  // Only what the partner named in its answer is done; a deletion queued
  // meanwhile stays.
  if (!confirmed.empty()) {
    std::erase_if(delete_sync_.pending, [&](const PendingDelete& p) {
      for (const PendingDelete& sent : pending)
        if (sent.name == p.name && sent.seit_ms == p.seit_ms)
          return std::find(confirmed.begin(), confirmed.end(), p.name) !=
                 confirmed.end();
      return false;
    });
    SaveDeletesLocked();
  }
  delete_sync_.unsupported = reply.status == 404;
  if (!error.empty()) {
    delete_sync_.last_error = error;
    Logger::Warn("router", "event=account_delete_sync_failed partner=" +
                               delete_sync_.partner + " open=" +
                               std::to_string(delete_sync_.pending.size()) +
                               " reason=\"" + error + "\"");
    return false;
  }
  delete_sync_.last_ok_ms = now;
  delete_sync_.last_error.clear();
  return delete_sync_.pending.empty();
}

bool Gate::DeleteSyncDue() {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  LoadDeletesLocked();
  return delete_sync_.call && !delete_sync_.pending.empty() &&
         !delete_sync_.unsupported &&
         NowUnixMs() - delete_sync_.last_try_ms >= 60000;
}

json::Value Gate::DeleteSyncStatus() {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  LoadDeletesLocked();
  json::Value out = json::Value::object();
  out["partner"] =
      delete_sync_.call ? json::Value(delete_sync_.partner) : json::Value();
  json::Value names = json::Value::array();
  for (const PendingDelete& p : delete_sync_.pending)
    names.push_back(p.name);
  out["offen"] = std::move(names);
  out["zuletzt_ok_ms"] = delete_sync_.last_ok_ms;
  out["zuletzt_versuch_ms"] = delete_sync_.last_try_ms;
  out["fehler"] = delete_sync_.last_error;
  out["partner_ohne_loeschung"] = delete_sync_.unsupported;
  return out;
}

void Gate::StopFilterSync() {
  {
    const std::lock_guard<std::mutex> lock(sync_mutex_);
    sync_.stopping = true;
  }
  sync_cv_.notify_all();
}

json::Value Gate::FilterSyncStatus() {
  const std::lock_guard<std::mutex> lock(sync_mutex_);
  json::Value out = json::Value::object();
  out["partner"] = sync_.call ? json::Value(sync_.partner) : json::Value();
  out["offen"] = sync_.open;
  out["zuletzt_ok_ms"] = sync_.last_ok_ms;
  out["zuletzt_versuch_ms"] = sync_.last_try_ms;
  out["fehler"] = sync_.last_error;
  return out;
}

HttpResponse Gate::ChatsApi(const HttpRequest& req, const Identity& who) {
  if (!who.authenticated())
    return AuthError(401, "Unauthorized", "login required",
                     "not_authenticated");
  if (who.placeholder || who.source == Identity::Source::kPool ||
      who.source == Identity::Source::kInternal ||
      who.source == Identity::Source::kOff)
    return Forbidden("kein Nutzerkonto: die Chat-Seite speichert im Browser "
                     "(no account; the page keeps chats in the browser)",
                     "no_account");
  // The users file may move (setup assistant): the chats move with it.
  chats_.SetRoot(store_->dir() / "chats");
  constexpr std::string_view kBase = "/router/me/chats";
  std::string id = req.path.substr(kBase.size());
  if (id.starts_with('/'))
    id.erase(0, 1);
  const auto not_allowed = [] {
    return AuthError(405, "Method Not Allowed",
                     "GET, PUT or DELETE (method not allowed)",
                     "method_not_allowed");
  };
  if (id.empty()) {
    if (req.method == "GET" || req.method == "HEAD") {
      json::Value body = json::Value::object();
      body["konto"] = who.name;
      body["chats"] = chats_.List(who.name);
      body["max"] = static_cast<long long>(kMaxChats);
      body["max_bytes"] = static_cast<long long>(kMaxChatBytes);
      body["max_bild_bytes"] = static_cast<long long>(kMaxChatImageBytes);
      return JsonOk(body);
    }
    if (req.method == "DELETE") {
      const std::size_t count = chats_.RemoveAll(who.name);
      Log(req, who, "chats_geloescht:" + std::to_string(count));
      json::Value body = json::Value::object();
      body["ok"] = true;
      body["entfernt"] = static_cast<long long>(count);
      return JsonOk(body);
    }
    return not_allowed();
  }
  if (!IsValidChatId(id))
    return AuthError(400, "Bad Request",
                     "Kennung: 1-64 Zeichen A-Z a-z 0-9 _ - (invalid "
                     "conversation id)",
                     "invalid_id");
  if (req.method == "GET" || req.method == "HEAD") {
    auto text = chats_.Get(who.name, id);
    if (!text.has_value())
      return AuthError(404, "Not Found",
                       "Gespräch nicht gefunden (conversation not found)",
                       "chat_not_found");
    return HttpResponse{.status = 200,
                        .reason = "OK",
                        .body = std::move(*text),
                        .headers = {{"Content-Type", "application/json"},
                                    {"Cache-Control", "no-store"}}};
  }
  if (req.method == "PUT") {
    if (req.body.size() > kMaxChatBytes)
      return AuthError(413, "Payload Too Large",
                       "Gespräch größer als " +
                           std::to_string(kMaxChatBytes / (1024 * 1024)) +
                           " MB (conversation exceeds " +
                           std::to_string(kMaxChatBytes) + " bytes)",
                       "chat_too_large");
    json::Value chat;
    try {
      chat = json::parse(req.body);
    } catch (const std::exception&) {
      chat = json::Value();
    }
    if (!chat.is_object())
      return AuthError(400, "Bad Request",
                       "JSON-Objekt erwartet (a JSON object expected)",
                       "invalid_request");
    std::vector<std::string> removed;
    std::string error;
    if (!chats_.Put(who.name, id, std::move(chat), &removed, &error)) {
      Logger::Warn("router", "event=chat_save_failed user=" + who.name +
                                 " reason=\"" + error + "\"");
      return AuthError(500, "Internal Server Error",
                       "Gespräch nicht gespeichert (cannot store)",
                       "chat_store_failed");
    }
    json::Value body = json::Value::object();
    body["ok"] = true;
    body["id"] = id;
    body["entfernt"] = ArrayOf(removed);
    return JsonOk(body);
  }
  if (req.method == "DELETE") {
    if (!chats_.Remove(who.name, id))
      return AuthError(404, "Not Found",
                       "Gespräch nicht gefunden (conversation not found)",
                       "chat_not_found");
    json::Value body = json::Value::object();
    body["ok"] = true;
    return JsonOk(body);
  }
  return not_allowed();
}

std::optional<HttpResponse> Gate::AuthEndpoint(const HttpRequest& req,
                                               const Route& route,
                                               const Identity& who) {
  switch (route.kind) {
    case Route::Kind::kMe: {
      if (who.authenticated()) {
        json::Value me = MeJson(who);
        me["proxy_login"] = ProxyLoginJson(req, who);
        // 2.2.35: whether this account may delete itself and what the page
        // asks for (the password when the account has one).
        json::Value del = json::Value::object();
        bool possible = false;
        bool password = false;
        bool last_admin = false;
        if (!who.placeholder && who.rolle != "dienst" &&
            (who.source == Identity::Source::kCookie ||
             who.source == Identity::Source::kBearer ||
             who.source == Identity::Source::kProxy)) {
          if (const auto user = store_->Find(who.name); user.has_value()) {
            possible = true;
            password = !user->hash_hex.empty();
            if (user->admin()) {
              last_admin = true;
              for (const User& other : store_->List())
                if (other.name != user->name && other.admin() &&
                    !other.gesperrt && !other.hash_hex.empty())
                  last_admin = false;
            }
          }
        }
        del["moeglich"] = possible && !last_admin;
        del["passwort"] = password;
        del["letzter_admin"] = last_admin;
        {
          const std::lock_guard<std::mutex> lock(sync_mutex_);
          del["partner"] = static_cast<bool>(delete_sync_.call);
        }
        me["konto_loeschen"] = std::move(del);
        return JsonOk(me);
      }
      json::Value body = json::Value::object();
      json::Value detail = json::Value::object();
      detail["message"] = SetupPending()
                              ? "no admin user yet"
                              : "login required";
      detail["type"] = "authentication_error";
      detail["code"] = SetupPending() ? "no_admin" : "not_authenticated";
      body["error"] = std::move(detail);
      body["auth"] = ModeName(settings_.mode);
      body["setup"] = SetupPending();
      body["setup_api"] = true;
      // The login page reads it: a person the proxy signed in whose
      // identity is linked to no account gets the hint to link it.
      body["proxy_login"] = ProxyLoginJson(req, who);
      return Json(401, "Unauthorized", body);
    }
    case Route::Kind::kLogin:
      return Login(req);
    case Route::Kind::kLogout:
      return Logout(req, who);
    case Route::Kind::kPasswort:
      return ChangePassword(req, who);
    case Route::Kind::kMeChats:
      return ChatsApi(req, who);
    case Route::Kind::kMeLink:
      return LinkApi(req, who);
    case Route::Kind::kMeDelete:
      return DeleteAccountApi(req, who);
    case Route::Kind::kDeleteSync:
      return DeleteSyncEndpoint(req, who);
    case Route::Kind::kLinkSync:
      return LinkSyncEndpoint(req, who);
    case Route::Kind::kLinkResolve:
      return ResolveLinkEndpoint(req);
    case Route::Kind::kFilter:
      return FilterApi(req, who);
    case Route::Kind::kFilterSync:
      return FilterSyncEndpoint(req, who);
    case Route::Kind::kUsers:
    case Route::Kind::kAdminPage:
    case Route::Kind::kSetup: {
      // Loopback while it counts as admin (auth = lan with auth-loopback
      // = admin, or auth = off) or an admin session; everyone else sees
      // 404 so the pages stay invisible from outside. With auth-loopback
      // = login the emergency path is the preset: set it to admin, restart.
      const bool loopback_ok = IsLoopback(RequestAddress(req)) &&
                               !ProxyClaimOf(req).keyed &&
                               settings_.mode != Mode::kAll &&
                               settings_.loopback == LoopbackPolicy::kAdmin;
      const bool admin_ok = who.authenticated() && who.admin() &&
                            who.source != Identity::Source::kOff;
      if (!loopback_ok && !admin_ok)
        return NotFound();
      if (route.kind == Route::Kind::kAdminPage)
        return std::nullopt;
      if (req.method != "GET" && req.method != "HEAD" && !req.body.empty() &&
          !Lower(req.header("Content-Type")).starts_with("application/json"))
        return AuthError(415, "Unsupported Media Type",
                         "the users API takes application/json",
                         "json_required");
      if (route.kind == Route::Kind::kSetup)
        return std::nullopt;  // the setup service answers (einrichtung.cpp)
      return UsersApi(req, who);
    }
    default:
      return std::nullopt;
  }
}

HttpResponse Gate::Serve(
    const HttpRequest& req,
    const std::function<HttpResponse(const HttpRequest&)>& next) {
  const Route route = Classify(req);
  if (route.kind == Route::Kind::kFree) {
    if (!settings_.proxy_login_requested)
      return next(req);
    HttpRequest copy = req;
    DropProxyHeaders(&copy);
    return next(copy);
  }
  Identity who = Identify(req);
  // Automatic accounts: the first page (or the page's first /router/me) of
  // a person the proxy signed in whom no account is linked to.
  if (!who.authenticated() && settings_.proxy_login_auto_create &&
      req.method == "GET" &&
      (route.kind == Route::Kind::kMe || route.kind == Route::Kind::kPage)) {
    if (auto answer = AutoSignIn(req, route, &who))
      return std::move(*answer);
  }
  HttpResponse response = ServeAs(req, route, who, next);
  // Proxy login: a browser page (or the page's first /router/me) gets an
  // ordinary session, so sub-pages and downloads do not depend on the
  // proxy's headers. Not remembered: the proxy signs in again.
  if (who.source == Identity::Source::kProxy && req.method == "GET" &&
      (route.kind == Route::Kind::kMe || route.kind == Route::Kind::kPage ||
       route.kind == Route::Kind::kAdminPage) &&
      response.status < 400) {
    if (const auto user = store_->Find(who.name);
        user.has_value() && !user->gesperrt) {
      const ProxyClaim claim = ProxyClaimOf(req);
      const std::string id = NewSession(*user, false, true, claim.kennung);
      response.headers.emplace_back(
          "Set-Cookie", SessionCookie(id, kSessionTtl.count()));
      store_->NoteLogin(user->name);
      Log(req, who, "login_ok_proxy");
      Logger::Info("router",
                   "event=proxy_login user=" + user->name +
                       " id=" + Sha256Hex(claim.kennung).substr(0, 8));
    }
  }
  return response;
}

UserStore::AutoPolicy Gate::AutoPolicyNow() const {
  UserStore::AutoPolicy policy;
  policy.rolle = settings_.proxy_login_auto_role;
  policy.rechte = settings_.proxy_login_auto_rights;
  policy.per_hour = settings_.proxy_login_auto_per_hour;
  policy.per_day = settings_.proxy_login_auto_per_day;
  policy.now = Now();
  return policy;
}

std::optional<HttpResponse> Gate::AutoSignIn(const HttpRequest& req,
                                             const Route& route,
                                             Identity* who) {
  // Only the proxy's word as ProxyClaimOf checks it (peer, key, each
  // header once) makes an account; a request that showed a credential of
  // its own and was refused stays refused.
  const ProxyClaim claim = ProxyClaimOf(req);
  if (!claim.valid() || !BearerOf(req).empty() ||
      !req.header(kPoolKeyHeader).empty() ||
      !req.header(kInternalHeader).empty())
    return std::nullopt;
  // No admin yet: nobody could look after the account.
  if (SetupPending())
    return std::nullopt;
  ExternalLink link;
  link.anbieter = kProxyProvider;
  link.kennung = claim.kennung;
  link.email = claim.email;
  link.seit = Now();
  link.geaendert_ms = NowMs();
  std::string code;
  std::string error;
  const std::optional<User> user = store_->CreateLinked(
      UserStore::AutoNameOf(claim.email, claim.kennung), std::move(link),
      AutoPolicyNow(), &code, &error);
  const std::string id = Sha256Hex(claim.kennung).substr(0, 8);
  if (!user.has_value()) {
    Logger::Warn("router", "event=proxy_user_refused reason=" + code +
                               " id=" + id + " email=" +
                               MaskEmail(claim.email));
    const bool removed = code == "removed";
    const bool limit = code.starts_with("limit");
    if (!removed && !limit)
      return std::nullopt;  // the users file: the plain 401 / login page
    Log(req, *who,
        removed ? "abgelehnt:proxy_auto_removed"
                : "abgelehnt:proxy_auto_limit");
    // /router/me keeps its 401 (the login page reads it and still takes a
    // gufo password); proxy_login.auto_status there says why.
    if (route.kind != Route::Kind::kPage)
      return std::nullopt;
    const std::string html =
        std::string(
            "<!doctype html><html lang=\"de\"><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, "
            "initial-scale=1\"><title>gufo</title>"
            "<body style=\"font:16px system-ui;padding:24px;"
            "max-width:600px\">"
            "<h1 style=\"font-size:20px\">Kein Konto / No account</h1>") +
        (removed
             ? "<p>F&uuml;r diese Anmeldung gab es schon ein gufo-Konto. Es "
               "wurde entfernt und wird nicht von selbst neu angelegt. "
               "Bitte den Admin fragen.</p><p>This sign-in had a gufo "
               "account before. It was removed and is not created again "
               "by itself. Please ask the administrator.</p>"
             : "<p>Gerade wurden zu viele neue Konten angelegt. Bitte "
               "sp&auml;ter noch einmal versuchen oder den Admin fragen."
               "</p><p>Too many new accounts were created just now. "
               "Please try again later or ask the administrator.</p>") +
        "<p><a href=\"/login/\">Mit gufo-Passwort anmelden / Sign in with "
        "a gufo password</a></p></body></html>";
    return HttpResponse{
        .status = 403,
        .reason = "Forbidden",
        .body = html,
        .headers = {{"Content-Type", "text/html; charset=utf-8"},
                    {"Cache-Control", "no-store"}}};
  }
  if (code == "created") {
    QueueLinkPush(user->name);
    AnnounceAutoUser(*user, claim.email, claim.kennung, false);
    Identity made;
    made.source = Identity::Source::kProxy;
    made.name = user->name;
    made.rolle = user->rolle;
    Log(req, made, "nutzer_auto_angelegt:" + user->name);
  }
  if (!ProxySignsIn(*user))
    return std::nullopt;
  who->source = Identity::Source::kProxy;
  who->name = user->name;
  who->rolle = user->rolle;
  who->rechte = user->rechte;
  who->placeholder = false;
  return std::nullopt;
}

void Gate::AnnounceAutoUser(const User& user, std::string_view email,
                            std::string_view kennung, bool partner) {
  // The log names the account, its role and the masked address; never the
  // identifier or the whole address.
  Logger::Info("router",
               "event=proxy_user_created name=" + user.name + " role=" +
                   user.rolle + " email=" + MaskEmail(email) + " id=" +
                   Sha256Hex(kennung).substr(0, 8) + " areas=" +
                   Join(user.rechte.bereiche, ',') + " source=" +
                   (partner ? "partner" : "proxy"));
  // One line per account for a notifier outside the router (it sends the
  // mail; the router holds no mail credentials). The whole address is in
  // this file only, next to the users file that holds it as well.
  json::Value line = json::Value::object();
  line["id"] = RandomHex(8);
  line["zeit"] = user.auto_seit;
  line["zeit_text"] = IsoOf(user.auto_seit);
  line["name"] = user.name;
  line["rolle"] = user.rolle;
  line["email"] = std::string(email);
  line["rechte"] = user.rechte.ToJson();
  line["quelle"] = partner ? "partner" : "proxy";
  line["rechner"] = filter_.self();
  const std::filesystem::path file = store_->dir() / kProxyAutoQueueFile;
  const std::lock_guard<std::mutex> lock(auto_queue_mutex_);
  std::error_code ec;
  std::filesystem::create_directories(file.parent_path(), ec);
  std::ofstream out(file, std::ios::binary | std::ios::app);
  if (out)
    out << line.dump() << '\n';
  if (!out)
    Logger::Warn("router", "event=proxy_user_notify_failed name=" +
                               user.name + " file=" + file.string());
}

HttpResponse Gate::ServeAs(
    const HttpRequest& req, const Route& route, const Identity& who,
    const std::function<HttpResponse(const HttpRequest&)>& next) {
  if (settings_.mode == Mode::kOff) {
    // Stage 0: only the auth endpoints exist. A client's identity headers
    // still go (they would name a job's owner here and reach a partner
    // with auth = lan beside the real pool key); nothing else is touched.
    // Even at stage 0 a web page in a browser on this machine must not
    // reach the admin paths through loopback.
    if (req.method != "GET" && req.method != "HEAD" &&
        (((route.kind == Route::Kind::kUsers ||
           route.kind == Route::Kind::kAdminControl ||
           route.kind == Route::Kind::kSetup ||
           route.kind == Route::Kind::kFilter) &&
          IsLoopback(RequestAddress(req))) ||
         ((route.kind == Route::Kind::kPasswort ||
           route.kind == Route::Kind::kMeChats ||
           route.kind == Route::Kind::kMeLink ||
           route.kind == Route::Kind::kMeDelete) &&
          who.source == Identity::Source::kCookie))) {
      if (auto refusal = CsrfCheck(req)) {
        Log(req, who, "abgelehnt:csrf_rejected");
        return std::move(*refusal);
      }
    }
    if (auto answer = AuthEndpoint(req, route, who))
      return std::move(*answer);
    if (who.source == Identity::Source::kPool ||
        who.source == Identity::Source::kInternal)
      return next(req);  // the partner's relayed user, the router's own call
    HttpRequest copy = req;
    DropIdentityHeaders(&copy);
    DropProxyHeaders(&copy);
    return next(copy);
  }
  if (auto refusal = CsrfRefusal(req, who)) {
    Log(req, who, "abgelehnt:csrf_rejected");
    return std::move(*refusal);
  }
  if (auto answer = AuthEndpoint(req, route, who))
    return std::move(*answer);
  // A job submit is parsed once here for the inner-request check (the job
  // API parses its own copy; nothing is re-serialised).
  json::Value submit;
  const json::Value* submit_body = nullptr;
  if (who.authenticated() && req.method == "POST" &&
      ((req.path == "/v1/jobs" && !who.admin() && !who.trusted()) ||
       req.path == "/prompt")) {
    // Parsed once, for signed-in callers only (an unknown caller gets
    // its 401 without a parse): the plan, the filter and the prompt id
    // reuse it.
    try {
      submit = json::parse(req.body);
      submit_body = &submit;
    } catch (const std::exception&) {
      // The job API / the adapter answers the parse error.
    }
  }
  // A client-chosen prompt id is taken only now, after every check, and
  // given back on any way out of here (the adapter refused, used another
  // id, threw) unless the answer confirmed it (After).
  struct Reservation {
    Gate* gate;
    std::string key;
    std::string name;
    unsigned long long generation{0};
    ~Reservation() {
      if (!key.empty())
        gate->ReleaseOwner(key, name, generation);
    }
  } reservation{this, {}, who.name};
  std::optional<HttpResponse> refusal = Refuse(req, route, who, submit_body);
  if (!refusal.has_value() && submit_body != nullptr && req.path == "/prompt")
    refusal = ReservePrompt(who, *submit_body, &reservation.key,
                            &reservation.generation);
  if (refusal.has_value()) {
    std::string model;
    if (hooks_.model_of && route.kind == Route::Kind::kWork)
      model = hooks_.model_of(req);
    std::string code = "abgelehnt:" + std::to_string(refusal->status);
    if (refusal->status != 302) {
      try {
        const json::Value body = json::parse(refusal->body);
        if (const json::Value* error = body.find("error"))
          code = "abgelehnt:" + error->member_str("code", code);
      } catch (const std::exception&) {
      }
      Log(req, who, code, model);
    }
    return std::move(*refusal);
  }
  HttpRequest copy = req;
  Rewrite(&copy, who);
  HttpResponse response = next(copy);
  After(req, route, who, &response);
  if (req.method != "GET" && req.method != "HEAD" &&
      (route.kind == Route::Kind::kWork || route.kind == Route::Kind::kJobs ||
       route.kind == Route::Kind::kAdminControl)) {
    std::string model;
    if (hooks_.model_of)
      model = hooks_.model_of(req);
    Log(req, who,
        response.status < 400 ? "ok" : "fehler:" + std::to_string(response.status),
        model);
  }
  return response;
}

// ---------------------------------------------------------------------------
// Access log

void Gate::RotateLogLocked() {
  const std::string today = DayOf(Now());
  if (log_day_ == today)
    return;
  std::error_code ec;
  const std::filesystem::path file = log_file();
  if (!log_day_.empty() && std::filesystem::is_regular_file(file, ec)) {
    std::filesystem::path dated = file;
    dated.replace_filename("zugriff-" + log_day_ + ".log");
    std::filesystem::rename(file, dated, ec);
  }
  log_day_ = today;
  // Files older than kLogKeepDays: the name carries the day.
  const std::string cutoff = DayOf(Now() - kLogKeepDays * 86400LL);
  for (const auto& entry : std::filesystem::directory_iterator(
           file.parent_path(), ec)) {
    const std::string name = entry.path().filename().string();
    if (name.starts_with("zugriff-") && name.ends_with(".log") &&
        name.size() == std::string("zugriff-YYYY-MM-DD.log").size() &&
        name.substr(8, 10) < cutoff)
      std::filesystem::remove(entry.path(), ec);
  }
}

void Gate::Log(const HttpRequest& req, const Identity& who,
               std::string_view result, std::string_view model) {
  const std::lock_guard<std::mutex> lock(log_mutex_);
  RotateLogLocked();
  std::error_code ec;
  std::filesystem::create_directories(log_file().parent_path(), ec);
  std::ofstream out(log_file(), std::ios::binary | std::ios::app);
  if (!out)
    return;
  const auto clean = [](std::string_view text) {
    std::string s(text.substr(0, 200));
    for (char& c : s)
      if (c == '\t' || c == '\n' || c == '\r')
        c = ' ';
    return s;
  };
  out << IsoOf(Now()) << '\t' << clean(who.name.empty() ? "-" : who.name)
      << '\t' << clean(RequestAddress(req)) << '\t' << clean(req.method) << ' '
      << clean(req.path) << '\t' << clean(model.empty() ? "-" : model) << '\t'
      << clean(result) << (who.bearer_ignored ? " bearer_ignored=1" : "")
      << (who.source == Identity::Source::kProxy || who.proxy_session
              ? " art=proxy"
              : "")
      << '\n';
}

std::vector<std::string> Gate::LogTail(std::size_t lines) {
  const std::lock_guard<std::mutex> lock(log_mutex_);
  std::ifstream in(log_file(), std::ios::binary);
  std::deque<std::string> tail;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    tail.push_back(line);
    if (tail.size() > lines)
      tail.pop_front();
  }
  return std::vector<std::string>(tail.begin(), tail.end());
}

}  // namespace gufo::router::auth
