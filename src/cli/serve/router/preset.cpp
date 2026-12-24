#include "src/cli/serve/router/preset.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <set>
#include <utility>

#include "src/cli/serve/router/auth.hpp"
#include "src/cli/serve/router/strings.hpp"
#include "src/cli/serve/serve_options.hpp"

// 1 when the build carries the fork-only `gufo serve` modalities (omni,
// music, foley, upscale) of gufo-studio-windows 1.x; 0 on the plain upstream
// v0.31.0 serve (WAVE-A). CMake sets it; default 0.
#ifndef GUFO_ROUTER_FORK_SERVE
#define GUFO_ROUTER_FORK_SERVE 0
#endif

namespace gufo::router {
namespace {

constexpr std::string_view kModalities[] = {"llm", "video", "image", "tts",
                                            "asr", "embedding", "omni",
                                            "external", "remote"};

// Further `modality` values a [remote/...] section without a local twin may
// name: the fork's own serve commands whose models only the partner runs
// (3D objects, speech isolation, stem separation, object generation worker).
constexpr std::string_view kRemoteOnlyModalities[] = {
    "objekt", "isolate", "separate", "object-generation"};

bool IsRemoteOnlyModality(std::string_view modality) {
  for (const auto candidate : kRemoteOnlyModalities) {
    if (candidate == modality) {
      return true;
    }
  }
  return false;
}

bool IsKnownModality(std::string_view modality) {
  for (const auto candidate : kModalities) {
    if (candidate == modality) {
      return true;
    }
  }
  return false;
}

// Keys whose values name files or directories, so a relative value can be
// resolved against the models directory. Derived from the per-modality
// registrations: `model` everywhere, `<x>-model` sidecars, the llm vision
// sidecar and disk cache, and the video job roots.
bool IsPathKey(std::string_view key) {
  if (key == "model" || key == "root" || key == "manifest" || key == "mmproj" ||
      key == "cache-disk") {
    return true;
  }
  return key.size() > 6 && key.ends_with("-model");
}

std::string_view TrimSpaces(std::string_view text) {
  const auto begin = text.find_first_not_of(' ');
  if (begin == std::string_view::npos) {
    return {};
  }
  const auto end = text.find_last_not_of(' ');
  return text.substr(begin, end - begin + 1);
}

std::string TrimLeadingSpaces(std::string_view text) {
  const auto begin = text.find_first_not_of(' ');
  if (begin == std::string_view::npos) {
    return {};
  }
  return std::string(text.substr(begin));
}

struct Section {
  std::string modality;
  std::string id;
  std::vector<std::pair<std::string, std::string>> entries;
  bool has_served_name = false;
};

bool SectionError(const Section& section, const std::string& message,
                  std::string* error) {
  *error = "[" + section.modality + "/" + section.id + "] " + message;
  return false;
}

// The NAME of a `NAME=DIR` value (gufo serve vision: `--depth-model
// large=D:\...`, `--find-model llmdet=...`): letters, digits, '.', '_'
// and '-' before the first '='. Empty for a plain path ("a=b/c" has a
// slash before nothing, "D:\x=y" a colon and a backslash).
std::string_view NamedValuePrefix(std::string_view value) {
  const auto eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 >= value.size()) {
    return {};
  }
  for (const char c : value.substr(0, eq)) {
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '_' &&
        c != '-') {
      return {};
    }
  }
  return value.substr(0, eq);
}

std::string ResolvePathValue(std::string_view value,
                             const std::filesystem::path& models_dir,
                             std::string_view key) {
  if (models_dir.empty() || value.empty() || !IsPathKey(key)) {
    return std::string(value);
  }
  // `NAME=DIR`: only DIR is a path. Before 2.1.6 the whole value was joined
  // to the models directory, so `depth-model = large=D:\x` became
  // `<models-dir>\large=D:\x` and the vision worker found no model.
  if (key != "model") {
    if (const std::string_view name = NamedValuePrefix(value); !name.empty()) {
      return std::string(name) + "=" +
             ResolvePathValue(value.substr(name.size() + 1), models_dir, key);
    }
  }
  const std::filesystem::path candidate(value);
  if (candidate.is_absolute()) {
    return std::string(value);
  }
  return (models_dir / candidate).string();
}

bool ParseNumber(std::string_view text, double* value) {
  const std::string copy(TrimSpaces(text));
  if (copy.empty()) {
    return false;
  }
  char* end = nullptr;
  *value = std::strtod(copy.c_str(), &end);
  return end == copy.c_str() + copy.size() && *value >= 0.0;
}

/// Router-only `router-*` keys; they configure residency, not the worker.
bool ParseHint(const std::string& key, std::string_view value,
               PresetHints* hints, std::string* error) {
  double number = 0.0;
  if (key == "router-gpu-gb" || key == "router-host-gb" ||
      key == "router-idle-seconds" || key == "router-load-fair-seconds") {
    if (!ParseNumber(value, &number)) {
      *error = "'" + key + "' needs a non-negative number";
      return false;
    }
    if (key == "router-gpu-gb") {
      hints->gpu_gb = number;
    } else if (key == "router-host-gb") {
      hints->host_gb = number;
    } else if (key == "router-idle-seconds") {
      hints->idle_seconds = static_cast<long long>(number);
    } else {
      hints->load_fair_seconds = static_cast<long long>(number);
    }
    return true;
  }
  if (key == "router-exclusive") {
    if (value != "true" && value != "false") {
      *error = "'router-exclusive' takes true|false";
      return false;
    }
    hints->exclusive = value == "true" ? 1 : 0;
    return true;
  }
  *error = "unknown router key '" + key + "'";
  return false;
}

/// Whole decimal number in [min, max].
bool ParseWhole(std::string_view text, long long min, long long max,
                long long* value) {
  text = TrimSpaces(text);
  const auto [ptr, ec] =
      std::from_chars(text.data(), text.data() + text.size(), *value);
  return !text.empty() && ec == std::errc{} &&
         ptr == text.data() + text.size() && *value >= min && *value <= max;
}

/// `[remote/<id>]`: only the remote keys; no worker argv, no router hints.
/// `modality` and `placement` are checked by LoadPreset once it knows
/// whether a local twin section exists; `placement_given` reports the key.
bool ParseRemoteSection(const Section& section, PresetModel* model,
                        bool* placement_given, std::string* error) {
  RemoteSpec spec;
  bool has_url = false;
  model->placement = Placement::kRemote;
  for (const auto& [key, value] : section.entries) {
    long long number = 0;
    std::string url_error;
    if (key == "placement") {
      const std::string_view text = TrimSpaces(value);
      if (text != "local" && text != "remote" && text != "pool") {
        return SectionError(section,
                            "placement takes local|remote|pool, not '" +
                                value + "'",
                            error);
      }
      model->placement = text == "remote" ? Placement::kRemote
                         : text == "pool" ? Placement::kPool
                                          : Placement::kLocal;
      *placement_given = true;
    } else if (key == "url") {
      if (!ParseRemoteUrl(value, /*allow_path=*/false, &spec.url,
                          &url_error)) {
        return SectionError(section, "url: " + url_error, error);
      }
      has_url = true;
    } else if (key == "modality") {
      if (value == "external" || value == "remote" ||
          (!IsKnownModality(value) && !IsRemoteOnlyModality(value))) {
        return SectionError(section,
                            "modality takes llm|image|video|tts|asr|"
                            "embedding|omni|objekt|isolate|separate|"
                            "object-generation, "
                            "not '" +
                                value + "'",
                            error);
      }
      model->modality = value;
    } else if (key == "api-key-env") {
      spec.api_key_env = std::string(TrimSpaces(value));
    } else if (key == "gpu-slot") {
      spec.gpu_slot = std::string(TrimSpaces(value));
    } else if (key == "busy-check-url") {
      RemoteEndpoint check;
      if (!ParseRemoteUrl(value, /*allow_path=*/true, &check, &url_error)) {
        return SectionError(section, "busy-check-url: " + url_error, error);
      }
      spec.busy_check = std::move(check);
    } else if (key == "connect-timeout-seconds") {
      if (!ParseWhole(value, 1, 300, &number)) {
        return SectionError(section,
                            "'connect-timeout-seconds' takes 1..300", error);
      }
      spec.connect_timeout_seconds = static_cast<int>(number);
    } else if (key == "head-timeout-seconds") {
      if (!ParseWhole(value, 0, 86400, &number)) {
        return SectionError(section, "'head-timeout-seconds' takes 0..86400",
                            error);
      }
      spec.head_timeout_seconds = static_cast<int>(number);
    } else if (key == "queue-timeout-seconds") {
      if (!ParseWhole(value, 0, 86400, &number)) {
        return SectionError(section,
                            "'queue-timeout-seconds' takes 0..86400", error);
      }
      spec.queue_timeout_seconds = static_cast<int>(number);
    } else if (key == "pool-wait-seconds") {
      if (!ParseWhole(value, 0, 86400, &number)) {
        return SectionError(section, "'pool-wait-seconds' takes 0..86400",
                            error);
      }
      spec.pool_wait_seconds = static_cast<int>(number);
    } else if (key == "pool-accept-remote") {
      const std::string_view text = TrimSpaces(value);
      if (text != "true" && text != "false") {
        return SectionError(section,
                            "'pool-accept-remote' takes true|false, not '" +
                                value + "'",
                            error);
      }
      spec.pool_accept_remote = text == "true";
    } else if (key == "max-request-bytes") {
      if (!ParseWhole(value, 1, 1LL << 40, &number)) {
        return SectionError(section,
                            "'max-request-bytes' needs a positive number",
                            error);
      }
      spec.max_request_bytes = static_cast<std::size_t>(number);
    } else if (key == "remote-model" || key == "served-model-name") {
      // Stage 1 routes by the same id on both routers.
      return SectionError(section,
                          "'" + key +
                              "' is not supported: the remote router must "
                              "serve this model under the same id",
                          error);
    } else if (key.starts_with("router-")) {
      return SectionError(section,
                          "'" + key +
                              "' does not apply to remote models (the remote "
                              "router manages their memory)",
                          error);
    } else if (IsReservedKey(key)) {
      return SectionError(
          section,
          "reserved key '" + key + "' (use api-key-env for the remote key)",
          error);
    } else {
      return SectionError(section, "unknown remote key '" + key + "'", error);
    }
  }
  if (!has_url) {
    return SectionError(section, "remote sections need 'url'", error);
  }
  if (!spec.api_key_env.empty()) {
    const char* key = std::getenv(spec.api_key_env.c_str());
    if (key == nullptr || *key == '\0') {
      return SectionError(section,
                          "environment variable '" + spec.api_key_env +
                              "' (api-key-env) is not set",
                          error);
    }
    spec.api_key = key;
  }
  model->id = section.id;
  model->remote = std::move(spec);
  return true;
}

}  // namespace

bool ParseRemoteUrl(std::string_view text, bool allow_path,
                    RemoteEndpoint* out, std::string* error) {
  text = TrimSpaces(text);
  constexpr std::string_view scheme = "http://";
  if (!text.starts_with(scheme)) {
    *error = "want http://<IPv4>:<port>, got '" + std::string(text) + "'";
    return false;
  }
  std::string_view rest = text.substr(scheme.size());
  std::string_view path;
  if (const auto slash = rest.find('/'); slash != std::string_view::npos) {
    path = rest.substr(slash);
    rest = rest.substr(0, slash);
  }
  if (!allow_path && !path.empty() && path != "/") {
    *error = "the url takes no path, got '" + std::string(text) + "'";
    return false;
  }
  for (const char c : path) {
    if (static_cast<unsigned char>(c) <= 0x20 || c == 0x7F || c == '#') {
      *error = "bad character in the path of '" + std::string(text) + "'";
      return false;
    }
  }
  const auto colon = rest.rfind(':');
  long long port = 0;
  if (colon == std::string_view::npos ||
      !ParseWhole(rest.substr(colon + 1), 1, 65535, &port)) {
    *error = "want http://<IPv4>:<port> with an explicit port, got '" +
             std::string(text) + "'";
    return false;
  }
  // Strict dotted quad: four decimal parts 0..255, nothing else.
  const std::string_view host = rest.substr(0, colon);
  std::uint32_t address = 0;
  int parts = 0;
  bool valid = true;
  for (std::size_t begin = 0; valid && begin <= host.size(); ++parts) {
    const auto end = std::min(host.find('.', begin), host.size());
    const std::string_view digits = host.substr(begin, end - begin);
    long long part = 0;
    valid = !digits.empty() && digits.size() <= 3 &&
            digits.find_first_not_of("0123456789") == std::string_view::npos &&
            ParseWhole(digits, 0, 255, &part);
    address = (address << 8) | static_cast<std::uint32_t>(part);
    begin = end + 1;
  }
  if (!valid || parts != 4) {
    *error = "the host must be a dotted IPv4 address, got '" +
             std::string(host) + "'";
    return false;
  }
  out->host = std::string(host);
  out->address = address;
  out->port = static_cast<int>(port);
  out->path = allow_path ? std::string(path) : std::string();
  if (allow_path && out->path.empty()) {
    out->path = "/";
  }
  return true;
}

namespace {

std::string UpperAscii(std::string_view text) {
  std::string upper(text);
  for (char& c : upper) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return upper;
}

/// One `env = NAME=value` line of a local section. The value is taken as
/// written (spaces, `;` and `=` inside it included); only the spaces
/// around it are dropped.
bool ParseWorkerEnvLine(const Section& section, std::string_view text,
                        PresetModel* model, std::string* error) {
  const auto equals = text.find('=');
  if (equals == std::string_view::npos) {
    return SectionError(section,
                        "env takes NAME=value, got '" + std::string(text) +
                            "' (env-unset = NAME removes a variable)",
                        error);
  }
  const std::string name(TrimSpaces(text.substr(0, equals)));
  if (!IsWorkerEnvName(name)) {
    return SectionError(section,
                        "env: '" + name + "' is not a variable name",
                        error);
  }
  if (IsReservedWorkerEnv(name)) {
    return SectionError(section,
                        "env: '" + name + "' is set by the router itself",
                        error);
  }
  const std::string upper = UpperAscii(name);
  for (const auto& [seen, value] : model->env) {
    if (UpperAscii(seen) == upper) {
      return SectionError(section, "env: '" + name + "' is set twice",
                          error);
    }
  }
  model->env.emplace_back(name,
                          std::string(TrimSpaces(text.substr(equals + 1))));
  return true;
}

/// `env-unset = NAME[,NAME...]`.
bool ParseWorkerEnvUnset(const Section& section, std::string_view text,
                         PresetModel* model, std::string* error) {
  std::size_t begin = 0;
  for (;;) {
    const auto comma = text.find(',', begin);
    const std::string name(TrimSpaces(text.substr(
        begin, comma == std::string_view::npos ? std::string_view::npos
                                               : comma - begin)));
    if (!IsWorkerEnvName(name)) {
      return SectionError(
          section,
          "env-unset takes NAME[,NAME...], got '" + std::string(text) + "'",
          error);
    }
    if (IsReservedWorkerEnv(name)) {
      return SectionError(
          section, "env-unset: '" + name + "' is set by the router itself",
          error);
    }
    const std::string upper = UpperAscii(name);
    for (const std::string& seen : model->env_unset) {
      if (UpperAscii(seen) == upper) {
        return SectionError(section,
                            "env-unset: '" + name + "' is named twice", error);
      }
    }
    model->env_unset.push_back(name);
    if (comma == std::string_view::npos) {
      return true;
    }
    begin = comma + 1;
  }
}

/// A variable both set and removed says nothing about what is meant.
bool CheckWorkerEnv(const Section& section, const PresetModel& model,
                    std::string* error) {
  for (const auto& [name, value] : model.env) {
    const std::string upper = UpperAscii(name);
    for (const std::string& removed : model.env_unset) {
      if (UpperAscii(removed) == upper) {
        return SectionError(
            section, "'" + name + "' is in env and in env-unset", error);
      }
    }
  }
  return true;
}

}  // namespace

bool IsWorkerEnvName(std::string_view name) {
  if (name.empty() || std::isdigit(static_cast<unsigned char>(name[0])) != 0) {
    return false;
  }
  return std::all_of(name.begin(), name.end(), [](unsigned char c) {
    return std::isalnum(c) != 0 || c == '_' || c == '.' || c == '-' ||
           c == '(' || c == ')';
  });
}

bool IsReservedWorkerEnv(std::string_view name) {
  const std::string upper = UpperAscii(name);
  return upper == "HOST" || upper == "PORT" || upper == "GUFO_HOST" ||
         upper == "GUFO_PORT" || upper == "GUFO_ROUTER_WORKER_EXE";
}

bool IsSecretEnvName(std::string_view name) {
  const std::string upper = UpperAscii(name);
  for (const char* part :
       {"KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL"}) {
    if (upper.find(part) != std::string::npos) {
      return true;
    }
  }
  return false;
}

std::string WorkerEnvText(std::string_view name, std::string_view value) {
  return std::string(name) + "=" +
         (IsSecretEnvName(name) ? std::string("<hidden>")
                                : std::string(value));
}

std::string ExpandWorkerEnv(std::string_view value,
                            const std::filesystem::path& program) {
  const std::string dir = program.parent_path().string();
  std::string out;
  std::size_t begin = 0;
  for (;;) {
    const auto at = value.find(kExeDirPlaceholder, begin);
    if (at == std::string_view::npos) {
      out.append(value.substr(begin));
      return out;
    }
    out.append(value.substr(begin, at - begin));
    out.append(dir);
    begin = at + kExeDirPlaceholder.size();
  }
}

bool IsReservedKey(std::string_view key) {
  return key == "host" || key == "port" || key == "api-key";
}

/// `[router]` keys (users and access control, 2.0.3). Values are checked
/// here so a typo stops the router at start like any other preset error.
bool ParseRouterSection(const Section& section, RouterSection* out,
                        std::string* error) {
  const auto fail = [&](const std::string& message) {
    *error = "[router] " + message;
    return false;
  };
  for (const auto& [key, value] : section.entries) {
    if (key == "auth") {
      if (value != "off" && value != "lan" && value != "all")
        return fail("auth takes off|lan|all, got '" + value + "'");
      out->auth = value;
    } else if (key == "auth-loopback") {
      if (value != "admin" && value != "login")
        return fail("auth-loopback takes admin|login, got '" + value + "'");
      out->auth_loopback = value;
    } else if (key == "users-file") {
      if (value.empty())
        return fail("users-file needs a path");
      out->users_file = value;
    } else if (key == "pool-secret-env") {
      if (value.empty())
        return fail("pool-secret-env needs an environment variable name");
      out->pool_secret_env = value;
    } else if (key == "csrf-allow-origins") {
      if (value.empty())
        return fail("csrf-allow-origins needs a comma list of origins "
                    "(http://host:port)");
      out->csrf_allow_origins = value;
    } else if (key == "proxy-login") {
      if (value != "on" && value != "off")
        return fail("proxy-login takes on|off, got '" + value + "'");
      out->proxy_login = value;
    } else if (key == "proxy-login-admins") {
      if (value != "on" && value != "off")
        return fail("proxy-login-admins takes on|off, got '" + value + "'");
      out->proxy_login_admins = value;
    } else if (key == "proxy-login-key-env") {
      if (value.empty())
        return fail("proxy-login-key-env needs an environment variable name");
      out->proxy_login_key_env = value;
    } else if (key == "proxy-login-key-file") {
      if (value.empty())
        return fail("proxy-login-key-file needs a path");
      out->proxy_login_key_file = value;
    } else if (key == "proxy-login-peers") {
      bool ok = !value.empty();
      for (const std::string& peer : Split(value, ','))
        ok = ok && !auth::NormalizePeer(peer).empty();
      if (!ok)
        return fail("proxy-login-peers takes a comma list of IP addresses "
                    "(127.0.0.1,::1), got '" + value + "'");
      out->proxy_login_peers = value;
    } else if (key == "proxy-login-user-header" ||
               key == "proxy-login-email-header" ||
               key == "proxy-login-key-header") {
      if (!auth::IsProxyHeaderName(value))
        return fail(key + " needs a header name (letters, digits, - and _; "
                    "none of the router's own headers), got '" + value + "'");
      (key == "proxy-login-user-header"
           ? out->proxy_login_user_header
           : key == "proxy-login-email-header" ? out->proxy_login_email_header
                                               : out->proxy_login_key_header) =
          value;
    } else if (key == "proxy-login-provider-name") {
      // Shown by the pages as text: short, printable, no markup.
      const bool plain =
          std::all_of(value.begin(), value.end(), [](unsigned char c) {
            return c >= 0x20 && c != 0x7f && c != '<' && c != '>' &&
                   c != '"' && c != '&';
          });
      if (value.empty() || value.size() > 40 || !plain)
        return fail("proxy-login-provider-name takes a short display name "
                    "(1-40 characters, no < > \" &)");
      out->proxy_login_provider_name = value;
    } else if (key == "proxy-login-auto-create" ||
               key == "proxy-login-auto-pool") {
      if (value != "on" && value != "off")
        return fail(key + " takes on|off, got '" + value + "'");
      (key == "proxy-login-auto-create" ? out->proxy_login_auto_create
                                        : out->proxy_login_auto_pool) = value;
    } else if (key == "proxy-login-auto-role") {
      // The proxy's word alone never makes an admin, and a service
      // account has no browser login.
      if (value == "admin")
        return fail("proxy-login-auto-role must not be admin: an automatic "
                    "account is never an admin (takes nutzer)");
      if (value != "nutzer")
        return fail("proxy-login-auto-role takes nutzer, got '" + value + "'");
      out->proxy_login_auto_role = value;
    } else if (key == "proxy-login-auto-areas") {
      const std::vector<std::string> areas = Split(value, ',');
      if (areas.empty())
        return fail("proxy-login-auto-areas needs a comma list of areas "
                    "(text, bild, video, stimme, musik, 3d, ablage, pool, "
                    "status)");
      for (const std::string& area : areas)
        if (!auth::IsArea(area))
          return fail("proxy-login-auto-areas: unknown area '" + area +
                      "' (text, bild, video, stimme, musik, 3d, ablage, "
                      "pool, status)");
      out->proxy_login_auto_areas = value;
    } else if (key == "proxy-login-auto-models") {
      if (Split(value, ',').empty())
        return fail("proxy-login-auto-models needs a comma list of model "
                    "ids");
      out->proxy_login_auto_models = value;
    } else if (key == "proxy-login-auto-daily-limit" ||
               key == "proxy-login-auto-per-hour" ||
               key == "proxy-login-auto-per-day") {
      const bool digits =
          !value.empty() && value.size() <= 6 &&
          std::all_of(value.begin(), value.end(),
                      [](unsigned char c) { return std::isdigit(c) != 0; });
      if (!digits)
        return fail(key + " takes a whole number (0-999999, 0 = no limit), "
                          "got '" + value + "'");
      (key == "proxy-login-auto-daily-limit"
           ? out->proxy_login_auto_daily_limit
           : key == "proxy-login-auto-per-hour"
                 ? out->proxy_login_auto_per_hour
                 : out->proxy_login_auto_per_day) = std::stoll(value);
    } else if (key == "proxy-login-logout-url") {
      const bool printable =
          std::all_of(value.begin(), value.end(), [](unsigned char c) {
            return c > 0x20 && c != 0x7f && c != '"' && c != '<' && c != '>';
          });
      if (!printable ||
          !(value.starts_with("https://") || value.starts_with("http://")) ||
          value.size() > 2000)
        return fail("proxy-login-logout-url takes an http(s) URL, got '" +
                    value + "'");
      out->proxy_login_logout_url = value;
    } else if (key == "mcp") {
      if (value != "on" && value != "off")
        return fail("mcp takes on|off, got '" + value + "'");
      out->mcp = value;
    } else if (key == "mcp-inline-mb") {
      if (value.empty() || value.size() > 4 ||
          !std::all_of(value.begin(), value.end(),
                       [](unsigned char c) { return std::isdigit(c) != 0; }))
        return fail("mcp-inline-mb takes whole megabytes (0-9999), got '" +
                    value + "'");
      out->mcp_inline_mb = value;
    } else if (key == "translate-model") {
      if (value.empty())
        return fail("translate-model needs a model id");
      out->translate_model = value;
    } else if (key == "pool-partner-cooldown-seconds") {
      const bool digits =
          !value.empty() && value.size() <= 5 &&
          std::all_of(value.begin(), value.end(),
                      [](unsigned char c) { return std::isdigit(c) != 0; });
      if (!digits || std::stoi(value) > 86400)
        return fail("pool-partner-cooldown-seconds takes 0..86400, got '" +
                    value + "'");
      out->pool_partner_cooldown_seconds = std::stoi(value);
    } else {
      return fail("unknown key '" + key +
                  "' (auth, auth-loopback, users-file, pool-secret-env, "
                  "csrf-allow-origins, proxy-login, proxy-login-key-env, "
                  "proxy-login-key-file, proxy-login-peers, "
                  "proxy-login-user-header, proxy-login-email-header, "
                  "proxy-login-key-header, proxy-login-logout-url, "
                  "proxy-login-admins, proxy-login-provider-name, "
                  "proxy-login-auto-create, "
                  "proxy-login-auto-role, proxy-login-auto-areas, "
                  "proxy-login-auto-models, proxy-login-auto-daily-limit, "
                  "proxy-login-auto-pool, proxy-login-auto-per-hour, "
                  "proxy-login-auto-per-day, mcp, "
                  "mcp-inline-mb, translate-model, "
                  "pool-partner-cooldown-seconds)");
    }
  }
  if (!out->proxy_login_key_env.empty() && !out->proxy_login_key_file.empty())
    return fail("proxy-login-key-env and proxy-login-key-file exclude each "
                "other");
  out->present = true;
  return true;
}

bool LoadPreset(const std::filesystem::path& file,
                const std::filesystem::path& models_dir,
                std::vector<PresetModel>* models, std::string* error,
                RouterSection* router) {
  std::ifstream input(file, std::ios::binary);
  if (!input) {
    *error = "cannot open preset file '" + file.string() + "'";
    return false;
  }
  models->clear();
  RouterSection router_section;
  if (router == nullptr)
    router = &router_section;
  bool router_seen = false;
  // `[remote/<id>]` sections, merged into a local twin of the same id (a
  // switchable model) or kept as remote-only models at the end.
  struct RemoteSection {
    Section section;
    PresetModel model;
    bool placement_given{false};
  };
  std::vector<RemoteSection> remote_sections;

  const auto flush = [&](const Section& section) -> bool {
    if (section.entries.empty()) {
      return SectionError(section, "empty section body", error);
    }
    if (section.modality == "router") {
      return ParseRouterSection(section, router, error);
    }
    if (section.modality == "remote") {
      RemoteSection remote{section, {}, false};
      if (!ParseRemoteSection(section, &remote.model, &remote.placement_given,
                              error)) {
        return false;
      }
      remote_sections.push_back(std::move(remote));
      // Placeholder keeps the section order; filled in after the file.
      models->push_back({});
      models->back().id = section.id;
      return true;
    }
#if !GUFO_ROUTER_FORK_SERVE
    // WAVE-A stub: `gufo serve omni` (Qwen3-Omni captioner) exists only in
    // the release/1.x fork. On the v0.31.0 base a local omni section cannot
    // start; a [remote/<id>] section with `modality = omni` still works.
    if (section.modality == "omni") {
      return SectionError(section,
                          "local omni workers need the fork's `gufo serve "
                          "omni` (not in this build); use [remote/<id>] "
                          "with modality = omni or an [external/<id>] "
                          "section",
                          error);
    }
#endif
    const bool external = section.modality == "external";
    std::vector<std::string> argv;
    std::string command;
    PresetHints hints;
    std::vector<std::string> aliases;
    // 2.2.34: `env` / `env-unset` are the router's own keys in every
    // local section; they never reach the worker's command line.
    PresetModel worker_env;
    for (const auto& [key, value] : section.entries) {
      if (key == "env") {
        if (!ParseWorkerEnvLine(section, value, &worker_env, error)) {
          return false;
        }
        continue;
      }
      if (key == "env-unset") {
        if (!ParseWorkerEnvUnset(section, value, &worker_env, error)) {
          return false;
        }
        continue;
      }
      if (key.starts_with("router-")) {
        std::string hint_error;
        if (!ParseHint(key, value, &hints, &hint_error)) {
          return SectionError(section, hint_error, error);
        }
        continue;
      }
      if (IsReservedKey(key)) {
        return SectionError(
            section, "reserved key '" + key + "' is managed by the router",
            error);
      }
      if (external && key == "command") {
        command = ResolvePathValue(value, models_dir, "model");
        continue;
      }
      if (external && key == "args") {
        // Leading positional arguments, e.g. "serve llm" to run another gufo
        // build. Space-separated; no quoting.
        std::vector<std::string> leading;
        std::size_t begin = 0;
        while ((begin = value.find_first_not_of(' ', begin)) !=
               std::string::npos) {
          const auto end = value.find(' ', begin);
          leading.emplace_back(value.substr(begin, end - begin));
          begin = end;
        }
        argv.insert(argv.begin(), leading.begin(), leading.end());
        continue;
      }
      if (!external && key == "served-model-name" && value != section.id &&
          std::find(aliases.begin(), aliases.end(), value) == aliases.end()) {
        aliases.push_back(value);
      }
      if (value == "true") {
        argv.push_back("--" + key);
      } else if (value == "false") {
        continue;
      } else {
        argv.push_back("--" + key);
        argv.push_back(ResolvePathValue(value, models_dir, key));
      }
    }
    if (!CheckWorkerEnv(section, worker_env, error)) {
      return false;
    }
    if (external) {
      // Another server's options are its own business; only the program
      // must exist.
      if (command.empty()) {
        return SectionError(section, "external sections need 'command'",
                            error);
      }
      // Non-throwing: an app execution alias or a denied path is an error
      // message, not a crash.
      std::error_code exists_error;
      if (!std::filesystem::exists(command, exists_error)) {
        return SectionError(section, "command '" + command + "' not found",
                            error);
      }
      models->push_back(
          {section.modality, section.id, std::move(argv), std::move(command)});
      models->back().hints = hints;
      models->back().env = std::move(worker_env.env);
      models->back().env_unset = std::move(worker_env.env_unset);
      return true;
    }
    // Video workers have no `--served-model-name`; the routing id still
    // reaches every other modality as the public model name default.
    if (!section.has_served_name && section.modality != "video") {
      argv.push_back("--served-model-name");
      argv.push_back(section.id);
    }
    const std::string validation =
        cli::ValidateServeArgv(section.modality, argv);
    if (!validation.empty()) {
      return SectionError(section, validation, error);
    }
    models->push_back({section.modality, section.id, std::move(argv), {}});
    models->back().aliases = std::move(aliases);
    models->back().hints = hints;
    models->back().env = std::move(worker_env.env);
    models->back().env_unset = std::move(worker_env.env_unset);
    return true;
  };

  std::set<std::string> ids;
  std::set<std::string> remote_ids;
  Section section;
  bool in_section = false;
  std::string raw;
  bool first_line = true;
  while (std::getline(input, raw)) {
    if (!raw.empty() && raw.back() == '\r') {
      raw.pop_back();
    }
    if (first_line) {
      first_line = false;
      if (raw.rfind("\xEF\xBB\xBF", 0) == 0) {
        raw.erase(0, 3);
      }
    }
    const std::string_view line = TrimSpaces(raw);
    if (line.empty() || line.front() == '#') {
      continue;
    }
    if (line.front() == '[') {
      if (in_section && !flush(section)) {
        return false;
      }
      section = Section();
      const auto close = line.find(']');
      const std::string_view header = close == std::string_view::npos
                                          ? line.substr(1)
                                          : line.substr(1, close - 1);
      const auto slash = header.find('/');
      if (close != std::string_view::npos && slash == std::string_view::npos &&
          TrimSpaces(header) == "router" &&
          TrimSpaces(line.substr(close + 1)).empty()) {
        // `[router]`: users and access control, once per file.
        if (router_seen) {
          *error = "[router] appears twice";
          return false;
        }
        router_seen = true;
        section.modality = "router";
        section.id = "router";
        in_section = true;
        continue;
      }
      if (close == std::string_view::npos || slash == std::string_view::npos ||
          !TrimSpaces(line.substr(close + 1)).empty()) {
        *error = "invalid section header '" + std::string(line) +
                 "': expected [modality/id] or [router]";
        return false;
      }
      section.modality = std::string(TrimSpaces(header.substr(0, slash)));
      section.id = std::string(TrimSpaces(header.substr(slash + 1)));
      in_section = true;
      if (section.modality == "router") {
        // Only the plain `[router]` carries the access keys.
        *error = "invalid section header '" + std::string(line) +
                 "': the router section is [router] without an id";
        return false;
      }
      if (!IsKnownModality(section.modality)) {
        return SectionError(
            section, "unknown modality '" + section.modality + "'", error);
      }
      if (section.id.empty()) {
        return SectionError(section, "empty model id", error);
      }
      // A local section and one `[remote/<id>]` may share an id (a model
      // switchable between this machine and the remote router).
      if (!(section.modality == "remote" ? remote_ids : ids)
               .insert(section.id)
               .second) {
        return SectionError(section, "duplicate model id '" + section.id + "'",
                            error);
      }
      continue;
    }
    if (!in_section) {
      *error =
          "key/value line outside any section: '" + std::string(line) + "'";
      return false;
    }
    const auto equals = line.find('=');
    if (equals == std::string_view::npos) {
      return SectionError(
          section, "expected 'key = value', got '" + std::string(line) + "'",
          error);
    }
    const std::string key(TrimSpaces(line.substr(0, equals)));
    if (key.empty()) {
      return SectionError(
          section, "empty key in line '" + std::string(line) + "'", error);
    }
    if (key == "served-model-name") {
      section.has_served_name = true;
    }
    section.entries.emplace_back(key,
                                 TrimLeadingSpaces(line.substr(equals + 1)));
  }
  if (in_section && !flush(section)) {
    return false;
  }
  for (RemoteSection& remote : remote_sections) {
    const std::string& id = remote.section.id;
    const auto placeholder = std::find_if(
        models->begin(), models->end(), [&id](const PresetModel& model) {
          return model.id == id && model.modality.empty();
        });
    const auto twin = std::find_if(
        models->begin(), models->end(), [&id](const PresetModel& model) {
          return model.id == id && !model.modality.empty();
        });
    if (twin == models->end()) {
      if (remote.placement_given) {
        return SectionError(remote.section,
                            "'placement' needs a local section with the "
                            "same id (e.g. [llm/" +
                                id + "])",
                            error);
      }
      if (remote.model.modality.empty()) {
        return SectionError(remote.section, "remote sections need 'modality'",
                            error);
      }
      *placeholder = std::move(remote.model);
      continue;
    }
    if (!remote.model.modality.empty() &&
        remote.model.modality != twin->modality) {
      return SectionError(remote.section,
                          "modality '" + remote.model.modality +
                              "' differs from the local section's '" +
                              twin->modality + "'",
                          error);
    }
    twin->remote = std::move(remote.model.remote);
    twin->switchable = true;
    twin->placement = remote.placement_given ? remote.model.placement
                                             : Placement::kLocal;
    models->erase(placeholder);
  }
  return true;
}

std::string CapabilityOf(const PresetModel& preset) {
  for (std::size_t i = 0; i + 1 < preset.argv.size(); ++i) {
    if (preset.argv[i] == "serve" && preset.argv[i + 1] == "objekt")
      return "image_to_3d";
    if (preset.argv[i] == "serve" && preset.argv[i + 1] == "voice")
      return "voice_convert";
    if (preset.argv[i] == "serve" && preset.argv[i + 1] == "separate")
      return "music_separation";
  }
  return "";
}

std::string ReportedModality(const PresetModel& preset) {
  if (preset.modality != "external")
    return preset.modality;
  // The `args` key puts its words first: "serve llm" names the modality.
  if (preset.argv.size() >= 2 && preset.argv[0] == "serve" &&
      !preset.argv[1].empty() && preset.argv[1][0] != '-')
    return preset.argv[1];
  // A llama.cpp server (2.1: `command = ...\llama-server.exe` without
  // `args`, as the production preset runs its GGUF chat models) is a
  // chat model.
  std::string command = preset.command;
  std::transform(
      command.begin(), command.end(), command.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (command.find("llama-server") != std::string::npos)
    return "llm";
  return "external";
}

bool IsVoiceConvertRead(std::string_view method, std::string_view path) {
  if (method != "GET")
    return false;
  for (std::string_view prefix : {std::string_view("/v1/audio/convert/"),
                                  std::string_view("/v1/audio/separate/")}) {
    if (path.size() > prefix.size() && path.substr(0, prefix.size()) == prefix)
      return true;
  }
  return false;
}

std::string SoleModelWithCapability(
    const std::vector<const PresetModel*>& presets, std::string_view capability,
    std::size_t* count) {
  std::string id;
  std::size_t found = 0;
  for (const PresetModel* preset : presets) {
    if (preset != nullptr && CapabilityOf(*preset) == capability) {
      ++found;
      id = preset->id;
    }
  }
  if (count != nullptr)
    *count = found;
  return found == 1 ? id : std::string();
}

}  // namespace gufo::router
