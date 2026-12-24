#ifndef GUFO_CLI_SERVE_ROUTER_PRESET_HPP_
#define GUFO_CLI_SERVE_ROUTER_PRESET_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::router {

/// Router-only keys (`router-*`), never passed to the worker:
/// router-gpu-gb / router-host-gb: peak memory estimate (GB, < 0 = unset),
/// router-exclusive: nothing else may stay loaded beside this model,
/// router-idle-seconds: idle unload override (< 0 = router default),
/// router-load-fair-seconds: while a cold load waits for this busy model,
/// it takes no new local requests, in phases of this length (LoadFairHold,
/// 2.2.9; < 0 = unset = off).
struct PresetHints {
  double gpu_gb{-1.0};
  double host_gb{-1.0};
  int exclusive{-1};  // -1 unset, 0 false, 1 true
  long long idle_seconds{-1};
  long long load_fair_seconds{-1};
};

/// `http://<IPv4>:<port>[/path]`: a remote gufo router or a busy-check
/// endpoint. No host names, no https, no user info.
struct RemoteEndpoint {
  std::string host;          // dotted IPv4
  std::uint32_t address{0};  // host byte order
  int port{0};
  std::string path;  // "" for a router url, "/queue" for a busy check
};

/// `[remote/<id>]`: the model runs on another gufo router under the same id.
/// The router never starts, measures or unloads it; requests are relayed.
struct RemoteSpec {
  RemoteEndpoint url;
  /// Environment variable holding the remote router's --api-key ("" = none)
  /// and its value, read when the preset loads.
  std::string api_key_env;
  std::string api_key;
  int connect_timeout_seconds{3};
  /// Response head deadline once the request is sent; 0 = none (a long
  /// image or a non-streamed chat answers only when done).
  int head_timeout_seconds{0};
  /// Remote models sharing a name share one GPU: one GPU-starting request
  /// at a time ("" = no slot).
  std::string gpu_slot;
  /// Optional GET that reports the remote GPU busy (ComfyUI /queue).
  std::optional<RemoteEndpoint> busy_check;
  /// Longest wait for the gpu slot (and the busy check) before 503.
  int queue_timeout_seconds{900};
  /// placement = pool: longest wait on the partner before a request this
  /// router can run falls back here (B5 "never stuck").
  int pool_wait_seconds{60};
  /// placement = pool: `pool-accept-remote = false` starts the model
  /// drained here (2.2.17, pool.hpp PresetDrainedModels): the partner's
  /// relayed work of it gets 503 pool_busy and the partner runs it itself.
  bool pool_accept_remote{true};
  /// Request body limit for this model (0 = only --max-request-bytes).
  std::size_t max_request_bytes{0};
};

/// Where a model's requests go: the local worker, the remote router, or
/// (kPool, switchable models only) per request to whichever of the two is
/// free; see pool.hpp.
enum class Placement { kLocal, kRemote, kPool };

[[nodiscard]] inline const char* PlacementName(Placement placement) {
  return placement == Placement::kRemote ? "remote"
         : placement == Placement::kPool ? "pool"
                                         : "local";
}

struct PresetModel {
  std::string modality;  // "llm"|"video"|"image"|"tts"|"asr"|"embedding"|
                         // "external"; a remote section's `modality` key
  std::string id;        // routing key from the section header
  std::vector<std::string> argv;  // worker args, e.g. {"--model", "/x.gguf"}
  /// external only: the program to start instead of `gufo serve`. It gets
  /// argv plus `--host 127.0.0.1 --port N` and must answer GET /health with
  /// 200 once ready, as llama-server does. An `args` key puts leading
  /// positional arguments first (`args = serve llm` for another gufo build).
  std::string command;
  /// `served-model-name` values of a local section other than `id`. Since
  /// upstream #957 every `gufo serve` modality accepts each repeated
  /// `--served-model-name` as an alias, so the router routes these names to
  /// this section too (the request keeps the alias as its `model`).
  std::vector<std::string> aliases{};
  PresetHints hints{};
  /// Set for `[remote/<id>]` sections, and for a local section with a
  /// `[remote/<id>]` twin of the same id.
  std::optional<RemoteSpec> remote;
  /// A local section with a `[remote/<id>]` twin: POST /router/placement
  /// moves it between the local worker and the remote router at runtime.
  bool switchable{false};
  /// Start placement: kRemote for `[remote/<id>]` alone, kLocal for a local
  /// section; a twin's `placement = local|remote|pool` key (default local).
  Placement placement{Placement::kLocal};
  /// 2.2.34, local sections: `env = NAME=value` lines (name, value as
  /// written; `{exe-dir}` is expanded when the worker starts,
  /// ExpandWorkerEnv) and the names of `env-unset`. They change the
  /// environment of this section's worker process only.
  std::vector<std::pair<std::string, std::string>> env{};
  std::vector<std::string> env_unset{};
};

/// A name `env` / `env-unset` accept: letters, digits, `_`, `.`, `-`, `(`
/// and `)` (Windows has `ProgramFiles(x86)`), not empty, no leading digit.
[[nodiscard]] bool IsWorkerEnvName(std::string_view name);

/// Variables the router sets for every worker itself (HOST, PORT,
/// GUFO_HOST, GUFO_PORT: the worker's bind address) or reads as its own
/// test seam (GUFO_ROUTER_WORKER_EXE); `env` / `env-unset` may not name
/// them. Compared without case, as Windows does.
[[nodiscard]] bool IsReservedWorkerEnv(std::string_view name);

/// Whether a variable's value is kept out of logs and status answers: its
/// name contains KEY, SECRET, TOKEN, PASSWORD, PASSWD or CREDENTIAL (any
/// case).
[[nodiscard]] bool IsSecretEnvName(std::string_view name);

/// "NAME=value" for logs and status answers, "NAME=<hidden>" for a name
/// IsSecretEnvName flags.
[[nodiscard]] std::string WorkerEnvText(std::string_view name,
                                        std::string_view value);

/// The placeholder an `env` value may contain: the directory of the
/// worker's program (an external section's `command`, else this router's
/// executable), without a trailing separator.
inline constexpr std::string_view kExeDirPlaceholder = "{exe-dir}";

/// `value` with every kExeDirPlaceholder replaced by the directory of
/// `program`. Nothing else is touched: relative paths stay as written.
[[nodiscard]] std::string ExpandWorkerEnv(std::string_view value,
                                          const std::filesystem::path& program);

/// The worker capability of an external preset derived from its command line
/// ("serve objekt" -> "image_to_3d", "serve voice" -> "voice_convert"); ""
/// when none is known.
std::string CapabilityOf(const PresetModel& preset);

/// The modality `/v1/models` and `/router/capabilities` report (2.0.5): the
/// section's own, or for an `[external/<id>]` section the one its leading
/// `args = serve <modality>` names ("llm", "image", "tts", ...); "external"
/// stays when the command line does not say.
std::string ReportedModality(const PresetModel& preset);

/// GET reads of `gufo serve voice` that carry no JSON body:
/// /v1/audio/convert/voices and the async job reads
/// /v1/audio/convert/<id>[/content] and /v1/audio/separate/<id>[/<part>].
/// The router takes their model from ?model= or, without it, from the only
/// preset whose CapabilityOf is "voice_convert" (SoleModelWithCapability).
[[nodiscard]] bool IsVoiceConvertRead(std::string_view method,
                                      std::string_view path);

/// The id of the one preset with `capability`; "" when there is none or
/// more than one (`count` receives how many there are).
[[nodiscard]] std::string SoleModelWithCapability(
    const std::vector<const PresetModel*>& presets, std::string_view capability,
    std::size_t* count = nullptr);

/// The optional `[router]` section (2.0.3): users and access control,
/// see docs/internal/server.md "Users and access". Values are kept as
/// text; the router resolves them (users-file against the preset's
/// directory, pool-secret-env against the environment).
struct RouterSection {
  bool present{false};
  std::string auth{"off"};             // off|lan|all
  std::string auth_loopback{"admin"};  // admin|login
  std::string users_file;              // "" = <preset dir>/nutzer/nutzer.json
  std::string pool_secret_env;         // "" = no pool secret
  /// Comma list of origins (scheme://host[:port]) whose pages may make
  /// browser writes besides this router's own address (a reverse proxy).
  std::string csrf_allow_origins;
  /// Proxy login (2.2.33): a trusted sign-in proxy names the signed-in
  /// person in request headers; see docs/internal/server.md "Proxy login".
  std::string proxy_login{"off"};        // on|off
  std::string proxy_login_key_env;       // environment variable with the key
  std::string proxy_login_key_file;      // or a file holding it (one line)
  std::string proxy_login_peers;         // "" = 127.0.0.1,::1
  std::string proxy_login_user_header;   // "" = X-Auth-Request-User
  std::string proxy_login_email_header;  // "" = X-Auth-Request-Email
  std::string proxy_login_key_header;    // "" = X-Gufo-Proxy-Key
  std::string proxy_login_logout_url;    // "" = none
  std::string proxy_login_admins{"off"};  // on|off: sign in admin accounts
  std::string proxy_login_provider_name;  // shown by the pages, "" = neutral
  /// Automatic accounts: a sign-in linked to no account gets one made
  /// (no password, the role and rights below); see "Automatic accounts"
  /// in docs/internal/server.md.
  std::string proxy_login_auto_create{"off"};  // on|off
  std::string proxy_login_auto_role{"nutzer"};  // nutzer only, never admin
  std::string proxy_login_auto_areas;   // comma list of areas, "" = text
  std::string proxy_login_auto_models;  // comma list, "" = every model
  long long proxy_login_auto_daily_limit{20};  // media jobs/day, 0 = none
  std::string proxy_login_auto_pool{"off"};    // on|off: use the partner
  long long proxy_login_auto_per_hour{3};  // accounts made, 0 = no limit
  long long proxy_login_auto_per_day{10};
  /// placement = pool (2.2.33): seconds a model stays off the partner after
  /// the partner refused to load it (507 insufficient_memory); 0 = off.
  /// The default is pool.hpp kPoolPartnerCooldownDefault.
  int pool_partner_cooldown_seconds{300};
  /// The MCP endpoint `POST /mcp` (2.1): on|off.
  std::string mcp{"on"};
  /// `ablage_lesen` embeds an image or audio file inline up to this many
  /// MiB (whole number, 0 = links only).
  std::string mcp_inline_mb{"4"};
  /// The translation model of POST /v1/translate and gufo.translate_*
  /// (2.2.30); "" = qwen3.8-27b.
  std::string translate_model;
};

/// Parse + validate a preset file. `models_dir` (may be empty) resolves
/// relative path values; when empty, values are passed through unchanged.
/// Returns false and sets `error` (section-prefixed, e.g.
/// "[llm/a] Unknown option: --bogus") on any problem. `router` (may be
/// null) receives the `[router]` section.
[[nodiscard]] bool LoadPreset(const std::filesystem::path& file,
                              const std::filesystem::path& models_dir,
                              std::vector<PresetModel>* models,
                              std::string* error,
                              RouterSection* router = nullptr);

/// Parses `http://<IPv4>:<port>` (with `allow_path`, an optional path
/// after it). Returns false and sets `error` otherwise.
[[nodiscard]] bool ParseRemoteUrl(std::string_view text, bool allow_path,
                                  RemoteEndpoint* out, std::string* error);

/// True when `key` is a router-managed option rejected in sections.
[[nodiscard]] bool IsReservedKey(std::string_view key);

}  // namespace gufo::router

#endif  // GUFO_CLI_SERVE_ROUTER_PRESET_HPP_
