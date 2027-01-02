// Proxy login (src/cli/serve/router/auth.*, 2.2.33): a trusted sign-in
// proxy names the signed-in person in request headers. Covers when the
// headers count (peer, key, identifier, each header once), linking and
// unlinking an account, the pass-through with its session, blocked
// accounts, rights, the logout redirect, the preset keys and the users
// file with and without links, and the automatic accounts
// (proxy-login-auto-create): made once per sign-in with limited rights and
// no password, the limits, removed accounts that stay removed, the queue
// file for a notifier and the exchange with the pool partner. Pure state,
// no sockets.

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/router/auth.hpp"
#include "src/cli/serve/router/preset.hpp"
#include "src/core/json.hpp"

namespace {

namespace auth = gufo::router::auth;
namespace json = gufo::json;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using Headers = std::vector<std::pair<std::string, std::string>>;

int failures = 0;

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond \
                << "\n";                                                  \
      ++failures;                                                         \
    }                                                                     \
  } while (0)

#define CHECK_EQ(a, b)                                                  \
  do {                                                                  \
    const auto va = (a);                                                \
    const auto vb = (b);                                                \
    if (!(va == vb)) {                                                  \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #a \
                << " == " #b << " (" << va << " vs " << vb << ")\n";    \
      ++failures;                                                       \
    }                                                                   \
  } while (0)

constexpr long long kTestRounds = 1000;  // fast hashes for the tests
const std::string kKey = "test-proxy-key-0123456789abcdef-0123456789";
const std::string kLogoutUrl = "https://sso.example.org/oauth2/sign_out";
const std::string kProxyPeer = "127.0.0.1";
const std::string kLan = "203.0.113.50";
const std::string kAnnaId = "108234567890123456789";
const std::string kAnnaMail = "anna@example.org";

std::filesystem::path TempDir() {
  const auto base = std::filesystem::temp_directory_path() /
                    ("gufo-proxy-login-test-" + auth::RandomHex(4));
  std::filesystem::create_directories(base);
  return base;
}

HttpRequest Req(std::string method, std::string path, std::string client,
                std::string body = {}, Headers headers = {}) {
  HttpRequest req;
  req.method = std::move(method);
  req.path = std::move(path);
  if (const auto q = req.path.find('?'); q != std::string::npos) {
    req.query = req.path.substr(q + 1);
    req.path.resize(q);
  }
  req.client_id = std::move(client);
  req.body = std::move(body);
  req.headers = std::move(headers);
  if (!req.body.empty() && req.header("Content-Type").empty())
    req.headers.emplace_back("Content-Type", "application/json");
  return req;
}

/// The headers the sign-in proxy adds for a signed-in person.
Headers Proxied(const std::string& id, const std::string& email = {},
                const std::string& key = kKey) {
  Headers headers;
  headers.emplace_back("X-Gufo-Proxy-Key", key);
  if (!id.empty())
    headers.emplace_back("X-Auth-Request-User", id);
  if (!email.empty())
    headers.emplace_back("X-Auth-Request-Email", email);
  return headers;
}

Headers With(Headers headers, std::string name, std::string value) {
  headers.emplace_back(std::move(name), std::move(value));
  return headers;
}

json::Value BodyOf(const HttpResponse& r) {
  try {
    return json::parse(r.body);
  } catch (const std::exception&) {
    return json::Value::object();
  }
}

std::string ErrorCode(const HttpResponse& r) {
  const json::Value body = BodyOf(r);
  if (const json::Value* e = body.find("error"); e != nullptr && e->is_object())
    return e->member_str("code");
  return "";
}

bool Flag(const json::Value& object, const char* key) {
  const json::Value* v = object.find(key);
  return v != nullptr && v->is_bool() && v->as_bool();
}

/// The "proxy_login" member of a /router/me answer.
json::Value ProxyOf(const HttpResponse& r) {
  const json::Value body = BodyOf(r);
  if (const json::Value* p = body.find("proxy_login");
      p != nullptr && p->is_object())
    return *p;
  return json::Value::object();
}

std::string Header(const HttpResponse& r, std::string_view name) {
  for (const auto& [k, v] : r.headers)
    if (k == name)
      return v;
  return "";
}

std::string CookieOf(const HttpResponse& r) {
  const std::string set = Header(r, "Set-Cookie");
  return set.substr(0, set.find(';'));
}

std::string ReadFile(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

struct Options {
  bool on{true};
  std::string key{kKey};
  std::string logout_url{kLogoutUrl};
  std::string peers;
  bool admins{false};
  bool auto_create{false};
  std::string auto_role;
  std::string auto_areas;
  std::string auto_models;
  long long auto_daily_limit{20};
  bool auto_pool{false};
  long long auto_per_hour{3};
  long long auto_per_day{10};
  std::string provider_name;
  auth::Mode mode{auth::Mode::kLan};
  std::string pool_secret;
};

struct Fixture {
  std::filesystem::path dir = TempDir();
  std::shared_ptr<auth::UserStore> store =
      std::make_shared<auth::UserStore>(dir / "nutzer" / "nutzer.json",
                                        kTestRounds);
  std::unique_ptr<auth::Gate> gate;
  std::vector<std::string> warnings;
  std::vector<std::string> seen;
  HttpRequest last;
  std::function<HttpResponse(const HttpRequest&)> next;

  explicit Fixture(const Options& options = {}) {
    auth::Settings settings;
    settings.mode = options.mode;
    settings.loopback = auth::LoopbackPolicy::kAdmin;
    settings.users_file = store->path();
    settings.pool_secret = options.pool_secret;
    auth::Settings::ProxyLogin proxy;
    proxy.on = options.on;
    proxy.key = options.key;
    proxy.peers = options.peers;
    proxy.logout_url = options.logout_url;
    proxy.admins = options.admins;
    proxy.auto_create = options.auto_create;
    proxy.auto_role = options.auto_role;
    proxy.auto_areas = options.auto_areas;
    proxy.auto_models = options.auto_models;
    proxy.auto_daily_limit = options.auto_daily_limit;
    proxy.auto_pool = options.auto_pool;
    proxy.auto_per_hour = options.auto_per_hour;
    proxy.auto_per_day = options.auto_per_day;
    proxy.provider_name = options.provider_name;
    settings.ConfigureProxyLogin(proxy, &warnings);
    auth::Gate::Hooks hooks;
    hooks.model_of = [](const HttpRequest& req) {
      try {
        return json::parse(req.body).member_str("model");
      } catch (const std::exception&) {
        return std::string();
      }
    };
    gate = std::make_unique<auth::Gate>(settings, store, std::move(hooks));
    next = [this](const HttpRequest& req) {
      seen.push_back(req.path);
      last = req;
      json::Value body = json::Value::object();
      body["ok"] = true;
      return HttpResponse{.status = 200, .reason = "OK", .body = body.dump()};
    };
  }
  ~Fixture() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  void AddUser(const std::string& name, const std::string& role,
               const std::string& password, auth::Rights rights = {}) {
    auth::User user;
    user.name = name;
    user.rolle = role;
    user.rechte = std::move(rights);
    std::string error;
    CHECK(store->Put(user, &error));
    if (!password.empty())
      CHECK(store->SetPassword(name, password, &error));
  }

  void LinkUser(const std::string& name, const std::string& id,
                const std::string& email = {}) {
    auth::ExternalLink link;
    link.kennung = id;
    link.email = email;
    std::string error;
    CHECK(store->Link(name, link, &error));
  }

  HttpResponse Serve(const HttpRequest& req) { return gate->Serve(req, next); }

  /// A password login from the LAN; returns the cookie header value.
  std::string LoginCookie(const std::string& name, const std::string& pw) {
    json::Value body = json::Value::object();
    body["name"] = name;
    body["passwort"] = pw;
    const HttpResponse r = Serve(Req("POST", "/login", kLan, body.dump()));
    CHECK_EQ(r.status, 200);
    return CookieOf(r);
  }

  /// GET /router/me through the proxy with these headers.
  HttpResponse Me(Headers headers, const std::string& client = kProxyPeer) {
    return Serve(Req("GET", "/router/me", client, {}, std::move(headers)));
  }
};

// ---------------------------------------------------------------------------

void TestConfigure() {
  const auto configure = [](auth::Mode mode,
                            const auth::Settings::ProxyLogin& config,
                            std::vector<std::string>* warnings) {
    auth::Settings settings;
    settings.mode = mode;
    settings.ConfigureProxyLogin(config, warnings);
    return settings;
  };
  auth::Settings::ProxyLogin config;
  config.on = true;
  config.key = kKey;
  std::vector<std::string> warnings;
  {
    const auth::Settings s = configure(auth::Mode::kLan, config, &warnings);
    CHECK(s.proxy_login);
    CHECK(s.proxy_login_requested);
    CHECK(warnings.empty());
    CHECK_EQ(s.proxy_login_peers.size(), std::size_t(2));
    CHECK_EQ(s.proxy_login_peers[0], std::string("127.0.0.1"));
    CHECK_EQ(s.proxy_login_peers[1], std::string("::1"));
    CHECK_EQ(s.proxy_login_user_header, std::string("X-Auth-Request-User"));
    CHECK_EQ(s.proxy_login_email_header, std::string("X-Auth-Request-Email"));
    CHECK_EQ(s.proxy_login_key_header, std::string("X-Gufo-Proxy-Key"));
    // Admins stay out unless asked for.
    CHECK(!s.proxy_login_admins);
    auth::Settings::ProxyLogin admins = config;
    admins.admins = true;
    CHECK(configure(auth::Mode::kLan, admins, &warnings).proxy_login_admins);
    CHECK(warnings.empty());
  }
  // Off by default, without a word.
  {
    auth::Settings::ProxyLogin off;
    off.key = kKey;
    const auth::Settings s = configure(auth::Mode::kLan, off, &warnings);
    CHECK(!s.proxy_login);
    CHECK(!s.proxy_login_requested);
    CHECK(warnings.empty());
  }
  // A key that is too short or missing: off, a warning, and the warning
  // never repeats the key.
  for (const std::string& key :
       {std::string(), std::string("short-key"), std::string(31, 'k')}) {
    auth::Settings::ProxyLogin bad = config;
    bad.key = key;
    warnings.clear();
    const auth::Settings s = configure(auth::Mode::kLan, bad, &warnings);
    CHECK(!s.proxy_login);
    CHECK(s.proxy_login_requested);
    CHECK(s.proxy_login_key.empty());
    CHECK_EQ(warnings.size(), std::size_t(1));
    if (!key.empty() && !warnings.empty())
      CHECK(warnings[0].find(key) == std::string::npos);
  }
  {
    auth::Settings::ProxyLogin edge = config;
    edge.key = std::string(32, 'k');
    warnings.clear();
    CHECK(configure(auth::Mode::kLan, edge, &warnings).proxy_login);
  }
  // auth = off has no accounts.
  warnings.clear();
  CHECK(!configure(auth::Mode::kOff, config, &warnings).proxy_login);
  CHECK_EQ(warnings.size(), std::size_t(1));
  // Header names: usable, different, none of the router's own.
  for (const char* name : {"Cookie", "Authorization", "X-Gufo-User",
                           "X-Gufo-Pool-Key", "bad name", "a:b"}) {
    auth::Settings::ProxyLogin bad = config;
    bad.user_header = name;
    warnings.clear();
    CHECK(!configure(auth::Mode::kLan, bad, &warnings).proxy_login);
    CHECK_EQ(warnings.size(), std::size_t(1));
  }
  {
    auth::Settings::ProxyLogin bad = config;
    bad.email_header = "x-auth-request-user";
    warnings.clear();
    CHECK(!configure(auth::Mode::kLan, bad, &warnings).proxy_login);
  }
  // Peers are normalised; a host name is refused.
  {
    auth::Settings::ProxyLogin peers = config;
    peers.peers = " 127.0.0.1, [::1] ,::FFFF:10.0.0.7, 10.0.0.7 ";
    warnings.clear();
    const auth::Settings s = configure(auth::Mode::kLan, peers, &warnings);
    CHECK(s.proxy_login);
    CHECK_EQ(s.proxy_login_peers.size(), std::size_t(3));
    peers.peers = "proxy.example.org";
    CHECK(!configure(auth::Mode::kLan, peers, &warnings).proxy_login);
  }
  CHECK_EQ(auth::NormalizePeer("[::FFFF:127.0.0.1]"), std::string("127.0.0.1"));
  CHECK_EQ(auth::NormalizePeer("::1"), std::string("::1"));
  CHECK_EQ(auth::NormalizePeer("localhost"), std::string());
  CHECK_EQ(auth::MaskEmail("anna@example.org"),
           std::string("a***@example.org"));
  CHECK_EQ(auth::MaskEmail("anna"), std::string("a***"));
  CHECK_EQ(auth::MaskEmail(""), std::string());
}

void TestPresetKeys() {
  const auto dir = TempDir();
  const auto file = dir / "preset.ini";
  const std::string model =
      "[remote/m]\nurl = http://192.0.2.2:8081\nmodality = llm\n\n";
  std::vector<gufo::router::PresetModel> models;
  gufo::router::RouterSection section;
  std::string error;
  {
    std::ofstream out(file, std::ios::binary);
    out << model
        << "[router]\nauth = lan\nproxy-login = on\n"
           "proxy-login-key-env = GUFO_PROXY_KEY\n"
           "proxy-login-peers = 127.0.0.1, ::1, 10.0.0.7\n"
           "proxy-login-user-header = X-Forwarded-User\n"
           "proxy-login-email-header = X-Forwarded-Email\n"
           "proxy-login-key-header = X-Proxy-Secret\n"
           "proxy-login-admins = on\n"
           "proxy-login-logout-url = "
           "https://sso.example.org/oauth2/sign_out?rd=https%3A%2F%2Fgufo."
           "example.org%2F\n";
  }
  CHECK(gufo::router::LoadPreset(file, {}, &models, &error, &section));
  CHECK(error.empty());
  CHECK_EQ(section.proxy_login, std::string("on"));
  CHECK_EQ(section.proxy_login_key_env, std::string("GUFO_PROXY_KEY"));
  CHECK(section.proxy_login_key_file.empty());
  CHECK_EQ(section.proxy_login_peers, std::string("127.0.0.1, ::1, 10.0.0.7"));
  CHECK_EQ(section.proxy_login_user_header, std::string("X-Forwarded-User"));
  CHECK_EQ(section.proxy_login_email_header, std::string("X-Forwarded-Email"));
  CHECK_EQ(section.proxy_login_key_header, std::string("X-Proxy-Secret"));
  CHECK(section.proxy_login_logout_url.starts_with(
      "https://sso.example.org/oauth2/sign_out?rd="));
  CHECK_EQ(section.proxy_login_admins, std::string("on"));
  // Without the keys: off, defaults.
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << model << "[router]\nauth = lan\n";
  }
  section = {};
  CHECK(gufo::router::LoadPreset(file, {}, &models, &error, &section));
  CHECK_EQ(section.proxy_login, std::string("off"));
  CHECK(section.proxy_login_peers.empty());
  CHECK_EQ(section.proxy_login_admins, std::string("off"));
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << model << "[router]\nauth = lan\nproxy-login-admins = off\n";
  }
  section = {};
  CHECK(gufo::router::LoadPreset(file, {}, &models, &error, &section));
  CHECK_EQ(section.proxy_login_admins, std::string("off"));
  // Bad values stop the router like any preset error.
  for (const char* body :
       {"proxy-login = ja\n", "proxy-login-admins = ja\n",
        "proxy-login-admins =\n", "proxy-login-admins = true\n",
        "proxy-login-key-env =\n",
        "proxy-login-peers = proxy.example.org\n",
        "proxy-login-user-header = Cookie\n",
        "proxy-login-key-header = X-Gufo-Pool-Key\n",
        "proxy-login-email-header = bad name\n",
        "proxy-login-logout-url = javascript:alert(1)\n",
        "proxy-login-logout-url = /oauth2/sign_out\n",
        "proxy-login-key-env = A\nproxy-login-key-file = key.txt\n"}) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << model << "[router]\nauth = lan\n" << body;
    out.close();
    section = {};
    error.clear();
    CHECK(!gufo::router::LoadPreset(file, {}, &models, &error, &section));
    CHECK(error.find("[router]") != std::string::npos);
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void TestStoreLinks() {
  const auto dir = TempDir();
  const auto file = dir / "nutzer.json";
  std::string error;
  std::string code;
  {
    auth::UserStore store(file, kTestRounds);
    auth::User anna;
    anna.name = "anna";
    CHECK(store.Put(anna, &error));
    auth::User tim;
    tim.name = "tim";
    CHECK(store.Put(tim, &error));
    // A file without links has no "extern" member: what older builds wrote.
    CHECK(ReadFile(file).find("extern") == std::string::npos);

    auth::ExternalLink link;
    link.kennung = kAnnaId;
    link.email = kAnnaMail;
    CHECK(!store.Link("niemand", link, &error, &code));
    CHECK_EQ(code, std::string("user_not_found"));
    CHECK(store.Link("anna", link, &error, &code));
    // The identifier belongs to one account only.
    CHECK(!store.Link("tim", link, &error, &code));
    CHECK_EQ(code, std::string("link_taken"));
    // One link per account; the same identifier again refreshes the address.
    auth::ExternalLink other;
    other.kennung = "another-id";
    CHECK(!store.Link("anna", other, &error, &code));
    CHECK_EQ(code, std::string("already_linked"));
    link.email = "anna.neu@example.org";
    CHECK(store.Link("anna", link, &error, &code));
    CHECK_EQ(store.Find("anna")->verknuepfungen.size(), std::size_t(1));
    CHECK_EQ(store.Find("anna")->verknuepfungen[0].email,
             std::string("anna.neu@example.org"));
    CHECK(store.Find("anna")->verknuepfungen[0].seit > 0);
    auth::ExternalLink empty;
    CHECK(!store.Link("tim", empty, &error, &code));
    CHECK_EQ(code, std::string("invalid_identity"));

    CHECK_EQ(store.FindByLink(auth::kProxyProvider, kAnnaId)->name,
             std::string("anna"));
    CHECK(!store.FindByLink(auth::kProxyProvider, "unknown").has_value());
    CHECK(!store.FindByLink(auth::kProxyProvider, "").has_value());
    CHECK(!store.FindByLink("other", kAnnaId).has_value());
    // The identifier is matched exactly.
    CHECK(!store.FindByLink(auth::kProxyProvider, kAnnaId + " ").has_value());

    // What the users API lists: linked, masked address, no identifier.
    const std::string listed = store.Find("anna")->PublicJson().dump();
    CHECK(listed.find(kAnnaId) == std::string::npos);
    CHECK(listed.find("anna.neu@example.org") == std::string::npos);
    CHECK(listed.find("a***@example.org") != std::string::npos);
    CHECK(Flag(store.Find("anna")->PublicJson(), "verknuepft"));
    CHECK(!Flag(store.Find("tim")->PublicJson(), "verknuepft"));
  }
  // The link survives a reload.
  {
    auth::UserStore store(file, kTestRounds);
    CHECK(store.Load(&error));
    CHECK_EQ(store.FindByLink(auth::kProxyProvider, kAnnaId)->name,
             std::string("anna"));
    CHECK(!store.Unlink("tim", auth::kProxyProvider, &error, &code));
    CHECK_EQ(code, std::string("not_linked"));
    CHECK(store.Unlink("anna", auth::kProxyProvider, &error, &code));
    CHECK(!store.FindByLink(auth::kProxyProvider, kAnnaId).has_value());
    CHECK(ReadFile(file).find(kAnnaId) == std::string::npos);
  }
  // A users file from before 2.2.33 (no "extern") loads as it did.
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << R"({"version": 1, "nutzer": [
      {"name": "anna", "rolle": "admin",
       "passwort": {"algo": "pbkdf2-sha256", "runden": 1000,
                    "salz": "00", "hash": "11"},
       "rechte": {}, "token": [], "sitzungen": [],
       "erstellt": 5, "letzte_anmeldung": 6, "gesperrt": false}]})";
  }
  {
    auth::UserStore store(file, kTestRounds);
    CHECK(store.Load(&error));
    CHECK_EQ(store.List().size(), std::size_t(1));
    CHECK(store.Find("anna")->verknuepfungen.empty());
    CHECK(store.Find("anna")->admin());
    CHECK_EQ(store.Find("anna")->erstellt, 5LL);
  }
  // A hand-edited file: an identifier named twice stays with the first
  // account, a second link of one account is dropped, broken entries are
  // skipped.
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << R"({"version": 1, "nutzer": [
      {"name": "anna", "extern": [
         {"anbieter": "proxy", "kennung": "id-1", "email": "a@example.org",
          "seit": 7},
         {"anbieter": "proxy", "kennung": "id-2"}]},
      {"name": "tim", "extern": [
         {"anbieter": "proxy", "kennung": "id-1"}, 5, {"kennung": ""}]},
      {"name": "eva", "extern": "kaputt"}]})";
  }
  {
    auth::UserStore store(file, kTestRounds);
    CHECK(store.Load(&error));
    CHECK_EQ(store.Find("anna")->verknuepfungen.size(), std::size_t(1));
    CHECK_EQ(store.Find("anna")->verknuepfungen[0].seit, 7LL);
    CHECK(store.Find("tim")->verknuepfungen.empty());
    CHECK(store.Find("eva")->verknuepfungen.empty());
    CHECK_EQ(store.FindByLink("proxy", "id-1")->name, std::string("anna"));
    CHECK(!store.FindByLink("proxy", "id-2").has_value());
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void TestClassify() {
  CHECK(auth::Classify(Req("POST", "/router/me/verknuepfung", kLan)).kind ==
        auth::Route::Kind::kMeLink);
  CHECK(auth::Classify(Req("DELETE", "/router/me/verknuepfung", kLan)).kind ==
        auth::Route::Kind::kMeLink);
  CHECK(auth::Classify(Req("DELETE", "/router/users/anna/verknuepfung", kLan))
            .kind == auth::Route::Kind::kUsers);
}

// When the headers count, and when they are ignored without an error.
void TestTrust() {
  Fixture f;
  CHECK(f.gate->settings().proxy_login);
  f.AddUser("chef", "admin", "geheim1");
  f.AddUser("anna", "nutzer", "geheim2");
  f.LinkUser("anna", kAnnaId, kAnnaMail);

  // Linked, through the proxy: the account, and a session.
  {
    const HttpResponse r = f.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(r.status, 200);
    const json::Value body = BodyOf(r);
    CHECK_EQ(body.member_str("name"), std::string("anna"));
    CHECK_EQ(body.member_str("rolle"), std::string("nutzer"));
    CHECK_EQ(body.member_str("quelle"), std::string("proxy"));
    CHECK(!Flag(body, "verwaltung"));
    const json::Value proxy = ProxyOf(r);
    CHECK(Flag(proxy, "aktiv"));
    CHECK(Flag(proxy, "kopfzeilen"));
    CHECK(Flag(proxy, "verknuepft"));
    CHECK(Flag(proxy, "sitzung"));
    CHECK_EQ(proxy.member_str("kopfzeilen_konto"), std::string("eigenes"));
    CHECK_EQ(proxy.member_str("email"), std::string("a***@example.org"));
    CHECK_EQ(proxy.member_str("abmelden_url"), kLogoutUrl);
    CHECK(r.body.find(kAnnaId) == std::string::npos);
    CHECK(r.body.find(kAnnaMail) == std::string::npos);
    const std::string cookie = CookieOf(r);
    CHECK(cookie.starts_with("gufo_sitzung=s"));
    CHECK(Header(r, "Set-Cookie").find("HttpOnly") != std::string::npos);
    // The session counts while the proxy vouches for the same sign-in on
    // the request; taken straight to the router it is nothing.
    const HttpResponse again =
        f.Me(With(Proxied(kAnnaId, kAnnaMail), "Cookie", cookie));
    CHECK_EQ(again.status, 200);
    CHECK_EQ(BodyOf(again).member_str("name"), std::string("anna"));
    CHECK_EQ(BodyOf(again).member_str("quelle"), std::string("cookie"));
    CHECK(Flag(ProxyOf(again), "sitzung"));
    CHECK(Flag(ProxyOf(again), "kopfzeilen"));
    CHECK(Header(again, "Set-Cookie").empty());
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", cookie}}))
                 .status,
             401);
    CHECK_EQ(f.Serve(Req("POST", "/v1/chat/completions", kLan,
                         R"({"model": "m"})", {{"Cookie", cookie}}))
                 .status,
             401);
    // Not ended by that: through the proxy it still counts.
    CHECK_EQ(f.Me(With(Proxied(kAnnaId), "Cookie", cookie)).status, 200);
    // Never written to the users file (not a remembered session).
    CHECK(f.store->Find("anna")->sitzungen.empty());
  }
  // A page navigation gets the session too; a work request does not.
  {
    const HttpResponse page =
        f.Serve(Req("GET", "/chat/", kProxyPeer, {}, Proxied(kAnnaId)));
    CHECK_EQ(page.status, 200);
    CHECK(CookieOf(page).starts_with("gufo_sitzung=s"));
    const HttpResponse work =
        f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                    R"({"model": "m", "messages": []})", Proxied(kAnnaId)));
    CHECK_EQ(work.status, 200);
    CHECK(Header(work, "Set-Cookie").empty());
    const HttpResponse models =
        f.Serve(Req("GET", "/v1/models", kProxyPeer, {}, Proxied(kAnnaId)));
    CHECK_EQ(models.status, 200);
    CHECK(Header(models, "Set-Cookie").empty());
  }
  // Each of these is ignored completely: no account, no error of its own,
  // the ordinary "login required".
  const auto ignored = [&f](Headers headers, const std::string& client) {
    const HttpResponse r = f.Me(std::move(headers), client);
    CHECK_EQ(r.status, 401);
    CHECK_EQ(ErrorCode(r), std::string("not_authenticated"));
    CHECK(!Flag(ProxyOf(r), "kopfzeilen"));
    CHECK(Header(r, "Set-Cookie").empty());
    CHECK(ProxyOf(r).find("kopfzeilen_konto") == nullptr);
  };
  // A wrong key, a key of another length, an empty key, no key.
  ignored(Proxied(kAnnaId, kAnnaMail, kKey + "x"), kLan);
  ignored(Proxied(kAnnaId, kAnnaMail, "x" + kKey.substr(1)), kLan);
  ignored(Proxied(kAnnaId, kAnnaMail, ""), kLan);
  ignored({{"X-Auth-Request-User", kAnnaId},
           {"X-Auth-Request-Email", kAnnaMail}},
          kLan);
  // The right key from an address that is no listed peer.
  ignored(Proxied(kAnnaId, kAnnaMail), kLan);
  ignored(Proxied(kAnnaId, kAnnaMail), "203.0.113.1");
  // A header twice: the proxy did not strip the client's copy. (From a
  // LAN address in these tests; from loopback an untrusted request is the
  // machine itself, see below.)
  {
    Options options;
    options.peers = kLan;
    Fixture g(options);
    g.AddUser("anna", "nutzer", "geheim2");
    g.LinkUser("anna", kAnnaId, kAnnaMail);
    CHECK_EQ(g.Me(Proxied(kAnnaId, kAnnaMail), kLan).status, 200);
    for (const Headers& twice :
         {With(Proxied(kAnnaId, kAnnaMail), "X-Auth-Request-User", kAnnaId),
          With(Proxied(kAnnaId, kAnnaMail), "x-gufo-proxy-key", kKey),
          With(Proxied(kAnnaId, kAnnaMail), "X-AUTH-REQUEST-EMAIL", "x@y")}) {
      const HttpResponse r = g.Me(twice, kLan);
      CHECK_EQ(r.status, 401);
      CHECK(!Flag(ProxyOf(r), "kopfzeilen"));
    }
  }
  // An empty identifier, a blank one, one with a control character, one
  // that is too long: the key is right, there is nobody to sign in.
  ignored(Proxied("", kAnnaMail), kProxyPeer);
  ignored(Proxied("   ", kAnnaMail), kProxyPeer);
  ignored(Proxied(kAnnaId + "\x01", kAnnaMail), kProxyPeer);
  ignored(Proxied(std::string(auth::kProxyIdMaxLength + 1, 'a')), kProxyPeer);

  // Header names are case-insensitive, the identifier is trimmed; the IPv6
  // loopback is a peer by default.
  {
    const HttpResponse r = f.Me({{"x-gufo-proxy-key", kKey},
                                 {"x-auth-request-user", " " + kAnnaId + " "}},
                                "::1");
    CHECK_EQ(r.status, 200);
    CHECK_EQ(BodyOf(r).member_str("name"), std::string("anna"));
  }

  // Not linked: the ordinary login, and the page learns why.
  {
    const HttpResponse r = f.Me(Proxied("unknown-id", "wer@example.org"));
    CHECK_EQ(r.status, 401);
    CHECK_EQ(ErrorCode(r), std::string("not_authenticated"));
    const json::Value proxy = ProxyOf(r);
    CHECK(Flag(proxy, "aktiv"));
    CHECK(Flag(proxy, "kopfzeilen"));
    CHECK(!Flag(proxy, "verknuepft"));
    CHECK_EQ(proxy.member_str("kopfzeilen_konto"), std::string("frei"));
    CHECK_EQ(proxy.member_str("kopfzeilen_email"),
             std::string("w***@example.org"));
    CHECK(Header(r, "Set-Cookie").empty());
    const HttpResponse page =
        f.Serve(Req("GET", "/chat/", kProxyPeer, {}, Proxied("unknown-id")));
    CHECK_EQ(page.status, 302);
    CHECK(Header(page, "Location").starts_with("/login/?zurueck="));
    const HttpResponse work =
        f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                    R"({"model": "m"})", Proxied("unknown-id")));
    CHECK_EQ(work.status, 401);
  }

  // Loopback as admin: the machine itself still is (no key, or a key that
  // does not count), a request the proxy forwarded never is, whoever it
  // names.
  {
    const HttpResponse own = f.Me({}, kProxyPeer);
    CHECK_EQ(own.status, 200);
    CHECK_EQ(BodyOf(own).member_str("name"), std::string("lokal"));
    CHECK_EQ(BodyOf(own).member_str("quelle"), std::string("loopback"));
    CHECK_EQ(BodyOf(f.Me(Proxied(kAnnaId, {}, kKey + "x"), kProxyPeer))
                 .member_str("name"),
             std::string("lokal"));
    const HttpResponse users =
        f.Serve(Req("GET", "/router/users", kProxyPeer));
    CHECK_EQ(users.status, 200);
    // Forwarded, nobody signed in at the proxy.
    CHECK_EQ(f.Me(Proxied("")).status, 401);
    CHECK_EQ(f.Serve(Req("GET", "/router/users", kProxyPeer, {}, Proxied("")))
                 .status,
             404);
    CHECK_EQ(f.Serve(Req("GET", "/verwaltung/", kProxyPeer, {}, Proxied("")))
                 .status,
             404);
    CHECK_EQ(f.Serve(Req("GET", "/router/filter", kProxyPeer, {}, Proxied("")))
                 .status,
             401);
    // Forwarded for a plain user: the users API stays invisible.
    CHECK_EQ(f.Serve(Req("GET", "/router/users", kProxyPeer, {},
                         Proxied(kAnnaId)))
                 .status,
             404);
    CHECK_EQ(f.Serve(Req("POST", "/models/load", kProxyPeer,
                         R"({"model": "m"})", Proxied(kAnnaId)))
                 .status,
             403);
  }

  // An existing gufo session wins over the headers.
  {
    const std::string cookie = f.LoginCookie("chef", "geheim1");
    const HttpResponse r =
        f.Me(With(Proxied(kAnnaId, kAnnaMail), "Cookie", cookie));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(BodyOf(r).member_str("name"), std::string("chef"));
    CHECK_EQ(ProxyOf(r).member_str("kopfzeilen_konto"), std::string("anderes"));
    CHECK(!Flag(ProxyOf(r), "sitzung"));
    CHECK(!Flag(ProxyOf(r), "verknuepft"));
    CHECK(Header(r, "Set-Cookie").empty());
  }
  // A wrong API token is refused, headers or not.
  {
    const HttpResponse r = f.Me(
        With(Proxied(kAnnaId), "Authorization", "Bearer gufo_" +
                                                    std::string(64, '0')));
    CHECK_EQ(r.status, 401);
  }
}

void TestOffAndShortKey() {
  // proxy-login = off: the headers mean nothing, the machine itself stays
  // what it was.
  {
    Options options;
    options.on = false;
    Fixture f(options);
    CHECK(!f.gate->settings().proxy_login);
    f.AddUser("anna", "nutzer", "geheim2");
    f.LinkUser("anna", kAnnaId);
    const HttpResponse lan = f.Me(Proxied(kAnnaId), kLan);
    CHECK_EQ(lan.status, 401);
    CHECK(!Flag(ProxyOf(lan), "aktiv"));
    CHECK(ProxyOf(lan).find("kopfzeilen") == nullptr);
    const HttpResponse loop = f.Me(Proxied(kAnnaId), kProxyPeer);
    CHECK_EQ(loop.status, 200);
    CHECK_EQ(BodyOf(loop).member_str("name"), std::string("lokal"));
    CHECK(Header(loop, "Set-Cookie").empty());
    const std::string cookie = f.LoginCookie("anna", "geheim2");
    const HttpResponse link =
        f.Serve(Req("POST", "/router/me/verknuepfung", kLan, {},
                    With(Proxied(kAnnaId), "Cookie", cookie)));
    CHECK_EQ(link.status, 404);
    CHECK_EQ(ErrorCode(link), std::string("proxy_login_off"));
    // Not asked for: the headers are no business of the gate.
    f.Serve(Req("POST", "/v1/chat/completions", kLan, R"({"model": "m"})",
                With(Proxied(kAnnaId), "Cookie", cookie)));
    CHECK(!f.last.header("X-Gufo-Proxy-Key").empty());
  }
  // A key that is too short: asked for, but off, with a warning; the
  // headers are ignored and no longer passed on.
  {
    Options options;
    options.key = "only-sixteen-ch";
    Fixture f(options);
    CHECK(!f.gate->settings().proxy_login);
    CHECK_EQ(f.warnings.size(), std::size_t(1));
    f.AddUser("anna", "nutzer", "geheim2");
    f.LinkUser("anna", kAnnaId);
    const HttpResponse r = f.Me(Proxied(kAnnaId, {}, options.key), kLan);
    CHECK_EQ(r.status, 401);
    CHECK(!Flag(ProxyOf(r), "aktiv"));
    const std::string cookie = f.LoginCookie("anna", "geheim2");
    f.Serve(Req("POST", "/v1/chat/completions", kLan, R"({"model": "m"})",
                With(Proxied(kAnnaId, kAnnaMail, options.key), "Cookie",
                     cookie)));
    CHECK(f.last.header("X-Gufo-Proxy-Key").empty());
    CHECK(f.last.header("X-Auth-Request-User").empty());
  }
  // Settings filled by hand with a short key: the gate refuses as well.
  {
    const auto dir = TempDir();
    auto store =
        std::make_shared<auth::UserStore>(dir / "nutzer.json", kTestRounds);
    auth::Settings settings;
    settings.mode = auth::Mode::kLan;
    settings.users_file = store->path();
    settings.proxy_login = true;
    settings.proxy_login_key = "short";
    settings.proxy_login_peers = {"127.0.0.1"};
    auth::Gate gate(settings, store, {});
    CHECK(!gate.settings().proxy_login);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
  // auth = off: no accounts, so no proxy login.
  {
    Options options;
    options.mode = auth::Mode::kOff;
    Fixture f(options);
    CHECK(!f.gate->settings().proxy_login);
    CHECK_EQ(f.warnings.size(), std::size_t(1));
  }
  // Another peer list: only those addresses count.
  {
    Options options;
    options.peers = "203.0.113.1";
    Fixture f(options);
    f.AddUser("anna", "nutzer", "geheim2");
    f.LinkUser("anna", kAnnaId);
    CHECK_EQ(f.Me(Proxied(kAnnaId), "203.0.113.1").status, 200);
    CHECK_EQ(f.Me(Proxied(kAnnaId), "::ffff:203.0.113.1").status, 200);
    CHECK_EQ(f.Me(Proxied(kAnnaId), kLan).status, 401);
    // Loopback is no peer here: the headers are ignored, it is the machine.
    CHECK_EQ(BodyOf(f.Me(Proxied(kAnnaId), kProxyPeer)).member_str("name"),
             std::string("lokal"));
  }
}

void TestBlockedAndRights() {
  Options options;
  options.admins = true;
  Fixture f(options);
  auth::Rights rights;
  rights.bereiche = {"text"};
  rights.modelle = {"m"};
  rights.tageslimit = 1;
  f.AddUser("chef", "admin", "geheim1");
  f.AddUser("anna", "nutzer", "geheim2", rights);
  auth::Rights bild;
  bild.bereiche = {"bild"};
  bild.tageslimit = 1;
  f.AddUser("tim", "nutzer", "geheim3", bild);
  f.AddUser("robot", "dienst", "");
  f.LinkUser("anna", kAnnaId, kAnnaMail);
  f.LinkUser("tim", "tim-id");
  f.LinkUser("robot", "robot-id");
  f.LinkUser("chef", "chef-id");

  // The account's rights apply unchanged.
  {
    const HttpResponse chat =
        f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                    R"({"model": "m", "messages": []})",
                    Proxied(kAnnaId, kAnnaMail)));
    CHECK_EQ(chat.status, 200);
    // What goes on names the account and carries none of the proxy headers.
    CHECK_EQ(f.last.header("X-Gufo-User"), std::string("anna"));
    CHECK(f.last.header("X-Gufo-Rights").find("rolle=nutzer") !=
          std::string::npos);
    CHECK(f.last.header("X-Gufo-Proxy-Key").empty());
    CHECK(f.last.header("X-Auth-Request-User").empty());
    CHECK(f.last.header("X-Auth-Request-Email").empty());
    const HttpResponse model =
        f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                    R"({"model": "anderes"})", Proxied(kAnnaId)));
    CHECK_EQ(model.status, 403);
    CHECK_EQ(ErrorCode(model), std::string("model_forbidden"));
    const HttpResponse image =
        f.Serve(Req("POST", "/v1/images/generations", kProxyPeer,
                    R"({"model": "m", "prompt": "ein haus"})",
                    Proxied(kAnnaId)));
    CHECK_EQ(image.status, 403);
    CHECK_EQ(ErrorCode(image), std::string("forbidden"));
    const HttpResponse page =
        f.Serve(Req("GET", "/bild/", kProxyPeer, {}, Proxied(kAnnaId)));
    CHECK_EQ(page.status, 403);
    CHECK(Header(page, "Set-Cookie").empty());
    // The daily limit counts for the account.
    const std::string picture = R"({"model": "b", "prompt": "ein haus"})";
    CHECK_EQ(f.Serve(Req("POST", "/v1/images/generations", kProxyPeer, picture,
                         Proxied("tim-id")))
                 .status,
             200);
    const HttpResponse limit = f.Serve(Req(
        "POST", "/v1/images/generations", kProxyPeer, picture,
        Proxied("tim-id")));
    CHECK_EQ(limit.status, 429);
    CHECK_EQ(ErrorCode(limit), std::string("daily_limit"));
    CHECK_EQ(f.gate->DailyCount("tim"), 1LL);
  }
  // A browser identity: the CSRF rule and "no MCP with a session" apply.
  {
    const HttpResponse csrf = f.Serve(
        Req("POST", "/v1/chat/completions", kProxyPeer, R"({"model": "m"})",
            With(With(Proxied(kAnnaId), "Origin", "https://evil.example.org"),
                 "Host", "gufo.example.org")));
    CHECK_EQ(csrf.status, 403);
    CHECK_EQ(ErrorCode(csrf), std::string("csrf_rejected"));
    const HttpResponse mcp =
        f.Serve(Req("POST", "/mcp", kProxyPeer, "{}", Proxied(kAnnaId)));
    CHECK_EQ(mcp.status, 403);
    CHECK_EQ(ErrorCode(mcp), std::string("mcp_token_required"));
  }
  // A linked admin is admin through the proxy (proxy-login-admins = on).
  {
    const HttpResponse users =
        f.Serve(
            Req("GET", "/router/users", kProxyPeer, {}, Proxied("chef-id")));
    CHECK_EQ(users.status, 200);
    CHECK(users.body.find("chef-id") == std::string::npos);
    CHECK(users.body.find(kAnnaId) == std::string::npos);
    CHECK(users.body.find(kAnnaMail) == std::string::npos);
    CHECK(users.body.find("a***@example.org") != std::string::npos);
  }
  // A service account has no browser login, linked or not.
  CHECK_EQ(f.Me(Proxied("robot-id")).status, 401);
  // A blocked account stays blocked, and its proxy session ends.
  {
    const HttpResponse before = f.Me(Proxied(kAnnaId));
    CHECK_EQ(before.status, 200);
    const std::string cookie = CookieOf(before);
    auth::User anna = *f.store->Find("anna");
    anna.gesperrt = true;
    std::string error;
    CHECK(f.store->Put(anna, &error));
    const HttpResponse r = f.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(r.status, 401);
    CHECK(Header(r, "Set-Cookie").empty());
    CHECK_EQ(ProxyOf(r).member_str("kopfzeilen_konto"), std::string("anderes"));
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", cookie}}))
                 .status,
             401);
    CHECK_EQ(f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                         R"({"model": "m"})", Proxied(kAnnaId)))
                 .status,
             401);
    CHECK_EQ(f.Serve(Req("GET", "/chat/", kProxyPeer, {}, Proxied(kAnnaId)))
                 .status,
             302);
    // The link itself survives the block.
    CHECK(f.store->Find("anna")->verknuepfungen.size() == 1);
  }
}

void TestLinking() {
  Fixture f;
  f.AddUser("chef", "admin", "geheim1");
  f.AddUser("anna", "nutzer", "geheim2");
  f.AddUser("tim", "nutzer", "geheim3");
  f.AddUser("robot", "dienst", "");
  const auto link = [&f](Headers headers,
                         const std::string& client = kProxyPeer,
                         const std::string& method = "POST") {
    return f.Serve(
        Req(method, "/router/me/verknuepfung", client, {}, std::move(headers)));
  };
  // The headers alone never link: without a gufo session it is 401.
  {
    const HttpResponse r = link(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(r.status, 401);
    CHECK_EQ(ErrorCode(r), std::string("not_authenticated"));
    CHECK(!f.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
  }
  // Nor does the machine itself (no account).
  {
    const HttpResponse r = link({}, kProxyPeer);
    CHECK_EQ(r.status, 403);
    CHECK_EQ(ErrorCode(r), std::string("no_account"));
  }
  const std::string anna = f.LoginCookie("anna", "geheim2");
  // A session without the proxy's headers (or with a wrong key, or from
  // another address) has nothing to link to.
  const auto nothing_to_link = [](const HttpResponse& r) {
    CHECK_EQ(r.status, 400);
    CHECK_EQ(ErrorCode(r), std::string("proxy_headers_missing"));
  };
  nothing_to_link(link({{"Cookie", anna}}, kLan));
  nothing_to_link(
      link(With(Proxied(kAnnaId, kAnnaMail, kKey + "x"), "Cookie", anna)));
  nothing_to_link(
      link(With(Proxied(kAnnaId, kAnnaMail), "Cookie", anna), kLan));
  nothing_to_link(link(With(Proxied("", kAnnaMail), "Cookie", anna)));
  CHECK(!f.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
  // Before the link the page sees: headers yes, linked no, identity free.
  {
    const HttpResponse me =
        f.Me(With(Proxied(kAnnaId, kAnnaMail), "Cookie", anna));
    CHECK_EQ(me.status, 200);
    CHECK(Flag(ProxyOf(me), "kopfzeilen"));
    CHECK(!Flag(ProxyOf(me), "verknuepft"));
    CHECK(!Flag(ProxyOf(me), "sitzung"));
    CHECK_EQ(ProxyOf(me).member_str("kopfzeilen_konto"), std::string("frei"));
    CHECK_EQ(ProxyOf(me).member_str("kopfzeilen_email"),
             std::string("a***@example.org"));
  }
  // A cross-site page cannot link through the session.
  {
    const HttpResponse r = link(With(
        With(With(Proxied(kAnnaId, kAnnaMail), "Cookie", anna), "Origin",
             "https://evil.example.org"),
        "Host", "gufo.example.org"));
    CHECK_EQ(r.status, 403);
    CHECK_EQ(ErrorCode(r), std::string("csrf_rejected"));
  }
  // Session and headers: linked.
  {
    const HttpResponse r =
        link(With(Proxied(kAnnaId, kAnnaMail), "Cookie", anna));
    CHECK_EQ(r.status, 200);
    CHECK(Flag(BodyOf(r), "verknuepft"));
    CHECK_EQ(BodyOf(r).member_str("email"), std::string("a***@example.org"));
    CHECK(r.body.find(kAnnaId) == std::string::npos);
    const auto owner = f.store->FindByLink(auth::kProxyProvider, kAnnaId);
    CHECK(owner.has_value() && owner->name == "anna");
    CHECK_EQ(owner->verknuepfungen[0].email, kAnnaMail);
    // In the file under "extern".
    const std::string file = ReadFile(f.store->path());
    CHECK(file.find("\"extern\"") != std::string::npos);
    CHECK(file.find(kAnnaId) != std::string::npos);
    // Again: fine, still one link.
    CHECK_EQ(link(With(Proxied(kAnnaId, kAnnaMail), "Cookie", anna)).status,
             200);
    CHECK_EQ(f.store->Find("anna")->verknuepfungen.size(), std::size_t(1));
    const HttpResponse me = f.Me(With(Proxied(kAnnaId), "Cookie", anna));
    CHECK(Flag(ProxyOf(me), "verknuepft"));
    CHECK_EQ(ProxyOf(me).member_str("kopfzeilen_konto"),
             std::string("eigenes"));
  }
  // The same identifier for a second account: refused.
  const std::string tim = f.LoginCookie("tim", "geheim3");
  {
    const HttpResponse r =
        link(With(Proxied(kAnnaId, kAnnaMail), "Cookie", tim));
    CHECK_EQ(r.status, 409);
    CHECK_EQ(ErrorCode(r), std::string("link_taken"));
    CHECK(f.store->Find("tim")->verknuepfungen.empty());
  }
  // A second identifier for a linked account: refused until it is removed.
  {
    const HttpResponse r = link(With(Proxied("another-id"), "Cookie", anna));
    CHECK_EQ(r.status, 409);
    CHECK_EQ(ErrorCode(r), std::string("already_linked"));
  }
  // A session the proxy login issued cannot link (here: move tim's
  // identity onto anna's account).
  {
    const HttpResponse issued = f.Me(Proxied(kAnnaId));
    const std::string proxy_cookie = CookieOf(issued);
    CHECK(!proxy_cookie.empty());
    const HttpResponse own =
        link(With(Proxied(kAnnaId), "Cookie", proxy_cookie));
    CHECK_EQ(own.status, 403);
    CHECK_EQ(ErrorCode(own), std::string("link_needs_login"));
    // With another identity in the headers the session is over at once.
    const HttpResponse r =
        link(With(Proxied("tim-id"), "Cookie", proxy_cookie));
    CHECK_EQ(r.status, 401);
    CHECK_EQ(ErrorCode(r), std::string("not_authenticated"));
    CHECK(!f.store->FindByLink(auth::kProxyProvider, "tim-id").has_value());
    // Nor the proxy identity itself.
    const HttpResponse direct = link(Proxied(kAnnaId));
    CHECK_EQ(direct.status, 403);
    CHECK_EQ(ErrorCode(direct), std::string("link_needs_login"));
  }
  // A token login may link; a service account may not.
  {
    std::string error;
    const std::string token = f.store->CreateToken("tim", "t", 0, &error);
    CHECK(!token.empty());
    const HttpResponse r = link(With(Proxied("tim-id", "tim@example.org"),
                                     "Authorization", "Bearer " + token));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(f.store->FindByLink(auth::kProxyProvider, "tim-id")->name,
             std::string("tim"));
    const std::string robot = f.store->CreateToken("robot", "t", 0, &error);
    const HttpResponse service = link(
        With(Proxied("robot-id"), "Authorization", "Bearer " + robot));
    CHECK_EQ(service.status, 403);
    CHECK_EQ(ErrorCode(service), std::string("link_not_allowed"));
  }
  CHECK_EQ(link({{"Cookie", anna}}, kLan, "GET").status, 405);
  CHECK_EQ(link({{"Cookie", anna}}, kLan, "PUT").status, 405);

  // The admin sees "linked" and the masked address, and may remove a link;
  // a user cannot reach that path.
  const std::string chef = f.LoginCookie("chef", "geheim1");
  {
    const HttpResponse list =
        f.Serve(Req("GET", "/router/users", kLan, {}, {{"Cookie", chef}}));
    CHECK_EQ(list.status, 200);
    CHECK(list.body.find(kAnnaId) == std::string::npos);
    CHECK(list.body.find(kAnnaMail) == std::string::npos);
    CHECK(list.body.find("a***@example.org") != std::string::npos);
    CHECK_EQ(f.Serve(Req("DELETE", "/router/users/tim/verknuepfung", kLan, {},
                         {{"Cookie", anna}}))
                 .status,
             404);
    CHECK_EQ(f.Serve(Req("POST", "/router/users/tim/verknuepfung", kLan, {},
                         {{"Cookie", chef}}))
                 .status,
             405);
    const HttpResponse issued = f.Me(Proxied("tim-id"));
    const std::string tim_proxy = CookieOf(issued);
    const HttpResponse gone =
        f.Serve(Req("DELETE", "/router/users/tim/verknuepfung", kLan, {},
                    {{"Cookie", chef}}));
    CHECK_EQ(gone.status, 200);
    CHECK(!Flag(BodyOf(gone), "verknuepft"));
    CHECK(!f.store->FindByLink(auth::kProxyProvider, "tim-id").has_value());
    // The session the proxy issued ends, the password session stays.
    CHECK_EQ(
        f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", tim_proxy}}))
            .status,
        401);
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", tim}}))
                 .status,
             200);
    CHECK_EQ(f.Me(Proxied("tim-id")).status, 401);
    const HttpResponse twice =
        f.Serve(Req("DELETE", "/router/users/tim/verknuepfung", kLan, {},
                    {{"Cookie", chef}}));
    CHECK_EQ(twice.status, 404);
    CHECK_EQ(ErrorCode(twice), std::string("not_linked"));
  }
  // The account removes its own link; a proxy session ends with it.
  {
    const HttpResponse issued = f.Me(Proxied(kAnnaId));
    const std::string proxy_cookie = CookieOf(issued);
    const HttpResponse r = link({{"Cookie", anna}}, kLan, "DELETE");
    CHECK_EQ(r.status, 200);
    CHECK(!Flag(BodyOf(r), "verknuepft"));
    CHECK(!Flag(BodyOf(r), "abgemeldet"));
    CHECK(BodyOf(r).find("weiter") == nullptr);
    CHECK(!f.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
    CHECK_EQ(
        f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", proxy_cookie}}))
            .status,
        401);
    CHECK_EQ(f.Me(Proxied(kAnnaId)).status, 401);
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", anna}}))
                 .status,
             200);
    const HttpResponse twice = link({{"Cookie", anna}}, kLan, "DELETE");
    CHECK_EQ(twice.status, 404);
    CHECK_EQ(ErrorCode(twice), std::string("not_linked"));
  }
  // Removing the link from the proxy session itself signs out and names
  // the proxy's sign-out.
  {
    CHECK_EQ(link(With(Proxied(kAnnaId, kAnnaMail), "Cookie", anna)).status,
             200);
    const std::string proxy_cookie = CookieOf(f.Me(Proxied(kAnnaId)));
    const HttpResponse r = link(
        With(Proxied(kAnnaId), "Cookie", proxy_cookie), kProxyPeer, "DELETE");
    CHECK_EQ(r.status, 200);
    CHECK(Flag(BodyOf(r), "abgemeldet"));
    CHECK_EQ(BodyOf(r).member_str("weiter"), kLogoutUrl);
    CHECK(Header(r, "Set-Cookie").find("Max-Age=0") != std::string::npos);
  }
  // The access log names the steps, never the identifier or the address.
  {
    std::string log;
    for (const std::string& line : f.gate->LogTail(500))
      log += line + "\n";
    CHECK(log.find("verknuepft") != std::string::npos);
    CHECK(log.find("verknuepfung_geloest") != std::string::npos);
    CHECK(log.find("verknuepfung_geloest:tim") != std::string::npos);
    CHECK(log.find("login_ok_proxy art=proxy") != std::string::npos);
    CHECK(log.find(kKey) == std::string::npos);
    CHECK(log.find(kAnnaId) == std::string::npos);
    CHECK(log.find(kAnnaMail) == std::string::npos);
    CHECK(log.find("tim-id") == std::string::npos);
  }
}

void TestLogout() {
  {
    Fixture f;
    f.AddUser("anna", "nutzer", "geheim2");
    f.AddUser("tim", "nutzer", "geheim3");
    f.LinkUser("anna", kAnnaId);
    // A session the proxy issued: the logout goes on to the proxy's
    // sign-out (the proxy would sign in again otherwise).
    const std::string proxy_cookie = CookieOf(f.Me(Proxied(kAnnaId)));
    const HttpResponse out =
        f.Serve(Req("POST", "/logout", kProxyPeer, {},
                    With(Proxied(kAnnaId), "Cookie", proxy_cookie)));
    CHECK_EQ(out.status, 200);
    CHECK_EQ(BodyOf(out).member_str("weiter"), kLogoutUrl);
    CHECK(Header(out, "Set-Cookie").find("Max-Age=0") != std::string::npos);
    CHECK_EQ(
        f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", proxy_cookie}}))
            .status,
        401);
    // A password session without the proxy: an ordinary logout.
    const std::string anna = f.LoginCookie("anna", "geheim2");
    const HttpResponse plain =
        f.Serve(Req("POST", "/logout", kLan, {}, {{"Cookie", anna}}));
    CHECK_EQ(plain.status, 200);
    CHECK(BodyOf(plain).find("weiter") == nullptr);
    // A password session of a person the proxy would sign in on the next
    // page: on to the sign-out as well.
    const std::string again = f.LoginCookie("anna", "geheim2");
    const HttpResponse via =
        f.Serve(Req("POST", "/logout", kProxyPeer, {},
                    With(Proxied(kAnnaId), "Cookie", again)));
    CHECK_EQ(BodyOf(via).member_str("weiter"), kLogoutUrl);
    // Through the proxy, but that identity is linked to nobody: ordinary.
    const std::string tim = f.LoginCookie("tim", "geheim3");
    const HttpResponse unlinked =
        f.Serve(Req("POST", "/logout", kProxyPeer, {},
                    With(Proxied("tim-id"), "Cookie", tim)));
    CHECK(BodyOf(unlinked).find("weiter") == nullptr);
    // The proxy identity without a session cookie.
    const HttpResponse direct =
        f.Serve(Req("POST", "/logout", kProxyPeer, {}, Proxied(kAnnaId)));
    CHECK_EQ(BodyOf(direct).member_str("weiter"), kLogoutUrl);
  }
  // No proxy-login-logout-url: nothing to go on to.
  {
    Options options;
    options.logout_url.clear();
    Fixture f(options);
    f.AddUser("anna", "nutzer", "geheim2");
    f.LinkUser("anna", kAnnaId);
    const HttpResponse me = f.Me(Proxied(kAnnaId));
    CHECK(ProxyOf(me).find("abmelden_url") == nullptr);
    const HttpResponse out =
        f.Serve(Req("POST", "/logout", kProxyPeer, {},
                    With(Proxied(kAnnaId), "Cookie", CookieOf(me))));
    CHECK_EQ(out.status, 200);
    CHECK(BodyOf(out).find("weiter") == nullptr);
  }
}

// The key never travels on: not to a worker, not to the partner, not with
// a free path.
void TestHeadersDropped() {
  Fixture f;
  f.AddUser("anna", "nutzer", "geheim2");
  f.LinkUser("anna", kAnnaId);
  const auto clean = [&f] {
    return f.last.header("X-Gufo-Proxy-Key").empty() &&
           f.last.header("X-Auth-Request-User").empty() &&
           f.last.header("X-Auth-Request-Email").empty();
  };
  CHECK_EQ(f.Serve(Req("GET", "/health", kProxyPeer, {},
                       Proxied(kAnnaId, kAnnaMail)))
               .status,
           200);
  CHECK(clean());
  CHECK_EQ(f.Serve(Req("GET", "/login/", kProxyPeer, {},
                       Proxied("unknown-id", kAnnaMail)))
               .status,
           200);
  CHECK(clean());
  CHECK_EQ(f.Serve(Req("GET", "/v1/models", kProxyPeer, {},
                       Proxied(kAnnaId, kAnnaMail)))
               .status,
           200);
  CHECK(clean());
  // A client's own copy sent straight to the router goes as well.
  const std::string cookie = f.LoginCookie("anna", "geheim2");
  CHECK_EQ(f.Serve(Req("GET", "/v1/models", kLan, {},
                       {{"Cookie", cookie},
                        {"x-gufo-proxy-key", "guess"},
                        {"X-Auth-Request-User", "someone"}}))
               .status,
           200);
  CHECK(clean());
  CHECK(!f.last.header("Cookie").empty());
}

// The pool partners keep the links in step: matched by account name, the
// newer entry wins, a removed link travels as a tombstone, accounts are
// never created, and nothing but link entries is exchanged.
void TestPartnerSync() {
  const std::string kPool = "pool-secret-for-the-test";
  const std::string kPartnerAddress = "203.0.113.56";
  Options options;
  options.pool_secret = kPool;
  Fixture a(options);
  Fixture b(options);
  std::vector<std::string> sent;  // every body that crossed the pool link
  const auto call_to = [&](Fixture* target) {
    return [&sent, target, kPool, kPartnerAddress](const std::string& body) {
      sent.push_back(body);
      const HttpResponse r = target->Serve(
          Req("POST", "/router/pool/verknuepfungen", kPartnerAddress, body,
              {{"X-Gufo-Pool-Key", kPool}}));
      sent.push_back(r.body);
      auth::FilterReply reply;
      reply.status = r.status;
      reply.body = r.body;
      return reply;
    };
  };
  a.gate->SetLinkPartner("b", call_to(&b));
  b.gate->SetLinkPartner("a", call_to(&a));
  a.AddUser("anna", "nutzer", "geheim-a");
  a.AddUser("tim", "nutzer", "geheim-t");
  b.AddUser("anna", "nutzer", "geheim-b");
  const std::string b_hash = b.store->Find("anna")->hash_hex;
  const auto link = [](Fixture* f, Headers headers,
                       const std::string& method = "POST") {
    return f->Serve(Req(method, "/router/me/verknuepfung", kProxyPeer, {},
                        std::move(headers)));
  };
  // Nothing queued: nothing sent.
  CHECK(a.gate->SyncLinksOnce());
  CHECK(sent.empty());

  // Linked once on A: pushed, valid on B.
  const std::string anna_a = a.LoginCookie("anna", "geheim-a");
  CHECK_EQ(link(&a, With(Proxied(kAnnaId, kAnnaMail), "Cookie", anna_a)).status,
           200);
  CHECK_EQ(b.Me(Proxied(kAnnaId)).status, 401);
  CHECK(a.gate->SyncLinksOnce());
  CHECK_EQ(sent.size(), std::size_t(2));
  {
    const auto owner = b.store->FindByLink(auth::kProxyProvider, kAnnaId);
    CHECK(owner.has_value() && owner->name == "anna");
    CHECK_EQ(owner->ActiveLink()->email, kAnnaMail);
    const HttpResponse me = b.Me(Proxied(kAnnaId));
    CHECK_EQ(me.status, 200);
    CHECK_EQ(BodyOf(me).member_str("name"), std::string("anna"));
  }
  // An account the partner does not have: logged there, not created.
  {
    const std::string tim_a = a.LoginCookie("tim", "geheim-t");
    CHECK_EQ(link(&a, With(Proxied("tim-id"), "Cookie", tim_a)).status, 200);
    CHECK(a.gate->SyncLinksOnce());
    CHECK(!b.store->Find("tim").has_value());
    CHECK(!b.store->FindByLink(auth::kProxyProvider, "tim-id").has_value());
    CHECK_EQ(b.Me(Proxied("tim-id")).status, 401);
    CHECK_EQ(json::parse(sent.back()).member_double("unbekannt", 0), 1.0);
    CHECK_EQ(b.store->List().size(), std::size_t(1));
  }
  // Removed on B: gone on A as well, with the session the proxy issued
  // there; the tombstone keeps a later full exchange from bringing it back.
  {
    const std::string proxy_a = CookieOf(a.Me(Proxied(kAnnaId)));
    CHECK(!proxy_a.empty());
    const std::string anna_b = b.LoginCookie("anna", "geheim-b");
    CHECK_EQ(link(&b, {{"Cookie", anna_b}}, "DELETE").status, 200);
    CHECK(a.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
    CHECK(b.gate->SyncLinksOnce());
    CHECK(!a.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
    CHECK_EQ(a.Me(Proxied(kAnnaId)).status, 401);
    CHECK_EQ(a.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", proxy_a}}))
                 .status,
             401);
    // The password session on A is untouched.
    CHECK_EQ(a.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", anna_a}}))
                 .status,
             200);
    for (Fixture* f : {&a, &b, &a}) {
      f->gate->RequestLinkSync();
      CHECK(f->gate->SyncLinksOnce());
    }
    CHECK(!a.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
    CHECK(!b.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
    // The tombstone holds neither identifier nor address.
    CHECK(ReadFile(a.store->path()).find(kAnnaId) == std::string::npos);
    CHECK(ReadFile(a.store->path()).find(kAnnaMail) == std::string::npos);
    CHECK(ReadFile(b.store->path()).find(kAnnaId) == std::string::npos);
    CHECK(ReadFile(a.store->path()).find("\"geloest\"") != std::string::npos);
    // Linked again (on B this time): newer than the tombstone, valid on A.
    CHECK_EQ(
        link(&b, With(Proxied(kAnnaId, kAnnaMail), "Cookie", anna_b)).status,
        200);
    CHECK(b.gate->SyncLinksOnce());
    CHECK_EQ(a.Me(Proxied(kAnnaId)).status, 200);
  }
  // Only link entries cross: no password, no token, no rights.
  CHECK_EQ(b.store->Find("anna")->hash_hex, b_hash);
  CHECK(a.store->Find("anna")->hash_hex != b_hash);
  for (const std::string& body : sent) {
    CHECK(body.find("hash") == std::string::npos);
    CHECK(body.find("passwort") == std::string::npos);
    CHECK(body.find("token") == std::string::npos);
    CHECK(body.find("rechte") == std::string::npos);
    CHECK(body.find("sitzung") == std::string::npos);
  }
  // The endpoint is the partner's alone.
  {
    const std::string body = R"({"voll": true, "eintraege": []})";
    CHECK_EQ(a.Serve(Req("POST", "/router/pool/verknuepfungen", kLan, body))
                 .status,
             404);
    CHECK_EQ(a.Serve(Req("POST", "/router/pool/verknuepfungen", kLan, body,
                         {{"Cookie", anna_a}}))
                 .status,
             404);
    CHECK_EQ(a.Serve(Req("POST", "/router/pool/verknuepfungen", kProxyPeer,
                         body))
                 .status,
             404);
    CHECK_EQ(a.Serve(Req("POST", "/router/pool/verknuepfungen", kPartnerAddress,
                         body, {{"X-Gufo-Pool-Key", "wrong"}}))
                 .status,
             404);
    // A user the partner relays is not the partner router.
    CHECK_EQ(a.Serve(Req("POST", "/router/pool/verknuepfungen", kPartnerAddress,
                         body,
                         {{"X-Gufo-Pool-Key", kPool}, {"X-Gufo-User", "anna"}}))
                 .status,
             404);
    CHECK_EQ(a.Serve(Req("GET", "/router/pool/verknuepfungen", kPartnerAddress,
                         {}, {{"X-Gufo-Pool-Key", kPool}}))
                 .status,
             405);
    CHECK_EQ(a.Serve(Req("POST", "/router/pool/verknuepfungen", kPartnerAddress,
                         "kein json", {{"X-Gufo-Pool-Key", kPool}}))
                 .status,
             400);
  }
  // The access log names the exchange, never an identifier.
  {
    std::string log;
    for (Fixture* f : {&a, &b})
      for (const std::string& line : f->gate->LogTail(500))
        log += line + "\n";
    CHECK(log.find("verknuepfung_abgleich:") != std::string::npos);
    CHECK(log.find(kAnnaId) == std::string::npos);
    CHECK(log.find("tim-id") == std::string::npos);
    CHECK(log.find(kAnnaMail) == std::string::npos);
  }
}

void TestMergeRules() {
  const auto dir = TempDir();
  std::string error;
  auth::UserStore store(dir / "nutzer.json", kTestRounds);
  for (const char* name : {"anna", "tim"}) {
    auth::User user;
    user.name = name;
    CHECK(store.Put(user, &error));
  }
  const auto record = [](std::string name, std::string id, long long ms,
                         bool removed = false) {
    auth::LinkRecord r;
    r.name = std::move(name);
    r.link.kennung = std::move(id);
    r.link.geaendert_ms = ms;
    r.link.geloest = removed;
    r.link.seit = removed ? 0 : 5;
    return r;
  };
  std::vector<auth::LinkRecord> changed;
  std::vector<std::string> unknown;
  // A new entry is taken; an unknown account is named, not created.
  CHECK(store.MergeLinks({record("anna", "id-1", 2000),
                          record("eva", "id-9", 2000)},
                         &changed, &unknown, &error));
  CHECK_EQ(changed.size(), std::size_t(1));
  CHECK_EQ(unknown.size(), std::size_t(1));
  CHECK_EQ(unknown[0], std::string("eva"));
  CHECK(!store.Find("eva").has_value());
  CHECK_EQ(store.FindByLink("proxy", "id-1")->name, std::string("anna"));
  // Older or equal: ignored. Newer: wins.
  CHECK(store.MergeLinks({record("anna", "id-2", 1500)}, &changed, &unknown,
                         &error));
  CHECK(changed.empty());
  CHECK(store.MergeLinks({record("anna", "id-1", 2000)}, &changed, &unknown,
                         &error));
  CHECK(changed.empty());
  CHECK(store.MergeLinks({record("anna", "", 1999, true)}, &changed, &unknown,
                         &error));
  CHECK(changed.empty());
  CHECK(store.FindByLink("proxy", "id-1").has_value());
  CHECK(store.MergeLinks({record("anna", "id-2", 2500)}, &changed, &unknown,
                         &error));
  CHECK_EQ(changed.size(), std::size_t(1));
  CHECK(!store.FindByLink("proxy", "id-1").has_value());
  CHECK_EQ(store.FindByLink("proxy", "id-2")->name, std::string("anna"));
  // At the same time the tombstone wins.
  CHECK(store.MergeLinks({record("anna", "", 2500, true)}, &changed, &unknown,
                         &error));
  CHECK_EQ(changed.size(), std::size_t(1));
  CHECK(!store.FindByLink("proxy", "id-2").has_value());
  CHECK(store.Find("anna")->ActiveLink() == nullptr);
  // An older link does not come back over the tombstone; a newer one does.
  CHECK(store.MergeLinks({record("anna", "id-2", 2400)}, &changed, &unknown,
                         &error));
  CHECK(changed.empty());
  CHECK(store.MergeLinks({record("anna", "id-3", 3000)}, &changed, &unknown,
                         &error));
  CHECK_EQ(store.FindByLink("proxy", "id-3")->name, std::string("anna"));
  // One identifier, one account: an older claim of another account is
  // refused, a newer one moves it and leaves a tombstone.
  CHECK(store.MergeLinks({record("tim", "id-3", 2900)}, &changed, &unknown,
                         &error));
  CHECK(changed.empty());
  CHECK_EQ(store.FindByLink("proxy", "id-3")->name, std::string("anna"));
  CHECK(store.MergeLinks({record("tim", "id-3", 3100)}, &changed, &unknown,
                         &error));
  CHECK_EQ(changed.size(), std::size_t(2));
  CHECK_EQ(store.FindByLink("proxy", "id-3")->name, std::string("tim"));
  CHECK(store.Find("anna")->ActiveLink() == nullptr);
  CHECK_EQ(store.Find("anna")->verknuepfungen.size(), std::size_t(1));
  // A local link after a tombstone is newer than it, whatever the clock.
  {
    auth::ExternalLink link;
    link.kennung = "id-4";
    link.geaendert_ms = 1;  // a clock far behind
    CHECK(store.Link("anna", link, &error));
    CHECK(store.Find("anna")->ActiveLink()->geaendert_ms > 3100);
    std::string code;
    const long long linked_ms = store.Find("anna")->ActiveLink()->geaendert_ms;
    CHECK(store.Unlink("anna", "proxy", &error, &code));
    CHECK(store.LinkRecords("anna")[0].link.geaendert_ms > linked_ms);
    CHECK(store.LinkRecords("anna")[0].link.geloest);
  }
  // It all survives a reload, tombstones included.
  {
    auth::UserStore again(dir / "nutzer.json", kTestRounds);
    CHECK(again.Load(&error));
    CHECK_EQ(again.FindByLink("proxy", "id-3")->name, std::string("tim"));
    CHECK_EQ(again.LinkRecords().size(), std::size_t(2));
    CHECK(again.LinkRecords("anna")[0].link.geloest);
    CHECK(again.Find("anna")->ActiveLink() == nullptr);
    CHECK(!Flag(again.Find("anna")->PublicJson(), "verknuepft"));
  }
  // What the wire format refuses.
  {
    const json::Value list = json::parse(R"([
      {"name": "anna", "anbieter": "proxy", "kennung": "ok", "geaendert_ms": 5},
      {"name": "Bad Name", "anbieter": "proxy", "kennung": "x"},
      {"name": "anna", "anbieter": "proxy", "kennung": ""},
      {"name": "anna", "anbieter": "", "kennung": "x"},
      {"name": "anna", "anbieter": "proxy", "kennung": "", "geloest": true},
      7, "text"])");
    const auto records = auth::UserStore::LinkRecordsFromJson(list);
    CHECK_EQ(records.size(), std::size_t(2));
    CHECK(auth::UserStore::LinkRecordsFromJson(json::Value::object()).empty());
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void TestSyncFailures() {
  Options options;
  options.pool_secret = "pool-secret-for-the-test";
  // Not reachable: owed, and done when the partner is back.
  {
    Fixture f(options);
    f.AddUser("anna", "nutzer", "geheim2");
    int calls = 0;
    bool up = false;
    f.gate->SetLinkPartner("b", [&](const std::string&) {
      ++calls;
      auth::FilterReply reply;
      if (up) {
        reply.status = 200;
        reply.body = R"({"ok": true, "eintraege": []})";
      } else {
        reply.error = "connect failed";
      }
      return reply;
    });
    f.gate->RequestLinkSync();
    CHECK(!f.gate->SyncLinksOnce());
    CHECK(f.gate->LinkSyncDue());
    CHECK(Flag(f.gate->LinkSyncStatus(), "offen"));
    up = true;
    f.gate->RequestLinkSync();
    CHECK(f.gate->SyncLinksOnce());
    CHECK(!f.gate->LinkSyncDue());
    CHECK(!Flag(f.gate->LinkSyncStatus(), "offen"));
    CHECK_EQ(calls, 2);
  }
  // A partner without the exchange (an older build): asked once.
  {
    Fixture f(options);
    f.AddUser("anna", "nutzer", "geheim2");
    int calls = 0;
    f.gate->SetLinkPartner("b", [&](const std::string&) {
      ++calls;
      auth::FilterReply reply;
      reply.status = 404;
      return reply;
    });
    f.gate->RequestLinkSync();
    CHECK(!f.gate->SyncLinksOnce());
    CHECK(Flag(f.gate->LinkSyncStatus(), "partner_ohne_abgleich"));
    CHECK(!f.gate->LinkSyncDue());
    f.gate->RequestLinkSync();
    f.LinkUser("anna", kAnnaId);
    CHECK(f.gate->SyncLinksOnce());
    CHECK_EQ(calls, 1);
  }
  // No partner: nothing to do.
  {
    Fixture f(options);
    f.gate->RequestLinkSync();
    CHECK(f.gate->SyncLinksOnce());
    CHECK(!f.gate->LinkSyncDue());
  }
}

// POST /router/verknuepfung/aufloesen: for a program on this machine.
void TestResolve() {
  const auto resolve = [](Fixture* f, const std::string& id,
                          const std::string& client = kProxyPeer,
                          Headers headers = {}) {
    json::Value body = json::Value::object();
    body["kennung"] = id;
    return f->Serve(Req("POST", "/router/verknuepfung/aufloesen", client,
                        body.dump(), std::move(headers)));
  };
  {
    Fixture f;
    f.AddUser("chef", "admin", "geheim1");
    f.AddUser("anna", "nutzer", "geheim2");
    f.AddUser("robot", "dienst", "");
    f.LinkUser("anna", kAnnaId, kAnnaMail);
    f.LinkUser("robot", "robot-id");
    // The machine itself, directly.
    {
      const HttpResponse r = resolve(&f, kAnnaId);
      CHECK_EQ(r.status, 200);
      const json::Value body = BodyOf(r);
      CHECK(Flag(body, "linked"));
      CHECK_EQ(body.member_str("name"), std::string("anna"));
      CHECK_EQ(body.member_str("rolle"), std::string("nutzer"));
      CHECK(!Flag(body, "gesperrt"));
      CHECK(Flag(body, "anmeldung"));
      CHECK(r.body.find(kAnnaMail) == std::string::npos);
      CHECK_EQ(resolve(&f, " " + kAnnaId + " ", "::1").status, 200);
    }
    {
      const HttpResponse r = resolve(&f, "unknown-id");
      CHECK_EQ(r.status, 200);
      CHECK(!Flag(BodyOf(r), "linked"));
      CHECK(BodyOf(r).find("name") == nullptr);
    }
    {
      const json::Value body = BodyOf(resolve(&f, "robot-id"));
      CHECK(Flag(body, "linked"));
      CHECK(!Flag(body, "anmeldung"));
    }
    // Never for anyone else: the LAN, a signed-in admin from the LAN.
    CHECK_EQ(resolve(&f, kAnnaId, kLan).status, 404);
    const std::string chef = f.LoginCookie("chef", "geheim1");
    CHECK_EQ(resolve(&f, kAnnaId, kLan, {{"Cookie", chef}}).status, 404);
    // Never for a request a proxy forwarded, key or not.
    for (const char* forwarded :
         {"X-Forwarded-For", "Forwarded", "X-Real-IP", "X-Forwarded-Host",
          "X-Forwarded-Proto", "Via"}) {
      CHECK_EQ(resolve(&f, kAnnaId, kProxyPeer, {{forwarded, "203.0.113.9"}})
                   .status,
               404);
      CHECK_EQ(resolve(&f, kAnnaId, kProxyPeer,
                       With(Proxied(""), forwarded, "203.0.113.9"))
                   .status,
               404);
    }
    // The shape of the request.
    CHECK_EQ(f.Serve(Req("GET", "/router/verknuepfung/aufloesen", kProxyPeer))
                 .status,
             405);
    CHECK_EQ(f.Serve(Req("POST", "/router/verknuepfung/aufloesen", kProxyPeer,
                         R"({"kennung": "x"})",
                         {{"Content-Type", "text/plain"}}))
                 .status,
             415);
    CHECK_EQ(resolve(&f, "").status, 400);
    CHECK_EQ(resolve(&f, std::string(auth::kProxyIdMaxLength + 1, 'a')).status,
             400);
    CHECK_EQ(f.Serve(Req("POST", "/router/verknuepfung/aufloesen", kProxyPeer,
                         "kein json"))
                 .status,
             400);
    // A web page in a browser on this machine cannot ask.
    {
      const HttpResponse r =
          resolve(&f, kAnnaId, kProxyPeer,
                  {{"Origin", "https://evil.example.org"},
                   {"Host", "127.0.0.1:8081"}});
      CHECK_EQ(r.status, 403);
      CHECK_EQ(ErrorCode(r), std::string("csrf_rejected"));
    }
    // A blocked account is named as blocked.
    {
      auth::User anna = *f.store->Find("anna");
      anna.gesperrt = true;
      std::string error;
      CHECK(f.store->Put(anna, &error));
      const json::Value body = BodyOf(resolve(&f, kAnnaId));
      CHECK(Flag(body, "linked"));
      CHECK(Flag(body, "gesperrt"));
      CHECK(!Flag(body, "anmeldung"));
    }
    // A lookup leaves no line in the access log (only the refused
    // cross-site try above does), and never the identifier.
    {
      int lines = 0;
      for (const std::string& line : f.gate->LogTail(500)) {
        CHECK(line.find(kAnnaId) == std::string::npos);
        if (line.find("aufloesen") != std::string::npos) {
          ++lines;
          CHECK(line.find("csrf_rejected") != std::string::npos);
        }
      }
      CHECK_EQ(lines, 1);
    }
  }
  // With the proxy key from a listed peer that is not this machine.
  {
    Options options;
    options.peers = kLan;
    Fixture f(options);
    f.AddUser("anna", "nutzer", "geheim2");
    f.LinkUser("anna", kAnnaId);
    CHECK_EQ(resolve(&f, kAnnaId, kLan, Proxied("")).status, 200);
    CHECK_EQ(resolve(&f, kAnnaId, kLan, Proxied("", {}, kKey + "x")).status,
             404);
    CHECK_EQ(resolve(&f, kAnnaId, kLan).status, 404);
    CHECK_EQ(resolve(&f, kAnnaId, "203.0.113.99", Proxied("")).status, 404);
  }
  // proxy-login = off: the machine itself may still ask (links may come
  // from the partner); auth = off has no accounts.
  {
    Options options;
    options.on = false;
    Fixture f(options);
    f.AddUser("anna", "nutzer", "geheim2");
    f.LinkUser("anna", kAnnaId);
    CHECK_EQ(resolve(&f, kAnnaId).status, 200);
    CHECK_EQ(resolve(&f, kAnnaId, kLan, Proxied("")).status, 404);
    options.mode = auth::Mode::kOff;
    Fixture off(options);
    CHECK_EQ(resolve(&off, kAnnaId).status, 404);
  }
}

// proxy-login-admins: off (the default) leaves admin accounts out of the
// pass-through, on signs them in like everyone else.
void TestAdminExempt() {
  const auto resolve = [](Fixture* f, const std::string& id) {
    json::Value body = json::Value::object();
    body["kennung"] = id;
    return BodyOf(f->Serve(Req("POST", "/router/verknuepfung/aufloesen",
                               kProxyPeer, body.dump())));
  };
  // Off: the default.
  {
    Fixture f;
    CHECK(!f.gate->settings().proxy_login_admins);
    f.AddUser("chef", "admin", "geheim1");
    f.AddUser("anna", "nutzer", "geheim2");
    f.LinkUser("chef", "chef-id", "chef@example.org");
    f.LinkUser("anna", kAnnaId, kAnnaMail);

    // The admin's identity is not passed through: no account, no session,
    // the ordinary 401 or login page, and the reason for the login page.
    const HttpResponse me = f.Me(Proxied("chef-id", "chef@example.org"));
    CHECK_EQ(me.status, 401);
    CHECK(Header(me, "Set-Cookie").empty());
    const json::Value proxy = ProxyOf(me);
    CHECK(Flag(proxy, "aktiv"));
    CHECK(Flag(proxy, "kopfzeilen"));
    CHECK(Flag(proxy, "admin_ausgenommen"));
    CHECK(!Flag(proxy, "admins"));
    CHECK(!Flag(proxy, "sitzung"));
    CHECK_EQ(proxy.member_str("kopfzeilen_konto"), std::string("anderes"));
    CHECK(me.body.find("chef-id") == std::string::npos);
    CHECK_EQ(f.Serve(Req("GET", "/chat/", kProxyPeer, {}, Proxied("chef-id")))
                 .status,
             302);
    // The admin pages and the user API stay hidden, as for everyone who
    // is not an admin.
    CHECK_EQ(f.Serve(Req("GET", "/verwaltung/", kProxyPeer, {},
                         Proxied("chef-id")))
                 .status,
             404);
    CHECK_EQ(f.Serve(Req("GET", "/router/users", kProxyPeer, {},
                         Proxied("chef-id")))
                 .status,
             404);
    CHECK_EQ(f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                         R"({"model": "m"})", Proxied("chef-id")))
                 .status,
             401);
    CHECK(f.seen.empty());

    // Everyone else is passed through as before, without the mark.
    const HttpResponse anna = f.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(anna.status, 200);
    CHECK_EQ(BodyOf(anna).member_str("name"), std::string("anna"));
    CHECK_EQ(BodyOf(anna).member_str("quelle"), std::string("proxy"));
    CHECK(!Header(anna, "Set-Cookie").empty());
    CHECK(ProxyOf(anna).find("admin_ausgenommen") == nullptr);
    CHECK(ProxyOf(f.Me(Proxied("free-id"))).find("admin_ausgenommen") ==
          nullptr);

    // The gufo password still signs the admin in, also through the proxy;
    // the page then knows the link is the admin's own and without effect.
    const std::string cookie = f.LoginCookie("chef", "geheim1");
    const HttpResponse own =
        f.Me(With(Proxied("chef-id"), "Cookie", cookie));
    CHECK_EQ(own.status, 200);
    CHECK_EQ(BodyOf(own).member_str("name"), std::string("chef"));
    CHECK_EQ(BodyOf(own).member_str("quelle"), std::string("cookie"));
    CHECK(Flag(ProxyOf(own), "verknuepft"));
    CHECK(Flag(ProxyOf(own), "admin_ausgenommen"));
    CHECK_EQ(ProxyOf(own).member_str("kopfzeilen_konto"),
             std::string("eigenes"));
    CHECK_EQ(f.Serve(Req("GET", "/router/users", kProxyPeer, {},
                         With(Proxied("chef-id"), "Cookie", cookie)))
                 .status,
             200);
    // The logout of that password session goes nowhere: the proxy would
    // not sign the admin in again.
    const HttpResponse out =
        f.Serve(Req("POST", "/logout", kProxyPeer, {},
                    With(Proxied("chef-id"), "Cookie", cookie)));
    CHECK_EQ(out.status, 200);
    CHECK(BodyOf(out).find("weiter") == nullptr);

    // The lookup: not linked, no name, and the reason.
    {
      const json::Value body = resolve(&f, "chef-id");
      CHECK(!Flag(body, "linked"));
      CHECK(Flag(body, "admin_ausgenommen"));
      CHECK(body.find("name") == nullptr);
      CHECK(body.find("rolle") == nullptr);
      CHECK(body.find("gesperrt") == nullptr);
      CHECK(body.find("anmeldung") == nullptr);
      const json::Value other = resolve(&f, kAnnaId);
      CHECK(Flag(other, "linked"));
      CHECK(Flag(other, "anmeldung"));
      CHECK(other.find("admin_ausgenommen") == nullptr);
      CHECK(resolve(&f, "free-id").find("admin_ausgenommen") == nullptr);
    }
  }
  // Off: an admin may still link (a later proxy-login-admins = on needs no
  // new link); the answer says that the link signs nobody in.
  {
    Fixture f;
    f.AddUser("chef", "admin", "geheim1");
    f.AddUser("anna", "nutzer", "geheim2");
    const std::string chef = f.LoginCookie("chef", "geheim1");
    const HttpResponse link =
        f.Serve(Req("POST", "/router/me/verknuepfung", kProxyPeer, {},
                    With(Proxied("chef-id", "chef@example.org"), "Cookie",
                         chef)));
    CHECK_EQ(link.status, 200);
    CHECK(Flag(BodyOf(link), "verknuepft"));
    CHECK(Flag(BodyOf(link), "admin_ausgenommen"));
    CHECK(f.store->Find("chef")->ActiveLink() != nullptr);
    CHECK_EQ(f.Me(Proxied("chef-id")).status, 401);
    const std::string anna = f.LoginCookie("anna", "geheim2");
    const HttpResponse plain =
        f.Serve(Req("POST", "/router/me/verknuepfung", kProxyPeer, {},
                    With(Proxied(kAnnaId), "Cookie", anna)));
    CHECK_EQ(plain.status, 200);
    CHECK(BodyOf(plain).find("admin_ausgenommen") == nullptr);
    // The user list names the setting.
    const HttpResponse users = f.Serve(
        Req("GET", "/router/users", kLan, {}, {{"Cookie", chef}}));
    CHECK_EQ(users.status, 200);
    CHECK(BodyOf(users).find("proxy_login_admins") != nullptr);
    CHECK(!Flag(BodyOf(users), "proxy_login_admins"));
  }
  // Off: a role change ends the session the proxy login issued, and the
  // way back to an ordinary account opens the pass-through again.
  {
    Fixture f;
    f.AddUser("chef", "admin", "geheim1");
    f.AddUser("anna", "nutzer", "geheim2");
    f.LinkUser("anna", kAnnaId, kAnnaMail);
    const HttpResponse before = f.Me(Proxied(kAnnaId));
    CHECK_EQ(before.status, 200);
    const std::string proxy_cookie = CookieOf(before);
    const std::string password_cookie = f.LoginCookie("anna", "geheim2");
    CHECK_EQ(f.Me(With(Proxied(kAnnaId), "Cookie", proxy_cookie)).status, 200);
    auth::User anna = *f.store->Find("anna");
    anna.rolle = "admin";
    std::string error;
    CHECK(f.store->Put(anna, &error));
    // The proxy session is gone, with and without the headers.
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {},
                         {{"Cookie", proxy_cookie}}))
                 .status,
             401);
    const HttpResponse again =
        f.Me(With(Proxied(kAnnaId), "Cookie", proxy_cookie));
    CHECK_EQ(again.status, 401);
    CHECK(Header(again, "Set-Cookie").empty());
    CHECK(Flag(ProxyOf(again), "admin_ausgenommen"));
    CHECK_EQ(f.Serve(Req("GET", "/router/users", kLan, {},
                         {{"Cookie", proxy_cookie}}))
                 .status,
             404);
    // The password session is the new admin's own and stays.
    const HttpResponse own = f.Serve(
        Req("GET", "/router/me", kLan, {}, {{"Cookie", password_cookie}}));
    CHECK_EQ(own.status, 200);
    CHECK_EQ(BodyOf(own).member_str("rolle"), std::string("admin"));
    // The link survived; back to an ordinary account it counts again, but
    // the ended session does not come back.
    CHECK(f.store->Find("anna")->ActiveLink() != nullptr);
    anna = *f.store->Find("anna");
    anna.rolle = "nutzer";
    CHECK(f.store->Put(anna, &error));
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {},
                         {{"Cookie", proxy_cookie}}))
                 .status,
             401);
    CHECK_EQ(f.Me(Proxied(kAnnaId)).status, 200);
  }
  // On: a linked admin is signed in like everyone else.
  {
    Options options;
    options.admins = true;
    Fixture f(options);
    CHECK(f.gate->settings().proxy_login_admins);
    f.AddUser("chef", "admin", "geheim1");
    f.AddUser("anna", "nutzer", "geheim2");
    f.LinkUser("chef", "chef-id");
    f.LinkUser("anna", kAnnaId);
    const HttpResponse me = f.Me(Proxied("chef-id"));
    CHECK_EQ(me.status, 200);
    CHECK_EQ(BodyOf(me).member_str("name"), std::string("chef"));
    CHECK_EQ(BodyOf(me).member_str("rolle"), std::string("admin"));
    CHECK_EQ(BodyOf(me).member_str("quelle"), std::string("proxy"));
    CHECK(Flag(ProxyOf(me), "admins"));
    CHECK(ProxyOf(me).find("admin_ausgenommen") == nullptr);
    const std::string cookie = CookieOf(me);
    CHECK(!cookie.empty());
    CHECK_EQ(f.Serve(Req("GET", "/router/users", kProxyPeer, {},
                         With(Proxied("chef-id"), "Cookie", cookie)))
                 .status,
             200);
    CHECK_EQ(f.Serve(Req("GET", "/router/users", kLan, {},
                         {{"Cookie", cookie}}))
                 .status,
             404);
    const json::Value body = resolve(&f, "chef-id");
    CHECK(Flag(body, "linked"));
    CHECK_EQ(body.member_str("name"), std::string("chef"));
    CHECK_EQ(body.member_str("rolle"), std::string("admin"));
    CHECK(Flag(body, "anmeldung"));
    CHECK(body.find("admin_ausgenommen") == nullptr);
    // A role change ends nothing here.
    auth::User anna = *f.store->Find("anna");
    const std::string anna_cookie = CookieOf(f.Me(Proxied(kAnnaId)));
    anna.rolle = "admin";
    std::string error;
    CHECK(f.store->Put(anna, &error));
    CHECK_EQ(f.Me(With(Proxied(kAnnaId), "Cookie", anna_cookie)).status, 200);
    const HttpResponse link_answer =
        f.Serve(Req("POST", "/logout", kProxyPeer, {}, Proxied("chef-id")));
    CHECK_EQ(BodyOf(link_answer).member_str("weiter"), kLogoutUrl);
  }
  // The setting is read whether or not proxy login itself is on: the
  // lookup on a router with proxy-login = off leaves admins out too.
  {
    Options options;
    options.on = false;
    Fixture f(options);
    f.AddUser("chef", "admin", "geheim1");
    f.LinkUser("chef", "chef-id");
    CHECK(!Flag(resolve(&f, "chef-id"), "linked"));
    CHECK(Flag(resolve(&f, "chef-id"), "admin_ausgenommen"));
    options.admins = true;
    Fixture on(options);
    on.AddUser("chef", "admin", "geheim1");
    on.LinkUser("chef", "chef-id");
    CHECK(Flag(resolve(&on, "chef-id"), "linked"));
  }
}

// ---------------------------------------------------------------------------
// Automatic accounts (proxy-login-auto-create)

Options AutoOptions() {
  Options options;
  options.auto_create = true;
  return options;
}

HttpResponse Page(Fixture* f, Headers headers,
                  const std::string& path = "/chat/") {
  return f->Serve(Req("GET", path, kProxyPeer, {}, std::move(headers)));
}

std::vector<json::Value> QueueLines(const Fixture& f) {
  std::vector<json::Value> out;
  std::ifstream in(f.store->dir() / auth::kProxyAutoQueueFile,
                   std::ios::binary);
  std::string line;
  while (std::getline(in, line))
    if (!line.empty())
      out.push_back(json::parse(line));
  return out;
}

json::Value AutoOf(const HttpResponse& users) {
  const json::Value body = BodyOf(users);
  if (const json::Value* a = body.find("proxy_login_auto");
      a != nullptr && a->is_object())
    return *a;
  return json::Value::object();
}

void TestAutoNames() {
  const auto name = [](const char* email, const char* id) {
    return auth::UserStore::AutoNameOf(email, id);
  };
  CHECK_EQ(name("Max.Mustermann+spam@example.org", "1"),
           std::string("max.mustermann"));
  CHECK_EQ(name("", "108234567890123456789"), std::string("gast"));
  CHECK_EQ(name("", "someone@example.org"), std::string("someone"));
  CHECK_EQ(name("admin@example.org", "1"), std::string("gast"));
  CHECK_EQ(name("Administrator@example.org", "1"), std::string("gast"));
  CHECK_EQ(name("lokal@example.org", "1"), std::string("gast"));
  CHECK_EQ(name("partner@example.org", "1"), std::string("gast"));
  CHECK_EQ(name("...@example.org", "1"), std::string("gast"));
  CHECK_EQ(name("@example.org", "1"), std::string("gast"));
  CHECK_EQ(name("12345@example.org", "1"), std::string("gast"));
  CHECK_EQ(name("j\xC3\xBCrgen m@example.org", "1"), std::string("j-rgen-m"));
  CHECK_EQ(name("a__b..c--d@example.org", "1"), std::string("a_b.c-d"));
  CHECK_EQ(name("  Tim_2@example.org ", "1"), std::string("tim_2"));
  const std::string longname =
      name("a.very.long.address.that.never.ends.at.all@example.org", "1");
  CHECK(longname.size() <= 24);
  for (const char* email :
       {"Max.Mustermann+spam@example.org", "x@example.org", "<script>@x",
        "a.very.long.address.that.never.ends.at.all@example.org", "",
        "\x01\x02@example.org", "UPPER@example.org"})
    CHECK(auth::IsValidName(name(email, "id")));
}

void TestAutoCreate() {
  // No admin yet: nobody could look after the account, none is made.
  {
    Fixture f(AutoOptions());
    CHECK(f.warnings.empty());
    CHECK(f.gate->settings().proxy_login_auto_create);
    CHECK_EQ(f.Me(Proxied(kAnnaId, kAnnaMail)).status, 401);
    CHECK(f.store->empty());
  }
  Fixture f(AutoOptions());
  f.AddUser("chef", "admin", "geheim1");
  // The first page of a sign-in without an account: the account is made,
  // linked and signed in.
  const HttpResponse first = Page(&f, Proxied(kAnnaId, kAnnaMail));
  CHECK_EQ(first.status, 200);
  CHECK(CookieOf(first).starts_with("gufo_sitzung=s"));
  {
    const auto anna = f.store->Find("anna");
    CHECK(anna.has_value());
    if (!anna.has_value())
      return;
    CHECK_EQ(anna->rolle, std::string("nutzer"));
    CHECK(anna->hash_hex.empty());
    CHECK(anna->token.empty());
    CHECK(anna->automatic());
    CHECK(!anna->auto_partner);
    CHECK(!anna->gesperrt);
    CHECK_EQ(anna->rechte.bereiche.size(), std::size_t(1));
    CHECK_EQ(anna->rechte.bereiche.front(), std::string("text"));
    CHECK(anna->rechte.modelle.empty());
    CHECK_EQ(anna->rechte.tageslimit, 20LL);
    CHECK(!anna->rechte.pool);
    CHECK(anna->rechte.FilterOn("nutzer"));
    CHECK(anna->ActiveLink() != nullptr);
    CHECK_EQ(anna->ActiveLink()->kennung, kAnnaId);
    CHECK_EQ(anna->ActiveLink()->email, kAnnaMail);
  }
  // The second visit is the same account, nothing new.
  {
    const HttpResponse me = f.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(me.status, 200);
    CHECK_EQ(BodyOf(me).member_str("name"), std::string("anna"));
    CHECK_EQ(BodyOf(me).member_str("rolle"), std::string("nutzer"));
    CHECK_EQ(BodyOf(me).member_str("quelle"), std::string("proxy"));
    CHECK(Flag(ProxyOf(me), "automatisch"));
    CHECK(ProxyOf(me).find("passwort") != nullptr);
    CHECK(!Flag(ProxyOf(me), "passwort"));
    CHECK(Flag(ProxyOf(me), "auto"));
    CHECK(ProxyOf(me).find("anbieter_name") == nullptr);
    CHECK(Flag(ProxyOf(me), "verknuepft"));
    CHECK_EQ(Page(&f, Proxied(kAnnaId, kAnnaMail)).status, 200);
    CHECK_EQ(f.store->List().size(), std::size_t(2));
    // The session of the first answer, through the proxy; straight to
    // the router it is nothing.
    const HttpResponse again =
        f.Me(With(Proxied(kAnnaId), "Cookie", CookieOf(first)));
    CHECK_EQ(again.status, 200);
    CHECK_EQ(BodyOf(again).member_str("name"), std::string("anna"));
    CHECK_EQ(BodyOf(again).member_str("quelle"), std::string("cookie"));
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {},
                         {{"Cookie", CookieOf(first)}}))
                 .status,
             401);
  }
  // One queue line per account, with the whole address for the notifier.
  {
    const std::vector<json::Value> lines = QueueLines(f);
    CHECK_EQ(lines.size(), std::size_t(1));
    if (!lines.empty()) {
      CHECK_EQ(lines[0].member_str("name"), std::string("anna"));
      CHECK_EQ(lines[0].member_str("rolle"), std::string("nutzer"));
      CHECK_EQ(lines[0].member_str("email"), kAnnaMail);
      CHECK_EQ(lines[0].member_str("quelle"), std::string("proxy"));
      CHECK(!lines[0].member_str("id").empty());
      CHECK(lines[0].find("rechte") != nullptr);
      CHECK(lines[0].find("kennung") == nullptr);
    }
    // The access log holds neither the identifier nor the address.
    const std::string log = ReadFile(f.gate->log_file());
    CHECK(log.find("nutzer_auto_angelegt:anna") != std::string::npos);
    CHECK(log.find(kAnnaId) == std::string::npos);
    CHECK(log.find(kAnnaMail) == std::string::npos);
    CHECK(log.find(kKey) == std::string::npos);
    // The registry of the users file holds a hash, never the identifier.
    const json::Value doc = json::parse(ReadFile(f.store->path()));
    const json::Value* made = doc.find("auto_angelegt");
    CHECK(made != nullptr && made->is_array() && made->items().size() == 1);
    if (made != nullptr && made->is_array() && !made->items().empty()) {
      CHECK_EQ(made->items()[0].member_str("kennung_sha256"),
               auth::UserStore::AutoHashOf(auth::kProxyProvider, kAnnaId));
      CHECK_EQ(made->items()[0].member_str("name"), std::string("anna"));
      CHECK(made->items()[0].dump().find(kAnnaId) == std::string::npos);
    }
  }
  // No password: no password login, and the account cannot set one itself.
  {
    for (const char* pw : {"", "anna", "geheim1", "    "}) {
      json::Value body = json::Value::object();
      body["name"] = "anna";
      body["passwort"] = pw;
      CHECK(f.Serve(Req("POST", "/login", kLan, body.dump())).status != 200);
    }
    const HttpResponse change = f.Serve(
        Req("POST", "/router/me/passwort", kProxyPeer,
            R"({"alt": "", "neu": "ein-neues-passwort"})",
            With(Proxied(kAnnaId), "Cookie", CookieOf(first))));
    CHECK(change.status == 400 || change.status == 401 ||
          change.status == 403);
    CHECK(change.status != 200);
    CHECK(f.store->Find("anna")->hash_hex.empty());
  }
  // The limited rights: chat, nothing else.
  {
    const HttpResponse chat =
        f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                    R"({"model": "m", "messages": []})",
                    Proxied(kAnnaId, kAnnaMail)));
    CHECK_EQ(chat.status, 200);
    CHECK_EQ(f.last.header("X-Gufo-User"), std::string("anna"));
    CHECK(f.last.header("X-Gufo-Rights").find("rolle=nutzer") !=
          std::string::npos);
    CHECK(f.last.header("X-Gufo-Rights").find("pool=aus") !=
          std::string::npos);
    CHECK_EQ(f.Serve(Req("POST", "/v1/images/generations", kProxyPeer,
                         R"({"model": "m", "prompt": "ein haus"})",
                         Proxied(kAnnaId)))
                 .status,
             403);
    CHECK_EQ(Page(&f, Proxied(kAnnaId), "/bild/").status, 403);
    CHECK_EQ(Page(&f, Proxied(kAnnaId), "/verwaltung/").status, 404);
    CHECK_EQ(f.Serve(Req("GET", "/router/users", kProxyPeer, {},
                         Proxied(kAnnaId)))
                 .status,
             404);
    CHECK_EQ(f.Serve(Req("GET", "/v1/jobs", kProxyPeer, {}, Proxied(kAnnaId)))
                 .status,
             403);
    CHECK_EQ(f.Serve(Req("POST", "/router/users/anna/tokens", kProxyPeer,
                         R"({"name": "t"})", Proxied(kAnnaId)))
                 .status,
             404);
  }
  // Another person with the same name before the @: a name of its own.
  // A hand-made account's name is taken as well.
  {
    CHECK_EQ(Page(&f, Proxied("id-2", "Anna@other.example")).status, 200);
    const auto second = f.store->FindByLink(auth::kProxyProvider, "id-2");
    CHECK(second.has_value() && second->name == "anna-2");
    CHECK_EQ(f.Me(Proxied("id-3", "chef@example.org")).status, 200);
    const auto third = f.store->FindByLink(auth::kProxyProvider, "id-3");
    CHECK(third.has_value() && third->name == "chef-2");
    CHECK(third.has_value() && third->rolle == "nutzer");
    CHECK(!f.store->Find("chef")->automatic());
    CHECK(f.store->Find("chef")->ActiveLink() == nullptr);
    CHECK_EQ(QueueLines(f).size(), std::size_t(3));
  }
  // Only a page or the page's /router/me makes an account: not a work
  // request, not a write.
  {
    const std::size_t before = f.store->List().size();
    CHECK_EQ(f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                         R"({"model": "m"})", Proxied("id-9", "neu@x.org")))
                 .status,
             401);
    CHECK_EQ(f.Serve(Req("GET", "/v1/models", kProxyPeer, {},
                         Proxied("id-9", "neu@x.org")))
                 .status,
             401);
    CHECK_EQ(f.Serve(Req("POST", "/router/me/verknuepfung", kProxyPeer, {},
                         Proxied("id-9", "neu@x.org")))
                 .status,
             401);
    CHECK_EQ(f.store->List().size(), before);
    CHECK(!f.store->Find("neu").has_value());
  }
  // The users API: which accounts are automatic and since when; never the
  // identifier or the whole address.
  {
    const HttpResponse users = f.Serve(Req("GET", "/router/users", kProxyPeer));
    CHECK_EQ(users.status, 200);
    CHECK(users.body.find(kAnnaId) == std::string::npos);
    CHECK(users.body.find(kAnnaMail) == std::string::npos);
    const json::Value body = BodyOf(users);
    int automatic = 0;
    for (const json::Value& u : body.find("users")->items()) {
      if (u.member_str("name") == "chef") {
        CHECK(!Flag(u, "automatisch"));
        CHECK(u.find("automatisch_seit") == nullptr);
      } else {
        CHECK(Flag(u, "automatisch"));
        CHECK(u.member_double("automatisch_seit", 0) > 0);
        CHECK(!Flag(u, "passwort"));
        ++automatic;
      }
    }
    CHECK_EQ(automatic, 3);
    const json::Value made = AutoOf(users);
    CHECK(Flag(made, "aktiv"));
    CHECK_EQ(made.member_str("rolle"), std::string("nutzer"));
    CHECK_EQ(made.member_double("pro_stunde", -1), 3.0);
    CHECK_EQ(made.member_double("pro_tag", -1), 10.0);
    CHECK_EQ(made.member_double("angelegt_stunde", -1), 3.0);
    CHECK(made.find("entfernt")->items().empty());
  }
  // An admin gives the account a password: then the password login works.
  {
    CHECK_EQ(f.Serve(Req("PUT", "/router/users/anna", kProxyPeer,
                         R"({"passwort": "vom-admin-gesetzt"})"))
                 .status,
             200);
    CHECK(!f.LoginCookie("anna", "vom-admin-gesetzt").empty());
    CHECK(Flag(ProxyOf(f.Me(Proxied(kAnnaId, kAnnaMail))), "passwort"));
    CHECK(f.store->Find("anna")->automatic());
  }
}

void TestAutoNeedsTrust() {
  // The proxy on another machine, so a refused request is nobody (from
  // the machine itself it would be the local admin as before).
  const std::string kProxyLan = "203.0.113.7";
  Options options = AutoOptions();
  options.peers = kProxyLan;
  Fixture f(options);
  f.AddUser("chef", "admin", "geheim1");
  const std::size_t before = f.store->List().size();
  const auto me = [&f](Headers headers, const std::string& client) {
    return f.Me(std::move(headers), client).status;
  };
  const auto page = [&f](Headers headers, const std::string& client) {
    return f.Serve(Req("GET", "/chat/", client, {}, std::move(headers)))
        .status;
  };
  const std::string wrong = "wrong-proxy-key-0123456789abcdef-0123456789";
  // A wrong, short, empty or missing key.
  for (const std::string& key : {wrong, std::string("kurz"), std::string()}) {
    CHECK_EQ(me(Proxied("evil-1", "eve@example.org", key), kProxyLan), 401);
    CHECK_EQ(page(Proxied("evil-1", "eve@example.org", key), kProxyLan), 302);
  }
  CHECK_EQ(me({{"X-Auth-Request-User", "evil-1"},
               {"X-Auth-Request-Email", "eve@example.org"}},
              kProxyLan),
           401);
  // The right key from an address that is no proxy peer.
  CHECK_EQ(me(Proxied("evil-2", "eve@example.org"), kLan), 401);
  CHECK_EQ(page(Proxied("evil-2", "eve@example.org"), kLan), 302);
  // From the machine itself (no peer here): the local admin as before,
  // and no account.
  CHECK_EQ(me(Proxied("evil-2", "eve@example.org"), "127.0.0.1"), 200);
  // A header twice: the proxy did not strip the client's copy.
  CHECK_EQ(me(With(Proxied("evil-3", "eve@example.org"),
                   "X-Auth-Request-User", "evil-4"),
              kProxyLan),
           401);
  CHECK_EQ(me(With(Proxied("evil-3", "eve@example.org"), "X-Gufo-Proxy-Key",
                   kKey),
              kProxyLan),
           401);
  CHECK_EQ(me(With(Proxied("evil-3", "eve@example.org"),
                   "X-Auth-Request-Email", "eve2@example.org"),
              kProxyLan),
           401);
  // No usable identifier.
  CHECK_EQ(me(Proxied("", "eve@example.org"), kProxyLan), 401);
  CHECK_EQ(me(Proxied("   ", "eve@example.org"), kProxyLan), 401);
  CHECK_EQ(me(Proxied(std::string(300, 'x'), "eve@example.org"), kProxyLan),
           401);
  CHECK_EQ(me(Proxied(std::string("a\x01") + "b", "eve@example.org"),
              kProxyLan),
           401);
  // A credential of its own that was refused stays refused.
  CHECK_EQ(me(With(Proxied("evil-5", "eve@example.org"), "Authorization",
                   "Bearer gufo_0000000000000000000000000000000000000000"),
              kProxyLan),
           401);
  CHECK_EQ(me(With(Proxied("evil-6", "eve@example.org"), "X-Gufo-Pool-Key",
                   "not-the-pool-key"),
              kProxyLan),
           401);
  CHECK_EQ(f.store->List().size(), before);
  CHECK(!f.store->Find("eve").has_value());
  CHECK(QueueLines(f).empty());
  CHECK(ReadFile(f.store->path()).find("auto_angelegt") == std::string::npos);
  // And the same person through the proxy: an account.
  CHECK_EQ(me(Proxied("eve-id", "eve@example.org"), kProxyLan), 200);
  CHECK(f.store->Find("eve").has_value());
}

void TestAutoOffIsUnchanged() {
  // Without the switch: a sign-in without an account is nobody, as before.
  {
    Fixture f;
    f.AddUser("chef", "admin", "geheim1");
    CHECK(!f.gate->settings().proxy_login_auto_create);
    CHECK_EQ(Page(&f, Proxied(kAnnaId, kAnnaMail)).status, 302);
    const HttpResponse me = f.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(me.status, 401);
    CHECK_EQ(ErrorCode(me), std::string("not_authenticated"));
    CHECK_EQ(ProxyOf(me).member_str("kopfzeilen_konto"), std::string("frei"));
    CHECK(!Flag(ProxyOf(me), "auto"));
    CHECK(ProxyOf(me).find("auto_status") == nullptr);
    CHECK_EQ(f.store->List().size(), std::size_t(1));
    CHECK(QueueLines(f).empty());
    CHECK(!std::filesystem::exists(f.store->dir() /
                                   auth::kProxyAutoQueueFile));
    // The users file gets no new field.
    const std::string file = ReadFile(f.store->path());
    CHECK(file.find("auto") == std::string::npos);
    const HttpResponse users = f.Serve(Req("GET", "/router/users", kProxyPeer));
    CHECK(!Flag(AutoOf(users), "aktiv"));
    CHECK(AutoOf(users).find("rolle") == nullptr);
    // Linking by hand works as before.
    const std::string chef = f.LoginCookie("chef", "geheim1");
    CHECK_EQ(f.Serve(Req("POST", "/router/me/verknuepfung", kProxyPeer, {},
                         With(Proxied(kAnnaId, kAnnaMail), "Cookie", chef)))
                 .status,
             200);
    CHECK(ReadFile(f.store->path()).find("auto") == std::string::npos);
  }
  // Proxy login off: the switch alone does nothing, and says so.
  {
    Options options = AutoOptions();
    options.on = false;
    Fixture f(options);
    f.AddUser("chef", "admin", "geheim1");
    CHECK(!f.gate->settings().proxy_login_auto_create);
    CHECK_EQ(f.warnings.size(), std::size_t(1));
    CHECK(f.warnings.front().find("proxy-login-auto-create is off") !=
          std::string::npos);
    (void)f.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(f.store->List().size(), std::size_t(1));
  }
  // The key too short: proxy login off, automatic accounts with it.
  {
    Options options = AutoOptions();
    options.key = "zu-kurz";
    Fixture f(options);
    f.AddUser("chef", "admin", "geheim1");
    CHECK(!f.gate->settings().proxy_login_auto_create);
    CHECK_EQ(f.warnings.size(), std::size_t(2));
    (void)f.Me(Proxied(kAnnaId, kAnnaMail, "zu-kurz"));
    CHECK_EQ(f.store->List().size(), std::size_t(1));
  }
}

void TestAutoRole() {
  // Never an admin, no service account, never "every area": the feature
  // stays off with a warning.
  struct Case {
    const char* role;
    const char* areas;
  };
  for (const Case& c : {Case{"admin", ""}, Case{"dienst", ""},
                        Case{"Admin", ""}, Case{"chef", ""},
                        Case{"nutzer", "alles"}, Case{"nutzer", " , "}}) {
    Options options = AutoOptions();
    options.auto_role = c.role;
    options.auto_areas = c.areas;
    Fixture f(options);
    f.AddUser("chef", "admin", "geheim1");
    CHECK(f.gate->settings().proxy_login);
    CHECK(!f.gate->settings().proxy_login_auto_create);
    CHECK_EQ(f.warnings.size(), std::size_t(1));
    if (!f.warnings.empty())
      CHECK(f.warnings.front().find("proxy-login-auto-create is off") !=
            std::string::npos);
    CHECK_EQ(f.Me(Proxied(kAnnaId, kAnnaMail)).status, 401);
    CHECK_EQ(f.store->List().size(), std::size_t(1));
  }
  // Settings filled without ConfigureProxyLogin: the gate refuses as well.
  {
    const auto dir = TempDir();
    auto store = std::make_shared<auth::UserStore>(dir / "nutzer.json",
                                                   kTestRounds);
    auth::Settings settings;
    settings.mode = auth::Mode::kLan;
    settings.proxy_login = true;
    settings.proxy_login_key = kKey;
    settings.proxy_login_peers = {"127.0.0.1"};
    settings.proxy_login_auto_create = true;
    settings.proxy_login_auto_role = "admin";
    settings.proxy_login_auto_rights.bereiche = {"text"};
    auth::Gate gate(settings, store, {});
    CHECK(!gate.settings().proxy_login_auto_create);
    settings.proxy_login_auto_role = "nutzer";
    settings.proxy_login_auto_rights.bereiche.clear();
    auth::Gate open(settings, store, {});
    CHECK(!open.settings().proxy_login_auto_create);
    // The store itself never makes an admin either.
    auth::UserStore::AutoPolicy policy;
    policy.rolle = "admin";
    policy.rechte.bereiche = {"text"};
    policy.now = 1000;
    auth::ExternalLink link;
    link.kennung = "id";
    std::string code;
    std::string error;
    CHECK(!store->CreateLinked("eve", link, policy, &code, &error).has_value());
    CHECK_EQ(code, std::string("invalid_policy"));
    policy.rolle = "nutzer";
    policy.rechte.bereiche.clear();
    CHECK(!store->CreateLinked("eve", link, policy, &code, &error).has_value());
    CHECK(store->empty());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
  // The configured level: areas, models, daily limit, pool.
  {
    Options options = AutoOptions();
    options.auto_role = "nutzer";
    options.auto_areas = "Text, bild,text";
    options.auto_models = "m, n";
    options.auto_daily_limit = 5;
    options.auto_pool = true;
    options.provider_name = "Example ID";
    Fixture f(options);
    f.AddUser("chef", "admin", "geheim1");
    CHECK(f.warnings.empty());
    // The sign-in service's display name, for the pages.
    CHECK_EQ(ProxyOf(f.Me(Proxied(kAnnaId, kAnnaMail), kLan))
                 .member_str("anbieter_name"),
             std::string("Example ID"));
    CHECK_EQ(f.Me(Proxied(kAnnaId, kAnnaMail)).status, 200);
    const auto anna = f.store->Find("anna");
    CHECK(anna.has_value());
    if (anna.has_value()) {
      CHECK_EQ(anna->rolle, std::string("nutzer"));
      CHECK_EQ(anna->rechte.bereiche.size(), std::size_t(2));
      CHECK_EQ(anna->rechte.modelle.size(), std::size_t(2));
      CHECK_EQ(anna->rechte.tageslimit, 5LL);
      CHECK(anna->rechte.pool);
      CHECK(anna->rechte.FilterOn("nutzer"));
    }
    CHECK_EQ(Page(&f, Proxied(kAnnaId), "/bild/").status, 200);
    CHECK_EQ(Page(&f, Proxied(kAnnaId), "/video/").status, 403);
    CHECK_EQ(f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                         R"({"model": "anderes"})", Proxied(kAnnaId)))
                 .status,
             403);
  }
  // The preset: the keys, and admin as a value stops the router.
  {
    const auto dir = TempDir();
    const auto file = dir / "preset.ini";
    const std::string model =
        "[remote/m]\nurl = http://192.0.2.2:8081\nmodality = llm\n\n";
    std::vector<gufo::router::PresetModel> models;
    gufo::router::RouterSection section;
    std::string error;
    {
      std::ofstream out(file, std::ios::binary);
      out << model
          << "[router]\nauth = lan\nproxy-login = on\n"
             "proxy-login-key-env = GUFO_PROXY_KEY\n"
             "proxy-login-auto-create = on\n"
             "proxy-login-auto-role = nutzer\n"
             "proxy-login-auto-areas = text, status\n"
             "proxy-login-auto-models = m\n"
             "proxy-login-auto-daily-limit = 7\n"
             "proxy-login-auto-pool = on\n"
             "proxy-login-auto-per-hour = 2\n"
             "proxy-login-auto-per-day = 0\n"
             "proxy-login-provider-name = Example ID\n";
    }
    CHECK(gufo::router::LoadPreset(file, {}, &models, &error, &section));
    CHECK(error.empty());
    CHECK_EQ(section.proxy_login_auto_create, std::string("on"));
    CHECK_EQ(section.proxy_login_auto_role, std::string("nutzer"));
    CHECK_EQ(section.proxy_login_auto_areas, std::string("text, status"));
    CHECK_EQ(section.proxy_login_auto_models, std::string("m"));
    CHECK_EQ(section.proxy_login_auto_daily_limit, 7LL);
    CHECK_EQ(section.proxy_login_auto_pool, std::string("on"));
    CHECK_EQ(section.proxy_login_auto_per_hour, 2LL);
    CHECK_EQ(section.proxy_login_auto_per_day, 0LL);
    CHECK_EQ(section.proxy_login_provider_name, std::string("Example ID"));
    {
      std::ofstream out(file, std::ios::binary | std::ios::trunc);
      out << model << "[router]\nauth = lan\n";
    }
    section = {};
    CHECK(gufo::router::LoadPreset(file, {}, &models, &error, &section));
    CHECK_EQ(section.proxy_login_auto_create, std::string("off"));
    CHECK_EQ(section.proxy_login_auto_role, std::string("nutzer"));
    CHECK(section.proxy_login_auto_areas.empty());
    CHECK_EQ(section.proxy_login_auto_daily_limit, 20LL);
    CHECK_EQ(section.proxy_login_auto_pool, std::string("off"));
    CHECK_EQ(section.proxy_login_auto_per_hour, 3LL);
    CHECK_EQ(section.proxy_login_auto_per_day, 10LL);
    for (const char* body :
         {"proxy-login-auto-role = admin\n", "proxy-login-auto-role = dienst\n",
          "proxy-login-auto-role = Admin\n", "proxy-login-auto-role =\n",
          "proxy-login-auto-create = ja\n", "proxy-login-auto-create =\n",
          "proxy-login-auto-areas = alles\n", "proxy-login-auto-areas =\n",
          "proxy-login-auto-areas = text, admin\n",
          "proxy-login-auto-models =\n", "proxy-login-auto-pool = 1\n",
          "proxy-login-auto-daily-limit = viel\n",
          "proxy-login-auto-per-hour = -1\n",
          "proxy-login-auto-per-day = 1.5\n",
          "proxy-login-auto-per-day = 12345678\n",
          "proxy-login-provider-name =\n",
          "proxy-login-provider-name = <b>x</b>\n",
          "proxy-login-provider-name = a name that is far too long to be "
          "shown on a button anywhere\n"}) {
      std::ofstream out(file, std::ios::binary | std::ios::trunc);
      out << model << "[router]\nauth = lan\n" << body;
      out.close();
      section = {};
      error.clear();
      CHECK(!gufo::router::LoadPreset(file, {}, &models, &error, &section));
      CHECK(error.find("[router]") != std::string::npos);
    }
    {
      std::ofstream out(file, std::ios::binary | std::ios::trunc);
      out << model << "[router]\nauth = lan\nproxy-login-auto-role = admin\n";
    }
    error.clear();
    CHECK(!gufo::router::LoadPreset(file, {}, &models, &error, &section));
    CHECK(error.find("never an admin") != std::string::npos);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
}

void TestAutoLimits() {
  Options options = AutoOptions();
  options.auto_per_hour = 2;
  options.auto_per_day = 3;
  Fixture f(options);
  long long now = 1800000000;
  f.gate->SetClock([&now] { return now; });
  f.AddUser("chef", "admin", "geheim1");
  CHECK_EQ(Page(&f, Proxied("id-1", "eins@example.org")).status, 200);
  now += 60;
  CHECK_EQ(Page(&f, Proxied("id-2", "zwei@example.org")).status, 200);
  now += 60;
  // The third within the hour: a clear 403 on the page, the plain 401 with
  // the reason on /router/me (the login page still takes a password).
  {
    const HttpResponse page = Page(&f, Proxied("id-3", "drei@example.org"));
    CHECK_EQ(page.status, 403);
    CHECK(page.body.find("Too many new accounts") != std::string::npos);
    CHECK(Header(page, "Set-Cookie").empty());
    CHECK(page.body.find("id-3") == std::string::npos);
    CHECK(page.body.find("drei@") == std::string::npos);
    const HttpResponse me = f.Me(Proxied("id-3", "drei@example.org"));
    CHECK_EQ(me.status, 401);
    CHECK_EQ(ProxyOf(me).member_str("auto_status"), std::string("limit"));
    CHECK(!f.store->Find("drei").has_value());
    CHECK_EQ(f.store->List().size(), std::size_t(3));
    CHECK_EQ(QueueLines(f).size(), std::size_t(2));
    const std::string log = ReadFile(f.gate->log_file());
    CHECK(log.find("abgelehnt:proxy_auto_limit") != std::string::npos);
    // The accounts that exist are not touched by the limit.
    CHECK_EQ(f.Me(Proxied("id-1", "eins@example.org")).status, 200);
    // A password login still works.
    CHECK(!f.LoginCookie("chef", "geheim1").empty());
  }
  // An hour later the third gets its account: a refusal left no trace.
  now += 3600;
  CHECK_EQ(Page(&f, Proxied("id-3", "drei@example.org")).status, 200);
  CHECK(f.store->Find("drei").has_value());
  // The day's limit.
  now += 3600;
  {
    const HttpResponse page = Page(&f, Proxied("id-4", "vier@example.org"));
    CHECK_EQ(page.status, 403);
    const HttpResponse users = f.Serve(Req("GET", "/router/users", kProxyPeer));
    CHECK_EQ(AutoOf(users).member_double("angelegt_tag", -1), 3.0);
    CHECK_EQ(AutoOf(users).member_double("angelegt_stunde", -1), 0.0);
  }
  now += 86400;
  CHECK_EQ(Page(&f, Proxied("id-4", "vier@example.org")).status, 200);
  // The count survives a restart (it is in the users file).
  {
    auth::UserStore again(f.store->path(), kTestRounds);
    std::string error;
    CHECK(again.Load(&error));
    CHECK_EQ(again.AutoCount(now - 3600), 1LL);
    CHECK_EQ(again.AutoCount(0), 4LL);
    auth::UserStore::AutoPolicy policy;
    policy.rechte.bereiche = {"text"};
    policy.per_hour = 1;
    policy.now = now;
    CHECK_EQ(again.AutoRefusal(auth::kProxyProvider, "id-5", policy),
             std::string("limit_hour"));
    policy.per_hour = 0;
    CHECK(again.AutoRefusal(auth::kProxyProvider, "id-5", policy).empty());
    CHECK_EQ(again.AutoRefusal(auth::kProxyProvider, "id-4", policy),
             std::string("linked"));
  }
  // 0 = no limit.
  {
    Options open = AutoOptions();
    open.auto_per_hour = 0;
    open.auto_per_day = 0;
    Fixture g(open);
    g.AddUser("chef", "admin", "geheim1");
    for (int i = 0; i < 25; ++i)
      CHECK_EQ(g.Me(Proxied("n-" + std::to_string(i),
                            "viele" + std::to_string(i) + "@example.org"))
                   .status,
               200);
    CHECK_EQ(g.store->List().size(), std::size_t(26));
  }
}

void TestAutoRemoved() {
  Fixture f(AutoOptions());
  f.AddUser("chef", "admin", "geheim1");
  CHECK_EQ(Page(&f, Proxied(kAnnaId, kAnnaMail)).status, 200);
  const std::string session = CookieOf(Page(&f, Proxied(kAnnaId, kAnnaMail)));
  CHECK(!session.empty());
  // Blocked: stays blocked, no second account.
  {
    CHECK_EQ(f.Serve(Req("PUT", "/router/users/anna", kProxyPeer,
                         R"({"gesperrt": true})"))
                 .status,
             200);
    CHECK_EQ(Page(&f, Proxied(kAnnaId, kAnnaMail)).status, 302);
    const HttpResponse me = f.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(me.status, 401);
    CHECK_EQ(ProxyOf(me).member_str("kopfzeilen_konto"),
             std::string("anderes"));
    CHECK(ProxyOf(me).find("auto_status") == nullptr);
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", session}}))
                 .status,
             401);
    CHECK_EQ(f.store->List().size(), std::size_t(2));
    CHECK_EQ(QueueLines(f).size(), std::size_t(1));
    CHECK_EQ(f.Serve(Req("PUT", "/router/users/anna", kProxyPeer,
                         R"({"gesperrt": false})"))
                 .status,
             200);
    CHECK_EQ(f.Me(Proxied(kAnnaId, kAnnaMail)).status, 200);
  }
  // Deleted: not made again by the next visit.
  {
    CHECK_EQ(f.Serve(Req("DELETE", "/router/users/anna?loeschen=1", kProxyPeer))
                 .status,
             200);
    CHECK(!f.store->Find("anna").has_value());
    const HttpResponse page = Page(&f, Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(page.status, 403);
    CHECK(page.body.find("It was removed") != std::string::npos);
    const HttpResponse me = f.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(me.status, 401);
    CHECK_EQ(ProxyOf(me).member_str("auto_status"), std::string("entfernt"));
    CHECK_EQ(ProxyOf(me).member_str("kopfzeilen_konto"), std::string("frei"));
    CHECK(!f.store->Find("anna").has_value());
    CHECK_EQ(f.store->List().size(), std::size_t(1));
    CHECK_EQ(QueueLines(f).size(), std::size_t(1));
    CHECK(ReadFile(f.gate->log_file()).find("abgelehnt:proxy_auto_removed") !=
          std::string::npos);
    // Another person with the same name gets a name of its own (the old
    // account's chats and jobs are kept by name).
    CHECK_EQ(f.Me(Proxied("other-anna", "anna@other.example")).status, 200);
    CHECK(f.store->Find("anna-2").has_value());
    CHECK(!f.store->Find("anna").has_value());
    // The admin sees it, without identifier and address.
    const HttpResponse users = f.Serve(Req("GET", "/router/users", kProxyPeer));
    const json::Value gone = *AutoOf(users).find("entfernt");
    CHECK_EQ(gone.items().size(), std::size_t(1));
    if (!gone.items().empty()) {
      CHECK_EQ(gone.items()[0].member_str("name"), std::string("anna"));
      CHECK(!Flag(gone.items()[0], "konto"));
    }
    CHECK(users.body.find(kAnnaId) == std::string::npos);
    // It holds after a restart.
    auth::UserStore again(f.store->path(), kTestRounds);
    std::string error;
    CHECK(again.Load(&error));
    auth::UserStore::AutoPolicy policy;
    policy.rechte.bereiche = {"text"};
    policy.now = auth::NowUnix();
    CHECK_EQ(again.AutoRefusal(auth::kProxyProvider, kAnnaId, policy),
             std::string("removed"));
    auth::ExternalLink link;
    link.kennung = kAnnaId;
    std::string code;
    CHECK(!again.CreateLinked("anna", link, policy, &code, &error).has_value());
    CHECK_EQ(code, std::string("removed"));
  }
  // The admin allows a new account; only an admin can.
  {
    CHECK_EQ(f.Serve(Req("DELETE", "/router/users/anna/autosperre", kLan, {},
                         Proxied("other-anna")))
                 .status,
             404);
    CHECK_EQ(f.Serve(Req("DELETE", "/router/users/anna/autosperre", kLan))
                 .status,
             404);
    CHECK_EQ(f.Serve(Req("GET", "/router/users/anna/autosperre", kProxyPeer))
                 .status,
             405);
    // A live account's entry is not in force and cannot be dropped.
    CHECK_EQ(
        f.Serve(Req("DELETE", "/router/users/anna-2/autosperre", kProxyPeer))
            .status,
        404);
    CHECK_EQ(f.Serve(Req("DELETE", "/router/users/anna/autosperre", kProxyPeer))
                 .status,
             200);
    CHECK_EQ(f.Serve(Req("DELETE", "/router/users/anna/autosperre", kProxyPeer))
                 .status,
             404);
    CHECK_EQ(f.Me(Proxied(kAnnaId, kAnnaMail)).status, 200);
    const auto back = f.store->FindByLink(auth::kProxyProvider, kAnnaId);
    CHECK(back.has_value() && back->name == "anna");
    CHECK_EQ(QueueLines(f).size(), std::size_t(3));
  }
  // The link removed by the admin: the account stays, the sign-in gets no
  // second one.
  {
    CHECK_EQ(
        f.Serve(Req("DELETE", "/router/users/anna/verknuepfung", kProxyPeer))
            .status,
        200);
    CHECK(f.store->Find("anna").has_value());
    CHECK_EQ(Page(&f, Proxied(kAnnaId, kAnnaMail)).status, 403);
    CHECK_EQ(f.Me(Proxied(kAnnaId, kAnnaMail)).status, 401);
    CHECK_EQ(f.store->List().size(), std::size_t(3));
    const HttpResponse users = f.Serve(Req("GET", "/router/users", kProxyPeer));
    const json::Value gone = *AutoOf(users).find("entfernt");
    CHECK_EQ(gone.items().size(), std::size_t(1));
    if (!gone.items().empty())
      CHECK(Flag(gone.items()[0], "konto"));
  }
  // A hand-made account that is deleted leaves nothing behind.
  {
    f.AddUser("tim", "nutzer", "geheim-t");
    f.LinkUser("tim", "tim-id", "tim@example.org");
    CHECK_EQ(f.Serve(Req("DELETE", "/router/users/tim?loeschen=1", kProxyPeer))
                 .status,
             200);
    CHECK_EQ(f.Me(Proxied("tim-id", "tim@example.org")).status, 200);
    const auto tim = f.store->FindByLink(auth::kProxyProvider, "tim-id");
    CHECK(tim.has_value() && tim->name == "tim" && tim->automatic());
  }
}

void TestAutoPartner() {
  const std::string kPool = "pool-secret-for-the-test";
  const std::string kPartnerAddress = "203.0.113.56";
  Options options = AutoOptions();
  options.pool_secret = kPool;
  std::vector<std::string> sent;
  const auto call_to = [&](Fixture* target) {
    return [&sent, target, kPool, kPartnerAddress](const std::string& body) {
      sent.push_back(body);
      const HttpResponse r = target->Serve(
          Req("POST", "/router/pool/verknuepfungen", kPartnerAddress, body,
              {{"X-Gufo-Pool-Key", kPool}}));
      sent.push_back(r.body);
      auth::FilterReply reply;
      reply.status = r.status;
      reply.body = r.body;
      return reply;
    };
  };
  // Both routers make automatic accounts: the account follows to the
  // partner, with the partner's own rights.
  {
    Fixture a(options);
    Options wider = options;
    wider.auto_areas = "text,bild";
    Fixture b(wider);
    a.gate->SetLinkPartner("b", call_to(&b));
    b.gate->SetLinkPartner("a", call_to(&a));
    a.AddUser("chef", "admin", "geheim1");
    b.AddUser("chef", "admin", "geheim1");
    CHECK_EQ(a.Me(Proxied(kAnnaId, kAnnaMail)).status, 200);
    // Before the partner said it knows such entries, none is sent.
    CHECK(a.gate->SyncLinksOnce());
    CHECK_EQ(sent.size(), std::size_t(2));
    CHECK(sent[0].find(kAnnaId) == std::string::npos);
    CHECK(!b.store->Find("anna").has_value());
    // Its answer said so: the full exchange that follows brings it.
    CHECK(a.gate->SyncLinksOnce());
    CHECK_EQ(sent.size(), std::size_t(4));
    const auto anna = b.store->Find("anna");
    CHECK(anna.has_value());
    if (anna.has_value()) {
      CHECK(anna->automatic());
      CHECK(anna->auto_partner);
      CHECK(anna->hash_hex.empty());
      CHECK_EQ(anna->rolle, std::string("nutzer"));
      CHECK_EQ(anna->rechte.bereiche.size(), std::size_t(2));  // b's own
      CHECK(anna->ActiveLink() != nullptr);
    }
    const HttpResponse me = b.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(me.status, 200);
    CHECK_EQ(BodyOf(me).member_str("name"), std::string("anna"));
    CHECK_EQ(b.store->List().size(), std::size_t(2));
    // Nothing but the link crossed: no rights, no role, no password.
    for (const std::string& body : sent) {
      CHECK(body.find("rechte") == std::string::npos);
      CHECK(body.find("rolle") == std::string::npos);
      CHECK(body.find("passwort") == std::string::npos);
      CHECK(body.find("bereiche") == std::string::npos);
    }
    // The partner notes it for its own notifier, marked as the partner's.
    const std::vector<json::Value> lines = QueueLines(b);
    CHECK_EQ(lines.size(), std::size_t(1));
    if (!lines.empty())
      CHECK_EQ(lines[0].member_str("quelle"), std::string("partner"));
    // Made on the partner's word: not counted against the limit there.
    CHECK_EQ(b.store->AutoCount(0), 0LL);
    CHECK_EQ(a.store->AutoCount(0), 1LL);
    // Later pushes go at once.
    sent.clear();
    CHECK_EQ(a.Me(Proxied("bob-id", "bob@example.org")).status, 200);
    CHECK(a.gate->SyncLinksOnce());
    CHECK_EQ(sent.size(), std::size_t(2));
    CHECK(b.store->Find("bob").has_value());
    // Deleted on A: the sign-in ends on B too and comes back on neither.
    CHECK_EQ(a.Serve(Req("DELETE", "/router/users/anna?loeschen=1", kProxyPeer))
                 .status,
             200);
    CHECK(a.gate->SyncLinksOnce());
    CHECK(b.store->Find("anna").has_value());
    CHECK(b.store->Find("anna")->ActiveLink() == nullptr);
    CHECK(!b.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
    const HttpResponse gone = b.Me(Proxied(kAnnaId, kAnnaMail));
    CHECK_EQ(gone.status, 401);
    CHECK_EQ(ProxyOf(gone).member_str("auto_status"), std::string("entfernt"));
    CHECK_EQ(Page(&b, Proxied(kAnnaId, kAnnaMail)).status, 403);
    b.gate->RequestLinkSync();
    CHECK(b.gate->SyncLinksOnce());
    a.gate->RequestLinkSync();
    CHECK(a.gate->SyncLinksOnce());
    CHECK(!a.store->Find("anna").has_value());
    CHECK_EQ(a.Me(Proxied(kAnnaId, kAnnaMail)).status, 401);
    CHECK_EQ(b.store->List().size(), std::size_t(3));
  }
  // The partner without automatic accounts: nothing is made there.
  {
    sent.clear();
    Fixture a(options);
    Options off;
    off.pool_secret = kPool;
    Fixture b(off);
    a.gate->SetLinkPartner("b", call_to(&b));
    a.AddUser("chef", "admin", "geheim1");
    b.AddUser("chef", "admin", "geheim1");
    CHECK_EQ(a.Me(Proxied(kAnnaId, kAnnaMail)).status, 200);
    CHECK(a.gate->SyncLinksOnce());
    CHECK(a.gate->SyncLinksOnce());
    CHECK(!b.store->Find("anna").has_value());
    CHECK_EQ(b.store->List().size(), std::size_t(1));
    CHECK_EQ(b.Me(Proxied(kAnnaId, kAnnaMail)).status, 401);
    CHECK_EQ(json::parse(sent.back()).member_double("unbekannt", 0), 1.0);
    CHECK(QueueLines(b).empty());
  }
  // An older partner (its answer does not say it knows such entries) never
  // sees one: it would attach it to a hand-made account of the same name.
  {
    Fixture a(options);
    std::vector<std::string> to_old;
    a.gate->SetLinkPartner("old", [&to_old](const std::string& body) {
      to_old.push_back(body);
      auth::FilterReply reply;
      reply.status = 200;
      reply.body =
          R"({"ok": true, "uebernommen": 0, "unbekannt": 0, "eintraege": []})";
      return reply;
    });
    a.AddUser("chef", "admin", "geheim1");
    a.AddUser("tim", "nutzer", "geheim-t");
    a.LinkUser("tim", "tim-id", "tim@example.org");
    CHECK_EQ(a.Me(Proxied(kAnnaId, kAnnaMail)).status, 200);
    for (int i = 0; i < 3; ++i) {
      a.gate->RequestLinkSync();
      CHECK(a.gate->SyncLinksOnce());
    }
    CHECK(!to_old.empty());
    bool tim_sent = false;
    for (const std::string& body : to_old) {
      CHECK(body.find(kAnnaId) == std::string::npos);
      CHECK(body.find(kAnnaMail) == std::string::npos);
      tim_sent = tim_sent || body.find("tim-id") != std::string::npos;
    }
    CHECK(tim_sent);  // hand-made accounts' links go as before
  }
  // An automatic account never meets a hand-made account of the same name
  // on the partner, and the other way round.
  {
    sent.clear();
    Fixture a(options);
    Fixture b(options);
    a.gate->SetLinkPartner("b", call_to(&b));
    b.gate->SetLinkPartner("a", call_to(&a));
    a.AddUser("chef", "admin", "geheim1");
    b.AddUser("chef", "admin", "geheim1");
    b.AddUser("anna", "nutzer", "geheim-b");  // someone else's account
    CHECK_EQ(a.Me(Proxied(kAnnaId, kAnnaMail)).status, 200);
    CHECK(a.gate->SyncLinksOnce());
    CHECK(a.gate->SyncLinksOnce());
    CHECK(b.store->Find("anna")->ActiveLink() == nullptr);
    CHECK(!b.store->Find("anna")->automatic());
    CHECK(!b.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
    CHECK_EQ(json::parse(sent.back()).member_double("unbekannt", 0), 1.0);
    // The person's own visit there makes an account of its own.
    CHECK_EQ(b.Me(Proxied(kAnnaId, kAnnaMail)).status, 200);
    const auto own = b.store->FindByLink(auth::kProxyProvider, kAnnaId);
    CHECK(own.has_value() && own->name == "anna-2");
    // And that entry does not move A's link or make a second account there.
    CHECK(b.gate->SyncLinksOnce());
    b.gate->RequestLinkSync();
    CHECK(b.gate->SyncLinksOnce());
    const auto on_a = a.store->FindByLink(auth::kProxyProvider, kAnnaId);
    CHECK(on_a.has_value() && on_a->name == "anna");
    CHECK(!a.store->Find("anna-2").has_value());
    // B's hand-made anna links by hand: A's automatic anna keeps its own.
    const std::string anna_b = b.LoginCookie("anna", "geheim-b");
    CHECK_EQ(b.Serve(Req("POST", "/router/me/verknuepfung", kProxyPeer, {},
                         With(Proxied("hand-id", "hand@example.org"), "Cookie",
                              anna_b)))
                 .status,
             200);
    CHECK(b.gate->SyncLinksOnce());
    CHECK_EQ(a.store->Find("anna")->ActiveLink()->kennung, kAnnaId);
    CHECK(!a.store->FindByLink(auth::kProxyProvider, "hand-id").has_value());
  }
  // The store alone: the partner's word makes no account without a policy,
  // none for a tombstone, none for a hand-made entry.
  {
    const auto dir = TempDir();
    auth::UserStore store(dir / "nutzer.json", kTestRounds);
    auth::LinkRecord record;
    record.name = "eve";
    record.link.kennung = "eve-id";
    record.link.geaendert_ms = 5;
    record.auto_konto = true;
    std::vector<auth::LinkRecord> changed;
    std::vector<auth::LinkRecord> created;
    std::vector<std::string> unknown;
    std::string error;
    CHECK(store.MergeLinks({record}, &changed, &unknown, &error));
    CHECK(store.empty());
    CHECK_EQ(unknown.size(), std::size_t(1));
    auth::UserStore::AutoPolicy policy;
    policy.rechte.bereiche = {"text"};
    policy.now = 1000;
    auth::LinkRecord hand = record;
    hand.auto_konto = false;
    auth::LinkRecord tomb = record;
    tomb.link.geloest = true;
    auth::LinkRecord reserved = record;
    reserved.name = "lokal";
    CHECK(store.MergeLinks({hand, tomb, reserved}, &changed, &unknown, &error,
                           &policy, &created));
    CHECK(store.empty());
    CHECK(created.empty());
    policy.rolle = "admin";
    CHECK(store.MergeLinks({record}, &changed, &unknown, &error, &policy,
                           &created));
    CHECK(store.empty());
    policy.rolle = "nutzer";
    CHECK(store.MergeLinks({record}, &changed, &unknown, &error, &policy,
                           &created));
    CHECK_EQ(created.size(), std::size_t(1));
    const auto eve = store.Find("eve");
    CHECK(eve.has_value() && eve->automatic() && eve->auto_partner &&
          eve->rolle == "nutzer" && eve->hash_hex.empty());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
}

void TestIdentitySwitch() {
  // The person switches accounts at the sign-in service in the same
  // browser: a session the proxy login issued does not outlive that.
  const auto with = [](const std::string& id, const std::string& cookie,
                       const std::string& email = {}) {
    return With(Proxied(id, email), "Cookie", cookie);
  };
  {
    Fixture f;
    f.AddUser("chef", "admin", "geheim1");
    f.AddUser("anna", "nutzer", "geheim2");
    f.AddUser("tim", "nutzer", "geheim3");
    f.LinkUser("anna", kAnnaId, kAnnaMail);
    f.LinkUser("tim", "tim-id", "tim@example.org");
    const std::string anna = CookieOf(f.Me(Proxied(kAnnaId, kAnnaMail)));
    CHECK(!anna.empty());
    // The same sign-in again: the session stays.
    {
      const HttpResponse me = f.Me(with(kAnnaId, anna));
      CHECK_EQ(me.status, 200);
      CHECK_EQ(BodyOf(me).member_str("name"), std::string("anna"));
      CHECK_EQ(BodyOf(me).member_str("quelle"), std::string("cookie"));
      CHECK(Header(me, "Set-Cookie").empty());
    }
    // Without the proxy's headers (the cookie taken straight to the
    // router, a wrong key, another sender, no identifier) the session is
    // nothing: withdrawn access at the sign-in service ends at once.
    {
      const auto status = [&f](const HttpRequest& req) {
        return f.Serve(req).status;
      };
      CHECK_EQ(status(Req("GET", "/router/me", kLan, {}, {{"Cookie", anna}})),
               401);
      CHECK_EQ(status(Req("GET", "/chat/", kLan, {}, {{"Cookie", anna}})), 302);
      CHECK_EQ(status(Req("POST", "/v1/chat/completions", kLan,
                          R"({"model": "m"})", {{"Cookie", anna}})),
               401);
      CHECK_EQ(status(Req("GET", "/v1/models", kLan, {}, {{"Cookie", anna}})),
               401);
      CHECK_EQ(status(Req("GET", "/router/me", kLan, {}, with(kAnnaId, anna))),
               401);
      CHECK_EQ(status(Req("GET", "/router/me", kLan, {},
                          With(Proxied(kAnnaId, {},
                                       "wrong-key-0123456789-0123456789-"
                                       "0123456789"),
                               "Cookie", anna))),
               401);
      CHECK_EQ(status(Req("GET", "/router/me", kLan, {},
                          With(Proxied(""), "Cookie", anna))),
               401);
      // From the machine itself it is the local admin as ever, not anna.
      const HttpResponse local = f.Serve(
          Req("GET", "/router/me", "127.0.0.1", {}, {{"Cookie", anna}}));
      CHECK_EQ(BodyOf(local).member_str("name"), std::string("lokal"));
      // The session was not ended by any of that.
      CHECK_EQ(BodyOf(f.Me(with(kAnnaId, anna))).member_str("name"),
               std::string("anna"));
    }
    // Another linked sign-in: that account, with a session of its own;
    // the old session is over, also for a work request.
    {
      const HttpResponse me = f.Me(with("tim-id", anna));
      CHECK_EQ(me.status, 200);
      CHECK_EQ(BodyOf(me).member_str("name"), std::string("tim"));
      CHECK_EQ(BodyOf(me).member_str("quelle"), std::string("proxy"));
      const std::string tim = CookieOf(me);
      CHECK(!tim.empty() && tim != anna);
      CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", anna}}))
                   .status,
               401);
      const HttpResponse chat =
          f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                      R"({"model": "m"})", with("tim-id", anna)));
      CHECK_EQ(chat.status, 200);
      CHECK_EQ(f.last.header("X-Gufo-User"), std::string("tim"));
    }
    // A sign-in without an account: nobody, the login page.
    {
      const std::string again = CookieOf(f.Me(Proxied(kAnnaId, kAnnaMail)));
      const HttpResponse me =
          f.Me(with("fremd-id", again, "fremd@example.org"));
      CHECK_EQ(me.status, 401);
      CHECK_EQ(ProxyOf(me).member_str("kopfzeilen_konto"), std::string("frei"));
      CHECK_EQ(f.Serve(Req("GET", "/chat/", kProxyPeer, {},
                           with("fremd-id", again)))
                   .status,
               302);
      CHECK_EQ(f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                           R"({"model": "m"})", with("fremd-id", again)))
                   .status,
               401);
      CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", again}}))
                   .status,
               401);
    }
    // A password session is the person's own choice: it stays, and
    // /router/me says the proxy's sign-in belongs elsewhere.
    {
      const std::string pw = f.LoginCookie("anna", "geheim2");
      const HttpResponse other = f.Me(with("tim-id", pw, "tim@example.org"));
      CHECK_EQ(other.status, 200);
      CHECK_EQ(BodyOf(other).member_str("name"), std::string("anna"));
      CHECK_EQ(BodyOf(other).member_str("quelle"), std::string("cookie"));
      CHECK(Flag(ProxyOf(other), "verknuepft"));
      CHECK(Flag(ProxyOf(other), "kopfzeilen"));
      CHECK(!Flag(ProxyOf(other), "sitzung"));
      CHECK_EQ(ProxyOf(other).member_str("kopfzeilen_konto"),
               std::string("anderes"));
      CHECK_EQ(ProxyOf(other).member_str("kopfzeilen_email"),
               std::string("t***@example.org"));
      const HttpResponse free = f.Me(with("fremd-id", pw));
      CHECK_EQ(free.status, 200);
      CHECK_EQ(BodyOf(free).member_str("name"), std::string("anna"));
      CHECK_EQ(ProxyOf(free).member_str("kopfzeilen_konto"),
               std::string("frei"));
      const HttpResponse own = f.Me(with(kAnnaId, pw));
      CHECK_EQ(ProxyOf(own).member_str("kopfzeilen_konto"),
               std::string("eigenes"));
      CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", pw}}))
                   .status,
               200);
      CHECK_EQ(f.Serve(Req("POST", "/v1/chat/completions", kLan,
                           R"({"model": "m"})", {{"Cookie", pw}}))
                   .status,
               200);
    }
    // A token needs no proxy either.
    {
      std::string error;
      const std::string token = f.store->CreateToken("anna", "t", 0, &error);
      CHECK(!token.empty());
      CHECK_EQ(f.Serve(Req("GET", "/v1/models", kLan, {},
                           {{"Authorization", "Bearer " + token}}))
                 .status,
               200);
    }
  }
  // With automatic accounts: the second person gets an account of its own
  // and never works as the first.
  {
    Fixture f(AutoOptions());
    f.AddUser("chef", "admin", "geheim1");
    const std::string anna = CookieOf(Page(&f, Proxied(kAnnaId, kAnnaMail)));
    CHECK(!anna.empty());
    // A work request first: no account is made by it, and it does not run
    // as the first person.
    const std::size_t seen = f.seen.size();
    CHECK_EQ(f.Serve(Req("POST", "/v1/chat/completions", kProxyPeer,
                         R"({"model": "m"})",
                         with("bert-id", anna, "bert@example.org")))
                 .status,
             401);
    CHECK_EQ(f.seen.size(), seen);
    const HttpResponse page = f.Serve(
        Req("GET", "/chat/", kProxyPeer, {},
            with("bert-id", anna, "bert@example.org")));
    CHECK_EQ(page.status, 200);
    const std::string bert = CookieOf(page);
    CHECK(!bert.empty() && bert != anna);
    const auto made = f.store->FindByLink(auth::kProxyProvider, "bert-id");
    CHECK(made.has_value() && made->name == "bert");
    const HttpResponse me = f.Me(with("bert-id", bert));
    CHECK_EQ(BodyOf(me).member_str("name"), std::string("bert"));
    // A password session of the admin with an unknown sign-in: no account
    // is made behind its back.
    const std::string chef = f.LoginCookie("chef", "geheim1");
    const HttpResponse admin = f.Me(with("carl-id", chef, "carl@example.org"));
    CHECK_EQ(BodyOf(admin).member_str("name"), std::string("chef"));
    CHECK_EQ(ProxyOf(admin).member_str("kopfzeilen_konto"),
             std::string("frei"));
    CHECK(!f.store->Find("carl").has_value());
  }
}

void TestAutoFile() {
  // An older users file loads, the new fields survive a reload, and a
  // file without automatic accounts is written as before.
  Fixture f(AutoOptions());
  f.AddUser("chef", "admin", "geheim1");
  const std::string plain = ReadFile(f.store->path());
  CHECK(plain.find("auto") == std::string::npos);
  CHECK_EQ(f.Me(Proxied(kAnnaId, kAnnaMail)).status, 200);
  auth::UserStore again(f.store->path(), kTestRounds);
  std::string error;
  CHECK(again.Load(&error));
  const auto anna = again.Find("anna");
  CHECK(anna.has_value() && anna->automatic() && !anna->auto_partner);
  CHECK(!again.Find("chef")->automatic());
  CHECK(again.AutoRemoved().empty());
  CHECK_EQ(again.AutoCount(0), 1LL);
  // Relocate keeps the registry too.
  auth::UserStore moved(f.dir / "anderswo.json", kTestRounds);
  CHECK(moved.Relocate(f.store->path(), &error));
  CHECK_EQ(moved.AutoCount(0), 1LL);
  // Entries that are no hashes are dropped at load.
  {
    json::Value doc = json::parse(ReadFile(f.store->path()));
    json::Value bad = json::Value::object();
    bad["kennung_sha256"] = "not-a-hash";
    bad["name"] = "x";
    doc["auto_angelegt"].push_back(std::move(bad));
    std::ofstream out(f.dir / "kaputt.json", std::ios::binary);
    out << doc.dump();
    out.close();
    auth::UserStore odd(f.dir / "kaputt.json", kTestRounds);
    CHECK(odd.Load(&error));
    CHECK_EQ(odd.AutoCount(0), 1LL);
  }
}

}  // namespace

int main() {
  TestConfigure();
  TestPresetKeys();
  TestStoreLinks();
  TestClassify();
  TestTrust();
  TestOffAndShortKey();
  TestBlockedAndRights();
  TestLinking();
  TestLogout();
  TestHeadersDropped();
  TestPartnerSync();
  TestMergeRules();
  TestSyncFailures();
  TestResolve();
  TestAdminExempt();
  TestAutoNames();
  TestAutoCreate();
  TestAutoNeedsTrust();
  TestAutoOffIsUnchanged();
  TestAutoRole();
  TestAutoLimits();
  TestAutoRemoved();
  TestAutoPartner();
  TestIdentitySwitch();
  TestAutoFile();
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "router_proxy_login_test: ok\n";
  return 0;
}
