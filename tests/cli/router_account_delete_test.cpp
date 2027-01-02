// Account deletion (src/cli/serve/router/auth.*, 2.2.35): a signed-in
// account deletes itself with its chats, sessions, link and results.
// Covers the confirmation (name, password), the last admin, accounts that
// cannot delete themselves, the access log without the sender's address,
// automatic accounts (tombstone, notifier queue file, no new account), the
// pool partner (same kind only, never an admin, never a newer account) and
// deletions the partner did not confirm (kept in a file, sent again after
// a restart). Pure state, no sockets.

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
const std::string kPartnerAddress = "203.0.113.56";
const std::string kPool = "pool-secret-for-the-test";
const std::string kAnnaId = "108234567890123456789";
const std::string kAnnaMail = "anna@example.org";

std::filesystem::path TempDir() {
  const auto base = std::filesystem::temp_directory_path() /
                    ("gufo-account-delete-test-" + auth::RandomHex(4));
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

Headers Proxied(const std::string& id, const std::string& email = {}) {
  Headers headers;
  headers.emplace_back("X-Gufo-Proxy-Key", kKey);
  if (!id.empty())
    headers.emplace_back("X-Auth-Request-User", id);
  if (!email.empty())
    headers.emplace_back("X-Auth-Request-Email", email);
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

std::string Confirm(const std::string& name, const std::string& password = {}) {
  json::Value body = json::Value::object();
  body["bestaetigung"] = name;
  if (!password.empty())
    body["passwort"] = password;
  return body.dump();
}

struct Options {
  bool proxy{true};
  bool auto_create{false};
  std::string pool_secret{kPool};
};

struct Fixture {
  std::filesystem::path dir;
  std::shared_ptr<auth::UserStore> store;
  std::unique_ptr<auth::Gate> gate;
  std::vector<std::string> warnings;
  /// Every purge_user call: "name@created_before".
  std::vector<std::string> purged;
  std::function<HttpResponse(const HttpRequest&)> next;

  explicit Fixture(const Options& options = {},
                   std::filesystem::path reuse = {}) {
    dir = reuse.empty() ? TempDir() : reuse;
    store = std::make_shared<auth::UserStore>(dir / "nutzer" / "nutzer.json",
                                              kTestRounds);
    std::string error;
    CHECK(store->Load(&error));
    auth::Settings settings;
    settings.mode = auth::Mode::kLan;
    settings.loopback = auth::LoopbackPolicy::kAdmin;
    settings.users_file = store->path();
    settings.pool_secret = options.pool_secret;
    auth::Settings::ProxyLogin proxy;
    proxy.on = options.proxy;
    proxy.key = kKey;
    proxy.logout_url = kLogoutUrl;
    proxy.auto_create = options.auto_create;
    settings.ConfigureProxyLogin(proxy, &warnings);
    auth::Gate::Hooks hooks;
    hooks.purge_user = [this](const std::string& name, long long before) {
      purged.push_back(name + "@" + std::to_string(before));
      json::Value out = json::Value::object();
      out["auftraege"] = 2LL;
      return out;
    };
    gate = std::make_unique<auth::Gate>(settings, store, std::move(hooks));
    next = [](const HttpRequest&) {
      return HttpResponse{.status = 200, .reason = "OK", .body = "{}"};
    };
  }
  void Drop() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  void AddUser(const std::string& name, const std::string& role,
               const std::string& password) {
    auth::User user;
    user.name = name;
    user.rolle = role;
    std::string error;
    CHECK(store->Put(user, &error));
    if (!password.empty())
      CHECK(store->SetPassword(name, password, &error));
  }

  HttpResponse Serve(const HttpRequest& req) { return gate->Serve(req, next); }

  std::string LoginCookie(const std::string& name, const std::string& pw) {
    json::Value body = json::Value::object();
    body["name"] = name;
    body["passwort"] = pw;
    const HttpResponse r = Serve(Req("POST", "/login", kLan, body.dump()));
    CHECK_EQ(r.status, 200);
    return CookieOf(r);
  }

  HttpResponse Delete(const std::string& body, Headers headers,
                      const std::string& client = kLan) {
    return Serve(
        Req("POST", "/router/me/loeschen", client, body, std::move(headers)));
  }

  void PutChat(const std::string& cookie, const std::string& id) {
    const HttpResponse r =
        Serve(Req("PUT", "/router/me/chats/" + id, kLan,
                  R"({"titel":"t","nachrichten":[]})", {{"Cookie", cookie}}));
    CHECK_EQ(r.status, 200);
  }
};

auth::FilterCall CallTo(Fixture* target, std::vector<std::string>* sent) {
  return [target, sent](const std::string& body) {
    if (sent != nullptr)
      sent->push_back(body);
    const HttpResponse r = target->Serve(
        Req("POST", "/router/pool/konto-loeschen", kPartnerAddress, body,
            {{"X-Gufo-Pool-Key", kPool}}));
    auth::FilterReply reply;
    reply.status = r.status;
    reply.body = r.body;
    return reply;
  };
}

auth::FilterCall Unreachable(int* calls) {
  return [calls](const std::string&) {
    ++*calls;
    auth::FilterReply reply;
    reply.error = "connect refused";
    return reply;
  };
}

// ---------------------------------------------------------------------------

void TestClassify() {
  CHECK(auth::Classify(Req("POST", "/router/me/loeschen", kLan)).kind ==
        auth::Route::Kind::kMeDelete);
  CHECK(auth::Classify(Req("GET", "/router/me/loeschen", kLan)).kind ==
        auth::Route::Kind::kMeDelete);
  CHECK(auth::Classify(Req("POST", "/router/pool/konto-loeschen", kLan))
            .kind == auth::Route::Kind::kDeleteSync);
}

void TestPasswordAccount() {
  Fixture f;
  f.AddUser("chef", "admin", "chef-pw");
  f.AddUser("paula", "nutzer", "paula-pw");
  f.AddUser("tim", "nutzer", "tim-pw");
  const std::string cookie = f.LoginCookie("paula", "paula-pw");
  const std::string other = f.LoginCookie("paula", "paula-pw");
  const std::string tims = f.LoginCookie("tim", "tim-pw");
  f.PutChat(cookie, "c1");
  f.PutChat(cookie, "c2");
  f.PutChat(tims, "t1");
  CHECK(std::filesystem::exists(f.dir / "nutzer" / "chats" / "paula"));

  // /router/me says what the page asks for.
  {
    const HttpResponse me =
        f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", cookie}}));
    const json::Value me_body1 = BodyOf(me);
    const json::Value* del = me_body1.find("konto_loeschen");
    CHECK(del != nullptr && del->is_object());
    if (del != nullptr) {
      CHECK(Flag(*del, "moeglich"));
      CHECK(Flag(*del, "passwort"));
      CHECK(!Flag(*del, "letzter_admin"));
      CHECK(!Flag(*del, "partner"));
    }
  }
  // Only POST.
  CHECK_EQ(f.Serve(Req("GET", "/router/me/loeschen", kLan, {},
                       {{"Cookie", cookie}}))
               .status,
           405);
  // Without a login: 401.
  CHECK_EQ(f.Delete(Confirm("paula", "paula-pw"), {}).status, 401);
  // Another site's page cannot do it with the cookie.
  {
    const HttpResponse r =
        f.Delete(Confirm("paula", "paula-pw"),
                 {{"Cookie", cookie}, {"Sec-Fetch-Site", "cross-site"}});
    CHECK_EQ(r.status, 403);
    CHECK_EQ(ErrorCode(r), std::string("csrf_rejected"));
  }
  // The name must be typed again, exactly this account's.
  {
    const HttpResponse r =
        f.Delete(Confirm("tim", "paula-pw"), {{"Cookie", cookie}});
    CHECK_EQ(r.status, 400);
    CHECK_EQ(ErrorCode(r), std::string("confirmation_mismatch"));
    CHECK_EQ(f.Delete(Confirm("", "paula-pw"), {{"Cookie", cookie}}).status,
             400);
    CHECK_EQ(f.Delete("[1]", {{"Cookie", cookie}}).status, 400);
  }
  // An account with a password proves it.
  {
    const HttpResponse missing =
        f.Delete(Confirm("paula"), {{"Cookie", cookie}});
    CHECK_EQ(missing.status, 403);
    CHECK_EQ(ErrorCode(missing), std::string("wrong_password"));
    const HttpResponse wrong =
        f.Delete(Confirm("paula", "falsch"), {{"Cookie", cookie}});
    CHECK_EQ(wrong.status, 403);
    CHECK(f.store->Find("paula").has_value());
    CHECK(f.purged.empty());
  }
  // Done: account, sessions, chats; the router's own data through the hook.
  {
    const HttpResponse r =
        f.Delete(Confirm(" Paula ", "paula-pw"), {{"Cookie", cookie}});
    CHECK_EQ(r.status, 200);
    const json::Value body = BodyOf(r);
    CHECK(Flag(body, "ok"));
    CHECK_EQ(body.member_str("geloescht"), std::string("paula"));
    CHECK_EQ(body.member_str("partner"), std::string("kein_partner"));
    CHECK(body.find("weiter") == nullptr);
    if (const json::Value* removed = body.find("entfernt")) {
      CHECK_EQ(removed->member_size("chats"), std::size_t{2});
      CHECK_EQ(removed->member_size("auftraege"), std::size_t{2});
    } else {
      CHECK(false);
    }
    CHECK(Header(r, "Set-Cookie").find("Max-Age=0") != std::string::npos);
    CHECK(!f.store->Find("paula").has_value());
    CHECK_EQ(f.purged.size(), std::size_t{1});
    CHECK_EQ(f.purged.front(), std::string("paula@0"));
    CHECK(!std::filesystem::exists(f.dir / "nutzer" / "chats" / "paula"));
    // Tim's chats stay.
    CHECK(std::filesystem::exists(f.dir / "nutzer" / "chats" / "tim"));
    // Every session of the account ended, the other browser's too.
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", other}}))
                 .status,
             401);
    CHECK_EQ(f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", cookie}}))
                 .status,
             401);
    // The password login is gone as well.
    json::Value login = json::Value::object();
    login["name"] = "paula";
    login["passwort"] = "paula-pw";
    CHECK_EQ(f.Serve(Req("POST", "/login", kLan, login.dump())).status, 401);
  }
  // The access log names the account, never the sender's address.
  {
    const std::string log = ReadFile(f.gate->log_file());
    const auto at = log.find("konto_selbst_geloescht");
    CHECK(at != std::string::npos);
    const auto begin = log.rfind('\n', at);
    const std::string line =
        log.substr(begin == std::string::npos ? 0 : begin + 1,
                   log.find('\n', at) - (begin == std::string::npos ? 0 : begin + 1));
    CHECK(line.find("\tpaula\t") != std::string::npos);
    CHECK(line.find(kLan) == std::string::npos);
    CHECK(log.find("paula-pw") == std::string::npos);
  }
  f.Drop();
}

void TestWhoMayNot() {
  Fixture f;
  f.AddUser("chef", "admin", "chef-pw");
  f.AddUser("robot", "dienst", "");
  // Loopback as admin is no account.
  {
    const HttpResponse r = f.Delete(Confirm("lokal"), {}, "127.0.0.1");
    CHECK_EQ(r.status, 403);
    CHECK_EQ(ErrorCode(r), std::string("no_account"));
  }
  // A service account: the admin deletes it.
  {
    std::string error;
    const std::string token =
        f.store->CreateToken("robot", "film", 0, &error);
    CHECK(!token.empty());
    const HttpResponse r = f.Delete(Confirm("robot"),
                                    {{"Authorization", "Bearer " + token}});
    CHECK_EQ(r.status, 403);
    CHECK_EQ(ErrorCode(r), std::string("account_delete_not_allowed"));
    CHECK(f.store->Find("robot").has_value());
  }
  // The pool partner itself has no account here.
  {
    const HttpResponse r = f.Delete(Confirm("partner"),
                                    {{"X-Gufo-Pool-Key", kPool}},
                                    kPartnerAddress);
    CHECK_EQ(r.status, 403);
  }
  // The last admin stays.
  {
    const std::string cookie = f.LoginCookie("chef", "chef-pw");
    const HttpResponse me =
        f.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", cookie}}));
    const json::Value me_body2 = BodyOf(me);
    const json::Value* del = me_body2.find("konto_loeschen");
    CHECK(del != nullptr && Flag(*del, "letzter_admin") &&
          !Flag(*del, "moeglich"));
    const HttpResponse r =
        f.Delete(Confirm("chef", "chef-pw"), {{"Cookie", cookie}});
    CHECK_EQ(r.status, 409);
    CHECK_EQ(ErrorCode(r), std::string("last_admin"));
    CHECK(f.store->Find("chef").has_value());
    // A blocked admin or one without a password does not count.
    f.AddUser("chef2", "admin", "");
    CHECK_EQ(f.Delete(Confirm("chef", "chef-pw"), {{"Cookie", cookie}}).status,
             409);
    f.AddUser("chef3", "admin", "chef3-pw");
    CHECK_EQ(f.Delete(Confirm("chef", "chef-pw"), {{"Cookie", cookie}}).status,
             200);
    CHECK(!f.store->Find("chef").has_value());
  }
  // The partner's endpoint is the partner's only.
  CHECK_EQ(f.Serve(Req("POST", "/router/pool/konto-loeschen", kLan,
                       R"({"konten":[{"name":"chef3"}]})"))
               .status,
           404);
  CHECK(f.store->Find("chef3").has_value());
  f.Drop();
}

void TestAutomaticAccount() {
  Options options;
  options.auto_create = true;
  Fixture f(options);
  f.AddUser("chef", "admin", "chef-pw");
  // The first visit through the sign-in proxy makes the account.
  const HttpResponse first = f.Serve(
      Req("GET", "/router/me", kProxyPeer, {}, Proxied(kAnnaId, kAnnaMail)));
  CHECK_EQ(first.status, 200);
  const std::string name = BodyOf(first).member_str("name");
  CHECK_EQ(name, std::string("anna"));
  const std::filesystem::path queue =
      f.dir / "nutzer" / auth::kProxyAutoQueueFile;
  CHECK(ReadFile(queue).find(kAnnaMail) != std::string::npos);
  // Another automatic account's line stays in the queue file.
  const HttpResponse bert = f.Serve(Req("GET", "/router/me", kProxyPeer, {},
                                        Proxied("bert-id", "bert@example.org")));
  CHECK_EQ(bert.status, 200);
  const json::Value me_body3 = BodyOf(first);
  const json::Value* del = me_body3.find("konto_loeschen");
  CHECK(del != nullptr && Flag(*del, "moeglich") && !Flag(*del, "passwort"));
  // No password: the name alone confirms.
  const HttpResponse r =
      f.Delete(Confirm("anna"), Proxied(kAnnaId, kAnnaMail), kProxyPeer);
  CHECK_EQ(r.status, 200);
  const json::Value body = BodyOf(r);
  // The proxy would sign the browser in again: its sign-out comes next.
  CHECK_EQ(body.member_str("weiter"), kLogoutUrl);
  CHECK(!f.store->Find("anna").has_value());
  CHECK(!f.store->FindByLink(auth::kProxyProvider, kAnnaId).has_value());
  const std::string left = ReadFile(queue);
  CHECK(left.find(kAnnaMail) == std::string::npos);
  CHECK(left.find("bert@example.org") != std::string::npos);
  // The sign-in gets no new account by itself (as after an admin's delete).
  const HttpResponse again = f.Serve(
      Req("GET", "/router/me", kProxyPeer, {}, Proxied(kAnnaId, kAnnaMail)));
  CHECK_EQ(again.status, 401);
  CHECK(!f.store->Find("anna").has_value());
  f.Drop();
}

void TestPartner() {
  Fixture a;
  Fixture b;
  std::vector<std::string> sent;
  a.gate->SetDeletePartner("b", CallTo(&b, &sent));
  a.AddUser("chef", "admin", "chef-pw");
  b.AddUser("chef", "admin", "chef-pw-b");
  a.AddUser("paula", "nutzer", "pw-a");
  b.AddUser("paula", "nutzer", "pw-b");
  const std::string on_b = b.LoginCookie("paula", "pw-b");
  b.PutChat(on_b, "b1");
  const std::string on_a = a.LoginCookie("paula", "pw-a");
  {
    const HttpResponse me =
        a.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", on_a}}));
    const json::Value me_body4 = BodyOf(me);
    const json::Value* del = me_body4.find("konto_loeschen");
    CHECK(del != nullptr && Flag(*del, "partner"));
  }
  const HttpResponse r = a.Delete(Confirm("paula", "pw-a"), {{"Cookie", on_a}});
  CHECK_EQ(r.status, 200);
  CHECK_EQ(BodyOf(r).member_str("partner"), std::string("erledigt"));
  CHECK(!a.store->Find("paula").has_value());
  CHECK(!b.store->Find("paula").has_value());
  CHECK(!std::filesystem::exists(b.dir / "nutzer" / "chats" / "paula"));
  CHECK_EQ(b.Serve(Req("GET", "/router/me", kLan, {}, {{"Cookie", on_b}}))
               .status,
           401);
  // The partner spares jobs made after the deletion: created_before set.
  CHECK_EQ(b.purged.size(), std::size_t{1});
  CHECK(b.purged.front().starts_with("paula@") &&
        b.purged.front() != "paula@0");
  // Names and times only cross the pool link: no password, no address.
  CHECK(!sent.empty());
  for (const std::string& body : sent) {
    CHECK(body.find("pw-a") == std::string::npos);
    CHECK(body.find(kLan) == std::string::npos);
  }
  CHECK(!std::filesystem::exists(a.dir / "nutzer" /
                                 auth::kAccountDeleteQueueFile));
  CHECK(b.LoginCookie("chef", "chef-pw-b").size() > 0);

  // What the partner keeps: an admin, another kind, a newer account.
  auto ask = [&](const std::string& konten) {
    return BodyOf(b.Serve(Req("POST", "/router/pool/konto-loeschen",
                              kPartnerAddress, konten,
                              {{"X-Gufo-Pool-Key", kPool}})));
  };
  const auto state_of = [](const json::Value& answer, std::size_t i) {
    const json::Value* list = answer.find("konten");
    if (list == nullptr || list->items().size() <= i)
      return std::string("?");
    return list->items()[i].member_str("konto");
  };
  {
    b.AddUser("bert", "nutzer", "bert-pw");
    const json::Value answer = ask(
        R"({"konten":[{"name":"chef","auto":false,"seit_ms":99999999999999},)"
        R"({"name":"bert","auto":true,"seit_ms":99999999999999},)"
        R"({"name":"bert","auto":false,"seit_ms":1000},)"
        R"({"name":"niemand","auto":false,"seit_ms":99999999999999},)"
        R"({"name":"lokal","auto":false}]})");
    CHECK_EQ(state_of(answer, 0), std::string("admin_behalten"));
    CHECK_EQ(state_of(answer, 1), std::string("anderes"));
    CHECK_EQ(state_of(answer, 2), std::string("neuer"));
    CHECK_EQ(state_of(answer, 3), std::string("kein_konto"));
    CHECK_EQ(answer.find("konten")->items().size(), std::size_t{4});
    CHECK(b.store->Find("chef").has_value());
    CHECK(b.store->Find("bert").has_value());
  }
  a.Drop();
  b.Drop();
}

void TestPartnerUnreachable() {
  Fixture a;
  int calls = 0;
  a.gate->SetDeletePartner("b", Unreachable(&calls));
  a.AddUser("chef", "admin", "chef-pw");
  a.AddUser("paula", "nutzer", "pw-a");
  const std::string on_a = a.LoginCookie("paula", "pw-a");
  const HttpResponse r = a.Delete(Confirm("paula", "pw-a"), {{"Cookie", on_a}});
  CHECK_EQ(r.status, 200);
  CHECK_EQ(BodyOf(r).member_str("partner"), std::string("offen"));
  CHECK_EQ(calls, 1);
  CHECK(!a.store->Find("paula").has_value());
  CHECK(a.gate->DeleteSyncOpen());
  const std::filesystem::path file =
      a.dir / "nutzer" / auth::kAccountDeleteQueueFile;
  const std::string saved = ReadFile(file);
  CHECK(saved.find("\"paula\"") != std::string::npos);
  CHECK(saved.find("pw-a") == std::string::npos);
  {
    const json::Value status = a.gate->DeleteSyncStatus();
    CHECK_EQ(status.find("offen")->items().size(), std::size_t{1});
    CHECK(!status.member_str("fehler").empty());
  }
  // The probe asks again at most once a minute.
  CHECK(!a.gate->DeleteSyncDue());
  CHECK(!a.gate->SyncDeletesOnce());
  CHECK_EQ(calls, 2);

  // After a restart the deletion is still owed and goes when the partner
  // answers.
  const std::filesystem::path dir = a.dir;
  a.gate.reset();
  Fixture restarted(Options{}, dir);
  Fixture b;
  b.AddUser("paula", "nutzer", "pw-b");
  CHECK(!restarted.gate->DeleteSyncOpen());  // no partner set yet
  restarted.gate->SetDeletePartner("b", CallTo(&b, nullptr));
  CHECK(restarted.gate->DeleteSyncOpen());
  CHECK(restarted.gate->DeleteSyncDue());
  CHECK(restarted.gate->SyncDeletesOnce());
  CHECK(!restarted.gate->DeleteSyncOpen());
  CHECK(!b.store->Find("paula").has_value());
  CHECK(!std::filesystem::exists(file));
  // A partner without the endpoint (404) keeps it owed.
  restarted.AddUser("chef2", "admin", "chef2-pw");
  restarted.AddUser("tim", "nutzer", "tim-pw");
  restarted.gate->SetDeletePartner("old", [](const std::string&) {
    auth::FilterReply reply;
    reply.status = 404;
    reply.body = "{}";
    return reply;
  });
  const std::string tims = restarted.LoginCookie("tim", "tim-pw");
  const HttpResponse t =
      restarted.Delete(Confirm("tim", "tim-pw"), {{"Cookie", tims}});
  CHECK_EQ(t.status, 200);
  CHECK_EQ(BodyOf(t).member_str("partner"), std::string("offen"));
  CHECK(restarted.gate->DeleteSyncOpen());
  // Not asked again by the probe until the next start.
  CHECK(!restarted.gate->DeleteSyncDue());
  CHECK(Flag(restarted.gate->DeleteSyncStatus(), "partner_ohne_loeschung"));
  restarted.Drop();
  b.Drop();
}

}  // namespace

int main() {
  TestClassify();
  TestPasswordAccount();
  TestWhoMayNot();
  TestAutomaticAccount();
  TestPartner();
  TestPartnerUnreachable();
  if (failures != 0) {
    std::cerr << failures << " account deletion checks failed\n";
    return 1;
  }
  std::cout << "All account deletion tests passed.\n";
  return 0;
}
