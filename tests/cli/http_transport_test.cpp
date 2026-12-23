// Portable checks of the C++ HTTP transport (Winsock and POSIX). The main
// suite, http_server_test, drives raw POSIX sockets and is not built on
// Windows; the checks here cover transport behaviour ported from upstream
// gufo-org/gufo that has to hold on both platforms.
// Written with AI assistance (Claude Code).

#include <cctype>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/core/platform/env.hpp"
#include "tests/cli/http_server_test_support.hpp"

namespace {

int failures = 0;

void Check(bool ok, std::string_view what, std::string_view detail = {}) {
  std::cout << (ok ? "PASS " : "FAIL ") << what;
  if (!ok && !detail.empty())
    std::cout << "  [" << detail << "]";
  std::cout << std::endl;
  if (!ok)
    ++failures;
}

std::string Lower(std::string_view text) {
  std::string out(text);
  for (char& c : out)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::string Head(const std::string& response) {
  return response.substr(0, response.find("\r\n\r\n"));
}

// Case-insensitive value of the first response header field `name`, or "".
std::string HeaderField(const std::string& response, std::string_view name) {
  const std::string head = Head(response);
  const std::string lowered = Lower(head);
  const std::string key = "\r\n" + Lower(name) + ":";
  const auto at = lowered.find(key);
  if (at == std::string::npos)
    return "";
  auto begin = at + key.size();
  auto end = head.find("\r\n", begin);
  if (end == std::string::npos)
    end = head.size();
  while (begin < end && (head[begin] == ' ' || head[begin] == '\t'))
    ++begin;
  return head.substr(begin, end - begin);
}

std::size_t HeaderCount(const std::string& response, std::string_view name) {
  const std::string lowered = Lower(Head(response));
  const std::string key = "\r\n" + Lower(name) + ":";
  std::size_t count = 0;
  for (auto at = lowered.find(key); at != std::string::npos;
       at = lowered.find(key, at + 1))
    ++count;
  return count;
}

bool HasStatus(const std::string& response, int status) {
  return response.starts_with("HTTP/1.1 " + std::to_string(status) + " ");
}

// Upstream gufo-org/gufo#1837 (#1737 there): browser OpenAI clients (the
// OpenAI JS SDK, ONLYOFFICE's AI plugin) preflight with their own
// `x-stainless-*` headers. The preflight echoes the requested names once each
// is a valid token, and keeps the fixed list otherwise.
void TestCorsPreflight() {
  RunningServer server;
  const auto preflight = [&](std::string_view path,
                             std::string_view request_headers) {
    std::string request = "OPTIONS " + std::string(path) +
                          " HTTP/1.1\r\nHost: x\r\n"
                          "Origin: onlyoffice://plugin\r\n"
                          "Access-Control-Request-Method: POST\r\n";
    if (!request_headers.empty()) {
      request +=
          "Access-Control-Request-Headers: " + std::string(request_headers) +
          "\r\n";
    }
    return server.Send(request + "\r\n");
  };
  constexpr std::string_view kFixed = "Content-Type, Authorization, Range";
  constexpr std::string_view kStainless =
      "authorization,x-stainless-arch,x-stainless-lang,x-stainless-os,"
      "x-stainless-package-version,x-stainless-retry-count,x-stainless-"
      "runtime,x-stainless-runtime-version";
  constexpr std::string_view kEchoed =
      "authorization, x-stainless-arch, x-stainless-lang, x-stainless-os, "
      "x-stainless-package-version, x-stainless-retry-count, x-stainless-"
      "runtime, x-stainless-runtime-version";
  for (const std::string_view path :
       {"/v1/models", "/v1/chat/completions", "/v1/completions",
        "/v1/responses", "/v1/messages", "/v1/embeddings",
        "/v1/audio/transcriptions", "/v1/audio/speech",
        "/v1/images/generations", "/v1/files/abc/content"}) {
    const auto response = preflight(path, kStainless);
    Check(HasStatus(response, 204) &&
              HeaderField(response, "Access-Control-Allow-Origin") == "*" &&
              HeaderField(response, "Access-Control-Allow-Headers") ==
                  kEchoed &&
              HeaderCount(response, "Access-Control-Allow-Headers") == 1 &&
              HeaderField(response, "Vary") ==
                  "Access-Control-Request-Headers" &&
              HeaderField(response, "Access-Control-Allow-Methods")
                      .find("POST") != std::string::npos,
          "preflight echoes the requested headers: " + std::string(path),
          Head(response));
  }
  Check(HeaderField(preflight("/v1/models", " Content-Type ,\tX-Foo "),
                    "Access-Control-Allow-Headers") == "Content-Type, X-Foo",
        "preflight trims optional whitespace");
  Check(HeaderField(preflight("/v1/models", ",authorization,,x-a, "),
                    "Access-Control-Allow-Headers") == "authorization, x-a",
        "preflight skips empty list elements");
  const auto repeated = server.Send(
      "OPTIONS /v1/models HTTP/1.1\r\nHost: x\r\n"
      "Access-Control-Request-Headers: authorization\r\n"
      "Access-Control-Request-Headers: x-a, x-b\r\n\r\n");
  Check(HasStatus(repeated, 204) &&
            HeaderField(repeated, "Access-Control-Allow-Headers") ==
                "authorization, x-a, x-b",
        "repeated request fields form one list", Head(repeated));
  for (const std::string_view bad :
       {"authorization, bad header", "x-a;b", "\"x-a\"", "x-\xc3\xa9", ", ,"}) {
    const auto response = preflight("/v1/models", bad);
    Check(HasStatus(response, 204) &&
              HeaderField(response, "Access-Control-Allow-Headers") == kFixed &&
              HeaderCount(response, "Access-Control-Allow-Headers") == 1,
          "a malformed list keeps the fixed list: " + std::string(bad),
          Head(response));
  }
  const auto plain = preflight("/v1/models", "");
  Check(HasStatus(plain, 204) &&
            HeaderField(plain, "Access-Control-Allow-Headers") == kFixed &&
            HeaderField(plain, "Vary") == "Access-Control-Request-Headers",
        "a preflight naming no headers keeps the fixed list", Head(plain));
  const auto health = server.Send(
      "GET /health HTTP/1.1\r\nOrigin: onlyoffice://plugin\r\n\r\n");
  Check(HasStatus(health, 200) &&
            HeaderField(health, "Access-Control-Allow-Origin") == "*" &&
            HeaderField(health, "Access-Control-Allow-Headers") == kFixed &&
            HeaderCount(health, "Access-Control-Allow-Headers") == 1,
        "other responses keep the fixed list once", Head(health));
}

// Upstream gufo-org/gufo#1791: a health poll is answered when every
// connection slot is taken; any other request keeps the 503 refusal.
void TestHealthAtConnectionLimit() {
  const auto roundtrip = [](net::Socket fd, std::string_view request) {
    while (!request.empty()) {
      const auto count = net::SendNoSignal(fd, request.data(), request.size());
      if (count <= 0)
        break;
      request.remove_prefix(static_cast<std::size_t>(count));
    }
    std::string response;
    char buffer[2048];
    for (;;) {
      const auto count = net::Receive(fd, buffer, sizeof(buffer));
      if (count <= 0)
        break;
      response.append(buffer, static_cast<std::size_t>(count));
    }
    net::CloseSocket(fd);
    return response;
  };
  {
    RunningServer server({.max_connections = 2});
    // Both slots hold a connection the server is still reading from.
    const net::Socket idle_a = server.Connect();
    const net::Socket idle_b = server.Connect();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    for (const std::string_view path :
         {"/health", "/", "/v1/health", "/healthz", "/health?x=1"}) {
      const auto health = roundtrip(
          server.Connect(),
          "GET " + std::string(path) + " HTTP/1.1\r\nHost: x\r\n\r\n");
      Check(HasStatus(health, 200) &&
                health.find("\"status\":\"ok\"") != std::string::npos &&
                HeaderField(health, "Access-Control-Allow-Origin") == "*" &&
                HeaderField(health, "Connection") == "close",
            "health poll at the connection limit: " + std::string(path),
            health);
    }
    for (const std::string_view request :
         {"GET /ready HTTP/1.1\r\n\r\n", "GET /v1/models HTTP/1.1\r\n\r\n",
          "POST /health HTTP/1.1\r\nContent-Length: 0\r\n\r\n",
          "GET /healthy HTTP/1.1\r\n\r\n", "GET /health\r\n\r\n"}) {
      const auto refused = roundtrip(server.Connect(), request);
      Check(HasStatus(refused, 503) &&
                refused.find("connection limit reached") != std::string::npos &&
                HeaderField(refused, "Retry-After") == "1",
            "other requests at the limit are refused: " +
                std::string(request.substr(0, request.find('\r'))),
            refused);
    }
    // A client that connects and sends nothing is refused after the wait.
    const auto started = std::chrono::steady_clock::now();
    const auto silent = roundtrip(server.Connect(), "");
    const auto waited = std::chrono::steady_clock::now() - started;
    Check(HasStatus(silent, 503) && waited < std::chrono::seconds(2),
          "a silent connection at the limit is refused after a bounded wait",
          silent);
    // More polls at once than there are threads for them: every one is
    // answered, with the health answer or the immediate refusal.
    std::vector<net::Socket> burst;
    for (int i = 0; i < 12; ++i)
      burst.push_back(server.Connect());
    int answered = 0, ok = 0;
    for (const net::Socket fd : burst) {
      // An immediate refusal is already there and its connection closed;
      // only a connection still being read gets the request.
      const bool refused_already = net::PollReadable(fd, 50) > 0;
      const auto response = roundtrip(
          fd, refused_already ? std::string_view{}
                              : std::string_view{
                                    "GET /health HTTP/1.1\r\n\r\n"});
      answered += HasStatus(response, 200) || HasStatus(response, 503) ? 1 : 0;
      ok += HasStatus(response, 200) ? 1 : 0;
    }
    Check(answered == 12 && ok >= 1, "a burst of polls is always answered",
          std::to_string(answered) + " answered, " + std::to_string(ok) +
              " ok");
    net::CloseSocket(idle_a);
    net::CloseSocket(idle_b);
    // With the slots free again the ordinary pipeline answers.
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const auto normal = server.Send("GET /health HTTP/1.1\r\n\r\n");
    Check(HasStatus(normal, 200) && !HeaderField(normal, "X-Request-ID").empty(),
          "below the limit the request pipeline answers", normal);
  }
  // A front (dispatcher) without a liveness hook keeps the refusal; with one
  // it answers its health paths, but not its own root.
  for (const bool hook : {false, true}) {
    gufo::server::HttpServerOptions options;
    options.max_connections = 1;
    options.dispatcher = [](const gufo::server::HttpRequest&) {
      return gufo::server::HttpResponse{.body = "dispatched"};
    };
    if (hook) {
      options.liveness = [] {
        return gufo::server::HttpResponse{.body = "{\"status\":\"ok\"}"};
      };
    }
    HttpServer front("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                     options);
    std::string error;
    if (!front.start(&error)) {
      Check(false, "front starts", error);
      return;
    }
    std::jthread run([&front] { front.run(false); });
    const auto connect = [&front] {
      sockaddr_in address{};
      address.sin_family = AF_INET;
      address.sin_port = htons(static_cast<unsigned short>(front.port()));
      ::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
      const net::Socket fd = net::CreateStreamSocket(AF_INET);
      (void)net::SetSocketTimeouts(fd, 3'000);
      (void)::connect(fd, reinterpret_cast<const sockaddr*>(&address),
                      sizeof(address));
      return fd;
    };
    const net::Socket idle = connect();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const auto health =
        roundtrip(connect(), "GET /health HTTP/1.1\r\n\r\n");
    const auto root = roundtrip(connect(), "GET / HTTP/1.1\r\n\r\n");
    Check(HasStatus(health, hook ? 200 : 503) &&
              (!hook || health.ends_with("{\"status\":\"ok\"}")),
          hook ? "a front with a liveness hook answers /health at the limit"
               : "a front without a liveness hook keeps the refusal",
          health);
    Check(HasStatus(root, 503), "a front's root is not a health alias", root);
    net::CloseSocket(idle);
    front.stop();
  }
}

}  // namespace

int main() {
  gufo::platform::SetEnv("NO_COLOR", "1");
  TestCorsPreflight();
  TestHealthAtConnectionLimit();
  if (failures != 0) {
    std::cout << failures << " HTTP transport check(s) failed.\n";
    return 1;
  }
  std::cout << "Portable HTTP transport checks passed.\n";
  return 0;
}
