// Portable checks of the C++ HTTP transport (Winsock and POSIX). The main
// suite, http_server_test, drives raw POSIX sockets and is not built on
// Windows; the checks here cover transport behaviour ported from upstream
// gufo-org/gufo that has to hold on both platforms.
// Written with AI assistance (Claude Code).

#include <cctype>
#include <cstddef>
#include <iostream>
#include <string>
#include <string_view>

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

}  // namespace

int main() {
  gufo::platform::SetEnv("NO_COLOR", "1");
  TestCorsPreflight();
  if (failures != 0) {
    std::cout << failures << " HTTP transport check(s) failed.\n";
    return 1;
  }
  std::cout << "Portable HTTP transport checks passed.\n";
  return 0;
}
