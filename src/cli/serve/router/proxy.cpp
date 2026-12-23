#include "src/cli/serve/router/proxy.hpp"

#include "src/core/platform/net.hpp"

#ifndef _WIN32
#include <sys/select.h>
#include <sys/time.h>
#endif

#include <algorithm>

#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/logging.hpp"
#include "src/core/json.hpp"

namespace gufo::router {
namespace {

using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using gufo::server::Logger;

using Milliseconds = std::chrono::milliseconds;

/// Receive timeout while streaming a body: bounds how long a cancelled
/// request takes to notice between upstream chunks.
constexpr Milliseconds kBodyPollInterval{50};
/// Bound for forwarding the request to the worker.
constexpr Milliseconds kHeaderBudget{std::chrono::seconds(30)};
/// Wait slice for the response head. A worker answers a non-streamed request
/// only once it is complete (minutes for a long reply), so the head is
/// awaited for as long as the client stays connected.
constexpr Milliseconds kHeadPollInterval{std::chrono::seconds(1)};

bool IEquals(std::string_view lhs, std::string_view rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

bool IsHopByHop(std::string_view name) {
  return IEquals(name, "Connection") || IEquals(name, "Keep-Alive") ||
         IEquals(name, "Transfer-Encoding") || IEquals(name, "Upgrade");
}

bool IsDroppedRequestHeader(std::string_view name) {
  // Expect: the front has already received the whole body. Forwarded, it
  // makes the worker answer "100 Continue" before the real response.
  return IsHopByHop(name) || IEquals(name, "Authorization") ||
         IEquals(name, "Host") || IEquals(name, "Content-Length") ||
         IEquals(name, "Expect") || IEquals(name, "TE") ||
         IEquals(name, "Proxy-Connection");
}

/// An interim 1xx head (100 Continue, 103 Early Hints) that precedes the
/// final one. 101 switches protocols and is final for this exchange.
bool IsInterimHead(std::string_view data) {
  return data.size() >= 12 && data.starts_with("HTTP/1.") && data[8] == ' ' &&
         data[9] == '1' && data.substr(9, 3) != "101";
}

std::string Trim(std::string value) {
  const auto not_space = [](unsigned char c) { return c != ' ' && c != '\t'; };
  while (!value.empty() &&
         !not_space(static_cast<unsigned char>(value.back()))) {
    value.pop_back();
  }
  std::size_t begin = 0;
  while (begin < value.size() &&
         !not_space(static_cast<unsigned char>(value[begin]))) {
    ++begin;
  }
  return value.substr(begin);
}

HttpResponse UpstreamUnavailable(std::string_view detail) {
  json::Value error = json::Value::object();
  error["message"] = "upstream worker unavailable: " + std::string(detail);
  error["type"] = "server_error";
  error["code"] = "upstream_unavailable";
  json::Value body = json::Value::object();
  body["error"] = std::move(error);
  HttpResponse response;
  response.status = 502;
  response.reason = "Bad Gateway";
  response.body = body.dump();
  response.log_details = "upstream_unavailable detail=" + std::string(detail);
  return response;
}

/// TCP keepalive: probes after 30 s of silence, every 5 s, 4 misses end
/// the connection (a dead remote link fails in about a minute instead of
/// never). Best effort; options the platform lacks are skipped.
void EnableKeepalive(net::Socket socket) {
  const int on = 1;
  (void)::setsockopt(socket, SOL_SOCKET, SO_KEEPALIVE,
                     reinterpret_cast<const char*>(&on), sizeof(on));
#if defined(TCP_KEEPIDLE)
  const int idle = 30;
  (void)::setsockopt(socket, IPPROTO_TCP, TCP_KEEPIDLE,
                     reinterpret_cast<const char*>(&idle), sizeof(idle));
#endif
#if defined(TCP_KEEPINTVL)
  const int interval = 5;
  (void)::setsockopt(socket, IPPROTO_TCP, TCP_KEEPINTVL,
                     reinterpret_cast<const char*>(&interval),
                     sizeof(interval));
#endif
#if defined(TCP_KEEPCNT)
  const int count = 4;
  (void)::setsockopt(socket, IPPROTO_TCP, TCP_KEEPCNT,
                     reinterpret_cast<const char*>(&count), sizeof(count));
#endif
}

/// connect() bounded by `timeout`: non-blocking connect, wait until the
/// socket is writable (or failed), then back to blocking mode. Returns 0 or
/// the socket error; ETIMEDOUT/WSAETIMEDOUT when the bound passed.
int ConnectWithTimeout(net::Socket socket, const sockaddr* address,
                       net::SocklenT length, Milliseconds timeout) {
  if (!net::SetNonBlocking(socket)) {
    return net::LastSocketError();
  }
  if (::connect(socket, address, length) != 0) {
    const int started = net::LastSocketError();
#ifdef _WIN32
    if (started != WSAEWOULDBLOCK) {
      return started;
    }
#else
    if (started != EINPROGRESS && started != EINTR) {
      return started;
    }
#endif
    fd_set writable;
    fd_set failed;
    FD_ZERO(&writable);
    FD_ZERO(&failed);
    FD_SET(socket, &writable);
    FD_SET(socket, &failed);
    timeval wait{static_cast<long>(timeout.count() / 1000),
                 static_cast<long>((timeout.count() % 1000) * 1000)};
    // Winsock reports a refused non-blocking connect in the except set.
    const int ready = ::select(static_cast<int>(socket) + 1, nullptr,
                               &writable, &failed, &wait);
    if (ready == 0) {
#ifdef _WIN32
      return WSAETIMEDOUT;
#else
      return ETIMEDOUT;
#endif
    }
    if (ready < 0) {
      return net::LastSocketError();
    }
    int socket_error = 0;
    net::SocklenT size = sizeof(socket_error);
    if (::getsockopt(socket, SOL_SOCKET, SO_ERROR,
                     reinterpret_cast<char*>(&socket_error), &size) != 0) {
      return net::LastSocketError();
    }
    if (socket_error != 0) {
      return socket_error;
    }
  }
  return net::SetBlocking(socket) ? 0 : net::LastSocketError();
}

int ConnectTo(const UpstreamTarget& target, std::string* error) {
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  const std::string service = std::to_string(target.port);
  addrinfo* results = nullptr;
  const int rc =
      ::getaddrinfo(target.host.c_str(), service.c_str(), &hints, &results);
  if (rc != 0 || results == nullptr) {
    *error = "resolve failed";
    return -1;
  }
  int fd = -1;
  int connect_error = 0;
  for (addrinfo* info = results; info != nullptr; info = info->ai_next) {
    const net::Socket socket = net::CreateStreamSocket(info->ai_family);
    if (socket == net::kInvalidSocket) {
      continue;
    }
    if (target.keepalive) {
      EnableKeepalive(socket);
    }
    if (target.connect_timeout.count() > 0) {
      connect_error = ConnectWithTimeout(
          socket, info->ai_addr, static_cast<net::SocklenT>(info->ai_addrlen),
          target.connect_timeout);
      if (connect_error == 0) {
        fd = static_cast<int>(socket);
        break;
      }
    } else if (::connect(socket, info->ai_addr,
                         static_cast<net::SocklenT>(info->ai_addrlen)) == 0) {
      fd = static_cast<int>(socket);
      break;
    } else {
      connect_error = net::LastSocketError();
    }
    net::CloseSocket(socket);
  }
  ::freeaddrinfo(results);
  if (fd < 0) {
#ifdef _WIN32
    const bool timed_out = connect_error == WSAETIMEDOUT;
#else
    const bool timed_out = connect_error == ETIMEDOUT;
#endif
    *error = timed_out && target.connect_timeout.count() > 0
                 ? "connect timed out after " +
                       std::to_string(target.connect_timeout.count()) + " ms"
                 : "connect failed (socket error " +
                       std::to_string(connect_error) + ")";
  }
  return fd;
}

bool SendAll(int fd, std::string_view payload) {
  while (!payload.empty()) {
    const auto count = net::SendNoSignal(fd, payload.data(), payload.size());
    if (count < 0 && net::IsSocketInterrupted()) {
      continue;
    }
    if (count <= 0) {
      return false;
    }
    payload.remove_prefix(static_cast<std::size_t>(count));
  }
  return true;
}

bool IsNumericAddress(const std::string& text) {
  in_addr ipv4{};
  in6_addr ipv6{};
  return ::inet_pton(AF_INET, text.c_str(), &ipv4) == 1 ||
         ::inet_pton(AF_INET6, text.c_str(), &ipv6) == 1;
}

}  // namespace

std::string UpstreamForwardedFor(const UpstreamTarget& target,
                                 const HttpRequest& request) {
  if (!target.forward_client || !IsNumericAddress(request.client_id))
    return {};
  std::string out;
  for (const auto& [name, value] : request.headers) {
    if (!IEquals(name, "X-Forwarded-For"))
      continue;
    const std::string entry = Trim(value);
    if (entry.empty())
      continue;
    if (!out.empty())
      out += ", ";
    out += entry;
  }
  if (!out.empty())
    out += ", ";
  out += request.client_id;
  return out;
}

namespace {

std::string BuildUpstreamRequest(const UpstreamTarget& target,
                                 const HttpRequest& request) {
  std::string out;
  out += request.method.empty() ? "GET" : request.method;
  out += ' ';
  out += request.path.empty() ? "/" : request.path;
  if (!request.query.empty()) {
    out += '?';
    out += request.query;
  }
  out += " HTTP/1.1\r\n";
  const std::string forwarded_for = UpstreamForwardedFor(target, request);
  for (const auto& [name, value] : request.headers) {
    const bool replaced =
        std::any_of(target.extra_headers.begin(), target.extra_headers.end(),
                    [&name](const auto& extra) {
                      return IEquals(extra.first, name);
                    }) ||
        (!forwarded_for.empty() && IEquals(name, "X-Forwarded-For"));
    if (!IsDroppedRequestHeader(name) && !replaced) {
      out += name;
      out += ": ";
      out += value;
      out += "\r\n";
    }
  }
  for (const auto& [name, value] : target.extra_headers) {
    out += name;
    out += ": ";
    out += value;
    out += "\r\n";
  }
  if (!forwarded_for.empty())
    out += "X-Forwarded-For: " + forwarded_for + "\r\n";
  out += "Host: " + target.host + ":" + std::to_string(target.port) + "\r\n";
  out += "Connection: close\r\n";
  if (!request.body.empty()) {
    out += "Content-Length: " + std::to_string(request.body.size()) + "\r\n";
  }
  out += "\r\n";
  out += request.body;
  return out;
}

/// recv with a timeout. Returns >0 bytes or 0 on EOF; on -1, *timed_out
/// distinguishes a timeout from a hard error, and *socket_error (when given)
/// holds the error code of a hard error.
/// The wait is a poll() for readability, not SO_RCVTIMEO: Winsock documents
/// a connection whose blocking recv timed out as "in an indeterminate state"
/// that "should be closed", and the relay ran into that timeout every 50 ms
/// between two tokens of a stream (15.11.: streams ended early on the .56).
std::intptr_t Receive(int fd, Milliseconds timeout, char* buffer,
                      std::size_t size, bool* timed_out,
                      int* socket_error = nullptr) {
  const int slice =
      static_cast<int>(std::max<long long>(timeout.count(), 1));
  for (;;) {
    const int ready = net::PollReadable(static_cast<net::Socket>(fd), slice);
    if (ready == 0) {
      *timed_out = true;
      return -1;
    }
    if (ready < 0) {
      if (net::IsSocketInterrupted()) {
        continue;
      }
      *timed_out = false;
      if (socket_error != nullptr) {
        *socket_error = net::LastSocketError();
      }
      return -1;
    }
    // Readable, closed or failed: recv returns at once.
    const auto count = net::Receive(fd, buffer, size, 0);
    if (count >= 0) {
      *timed_out = false;
      return count;
    }
    if (net::IsSocketInterrupted()) {
      continue;
    }
    *timed_out = net::IsSocketWouldBlockOrTimeout();
    if (!*timed_out && socket_error != nullptr) {
      *socket_error = net::LastSocketError();
    }
    return -1;
  }
}

enum class Framing { kContentLength, kChunked, kToClose };

struct UpstreamHead {
  int status{0};
  std::string reason;
  std::vector<std::pair<std::string, std::string>> headers;
  Framing framing{Framing::kToClose};
  std::size_t content_length{0};
  std::string remainder;  // body bytes received together with the head
};

/// Read status line + headers. Returns false on EOF before headers, a client
/// that went away while waiting, a passed `head_timeout` or a malformed head.
/// Without `head_timeout` there is no deadline: the worker's own request
/// limits end a stuck request, and its exit closes the connection.
bool ReadHead(int fd, const gufo::server::HttpRequest& front,
              Milliseconds head_timeout, UpstreamHead* head,
              std::string* error) {
  const auto deadline = std::chrono::steady_clock::now() + head_timeout;
  std::string data;
  std::size_t header_end = std::string::npos;
  char buffer[4096];
  while (header_end == std::string::npos) {
    bool timed_out = false;
    const Milliseconds slice =
        head_timeout.count() > 0 ? std::min(kHeadPollInterval, head_timeout)
                                 : kHeadPollInterval;
    const auto count = Receive(fd, slice, buffer, sizeof(buffer), &timed_out);
    if (count == 0) {
      *error = "connection closed before headers";
      return false;
    }
    if (count < 0 && timed_out) {
      if (front.is_cancelled && front.is_cancelled()) {
        *error = "client disconnected while waiting for the worker";
        return false;
      }
      if (head_timeout.count() > 0 &&
          std::chrono::steady_clock::now() >= deadline) {
        *error = "no response head within " +
                 std::to_string(head_timeout.count()) + " ms";
        return false;
      }
      continue;
    }
    if (count < 0) {
      *error = "receive failed (socket error " + std::to_string(net::LastSocketError()) + ")";
      return false;
    }
    data.append(buffer, static_cast<std::size_t>(count));
    if (data.size() > 1024 * 1024) {
      *error = "response headers too large";
      return false;
    }
    header_end = data.find("\r\n\r\n");
    // Relayed as final, an interim head would hand the client the real
    // response as its body.
    while (header_end != std::string::npos && IsInterimHead(data)) {
      data.erase(0, header_end + 4);
      header_end = data.find("\r\n\r\n");
    }
  }
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos < header_end) {
    const auto next = data.find("\r\n", pos);
    if (next == std::string::npos || next > header_end) {
      lines.push_back(data.substr(pos, header_end - pos));
      break;
    }
    lines.push_back(data.substr(pos, next - pos));
    pos = next + 2;
  }
  if (lines.empty() || lines[0].compare(0, 5, "HTTP/") != 0) {
    *error = "malformed status line";
    return false;
  }
  const auto first_space = lines[0].find(' ');
  const auto second_space = first_space == std::string::npos
                                ? std::string::npos
                                : lines[0].find(' ', first_space + 1);
  const std::string code =
      lines[0].substr(first_space + 1, second_space == std::string::npos
                                           ? std::string::npos
                                           : second_space - first_space - 1);
  head->status = std::atoi(code.c_str());
  if (head->status < 100 || head->status > 599) {
    *error = "invalid status code";
    return false;
  }
  if (second_space != std::string::npos) {
    head->reason = Trim(lines[0].substr(second_space + 1));
  }
  for (std::size_t i = 1; i < lines.size(); ++i) {
    const auto colon = lines[i].find(':');
    if (colon == std::string::npos) {
      continue;
    }
    const std::string name = Trim(lines[i].substr(0, colon));
    const std::string value = Trim(lines[i].substr(colon + 1));
    if (IEquals(name, "Transfer-Encoding") && IEquals(value, "chunked")) {
      head->framing = Framing::kChunked;
    }
    if (IEquals(name, "Content-Length")) {
      head->content_length =
          static_cast<std::size_t>(std::strtoull(value.c_str(), nullptr, 10));
    }
    if (!IsHopByHop(name)) {
      head->headers.emplace_back(name, value);
    }
  }
  if (head->framing != Framing::kChunked && head->content_length > 0) {
    head->framing = Framing::kContentLength;
  }
  head->remainder = data.substr(header_end + 4);
  return true;
}

/// Single close point for the upstream socket: closed explicitly when the
/// stream ends, otherwise when the last owner (streaming body or scope) is
/// dropped without streaming.
struct SocketCell {
  std::atomic<int> fd{-1};
  SocketCell() = default;
  SocketCell(const SocketCell&) = delete;
  SocketCell& operator=(const SocketCell&) = delete;
  ~SocketCell() { Close(); }
  void Close() {
    const int owned = fd.exchange(-1);
    if (owned >= 0) {
      net::CloseSocket(owned);
    }
  }
};

bool Cancelled(const HttpRequest& request) {
  return request.is_cancelled && request.is_cancelled();
}

/// Why a relayed body stopped before the worker's end of message. Empty
/// `code`: the body ended as the framing says (or the client write failed,
/// which the front already logs as a disconnect).
struct RelayEnd {
  std::string code;
  std::string detail;
  std::size_t bytes{0};  // upstream body bytes received
  std::chrono::steady_clock::time_point last_byte{
      std::chrono::steady_clock::now()};
};

/// Read one more socket slice, honouring cancellation while the upstream is
/// silent. Returns false to stop streaming and records why in `end`.
bool Refill(int fd, std::string& buffer, const HttpRequest& request,
            RelayEnd& end) {
  char raw[8192];
  for (;;) {
    if (Cancelled(request)) {
      end.code = "client_disconnected";
      return false;
    }
    bool timed_out = false;
    int socket_error = 0;
    const auto count = Receive(fd, kBodyPollInterval, raw, sizeof(raw),
                               &timed_out, &socket_error);
    if (count > 0) {
      buffer.append(raw, static_cast<std::size_t>(count));
      end.bytes += static_cast<std::size_t>(count);
      end.last_byte = std::chrono::steady_clock::now();
      return true;
    }
    if (count == 0) {
      end.code = "upstream_closed";
      end.detail = "worker closed the connection";
      return false;
    }
    if (!timed_out) {
      end.code = "upstream_receive_failed";
      end.detail = "socket error " + std::to_string(socket_error);
      return false;
    }
  }
}

/// Largest accepted chunk payload: 1 GiB.
constexpr std::size_t kMaxChunkBytes = static_cast<std::size_t>(1) << 30;

/// Strict chunk-size parse: only hex digits (extensions stripped by the
/// caller), non-empty and within kMaxChunkBytes. Rejects anything else,
/// including values large enough to wrap the size arithmetic.
bool ParseChunkSize(std::string_view token, std::size_t* size) {
  if (token.empty() || token.size() > 16) {
    return false;
  }
  for (const char c : token) {
    if (std::isxdigit(static_cast<unsigned char>(c)) == 0) {
      return false;
    }
  }
  // At most 16 hex digits, so strtoull cannot wrap or saturate.
  const unsigned long long value =
      std::strtoull(std::string(token).c_str(), nullptr, 16);
  if (value > kMaxChunkBytes) {
    return false;
  }
  *size = static_cast<std::size_t>(value);
  return true;
}

/// Printable excerpt of raw bytes for a log line.
std::string Excerpt(std::string_view data) {
  std::string out;
  for (const char c : data.substr(0, 48)) {
    const auto byte = static_cast<unsigned char>(c);
    if (byte == '\r') {
      out += "\\r";
    } else if (byte == '\n') {
      out += "\\n";
    } else if (byte < 0x20 || byte >= 0x7f || c == '"') {
      out += '.';
    } else {
      out += c;
    }
  }
  return out;
}

void StreamContentLength(int fd, std::string buffer, std::size_t remaining,
                         const HttpResponse::BodyWriter& write,
                         const HttpRequest& request, RelayEnd& end) {
  if (buffer.size() > remaining) {
    buffer.resize(remaining);
  }
  if (!buffer.empty() && !write(buffer)) {
    return;
  }
  remaining -= buffer.size();
  while (remaining > 0) {
    buffer.clear();
    if (!Refill(fd, buffer, request, end)) {
      end.detail += ", " + std::to_string(remaining) +
                    " bytes of the Content-Length missing";
      return;
    }
    if (buffer.size() > remaining) {
      buffer.resize(remaining);
    }
    if (!write(buffer)) {
      return;
    }
    remaining -= buffer.size();
  }
}

void StreamChunked(int fd, std::string buffer,
                   const HttpResponse::BodyWriter& write,
                   const HttpRequest& request, RelayEnd& end) {
  for (;;) {
    if (Cancelled(request)) {
      end.code = "client_disconnected";
      return;
    }
    const auto line_end = buffer.find("\r\n");
    if (line_end == std::string::npos) {
      if (!Refill(fd, buffer, request, end)) {
        end.detail += ", before a chunk size line";
        return;
      }
      continue;
    }
    std::string size_line = buffer.substr(0, line_end);
    const auto extension = size_line.find(';');
    if (extension != std::string::npos) {
      size_line.resize(extension);
    }
    std::size_t payload = 0;
    if (!ParseChunkSize(size_line, &payload)) {
      end.code = "upstream_bad_framing";
      end.detail = "invalid chunk size line '" + Excerpt(buffer) + "'";
      return;
    }
    const std::size_t consumed = line_end + 2;
    if (payload == 0) {
      return;  // final chunk; trailers are ignored
    }
    while (buffer.size() < consumed + payload + 2) {
      if (!Refill(fd, buffer, request, end)) {
        end.detail += ", inside a chunk of " + std::to_string(payload) +
                      " bytes";
        return;
      }
    }
    if (buffer.compare(consumed + payload, 2, "\r\n") != 0) {
      end.code = "upstream_bad_framing";
      end.detail = "chunk of " + std::to_string(payload) +
                   " bytes not followed by CRLF: '" +
                   Excerpt(std::string_view(buffer).substr(consumed + payload)) +
                   "'";
      return;
    }
    const std::string_view chunk(buffer.data() + consumed, payload);
    if (!write(chunk)) {
      return;
    }
    buffer.erase(0, consumed + payload + 2);
  }
}

void StreamToClose(int fd, std::string buffer,
                   const HttpResponse::BodyWriter& write,
                   const HttpRequest& request, RelayEnd& end) {
  if (!buffer.empty() && !write(buffer)) {
    return;
  }
  for (;;) {
    buffer.clear();
    if (!Refill(fd, buffer, request, end)) {
      if (end.code == "upstream_closed") {
        end.code.clear();  // close-delimited: EOF is the end of message
        end.detail.clear();
      }
      return;
    }
    if (!write(buffer)) {
      return;
    }
  }
}

/// Text routes whose clients read an SSE `error` event (the shape `gufo
/// serve` itself sends when generation fails mid-stream).
bool IsTextRoute(std::string_view path) {
  return path == "/v1/chat/completions" || path == "/v1/completions" ||
         path == "/v1/responses" || path == "/v1/messages" ||
         path == "/completion";
}

bool IsEventStreamHead(
    const std::vector<std::pair<std::string, std::string>>& headers) {
  for (const auto& [name, value] : headers) {
    if (IEquals(name, "Content-Type") &&
        value.find("text/event-stream") != std::string::npos) {
      return true;
    }
  }
  return false;
}

std::string RelayErrorEvent(std::string_view path, const RelayEnd& end) {
  json::Value error = json::Value::object();
  error["message"] =
      "upstream worker stream ended early (" + end.code + "): " + end.detail;
  error["type"] = "server_error";
  error["code"] = end.code;
  json::Value event = json::Value::object();
  event["error"] = std::move(error);
  const bool named = path == "/v1/messages" || path == "/v1/responses";
  return (named ? "event: error\n" : "") + std::string("data: ") +
         event.dump() + "\n\n";
}

}  // namespace

gufo::server::HttpResponse ProxyToWorker(
    const UpstreamTarget& target, const gufo::server::HttpRequest& request) {
  std::string error;
  const int fd = ConnectTo(target, &error);
  if (fd < 0) {
    return UpstreamUnavailable(error);
  }
  auto cell = std::make_shared<SocketCell>();
  cell->fd.store(fd);
  if (!net::SetSendTimeout(fd, static_cast<int>(kHeaderBudget.count()))) {
    return UpstreamUnavailable("cannot set the send timeout");
  }
  if (!SendAll(fd, BuildUpstreamRequest(target, request))) {
    return UpstreamUnavailable("failed to forward request");
  }
  UpstreamHead head;
  if (!ReadHead(fd, request, target.head_timeout, &head, &error)) {
    return UpstreamUnavailable(error);
  }

  HttpResponse response;
  response.status = head.status;
  response.reason = head.reason.empty() ? "OK" : head.reason;
  response.headers = std::move(head.headers);
  const Framing framing = head.framing;
  const std::size_t content_length = head.content_length;
  const bool sse = IsEventStreamHead(response.headers);
  std::string remainder = std::move(head.remainder);
  // A worker stream that stops before its end of message must not reach
  // the client as a clean end: the front withholds the final chunk for a
  // stream_log error and logs outcome=stream_error (15.11.: two qwen
  // streams on the .56 ended without [DONE], logged as "completed").
  auto log = std::make_shared<HttpResponse::StreamLog>();
  response.stream_log = log;
  HttpRequest front = request;
  const int port = target.port;
  response.streaming_body =
      [cell, framing, content_length, remainder = std::move(remainder),
       front, log, sse, port](const HttpResponse::BodyWriter& write) mutable {
        const int upstream = cell->fd.load();
        const auto started = std::chrono::steady_clock::now();
        RelayEnd end;
        end.bytes = remainder.size();
        switch (framing) {
          case Framing::kContentLength:
            StreamContentLength(upstream, std::move(remainder), content_length,
                                write, front, end);
            break;
          case Framing::kChunked:
            StreamChunked(upstream, std::move(remainder), write, front, end);
            break;
          case Framing::kToClose:
            StreamToClose(upstream, std::move(remainder), write, front, end);
            break;
        }
        cell->Close();
        if (end.code.empty()) {
          return;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto ms = [&now](std::chrono::steady_clock::time_point since) {
          return std::to_string(
              std::chrono::duration_cast<Milliseconds>(now - since).count());
        };
        log->error_code = end.code;
        log->details = "relay_end=" + end.code;
        const bool client_left = end.code == "client_disconnected";
        // A client that left is routine (Info); everything else is the
        // worker side breaking off and names what the relay saw (a socket
        // error 10038 WSAENOTSOCK, for example, means the descriptor was
        // closed under the relay).
        Logger::Log(client_left ? gufo::server::LogLevel::kInfo
                                : gufo::server::LogLevel::kWarn,
                    "router",
                    "event=relay_end request=" + front.request_id +
                        " path=" + front.path +
                        " worker_port=" + std::to_string(port) +
                        " reason=" + end.code + " detail=\"" + end.detail +
                        "\" upstream_bytes=" + std::to_string(end.bytes) +
                        " since_last_byte_ms=" + ms(end.last_byte) +
                        " relay_ms=" + ms(started));
        if (!client_left) {
          // The error event tells SSE clients why; error_event_sent stays
          // false on purpose, so the front still ends the chunked body
          // without its final chunk and plain HTTP clients see an error too.
          if (sse && IsTextRoute(front.path)) {
            (void)write(RelayErrorEvent(front.path, end));
          }
        }
      };
  return response;
}

}  // namespace gufo::router
