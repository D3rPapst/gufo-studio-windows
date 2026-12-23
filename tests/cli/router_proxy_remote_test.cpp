// Remote routers: proxy options (UpstreamTarget connect_timeout,
// head_timeout, extra_headers, keepalive), the --remote-allow check, GPU
// slots and the busy-check parser. Portable: Winsock and POSIX through
// src/core/platform/net.hpp, threads instead of fork.

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/router/jobs.hpp"
#include "src/cli/serve/router/preset.hpp"
#include "src/cli/serve/router/proxy.hpp"
#include "src/cli/serve/router/auth.hpp"
#include "src/cli/serve/router/remote.hpp"
#include "src/core/platform/net.hpp"

namespace {

namespace net = gufo::net;
using gufo::router::ProxyToWorker;
using gufo::router::UpstreamTarget;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using Clock = std::chrono::steady_clock;

/// One listener on 127.0.0.1:<ephemeral>. Each accepted connection runs
/// `serve` with the raw request text (head + Content-Length body).
class FakeUpstream {
public:
  using Serve = std::function<void(net::Socket, const std::string&)>;

  explicit FakeUpstream(Serve serve, int backlog = 4, bool accept = true)
      : serve_(std::move(serve)) {
    listener_ = net::CreateStreamSocket(AF_INET);
    assert(listener_ != net::kInvalidSocket);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = 0;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::bind(listener_, reinterpret_cast<const sockaddr*>(&address),
                  sizeof(address)) == 0);
    assert(::listen(listener_, backlog) == 0);
    net::SocklenT length = sizeof(address);
    assert(::getsockname(listener_, reinterpret_cast<sockaddr*>(&address),
                         &length) == 0);
    port_ = ntohs(address.sin_port);
    if (accept) {
      thread_ = std::thread([this] { Run(); });
    }
  }
  FakeUpstream(const FakeUpstream&) = delete;
  FakeUpstream& operator=(const FakeUpstream&) = delete;
  ~FakeUpstream() {
    stop_ = true;
    net::CloseSocket(listener_);
    if (thread_.joinable()) {
      thread_.join();
    }
  }

  int port() const { return port_; }
  net::Socket listener() const { return listener_; }

  std::string Captured() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return captured_;
  }

private:
  void Run() {
    while (!stop_) {
      if (net::PollReadable(listener_, 50) <= 0) {
        continue;
      }
      const net::Socket client = net::AcceptClientSocket(listener_);
      if (client == net::kInvalidSocket) {
        continue;
      }
      std::string request = ReadRequest(client);
      {
        const std::lock_guard<std::mutex> lock(mutex_);
        captured_ = request;
      }
      serve_(client, request);
      net::CloseSocket(client);
    }
  }

  static std::string ReadRequest(net::Socket client) {
    std::string data;
    char buffer[4096];
    std::size_t want = std::string::npos;
    while (want == std::string::npos || data.size() < want) {
      const auto count = net::Receive(client, buffer, sizeof(buffer));
      if (count <= 0) {
        break;
      }
      data.append(buffer, static_cast<std::size_t>(count));
      const auto end = data.find("\r\n\r\n");
      if (want == std::string::npos && end != std::string::npos) {
        std::size_t body = 0;
        const auto at = data.find("Content-Length: ");
        if (at != std::string::npos && at < end) {
          body = std::stoul(data.substr(at + 16));
        }
        want = end + 4 + body;
      }
    }
    return data;
  }

  Serve serve_;
  net::Socket listener_{net::kInvalidSocket};
  int port_{0};
  std::atomic<bool> stop_{false};
  std::thread thread_;
  std::mutex mutex_;
  std::string captured_;
};

void SendText(net::Socket socket, std::string_view text) {
  while (!text.empty()) {
    const auto count = net::SendNoSignal(socket, text.data(), text.size());
    assert(count > 0);
    text.remove_prefix(static_cast<std::size_t>(count));
  }
}

std::string Drain(HttpResponse& response) {
  std::string body = response.body;
  if (response.streaming_body) {
    response.streaming_body([&body](std::string_view chunk) {
      body.append(chunk);
      return true;
    });
  }
  return body;
}

HttpRequest PostJson(std::string body) {
  HttpRequest request;
  request.method = "POST";
  request.path = "/v1/images/generations";
  request.query = "trace=1";
  request.body = std::move(body);
  request.headers = {{"Content-Type", "application/json"},
                     {"Authorization", "Bearer client-secret"},
                     {"X-Trace", "client"}};
  return request;
}

void TestExtraHeadersReplaceClientAuthorization() {
  FakeUpstream upstream([](net::Socket client, const std::string&) {
    SendText(client,
             "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
             "Content-Length: 11\r\n\r\n{\"ok\":true}");
  });
  UpstreamTarget target;
  target.port = upstream.port();
  target.connect_timeout = std::chrono::milliseconds(2000);
  target.keepalive = true;
  target.extra_headers = {{"Authorization", "Bearer remote-key"},
                          {"x-trace", "router"}};
  const std::string body = "{\"model\":\"m\",\"prompt\":\"\xC3\xA4\"}";
  HttpResponse response = ProxyToWorker(target, PostJson(body));
  assert(response.status == 200);
  assert(Drain(response) == "{\"ok\":true}");
  const std::string seen = upstream.Captured();
  assert(seen.starts_with("POST /v1/images/generations?trace=1 HTTP/1.1\r\n"));
  assert(seen.find("Bearer client-secret") == std::string::npos);
  assert(seen.find("Authorization: Bearer remote-key\r\n") !=
         std::string::npos);
  assert(seen.find("X-Trace: client") == std::string::npos);
  assert(seen.find("x-trace: router\r\n") != std::string::npos);
  // The body reaches the remote byte for byte.
  assert(seen.ends_with("\r\n\r\n" + body));
}

void TestPartnerRead() {
  // GET /router/partner/<what>: the partner's answer passed through, the
  // call carries the pool key and the relay header, the query stays.
  FakeUpstream upstream([](net::Socket client, const std::string&) {
    SendText(client,
             "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
             "Content-Length: 27\r\n\r\n{\"object\":\"list\",\"data\":[]}");
  });
  gufo::router::RemoteSpec spec;
  spec.url.host = "127.0.0.1";
  spec.url.port = upstream.port();
  spec.connect_timeout_seconds = 2;
  gufo::router::auth::SetPoolSecret("geheim-204");
  HttpRequest request;
  request.method = "GET";
  request.path = "/router/partner/jobs";
  request.query = "status=queued&limit=5";
  request.headers = {{"Cookie", "gufo_sitzung=abc"}, {"X-Gufo-User", "tim"}};
  HttpResponse response =
      gufo::router::PartnerRead(spec, "r-204", request);
  assert(response.status == 200);
  assert(Drain(response) == "{\"object\":\"list\",\"data\":[]}");
  std::string seen = upstream.Captured();
  assert(seen.starts_with("GET /v1/jobs?status=queued&limit=5 HTTP/1.1\r\n"));
  assert(seen.find("X-Gufo-Pool-Key: geheim-204\r\n") != std::string::npos);
  assert(seen.find("X-Gufo-Relay: 1\r\n") != std::string::npos);
  assert(seen.find("X-Gufo-Forwarded: r-204\r\n") != std::string::npos);
  assert(seen.find("Cookie") == std::string::npos);
  assert(seen.find("X-Gufo-User") == std::string::npos);
  request.path = "/router/partner/status";
  request.query.clear();
  response = gufo::router::PartnerRead(spec, "r-204", request);
  assert(response.status == 200);
  Drain(response);
  seen = upstream.Captured();
  assert(seen.starts_with("GET /router/status HTTP/1.1\r\n"));
  request.path = "/router/partner/capabilities";
  response = gufo::router::PartnerRead(spec, "r-204", request);
  assert(response.status == 200);
  Drain(response);
  assert(upstream.Captured().starts_with("GET /router/capabilities HTTP/1.1"));
  // Anything else, and no partner, and a partner that does not answer.
  request.path = "/router/partner/users";
  response = gufo::router::PartnerRead(spec, "r-204", request);
  assert(response.status == 404);
  request.method = "POST";
  request.path = "/router/partner/status";
  response = gufo::router::PartnerRead(spec, "r-204", request);
  assert(response.status == 404);
  request.method = "GET";
  response = gufo::router::PartnerRead(std::nullopt, "r-204", request);
  assert(response.status == 503);
  assert(Drain(response).find("remote_unavailable") != std::string::npos);
  gufo::router::RemoteSpec gone = spec;
  gone.url.port = 9;  // discard: nobody listens
  response = gufo::router::PartnerRead(gone, "r-204", request,
                                       std::chrono::milliseconds(500));
  assert(response.status == 503);
  assert(Drain(response).find("remote_unavailable") != std::string::npos);
  // 2.1 (review finding 8): an answer over 8 MB is not relayed cut as a
  // 200 but refused as 502 upstream_too_large.
  {
    const std::string big = "[\"" + std::string(9 * 1024 * 1024, 'x') + "\"]";
    // The relay may hang up after 8 MB: a refused send is no failure here.
    const auto send_all = [](net::Socket socket, std::string_view text) {
      while (!text.empty()) {
        const auto count =
            net::SendNoSignal(socket, text.data(), text.size());
        if (count <= 0)
          return;
        text.remove_prefix(static_cast<std::size_t>(count));
      }
    };
    FakeUpstream large([big, send_all](net::Socket client, const std::string&) {
      send_all(client,
               "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
               "Content-Length: " + std::to_string(big.size()) + "\r\n\r\n");
      send_all(client, big);
    });
    gufo::router::RemoteSpec huge = spec;
    huge.url.port = large.port();
    request.path = "/router/partner/jobs";
    response = gufo::router::PartnerRead(huge, "r-204", request,
                                         std::chrono::milliseconds(5000));
    assert(response.status == 502);
    const std::string text = Drain(response);
    assert(text.find("upstream_too_large") != std::string::npos);
    assert(text.size() < 1024);
  }
  gufo::router::auth::SetPoolSecret("");
}

void TestDefaultTargetSendsNoExtras() {
  FakeUpstream upstream([](net::Socket client, const std::string&) {
    SendText(client, "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n");
  });
  UpstreamTarget target;
  target.port = upstream.port();
  HttpResponse response = ProxyToWorker(target, PostJson("{}"));
  assert(response.status == 204);
  Drain(response);
  const std::string seen = upstream.Captured();
  assert(seen.find("Authorization") == std::string::npos);
  assert(seen.find("X-Trace: client\r\n") != std::string::npos);
  // Nothing is appended for the front's peer unless the target asks for it.
  assert(seen.find("X-Forwarded-For") == std::string::npos);
}

// A relay to a model server on this machine names the front's client in
// X-Forwarded-For (upstream gufo-org/gufo#1735: the worker takes the client
// from it when its peer is loopback).
void TestForwardClientAppendsThePeer() {
  using gufo::router::UpstreamForwardedFor;
  UpstreamTarget plain;
  UpstreamTarget local;
  local.forward_client = true;
  HttpRequest request = PostJson("{}");
  request.client_id = "192.0.2.10";
  assert(UpstreamForwardedFor(plain, request).empty());
  assert(UpstreamForwardedFor(local, request) == "192.0.2.10");
  request.headers.emplace_back("X-Forwarded-For", "1.2.3.4");
  request.headers.emplace_back("x-forwarded-for", " 198.51.100.1 , 127.0.0.1");
  assert(UpstreamForwardedFor(local, request) ==
         "1.2.3.4, 198.51.100.1 , 127.0.0.1, 192.0.2.10");
  // A peer that is not an address appends nothing; the fields pass through.
  HttpRequest unnamed = request;
  unnamed.client_id = "anonymous";
  assert(UpstreamForwardedFor(local, unnamed).empty());

  FakeUpstream upstream([](net::Socket client, const std::string&) {
    SendText(client, "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n");
  });
  local.port = upstream.port();
  HttpResponse response = ProxyToWorker(local, request);
  assert(response.status == 204);
  Drain(response);
  const std::string seen = upstream.Captured();
  assert(seen.find("X-Forwarded-For: 1.2.3.4, 198.51.100.1 , 127.0.0.1, "
                   "192.0.2.10\r\n") != std::string::npos);
  // The client's own fields are folded into that one field.
  assert(seen.find("X-Forwarded-For: 1.2.3.4\r\n") == std::string::npos);
  assert(seen.find("x-forwarded-for:") == std::string::npos);
}

void TestConnectRefusedWithTimeout() {
  // A port nobody listens on: bind, read the port, close.
  int port = 0;
  {
    FakeUpstream closed([](net::Socket, const std::string&) {}, 1, false);
    port = closed.port();
  }
  UpstreamTarget target;
  target.port = port;
  target.connect_timeout = std::chrono::milliseconds(1500);
  const auto began = Clock::now();
  HttpResponse response = ProxyToWorker(target, PostJson("{}"));
  const auto took = Clock::now() - began;
  assert(response.status == 502 && !response.streaming_body);
  assert(response.body.find("upstream_unavailable") != std::string::npos);
  assert(took < std::chrono::milliseconds(3000));
}

void TestConnectTimeoutIsBounded() {
  // A listener that never accepts, with its backlog filled: Linux drops the
  // next SYN (connect hangs until the bound), Windows refuses it. Either
  // way the proxy answers 502 within the connect bound plus slack.
  FakeUpstream silent([](net::Socket, const std::string&) {}, 1, false);
  std::vector<net::Socket> fillers;
  for (int i = 0; i < 8; ++i) {
    const net::Socket filler = net::CreateStreamSocket(AF_INET);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<unsigned short>(silent.port()));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    net::SetNonBlocking(filler);
    (void)::connect(filler, reinterpret_cast<const sockaddr*>(&address),
                    sizeof(address));
    fillers.push_back(filler);
  }
  UpstreamTarget target;
  target.port = silent.port();
  target.connect_timeout = std::chrono::milliseconds(700);
  // A kernel that still completes the handshake leaves the request waiting
  // for a head; the head bound ends that case the same way.
  target.head_timeout = std::chrono::milliseconds(700);
  const auto began = Clock::now();
  HttpResponse response = ProxyToWorker(target, PostJson("{}"));
  const auto took = Clock::now() - began;
  for (const net::Socket filler : fillers) {
    net::CloseSocket(filler);
  }
  assert(response.status == 502 && !response.streaming_body);
  assert(took < std::chrono::milliseconds(700 + 700 + 1500));
}

void TestHeadTimeout() {
  std::atomic<bool> release{false};
  FakeUpstream upstream([&release](net::Socket, const std::string&) {
    // Reads the request, then never answers until the test is done.
    while (!release) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });
  UpstreamTarget target;
  target.port = upstream.port();
  target.connect_timeout = std::chrono::milliseconds(1000);
  target.head_timeout = std::chrono::milliseconds(400);
  const auto began = Clock::now();
  HttpResponse response = ProxyToWorker(target, PostJson("{}"));
  const auto took = Clock::now() - began;
  release = true;
  assert(response.status == 502 && !response.streaming_body);
  assert(response.log_details.find("no response head") != std::string::npos);
  assert(took >= std::chrono::milliseconds(350));
  assert(took < std::chrono::milliseconds(2500));
}

void TestHeadTimeoutDoesNotCutTheBody() {
  // The head deadline ends once the head arrived: a slow body still streams.
  FakeUpstream upstream([](net::Socket client, const std::string&) {
    SendText(client,
             "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
             "Transfer-Encoding: chunked\r\n\r\n");
    for (int i = 0; i < 3; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      SendText(client, "7\r\ndata: x\r\n");
    }
    SendText(client, "0\r\n\r\n");
  });
  UpstreamTarget target;
  target.port = upstream.port();
  target.head_timeout = std::chrono::milliseconds(200);
  HttpResponse response = ProxyToWorker(target, PostJson("{}"));
  assert(response.status == 200 && response.streaming_body);
  assert(Drain(response) == "data: xdata: xdata: x");
}

void TestRemoteAllowList() {
  using gufo::router::CheckRemoteAllowed;
  using gufo::router::RemoteSpec;
  std::vector<gufo::router::jobs::AllowEntry> allow;
  std::string error;
  RemoteSpec spec;
  assert(gufo::router::ParseRemoteUrl("http://10.100.0.56:8081", false,
                                      &spec.url, &error));
  assert(!CheckRemoteAllowed(spec, allow, &error));
  assert(error.find("--remote-allow") != std::string::npos);
  for (const char* list : {"10.100.0.56", "10.100.0.56:8081",
                           "10.100.0.0/24", "10.0.0.1,10.100.0.56:8081",
                           "*"}) {
    assert(gufo::router::jobs::ParseAllowList(list, &allow, &error));
    assert(CheckRemoteAllowed(spec, allow, &error));
  }
  for (const char* list : {"10.100.0.57", "10.100.0.56:8085",
                           "192.168.101.0/24", "studio.local"}) {
    assert(gufo::router::jobs::ParseAllowList(list, &allow, &error));
    assert(!CheckRemoteAllowed(spec, allow, &error));
  }
  // The busy-check url needs its own allow entry.
  assert(gufo::router::jobs::ParseAllowList("10.100.0.56:8081", &allow,
                                            &error));
  gufo::router::RemoteEndpoint check;
  assert(gufo::router::ParseRemoteUrl("http://10.100.0.56:8085/queue",
                                      true, &check, &error));
  spec.busy_check = check;
  assert(!CheckRemoteAllowed(spec, allow, &error));
  assert(error.find("busy-check-url") != std::string::npos);
}

void TestGpuSlotsSerialAndTimeout() {
  gufo::router::GpuSlots slots;
  auto first = slots.Acquire("s", "a", std::chrono::milliseconds(100), {});
  assert(first != nullptr);
  // Another slot name is independent.
  auto other = slots.Acquire("t", "x", std::chrono::milliseconds(100), {});
  assert(other != nullptr);
  const auto began = Clock::now();
  assert(slots.Acquire("s", "b", std::chrono::milliseconds(300), {}) ==
         nullptr);
  assert(Clock::now() - began >= std::chrono::milliseconds(280));
  // A cancelled waiter gives up without the timeout.
  const auto cancelled_at = Clock::now();
  assert(slots.Acquire("s", "c", std::chrono::seconds(10),
                       [] { return true; }) == nullptr);
  assert(Clock::now() - cancelled_at < std::chrono::seconds(1));
  // Waiters get the slot in arrival order once it is released.
  std::vector<int> order;
  std::mutex order_mutex;
  std::vector<std::thread> waiters;
  for (int i = 0; i < 3; ++i) {
    waiters.emplace_back([&slots, &order, &order_mutex, i] {
      auto hold = slots.Acquire("s", "w", std::chrono::seconds(10), {});
      assert(hold != nullptr);
      {
        const std::lock_guard<std::mutex> lock(order_mutex);
        order.push_back(i);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  const auto status = slots.Status();
  assert(status.find("s")->find("waiting")->as_size() == 3);
  assert(status.find("s")->find("holder")->str() == "a");
  first->Release();
  first->Release();  // idempotent
  for (auto& waiter : waiters) {
    waiter.join();
  }
  assert((order == std::vector<int>{0, 1, 2}));
  assert(!slots.Status().find("s")->find("held")->as_bool(true));
}

void TestBusyCheckParse() {
  using gufo::router::BusyCheckSaysBusy;
  assert(!BusyCheckSaysBusy("{\"queue_running\": [], \"queue_pending\": []}"));
  assert(BusyCheckSaysBusy("{\"queue_running\": [[1, \"x\"]], "
                           "\"queue_pending\": []}"));
  assert(BusyCheckSaysBusy("{\"queue_running\": [], \"queue_pending\": [1]}"));
  assert(!BusyCheckSaysBusy("not json"));
  assert(!BusyCheckSaysBusy("{\"status\": \"ok\"}"));
}

}  // namespace

int main() {
  net::EnsureSocketRuntimeStarted();  // WSAStartup on Windows
  TestExtraHeadersReplaceClientAuthorization();
  TestDefaultTargetSendsNoExtras();
  TestForwardClientAppendsThePeer();
  TestConnectRefusedWithTimeout();
  TestConnectTimeoutIsBounded();
  TestHeadTimeout();
  TestHeadTimeoutDoesNotCutTheBody();
  TestRemoteAllowList();
  TestGpuSlotsSerialAndTimeout();
  TestBusyCheckParse();
  TestPartnerRead();
  std::cout << "All router remote proxy tests passed.\n";
  return 0;
}
