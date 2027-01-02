// A client that gives up on an image request (2.2.28): `gufo router`
// (argv[1]) runs as a child process, the image worker is this test binary
// (--fake-worker), the pool partner a fake router on loopback.
//
// Report host B, 14.12. (2.2.27): curl gave up on POST /v1/images/generations
// after 30-90 s (the router logged 502 client disconnected), then
// qwen-image-2.1 stayed busy for about 10 minutes without a client:
// POST /models/unload answered 409 "model is busy" and another model could
// not load beside it. Checked here:
//   1. warm model, client leaves mid-generation: the busy count ends at
//      once (unload 200 long before the worker would have answered);
//   2. cold model, client leaves during the load: after the load the
//      request is not handed to the worker at all;
//   3. placement = pool, the partner takes the request and the client
//      leaves: the request is not run on this machine again afterwards.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/router/proxy.hpp"
#include "src/cli/serve/router/workers.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/net.hpp"

namespace {

namespace fs = std::filesystem;
namespace net = gufo::net;
using gufo::router::ProxyToWorker;
using gufo::router::UpstreamTarget;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using Clock = std::chrono::steady_clock;

int failures = 0;

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond \
                << "\n";                                                  \
      ++failures;                                                         \
    }                                                                     \
  } while (0)

std::string Answer(int status, std::string_view reason, std::string_view body) {
  return "HTTP/1.1 " + std::to_string(status) + " " + std::string(reason) +
         "\r\nContent-Type: application/json\r\nContent-Length: " +
         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" +
         std::string(body);
}

bool StartsWith(std::string_view text, std::string_view prefix) {
  return text.starts_with(prefix);
}

void SendText(net::Socket socket, std::string_view text) {
  while (!text.empty()) {
    const auto sent = net::SendNoSignal(socket, text.data(), text.size());
    if (sent <= 0)
      return;
    text.remove_prefix(static_cast<std::size_t>(sent));
  }
}

std::string ReadRequest(net::Socket client) {
  std::string data;
  char buffer[4096];
  std::size_t want = std::string::npos;
  while (want == std::string::npos || data.size() < want) {
    if (net::PollReadable(client, 10000) <= 0)
      break;
    const auto count = net::Receive(client, buffer, sizeof(buffer));
    if (count <= 0)
      break;
    data.append(buffer, static_cast<std::size_t>(count));
    const auto end = data.find("\r\n\r\n");
    if (want == std::string::npos && end != std::string::npos) {
      std::size_t body = 0;
      for (const char* name : {"Content-Length: ", "content-length: "}) {
        const auto at = data.find(name);
        if (at != std::string::npos && at < end)
          body = std::stoul(data.substr(at + 16));
      }
      want = end + 4 + body;
    }
  }
  return data;
}

/// Waits up to `limit` for the peer to close `socket` (nothing more is
/// expected from it); true when it did.
bool PeerClosedWithin(net::Socket socket, std::chrono::milliseconds limit) {
  const auto until = Clock::now() + limit;
  while (Clock::now() < until) {
    if (net::IsPeerDisconnected(socket))
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return false;
}

/// Loopback listener, one thread per connection.
class Listener {
public:
  using Serve = std::function<void(net::Socket client, const std::string&)>;

  Listener(int port, Serve serve) : serve_(std::move(serve)) {
    listener_ = net::CreateStreamSocket(AF_INET);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<unsigned short>(port));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (listener_ == net::kInvalidSocket ||
        ::bind(listener_, reinterpret_cast<const sockaddr*>(&address),
               sizeof(address)) != 0 ||
        ::listen(listener_, 16) != 0) {
      std::cerr << "cannot listen on 127.0.0.1:" << port << "\n";
      std::_Exit(3);
    }
    net::SocklenT length = sizeof(address);
    (void)::getsockname(listener_, reinterpret_cast<sockaddr*>(&address),
                        &length);
    port_ = ntohs(address.sin_port);
  }
  Listener(const Listener&) = delete;
  Listener& operator=(const Listener&) = delete;

  int port() const { return port_; }

  /// Serves until the process ends; with `idle_exit` the process ends after
  /// that long without a connection (a fake worker whose router is gone).
  void Run(std::chrono::seconds idle_exit = std::chrono::seconds(0)) {
    auto last = Clock::now();
    for (;;) {
      if (net::PollReadable(listener_, 100) <= 0) {
        if (idle_exit.count() > 0 && Clock::now() - last > idle_exit)
          std::_Exit(0);
        continue;
      }
      last = Clock::now();
      const net::Socket client = net::AcceptClientSocket(listener_);
      if (client == net::kInvalidSocket)
        continue;
      std::thread([this, client] {
        const std::string request = ReadRequest(client);
        serve_(client, request);
        net::CloseSocket(client);
      }).detach();
    }
  }

  void Start() {
    std::thread([this] { Run(); }).detach();
  }

private:
  Serve serve_;
  net::Socket listener_{net::kInvalidSocket};
  int port_{0};
};

/// Appends one line to the worker's log file (the test reads it).
void Note(const fs::path& file, const std::string& line) {
  std::ofstream out(file, std::ios::binary | std::ios::app);
  out << line << "\n";
}

/// The fake image worker: /health answers 503 for the first
/// `--load-ms` after the start (a slow model load), then 200. POST
/// /v1/images/generations takes `--generate-ms` before it answers; the
/// worker notes "post" when one arrives and "closed" when the router
/// closes the connection before that.
int ServeFakeWorker(std::span<char*> args) {
  int port = 0;
  int load_ms = 0;
  int generate_ms = 8000;
  fs::path log;
  for (std::size_t i = 0; i + 1 < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--port")
      port = std::atoi(args[i + 1]);
    else if (arg == "--load-ms")
      load_ms = std::atoi(args[i + 1]);
    else if (arg == "--generate-ms")
      generate_ms = std::atoi(args[i + 1]);
    else if (arg == "--log")
      log = args[i + 1];
  }
  if (port <= 0 || log.empty())
    return 2;
  const auto started = Clock::now();
  Listener worker(port, [&](net::Socket client, const std::string& request) {
    if (StartsWith(request, "POST /v1/images/generations")) {
      Note(log, "post");
      if (PeerClosedWithin(client, std::chrono::milliseconds(generate_ms))) {
        Note(log, "closed");
        return;
      }
      Note(log, "answered");
      SendText(client, Answer(200, "OK", "{\"created\":1,\"data\":[]}"));
      return;
    }
    if (StartsWith(request, "GET /health") &&
        Clock::now() - started < std::chrono::milliseconds(load_ms)) {
      SendText(client, Answer(503, "Service Unavailable",
                              "{\"status\":\"loading\"}"));
      return;
    }
    SendText(client, Answer(200, "OK", "{\"status\":\"ok\"}"));
  });
  worker.Run(std::chrono::seconds(60));
  return 0;
}

HttpResponse Ask(int port, const std::string& method, const std::string& path,
                 const std::string& body = "") {
  UpstreamTarget target;
  target.host = "127.0.0.1";
  target.port = port;
  target.connect_timeout = std::chrono::seconds(2);
  target.head_timeout = std::chrono::seconds(60);
  HttpRequest request;
  request.method = method;
  request.path = path;
  request.body = body;
  if (!body.empty())
    request.headers.emplace_back("Content-Type", "application/json");
  return ProxyToWorker(target, request);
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

/// Sends an image request for `model` and closes the connection after
/// `after` without reading the answer (curl --max-time).
void AbortedImageRequest(int port, const std::string& model,
                         std::chrono::milliseconds after) {
  const net::Socket socket = net::CreateStreamSocket(AF_INET);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<unsigned short>(port));
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(socket, reinterpret_cast<const sockaddr*>(&address),
                sizeof(address)) != 0) {
    std::cerr << "cannot connect to the router\n";
    ++failures;
    net::CloseSocket(socket);
    return;
  }
  const std::string body =
      "{\"model\":\"" + model + "\",\"prompt\":\"eine Eule\"}";
  SendText(socket, "POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                   "Content-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\n\r\n" + body);
  std::this_thread::sleep_for(after);
  net::CloseSocket(socket);
}

std::string ReadLog(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

/// POST /models/unload until it answers 200 or `limit` passed; the time it
/// took, or -1.
long long UnloadWithin(int port, const std::string& model,
                       std::chrono::milliseconds limit, int* last_status) {
  const auto start = Clock::now();
  while (Clock::now() - start < limit) {
    HttpResponse answer =
        Ask(port, "POST", "/models/unload", "{\"model\":\"" + model + "\"}");
    (void)Drain(answer);
    *last_status = answer.status;
    if (answer.status == 200)
      return std::chrono::duration_cast<std::chrono::milliseconds>(
                 Clock::now() - start)
          .count();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  return -1;
}

bool WaitFor(const std::function<bool()>& condition,
             std::chrono::milliseconds limit) {
  const auto until = Clock::now() + limit;
  while (Clock::now() < until) {
    if (condition())
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return condition();
}

}  // namespace

int main(int argc, char** argv) {
  net::EnsureSocketRuntimeStarted();
  const std::span<char*> args(argv, static_cast<std::size_t>(argc));
  for (char* arg : args)
    if (std::string_view(arg) == "--fake-worker")
      return ServeFakeWorker(args);
  if (argc < 2) {
    std::cerr << "usage: router_client_abort_test <path to gufo>\n";
    return 2;
  }
  const std::string gufo_exe = argv[1];

  // The partner of the pool model: lists "teilen" loaded and free and takes
  // 8 s for an image (the client leaves after 1 s).
  std::atomic<int> partner_posts{0};
  std::atomic<int> listings{0};
  Listener partner(0, [&](net::Socket client, const std::string& request) {
    if (StartsWith(request, "GET /v1/models")) {
      ++listings;
      SendText(client,
               Answer(200, "OK",
                      "{\"object\":\"list\",\"data\":[{\"id\":\"teilen\","
                      "\"object\":\"model\",\"loaded\":true,\"status\":"
                      "{\"value\":\"loaded\",\"args\":[]}}]}"));
      return;
    }
    if (StartsWith(request, "POST /v1/images/generations")) {
      ++partner_posts;
      if (!PeerClosedWithin(client, std::chrono::milliseconds(8000)))
        SendText(client, Answer(200, "OK", "{\"created\":1,\"data\":[]}"));
      return;
    }
    SendText(client,
             Answer(404, "Not Found", "{\"error\":{\"code\":\"not_found\"}}"));
  });
  partner.Start();

  const fs::path self = fs::absolute(fs::path(argv[0]));
  const fs::path dir = fs::temp_directory_path() /
                       ("gufo_client_abort_" + std::to_string(partner.port()));
  std::error_code ignored;
  fs::remove_all(dir, ignored);
  fs::create_directories(dir);
  // The router and its workers run in `dir` (the worker logs are named
  // relative: `args` is split at spaces, and the temp path may have some).
  fs::current_path(dir);
  const fs::path warm_log = dir / "warm.log";
  const fs::path cold_log = dir / "cold.log";
  const fs::path pool_log = dir / "pool.log";
  const fs::path preset = dir / "abort.preset";
  {
    std::ofstream out(preset, std::ios::binary);
    out << "[external/warm]\ncommand = " << self.string()
        << "\nargs = --fake-worker --generate-ms 8000 --log warm.log\n\n"
        << "[external/cold]\ncommand = " << self.string()
        << "\nargs = --fake-worker --load-ms 3000 --generate-ms 8000 --log cold.log\n\n"
        << "[external/teilen]\ncommand = " << self.string()
        << "\nargs = --fake-worker --generate-ms 8000 --log pool.log\n\n"
        << "[remote/teilen]\nurl = http://127.0.0.1:" << partner.port()
        << "\nqueue-timeout-seconds = 20\nplacement = pool\n";
  }

  std::string error;
  const int port = gufo::router::ReserveLoopbackPort(&error);
  if (port <= 0) {
    std::cerr << "no loopback port: " << error << "\n";
    return 1;
  }
  gufo::router::WorkerSpec spec;
  spec.model_id = "router";
  spec.port = port;
  spec.command = gufo_exe;
  spec.args = {"router",       "--models-preset", preset.string(),
               "--models-max", "0",               "--remote-allow",
               "127.0.0.1"};
  std::unique_ptr<gufo::router::Worker> router =
      gufo::router::Worker::Spawn(spec, gufo_exe, &error);
  if (router == nullptr) {
    std::cerr << "cannot start " << gufo_exe << ": " << error << "\n";
    return 1;
  }
  const bool healthy = WaitFor([&] { return router->Healthy(); },
                               std::chrono::seconds(30));
  CHECK(healthy);
  if (!healthy) {
    std::cerr << "router did not come up\n";
    std::_Exit(1);
  }

  // 1. Warm model, the client leaves 1 s into an 8 s generation.
  {
    HttpResponse load =
        Ask(port, "POST", "/models/load", "{\"model\":\"warm\"}");
    (void)Drain(load);
    CHECK(load.status == 200);
    AbortedImageRequest(port, "warm", std::chrono::milliseconds(1000));
    int status = 0;
    const long long took =
        UnloadWithin(port, "warm", std::chrono::milliseconds(4000), &status);
    // The worker needs 8 s; the busy count must end with the client.
    CHECK(took >= 0);
    if (took < 0)
      std::cerr << "warm: unload still answers " << status
                << " 4 s after the client left\n";
    // The worker got the request and never answered it (the unload ends
    // it right after the relay closed its connection, so whether it still
    // noted "closed" is a race).
    const std::string log = ReadLog(warm_log);
    CHECK(log.find("post") != std::string::npos);
    CHECK(log.find("answered") == std::string::npos);
  }

  // 2. Cold model (3 s load), the client leaves after 1 s: the request
  // never reaches the worker, and the model is free once loaded.
  {
    AbortedImageRequest(port, "cold", std::chrono::milliseconds(1000));
    // The load the request started goes on and ends after ~3 s.
    std::this_thread::sleep_for(std::chrono::milliseconds(4500));
    int status = 0;
    const long long took =
        UnloadWithin(port, "cold", std::chrono::milliseconds(3000), &status);
    CHECK(took >= 0);
    if (took < 0)
      std::cerr << "cold: unload answers " << status << "\n";
    const std::string log = ReadLog(cold_log);
    CHECK(log.find("post") == std::string::npos);
    if (log.find("post") != std::string::npos)
      std::cerr << "cold: the request of a client that left reached the "
                   "worker\n";
  }

  // 3. Pool model: the partner (warm, free) takes it, the client leaves.
  // Nothing is started here afterwards.
  {
    // The partner probe has seen "teilen" loaded at least once.
    CHECK(WaitFor([&] { return listings.load() >= 2; },
                  std::chrono::seconds(15)));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    AbortedImageRequest(port, "teilen", std::chrono::milliseconds(1000));
    std::this_thread::sleep_for(std::chrono::milliseconds(4000));
    CHECK(partner_posts.load() == 1);
    const std::string log = ReadLog(pool_log);
    CHECK(log.find("post") == std::string::npos);
    if (log.find("post") != std::string::npos)
      std::cerr << "pool: the request was run here after its client left\n";
    HttpResponse status = Ask(port, "GET", "/router/placement");
    const std::string body = Drain(status);
    CHECK(status.status == 200);
    // No local worker of "teilen" was started for the request.
    std::string local_status;
    try {
      const gufo::json::Value placement = gufo::json::parse(body);
      if (const auto* models = placement.find("models"))
        if (const auto* teilen = models->find("teilen"))
          local_status = teilen->member_str("local_status");
    } catch (const std::exception&) {
    }
    CHECK(local_status == "unloaded");
    if (local_status != "unloaded")
      std::cerr << "pool: local_status " << local_status << " (" << body
                << ")\n";
  }

  int exit_status = 0;
  CHECK(!router->PollExit(&exit_status));
  router->Stop(std::chrono::seconds(5));
  router.reset();
  fs::current_path(fs::temp_directory_path(), ignored);
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  fs::remove_all(dir, ignored);
  if (failures != 0) {
    std::cerr << failures << " router client abort check(s) failed\n";
    std::cerr.flush();
    std::_Exit(1);
  }
  std::cout << "All router client abort tests passed.\n";
  std::cout.flush();
  std::_Exit(0);
}
