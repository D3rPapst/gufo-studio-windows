// placement = pool, 2.2.33: the partner refuses to load a model (507
// insufficient_memory of its router's admission). `gufo router` (argv[1])
// runs as a child process against a fake partner router on loopback; the
// local twins are this test binary itself (--fake-worker).
//
// 23.12.: one machine sent 3D rig and paint requests to its partner
// (`event=pool choice=remote`), the partner answered each after ~45 s with
// 507 "cannot load '<m>': not enough free memory yet ...", the 507 went to
// the client, and the next request picked the partner again, forty times,
// while the same request ran locally in 32 s. A 3D create was never tried
// here after a partner failure (it may have started there), and a 507 put
// no hold on the partner.
//
// Checked here:
//  - the partner's load refusal: the create runs on the local worker, the
//    client only sees the delay;
//  - the cooldown ([router] pool-partner-cooldown-seconds): the next
//    request stays here although the partner looks warm and free, with
//    `partner_cooldown_until` in /router/status; after it the partner is
//    picked again;
//  - 0 = no cooldown: the next request asks the partner again (and still
//    runs here when refused);
//  - a model only the partner has: the 507 is passed on as before;
//  - no second run: a 507 that is not the admission's (a worker's own) and
//    a create whose answer was lost are passed on, never run here.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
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
#include "src/core/platform/net.hpp"

namespace {

namespace net = gufo::net;
using gufo::router::ProxyToWorker;
using gufo::router::UpstreamTarget;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;

int failures = 0;

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond \
                << "\n";                                                  \
      ++failures;                                                         \
    }                                                                     \
  } while (0)

/// One loopback listener; each connection gets the raw request text (head
/// + Content-Length body) and is closed after `serve` answered it.
class Listener {
public:
  using Serve = std::function<std::string(const std::string& request)>;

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
  ~Listener() { net::CloseSocket(listener_); }

  int port() const { return port_; }

  /// Serves connections one after the other until the process ends; with
  /// `idle_exit`, ends the process after that long without a connection
  /// (the fake worker, should its router be gone without a job object).
  void Run(std::chrono::seconds idle_exit = std::chrono::seconds(0)) {
    auto last = std::chrono::steady_clock::now();
    for (;;) {
      if (net::PollReadable(listener_, 100) <= 0) {
        if (idle_exit.count() > 0 &&
            std::chrono::steady_clock::now() - last > idle_exit)
          std::_Exit(0);
        continue;
      }
      last = std::chrono::steady_clock::now();
      const net::Socket client = net::AcceptClientSocket(listener_);
      if (client == net::kInvalidSocket)
        continue;
      const std::string request = ReadRequest(client);
      const std::string text = serve_(request);
      std::string_view answer = text;
      while (!answer.empty()) {
        const auto sent = net::SendNoSignal(client, answer.data(), answer.size());
        if (sent <= 0)
          break;
        answer.remove_prefix(static_cast<std::size_t>(sent));
      }
      net::CloseSocket(client);
    }
  }

  void Start() {
    std::thread([this] { Run(); }).detach();
  }

private:
  static std::string ReadRequest(net::Socket client) {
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

  Serve serve_;
  net::Socket listener_{net::kInvalidSocket};
  int port_{0};
};

std::string Answer(int status, std::string_view reason, std::string_view body) {
  return "HTTP/1.1 " + std::to_string(status) + " " + std::string(reason) +
         "\r\nContent-Type: application/json\r\nContent-Length: " +
         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" +
         std::string(body);
}

bool StartsWith(const std::string& text, std::string_view prefix) {
  return std::string_view(text).starts_with(prefix);
}

/// The local twin: /health and every GET 200, every POST a chat answer
/// marked "where": "local".
int ServeFakeWorker(std::span<char*> args) {
  int port = 0;
  for (std::size_t i = 0; i + 1 < args.size(); ++i)
    if (std::string_view(args[i]) == "--port")
      port = std::atoi(args[i + 1]);
  if (port <= 0)
    return 2;
  Listener worker(port, [](const std::string& request) {
    if (StartsWith(request, "POST "))
      return Answer(200, "OK",
                    "{\"object\":\"chat.completion\",\"where\":\"local\"}");
    return Answer(200, "OK", "{\"status\":\"ok\"}");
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

bool Has(const std::string& text, std::string_view part) {
  return text.find(part) != std::string::npos;
}

struct Router {
  std::unique_ptr<gufo::router::Worker> worker;
  int port{0};
};

/// Starts `gufo router` with `preset` and waits until it is healthy and
/// has probed the partner twice more (`listings`).
bool StartRouter(Router* router, const std::string& gufo_exe,
                 const std::filesystem::path& preset,
                 const std::atomic<int>& listings) {
  std::string error;
  router->port = gufo::router::ReserveLoopbackPort(&error);
  if (router->port <= 0) {
    std::cerr << "no loopback port: " << error << "\n";
    return false;
  }
  gufo::router::WorkerSpec spec;
  spec.model_id = "router";
  spec.port = router->port;
  spec.command = gufo_exe;
  spec.args = {"router",       "--models-preset", preset.string(),
               "--models-max", "0",               "--remote-allow",
               "127.0.0.1"};
  router->worker = gufo::router::Worker::Spawn(spec, gufo_exe, &error);
  if (router->worker == nullptr) {
    std::cerr << "cannot start " << gufo_exe << ": " << error << "\n";
    return false;
  }
  const int seen = listings.load();
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  bool healthy = false;
  while (!healthy && std::chrono::steady_clock::now() < deadline) {
    int status = 0;
    if (router->worker->PollExit(&status)) {
      std::cerr << "router exited with status " << status << "\n";
      return false;
    }
    healthy = router->worker->Healthy();
    if (!healthy)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  while (listings.load() < seen + 2 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  return healthy && listings.load() >= seen + 2;
}

struct Reply {
  int status{0};
  std::string body;
};

Reply Post(int port, const std::string& path, const std::string& model) {
  HttpResponse response =
      Ask(port, "POST", path, "{\"model\":\"" + model + "\",\"x\":1}");
  Reply reply;
  reply.body = Drain(response);
  reply.status = response.status;
  return reply;
}

/// Unloads the local twin so that only the partner is warm: without a
/// cooldown the pool then picks the partner.
void Unload(int port, const std::string& model) {
  HttpResponse response =
      Ask(port, "POST", "/models/unload", "{\"model\":\"" + model + "\"}");
  const std::string body = Drain(response);
  CHECK(response.status == 200);
  if (response.status != 200)
    std::cerr << "unload " << model << ": " << response.status << " " << body
              << "\n";
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
}

std::string Status(int port) {
  HttpResponse response = Ask(port, "GET", "/router/status");
  return Drain(response);
}

}  // namespace

int main(int argc, char** argv) {
  net::EnsureSocketRuntimeStarted();
  const std::span<char*> args(argv, static_cast<std::size_t>(argc));
  for (char* arg : args)
    if (std::string_view(arg) == "--fake-worker")
      return ServeFakeWorker(args);
  if (argc < 2) {
    std::cerr << "usage: router_pool_refused_test <path to gufo>\n";
    return 2;
  }
  const std::string gufo_exe = argv[1];

  // The partner lists every model as loaded and free, so the pool picks it
  // while the local twin is cold. What it answers:
  //  rig    while `refuse`: the admission's 507 (as on 23.12.), else 200
  //  paint  a 507 insufficient_memory that is not the admission's
  //  lost   nothing: it closes the connection after reading the request
  //  only   (no local twin, a chat) the admission's 507
  const std::string refusal =
      "{\"error\":{\"message\":\"cannot load 'rig': not enough free memory "
      "yet (held outside the router or still being released); needs 9.0 GB "
      "gpu; free 2.1 GB\",\"type\":\"server_error\","
      "\"code\":\"insufficient_memory\"}}";
  std::atomic<int> listings{0};
  std::atomic<int> rig{0};
  std::atomic<int> paint{0};
  std::atomic<int> lost{0};
  std::atomic<int> only{0};
  std::atomic<bool> refuse{true};
  Listener partner(0, [&](const std::string& request) -> std::string {
    if (StartsWith(request, "GET /v1/models")) {
      ++listings;
      std::string data;
      for (const char* id : {"rig", "paint", "lost", "only"})
        data += std::string(data.empty() ? "" : ",") + "{\"id\":\"" + id +
                "\",\"object\":\"model\",\"loaded\":true,\"status\":"
                "{\"value\":\"loaded\",\"args\":[]}}";
      return Answer(200, "OK", "{\"object\":\"list\",\"data\":[" + data + "]}");
    }
    if (StartsWith(request, "POST /v1/3d/")) {
      if (Has(request, "\"model\":\"rig\"")) {
        ++rig;
        if (refuse.load())
          return Answer(507, "Insufficient Storage", refusal);
        return Answer(200, "OK", "{\"object\":\"x\",\"where\":\"partner\"}");
      }
      if (Has(request, "\"model\":\"paint\"")) {
        ++paint;
        return Answer(507, "Insufficient Storage",
                      "{\"error\":{\"message\":\"texture bake ran out of "
                      "memory\",\"type\":\"server_error\","
                      "\"code\":\"insufficient_memory\"}}");
      }
      if (Has(request, "\"model\":\"lost\"")) {
        ++lost;
        return std::string();
      }
    }
    if (StartsWith(request, "POST /v1/chat/completions") &&
        Has(request, "\"model\":\"only\"")) {
      ++only;
      return Answer(507, "Insufficient Storage", refusal);
    }
    return Answer(404, "Not Found", "{\"error\":{\"code\":\"not_found\"}}");
  });
  partner.Start();

  const std::filesystem::path self =
      std::filesystem::absolute(std::filesystem::path(argv[0]));
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("gufo_pool_refused_" + std::to_string(partner.port()));
  std::filesystem::create_directories(dir);
  const auto write_preset = [&](const char* name, int cooldown_s) {
    const std::filesystem::path preset = dir / name;
    std::ofstream out(preset, std::ios::binary);
    for (const char* id : {"rig", "paint", "lost"})
      out << "[external/" << id << "]\ncommand = " << self.string()
          << "\nargs = --fake-worker\n\n"
          << "[remote/" << id << "]\nurl = http://127.0.0.1:"
          << partner.port()
          << "\nqueue-timeout-seconds = 20\nplacement = pool\n\n";
    out << "[remote/only]\nurl = http://127.0.0.1:" << partner.port()
        << "\nmodality = llm\n\n";
    if (cooldown_s >= 0)
      out << "[router]\npool-partner-cooldown-seconds = " << cooldown_s
          << "\n";
    return preset;
  };

  // --- Router 1: cooldown 8 s. ---
  {
    Router router;
    const bool up = StartRouter(&router, gufo_exe,
                                write_preset("cool.preset", 8), listings);
    CHECK(up);
    if (!up)
      std::_Exit(1);
    const int port = router.port;

    // The partner refuses the load: the rig create runs here.
    const auto refused_at = std::chrono::steady_clock::now();
    Reply reply = Post(port, "/v1/3d/rig", "rig");
    CHECK(rig.load() == 1);
    CHECK(reply.status == 200);
    CHECK(Has(reply.body, "\"where\":\"local\""));
    if (reply.status != 200)
      std::cerr << "rig answer " << reply.status << ": " << reply.body << "\n";
    std::string status = Status(port);
    CHECK(Has(status, "\"partner_cooldown_until\""));
    CHECK(Has(status, "\"partner_refused\":1"));

    // Cooldown: with the local twin cold again and the partner warm and
    // free the request still stays here; the partner is not asked.
    Unload(port, "rig");
    reply = Post(port, "/v1/3d/rig", "rig");
    CHECK(rig.load() == 1);
    CHECK(reply.status == 200);
    CHECK(Has(reply.body, "\"where\":\"local\""));
    status = Status(port);
    CHECK(Has(status, "local: partner_cooldown"));
    CHECK(std::chrono::steady_clock::now() - refused_at <
          std::chrono::seconds(8));

    // After the cooldown the partner is picked again (it can load now).
    std::this_thread::sleep_until(refused_at + std::chrono::milliseconds(8300));
    refuse.store(false);
    Unload(port, "rig");
    reply = Post(port, "/v1/3d/rig", "rig");
    CHECK(rig.load() == 2);
    CHECK(reply.status == 200);
    CHECK(Has(reply.body, "\"where\":\"partner\""));
    status = Status(port);
    CHECK(!Has(status, "\"partner_cooldown_until\""));

    // No second run: a 507 that is not the partner router's admission (a
    // worker's own) is passed on; the create may have started there.
    reply = Post(port, "/v1/3d/paint", "paint");
    CHECK(paint.load() == 1);
    CHECK(reply.status == 507);
    CHECK(!Has(reply.body, "\"where\":\"local\""));
    CHECK(Has(reply.body, "texture bake"));

    // No second run: the partner took the create and the answer was lost.
    reply = Post(port, "/v1/3d/generations", "lost");
    CHECK(lost.load() == 1);
    CHECK(reply.status == 503);
    CHECK(!Has(reply.body, "\"where\":\"local\""));
    CHECK(Has(reply.body, "remote_unavailable"));
    // The lost answer marked the partner unreachable until the next probe.
    {
      const int seen = listings.load();
      const auto until =
          std::chrono::steady_clock::now() + std::chrono::seconds(20);
      while (listings.load() < seen + 2 &&
             std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }

    // A model only the partner has: its 507 reaches the client as before.
    reply = Post(port, "/v1/chat/completions", "only");
    CHECK(only.load() == 1);
    CHECK(reply.status == 507);
    CHECK(Has(reply.body, "insufficient_memory"));

    int exit_status = 0;
    CHECK(!router.worker->PollExit(&exit_status));
    router.worker->Stop(std::chrono::seconds(5));
  }

  // --- Router 2: pool-partner-cooldown-seconds = 0, no cooldown. ---
  {
    refuse.store(true);
    const int before = rig.load();
    Router router;
    const bool up = StartRouter(&router, gufo_exe,
                                write_preset("off.preset", 0), listings);
    CHECK(up);
    if (!up)
      std::_Exit(1);
    const int port = router.port;
    Reply reply = Post(port, "/v1/3d/rig", "rig");
    CHECK(rig.load() == before + 1);
    CHECK(reply.status == 200);
    CHECK(Has(reply.body, "\"where\":\"local\""));
    std::string status = Status(port);
    CHECK(!Has(status, "\"partner_cooldown_until\""));
    CHECK(Has(status, "\"partner_refused\":1"));
    // The next request asks the partner again, and still runs here.
    Unload(port, "rig");
    reply = Post(port, "/v1/3d/rig", "rig");
    CHECK(rig.load() == before + 2);
    CHECK(reply.status == 200);
    CHECK(Has(reply.body, "\"where\":\"local\""));
    int exit_status = 0;
    CHECK(!router.worker->PollExit(&exit_status));
    router.worker->Stop(std::chrono::seconds(5));
  }

  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  if (failures != 0) {
    std::cerr << failures << " router pool refused check(s) failed\n";
    std::cerr.flush();
    std::_Exit(1);
  }
  std::cout << "All router pool refused tests passed.\n";
  std::cout.flush();
  // The partner's listener thread never returns.
  std::_Exit(0);
}
