// 2.2.34: a preset section's `env = NAME=value` and `env-unset = NAME,...`
// change the environment of that section's worker only. `gufo router`
// (argv[1]) runs as a child process with three variables in its own
// environment; its two workers are this test binary (--fake-worker), which
// answers every POST with the variables it sees.
//
// The case: one external worker (its own executable with another ROCm
// runtime) needs its own HIP_DEVICE_LIB_PATH while every other worker of
// the router keeps the machine's setting.
//
// Checked: section "own" gets its variables (a value with spaces and ';',
// {exe-dir} as the folder of its command, a replaced inherited variable, a
// removed one), section "plain" sees the router's environment unchanged,
// and GET /v1/models shows the names but never the value of a variable
// whose name looks like a secret.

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

std::string JsonEscape(std::string_view text) {
  std::string out;
  for (const char c : text) {
    if (c == '"' || c == '\\')
      out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

constexpr const char* kSeen[] = {"GUFO_ENVTEST_KEEP", "GUFO_ENVTEST_DROP",
                                 "GUFO_ENVTEST_LIST", "GUFO_ENVTEST_DIR",
                                 "GUFO_ENVTEST_API_KEY", "GUFO_ENVTEST_SAME"};

/// A worker: /health and every GET 200, every POST the variables of kSeen
/// as this process sees them ("<unset>" for a missing one).
int ServeFakeWorker(std::span<char*> args) {
  int port = 0;
  for (std::size_t i = 0; i + 1 < args.size(); ++i)
    if (std::string_view(args[i]) == "--port")
      port = std::atoi(args[i + 1]);
  if (port <= 0)
    return 2;
  std::string seen = "{\"object\":\"env\"";
  for (const char* name : kSeen) {
    const char* value = std::getenv(name);
    seen += std::string(",\"") + name + "\":\"" +
            JsonEscape(value == nullptr ? "<unset>" : value) + "\"";
  }
  seen += "}";
  Listener worker(port, [seen](const std::string& request) {
    if (StartsWith(request, "POST "))
      return Answer(200, "OK", seen);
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

}  // namespace

int main(int argc, char** argv) {
  net::EnsureSocketRuntimeStarted();
  const std::span<char*> args(argv, static_cast<std::size_t>(argc));
  for (char* arg : args)
    if (std::string_view(arg) == "--fake-worker")
      return ServeFakeWorker(args);
  if (argc < 2) {
    std::cerr << "usage: router_worker_env_test <path to gufo>\n";
    return 2;
  }
  const std::string gufo_exe = argv[1];
  const std::filesystem::path self =
      std::filesystem::absolute(std::filesystem::path(argv[0]));

  std::string error;
  const int port = gufo::router::ReserveLoopbackPort(&error);
  if (port <= 0) {
    std::cerr << "no loopback port: " << error << "\n";
    return 1;
  }
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("gufo_worker_env_" + std::to_string(port));
  std::filesystem::create_directories(dir);
  const std::filesystem::path preset = dir / "env.preset";
  {
    std::ofstream out(preset, std::ios::binary);
    out << "[external/own]\ncommand = " << self.string()
        << "\nargs = --fake-worker\n"
        << "env = GUFO_ENVTEST_KEEP=own value\n"
        << "env = GUFO_ENVTEST_LIST = C:\\Program Files\\a;D:\\b c;x=y\n"
        << "env = GUFO_ENVTEST_DIR={exe-dir}|{exe-dir}\n"
        << "env = GUFO_ENVTEST_API_KEY=geheim-4711\n"
        << "env-unset = GUFO_ENVTEST_DROP\n\n"
        << "[external/plain]\ncommand = " << self.string()
        << "\nargs = --fake-worker\n";
  }

  // The router under test, with the "machine's" variables in its own
  // environment: both workers inherit them unless their section says so.
  gufo::router::WorkerSpec spec;
  spec.model_id = "router";
  spec.port = port;
  spec.command = gufo_exe;
  spec.args = {"router", "--models-preset", preset.string(), "--models-max",
               "0"};
  spec.env = {{"GUFO_ENVTEST_KEEP", "machine"},
              {"GUFO_ENVTEST_DROP", "machine-drop"},
              {"GUFO_ENVTEST_SAME", "machine-same"}};
  std::unique_ptr<gufo::router::Worker> router =
      gufo::router::Worker::Spawn(spec, gufo_exe, &error);
  if (router == nullptr) {
    std::cerr << "cannot start " << gufo_exe << ": " << error << "\n";
    return 1;
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  bool healthy = false;
  int exit_status = 0;
  while (!healthy && std::chrono::steady_clock::now() < deadline &&
         !router->PollExit(&exit_status)) {
    healthy = router->Healthy();
    if (!healthy)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  CHECK(healthy);
  if (!healthy) {
    std::cerr << "router did not come up\n";
    std::_Exit(1);
  }

  const auto chat = [port](const std::string& model) {
    HttpResponse answer = Ask(
        port, "POST", "/v1/chat/completions",
        "{\"model\":\"" + model +
            "\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}");
    const std::string body = Drain(answer);
    CHECK(answer.status == 200);
    if (answer.status != 200)
      std::cerr << model << " answer " << answer.status << ": " << body
                << "\n";
    return body;
  };
  const std::string exe_dir = self.parent_path().string();

  // The section with env / env-unset.
  const std::string own = chat("own");
  CHECK(Has(own, "\"GUFO_ENVTEST_KEEP\":\"own value\""));
  CHECK(Has(own, "\"GUFO_ENVTEST_DROP\":\"<unset>\""));
  CHECK(Has(own, "\"GUFO_ENVTEST_LIST\":\"" +
                     JsonEscape("C:\\Program Files\\a;D:\\b c;x=y") + "\""));
  CHECK(Has(own, "\"GUFO_ENVTEST_DIR\":\"" +
                     JsonEscape(exe_dir + "|" + exe_dir) + "\""));
  CHECK(Has(own, "\"GUFO_ENVTEST_API_KEY\":\"geheim-4711\""));
  // What it does not name stays inherited.
  CHECK(Has(own, "\"GUFO_ENVTEST_SAME\":\"machine-same\""));

  // The other section: the router's environment, nothing of "own".
  const std::string plain = chat("plain");
  CHECK(Has(plain, "\"GUFO_ENVTEST_KEEP\":\"machine\""));
  CHECK(Has(plain, "\"GUFO_ENVTEST_DROP\":\"machine-drop\""));
  CHECK(Has(plain, "\"GUFO_ENVTEST_SAME\":\"machine-same\""));
  CHECK(Has(plain, "\"GUFO_ENVTEST_LIST\":\"<unset>\""));
  CHECK(Has(plain, "\"GUFO_ENVTEST_DIR\":\"<unset>\""));
  CHECK(Has(plain, "\"GUFO_ENVTEST_API_KEY\":\"<unset>\""));
  if (failures != 0)
    std::cerr << "own: " << own << "\nplain: " << plain << "\n";

  // GET /v1/models: names, values as written, the secret's value hidden.
  HttpResponse listing = Ask(port, "GET", "/v1/models");
  const std::string models = Drain(listing);
  CHECK(listing.status == 200);
  CHECK(Has(models, "GUFO_ENVTEST_KEEP=own value"));
  CHECK(Has(models, "GUFO_ENVTEST_DIR={exe-dir}|{exe-dir}"));
  CHECK(Has(models, "GUFO_ENVTEST_API_KEY=<hidden>"));
  CHECK(!Has(models, "geheim-4711"));
  CHECK(Has(models, "\"env_unset\":[\"GUFO_ENVTEST_DROP\"]"));
  HttpResponse status_answer = Ask(port, "GET", "/router/status");
  CHECK(!Has(Drain(status_answer), "geheim-4711"));
  if (failures != 0)
    std::cerr << "models: " << models << "\n";

  CHECK(!router->PollExit(&exit_status));
  router->Stop(std::chrono::seconds(5));
  router.reset();
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  if (failures != 0) {
    std::cerr << failures << " router worker env check(s) failed\n";
    std::cerr.flush();
    std::_Exit(1);
  }
  std::cout << "All router worker env tests passed.\n";
  std::cout.flush();
  std::_Exit(0);
}
