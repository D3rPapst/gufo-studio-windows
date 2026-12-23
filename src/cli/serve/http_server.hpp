#ifndef GUFO_SERVER_HTTP_SERVER_HPP_
#define GUFO_SERVER_HTTP_SERVER_HPP_

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/generation_metrics.hpp"
#include "src/cli/serve/text_generation_backend.hpp"

namespace gufo::server {

class VideoJobService;
class TtsService;
class AsrService;
class ImageService;
class EmbeddingService;
struct DecisionService;
class WebSocket;
class MediaService;

struct HttpRequest {
  std::string method;  // "GET" / "POST" / ...
  std::string path;    // "/v1/chat/completions" (no query)
  std::string query;   // raw query string (no leading '?')
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
  TextGenerationBackend::CancellationCheck is_cancelled;
  std::string request_id{};
  /// Client address: the socket peer. A model server (no dispatcher) takes
  /// the client a local proxy named in X-Forwarded-For when the peer is
  /// loopback (ForwardedClientAddress); the router front never does.
  std::string client_id{"anonymous"};

  /// URL-decoded value of a query param, or "" if absent.
  std::string query_param(const std::string& key) const;
  /// Case-insensitive request-header lookup, or "" if absent.
  std::string header(std::string_view name) const {
    const auto equal_case_insensitive = [](std::string_view lhs,
                                           std::string_view rhs) {
      if (lhs.size() != rhs.size()) {
        return false;
      }
      for (std::size_t index = 0; index < lhs.size(); ++index) {
        if (std::tolower(static_cast<unsigned char>(lhs[index])) !=
            std::tolower(static_cast<unsigned char>(rhs[index]))) {
          return false;
        }
      }
      return true;
    };
    for (const auto& [header_name, value] : headers) {
      if (equal_case_insensitive(header_name, name)) {
        return value;
      }
    }
    return "";
  }
};

struct HttpResponse {
  using BodyWriter = std::function<bool(std::string_view)>;
  using StreamingBody = std::function<void(const BodyWriter&)>;

  int status = 200;
  std::string reason = "OK";
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
  StreamingBody streaming_body;
  std::string log_details;
  struct StreamLog {
    std::string details;
    std::string error_code;
    /// A terminal error was successfully written in the stream's protocol.
    bool error_event_sent{false};
  };
  std::shared_ptr<StreamLog> stream_log{};
  std::function<void(WebSocket&)> websocket{};
  /// Text streams commit headers when generation starts or has queued for a
  /// bounded time, so failures before that return a real 5xx while
  /// keepalives still cover prefill and queue waits.
  bool defer_stream_headers{false};
};

using Handler =
    std::function<HttpResponse(const HttpRequest&, TextGenerationBackend&)>;

struct HttpServerOptions {
  std::size_t max_request_body_bytes{static_cast<std::size_t>(8) * 1024 * 1024};
  /// 2.2.13: optional per-request body limit, asked with the parsed head
  /// (method, path, headers; no body) instead of max_request_body_bytes.
  /// The router front gives its own calls (X-Gufo-Internal) a larger one.
  std::function<std::size_t(const HttpRequest& head)> body_limit{};
  std::size_t max_connections{16};
  std::chrono::milliseconds sse_heartbeat_interval{std::chrono::seconds(15)};
  /// Called once, on the listener or a request thread, when the text backend or
  /// the embedding service reports a lost device. Health, readiness and
  /// generation answer 503 `device_lost` from then on; the hook decides how the
  /// process exits.
  std::function<void()> on_device_lost{};
  /// gufo-studio-windows router front (`gufo router`): when set,
  /// handle_request returns dispatcher(request) for every request; built-in
  /// health/model routes are skipped and the constructor registers no model
  /// routes (a null backend is then legal).
  std::function<HttpResponse(const HttpRequest&)> dispatcher{};
  /// gufo-studio-windows router front: the router drains in-flight requests
  /// after a shutdown signal, so the signal path only stops the listener;
  /// established connections stay usable until the caller's drain ends and
  /// the destructor stops them.
  bool graceful_shutdown{false};
  /// gufo-studio-windows router front: the health answer for a poll that
  /// arrives with the connection budget spent (see HttpServer::run). Must not
  /// block or take request work. Without a dispatcher the server answers such
  /// a poll itself; with a dispatcher and no hook it keeps the 503 refusal.
  std::function<HttpResponse()> liveness{};
  /// gufo-studio-windows media services without an upstream capability
  /// (music, foley, image upscale; src/cli/serve/media). Asked before the
  /// built-in routes and listed in /ready and /v1/models.
  std::vector<std::shared_ptr<MediaService>> media{};
};

/// The client address a request from socket peer `peer` is served for
/// (upstream gufo-org/gufo#1735). A reverse proxy on the same host (the
/// router front, Caddy, llama-swap) connects over loopback, so every client
/// behind it would share the proxy's address. When `peer` is loopback, the
/// client is the rightmost address in `X-Forwarded-For` that is not loopback:
/// each proxy appends the address it received the connection from, so entries
/// a client wrote itself stay to the left. A peer that is not loopback is the
/// client whatever it sends. The peer stays the client when the header is
/// missing, holds only loopback addresses, or its rightmost other entry is not
/// an address. Addresses are canonical: IPv4-mapped IPv6 becomes IPv4, an IPv6
/// zone is dropped. A `peer` that is not an address is returned unchanged.
std::string ForwardedClientAddress(
    std::string_view peer,
    const std::vector<std::pair<std::string, std::string>>& headers);

/// True for a numeric IPv4 or IPv6 literal `HttpServer` can bind. Host names
/// are not resolved; IPv6 link-local literals may carry a `%<interface>` scope.
bool IsListenAddress(const std::string& host);

/// Minimal bounded HTTP/1.1 server for trusted-LAN model serving.
class HttpServer {
public:
  HttpServer(std::string host, int port,
             std::shared_ptr<TextGenerationBackend> backend,
             std::shared_ptr<VideoJobService> video_jobs = nullptr,
             std::shared_ptr<TtsService> tts = nullptr,
             std::shared_ptr<AsrService> asr = nullptr,
             HttpServerOptions options = {},
             std::shared_ptr<ImageService> images = nullptr,
             std::shared_ptr<EmbeddingService> embeddings = nullptr,
             std::shared_ptr<DecisionService> decisions = nullptr);
  ~HttpServer();

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;
  HttpServer(HttpServer&&) = delete;
  HttpServer& operator=(HttpServer&&) = delete;

  void add(const std::string& method, const std::string& path, Handler handler);

  /// Bind + listen. Returns false and sets *error on failure.
  bool start(std::string* error);

  /// Blocking accept loop. The CLI handles SIGINT/SIGTERM; embedded callers
  /// retain their own process signal handlers and call stop() explicitly.
  void run(bool handle_signals = false);

  void stop();

  /// Stop accepting new connections only. With
  /// HttpServerOptions::graceful_shutdown the shutdown-signal path uses this
  /// instead of stop() so an external drain (the router) can keep serving the
  /// established connections until it ends.
  void stop_listening();

  [[nodiscard]] int port() const noexcept { return port_; }

private:
  struct ConnectionWorker;

  HttpResponse handle_request(const HttpRequest& req);
  /// The whole health answer, computed in one place: the dispatch path calls
  /// it through `handle_request`, the accept loop through
  /// `answer_over_limit` when the connection budget is spent, so an idle and
  /// a saturated server cannot give a poller different answers.
  HttpResponse health_answer();
  /// Answers a connection accepted past the limit: a health poll gets the
  /// health answer, anything else the 503 refusal.
  void answer_over_limit(int client_fd);
  bool device_lost();
  void handle_connection(int client_fd, std::atomic<bool>& response_sent);
  void reap_workers();
  void register_routes();

  std::string host_;
  int port_;
  std::shared_ptr<TextGenerationBackend> backend_;
  std::shared_ptr<VideoJobService> video_jobs_;
  std::shared_ptr<TtsService> tts_;
  std::shared_ptr<AsrService> asr_;
  std::shared_ptr<ImageService> images_;
  std::shared_ptr<EmbeddingService> embeddings_;
  std::shared_ptr<DecisionService> decisions_;
  HttpServerOptions options_;
  int listen_fd_ = -1;
  std::atomic<bool> stopped_{false};
  std::atomic<bool> device_lost_reported_{false};
  std::mutex workers_mutex_;
  std::vector<std::unique_ptr<ConnectionWorker>> workers_;
  /// Short-lived threads answering connections accepted past the limit;
  /// guarded by workers_mutex_, bounded by kLivenessLanes.
  std::vector<std::unique_ptr<ConnectionWorker>> liveness_workers_;
  std::vector<std::pair<std::pair<std::string, std::string>, Handler>> routes_;
};

/// Holds the listen port while a model loads and answers every request with
/// llama-server's loading reply: 503 `Loading model`, `/health` included. A
/// poller can tell a loading server from a dead one, and a client that treats
/// a 200 health check as readiness (llama-swap, the functional runner) keeps
/// waiting instead of sending work to a server that cannot serve it.
///
/// Best effort: when the address cannot be bound, or for port 0, nothing
/// listens and the caller proceeds exactly as without it. stop() closes the
/// socket so `HttpServer::start` can bind the same address.
class LoadingResponder {
public:
  LoadingResponder(const std::string& host, int port);
  ~LoadingResponder();

  LoadingResponder(const LoadingResponder&) = delete;
  LoadingResponder& operator=(const LoadingResponder&) = delete;
  LoadingResponder(LoadingResponder&&) = delete;
  LoadingResponder& operator=(LoadingResponder&&) = delete;

  /// True while the responder owns the listen socket.
  [[nodiscard]] bool listening() const noexcept { return listen_fd_ >= 0; }

  /// Stops answering and releases the port. Returns within one poll interval
  /// plus the bounded waits for a request that is still arriving and for the
  /// answered client to close.
  void stop();

private:
  void serve();

  int listen_fd_ = -1;
  std::atomic<bool> stopped_{false};
  std::thread thread_;
};

/// Scheduled requests are recorded by the scheduler when they finish. Other
/// backends contribute here, at completion.
inline void RecordServerMetrics(const TextGenerationBackend::Result& result) {
  if (result.token_metrics_recorded)
    return;
  // Older backends may only report prompt/cache totals. Infer their completed
  // uncached prompt, but never infer work for a partially cancelled request.
  const auto prompt_tokens =
      result.prefill_tokens > 0 || result.cancelled
          ? result.prefill_tokens
          : result.prompt_tokens -
                std::min(result.prompt_tokens, result.cached_prompt_tokens);
  detail::TotalPromptTokens().fetch_add(prompt_tokens,
                                        std::memory_order_relaxed);
  detail::TotalGenTokens().fetch_add(result.completion_tokens,
                                     std::memory_order_relaxed);
  RecordRequestMetrics(result);
}

}  // namespace gufo::server

#endif  // GUFO_SERVER_HTTP_SERVER_HPP_
