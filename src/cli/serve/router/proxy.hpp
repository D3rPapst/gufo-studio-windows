#ifndef GUFO_CLI_SERVE_ROUTER_PROXY_HPP_
#define GUFO_CLI_SERVE_ROUTER_PROXY_HPP_

#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include "src/cli/serve/http_server.hpp"

namespace gufo::router {

struct UpstreamTarget {
  std::string host{"127.0.0.1"};
  int port{0};
  /// The defaults fit a loopback worker. A remote router sets them:
  /// connect bound (0 = blocking connect), response-head deadline after the
  /// request is sent (0 = wait while the client stays), headers sent after
  /// the forwarded ones (e.g. its Authorization), and TCP keepalive so a
  /// pulled cable ends a silent wait.
  std::chrono::milliseconds connect_timeout{0};
  std::chrono::milliseconds head_timeout{0};
  std::vector<std::pair<std::string, std::string>> extra_headers;
  bool keepalive{false};
  /// Relay to a model server on this machine: append the address the front
  /// received the request from to `X-Forwarded-For` (one field, after the
  /// entries the client sent), so the worker's per-client admission and logs
  /// see the client instead of the router's loopback connection. Off for
  /// remote routers, webhooks and the router's own calls.
  bool forward_client{false};
};

/// The `X-Forwarded-For` value sent upstream for `request` when
/// `target.forward_client` is set: the request's own entries, then the
/// front's peer (`request.client_id`). Empty when nothing is appended (flag
/// off, or the peer is not a numeric address) and the client's fields pass
/// through unchanged.
std::string UpstreamForwardedFor(const UpstreamTarget& target,
                                 const gufo::server::HttpRequest& request);

/// Forward one buffered front request to the worker and produce a front
/// response. The returned response streams the worker body through
/// `HttpResponse::streaming_body`, checking `request.is_cancelled` between
/// chunks. Connect failure / EOF before headers → 502 `upstream_unavailable`
/// JSON error. Hop-by-hop headers (Connection, Keep-Alive, Transfer-Encoding,
/// Upgrade) are stripped both ways; `Authorization`, `Host`, `Connection`
/// are not forwarded, and client headers named like an `extra_headers`
/// entry are replaced by it.
/// A body that stops before the worker's end of message (EOF or receive
/// error mid-body, broken chunk framing) or because the client left sets
/// `stream_log->error_code` (`upstream_closed`, `upstream_receive_failed`,
/// `upstream_bad_framing`, `client_disconnected`) and logs
/// `event=relay_end`; the front then ends the response without a clean
/// chunked end. Text routes with an SSE body also get an `error` event.
gufo::server::HttpResponse ProxyToWorker(
    const UpstreamTarget& target, const gufo::server::HttpRequest& request);

}  // namespace gufo::router

#endif  // GUFO_CLI_SERVE_ROUTER_PROXY_HPP_
