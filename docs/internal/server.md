# Server reference

The complete contract of `gufo serve`: execution and queues, every endpoint and
field, errors, lifecycle, metrics and logs. The user-facing guide is
[server](../server.md); this page holds the detail behind it. Supported fields
behave as documented here, and unsupported ones return explicit errors. Gufo
doesn't reproduce OpenAI-hosted storage, billing, organization or account
behavior.

Reference protocols:

- https://developers.openai.com/api/reference/resources/responses/methods/create/
- https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/
- https://developers.openai.com/api/reference/resources/models/methods/list/
- https://platform.claude.com/docs/en/api/handling-stop-reasons
- https://developers.openai.com/api/docs/guides/streaming-responses

## Implementation

The C++20 runtime serves bounded HTTP/1.1 requests with one connection worker
per request and a separate inference scheduler. Connections close after each
response. Request heads are parsed in Rust by httparse as RFC 9112 defines
them: a token method, single spaces in the request line, an origin-form target
without control bytes in UTF-8, HTTP/1.0 or HTTP/1.1, and header fields without
control bytes. A bare LF ends a line, and one empty line before the request line
is ignored. Other heads, `Transfer-Encoding` (chunked bodies are not
implemented), and `Content-Length` values that are not decimal digits or
disagree get 400; more than 100 header fields, llama-server's limit too, get
431. Multipart form bodies, which the ASR, image-edit and video APIs take, are
parsed in Rust as RFC 7578 defines them: a `boundary` of 1 to 70 RFC 2046
characters, the last one not a space; parameters as RFC 9110 writes them
(quoted strings with escapes, case-insensitive names, each at most once, at
most 16 per header field), tolerating spaces around `=` and
parameters without a value; exactly one `form-data` `Content-Disposition` with
a `name` per part; part header lines ending in CRLF, at most 16 KiB and 16
fields per part; the first boundary at the start of the body, a delimiter only
where optional spaces and tabs and CRLF follow it (or `--` followed by
padding and CRLF or EOF for the close delimiter). An epilogue after the final
CRLF is ignored. Each API sets its field limit (ASR 12, video 16, image 32)
and whether names must be unique (ASR and video). Chat Completions, Responses and Messages stream with Server-Sent
Events; closing the socket cancels the request in the scheduler. JSON parsing
rejects duplicate keys, invalid numbers and nesting beyond 128 containers.
Python may serve development tools and conformance tests, never requests.

One `gufo` executable holds every built model graph, tokenizer and HIP kernel;
`chat` and `prompt` drive the same scheduler without HTTP, `video` runs the H3
route the video worker uses, and `transcribe` the ASR route. Commands and
options are in the [command line](../cli.md).

## Model execution

### HIP execution

Qwen HTTP requests share one immutable `QwenGpuModel` containing the mapped
weights and tokenizer. Each request leases a preallocated `QwenGpuExecutor`
with independent KV, recurrent, graph, activation, and logit state.
`--sessions N` controls the bounded execution session pool, not the number of
remembered conversations. Checkpoints have separate entry and memory limits;
see [KV cache](cache.md#limits). The scheduler batches ready
requests when the model runner supports their execution mode.

Text serving defaults match llama.cpp for context and generation length:

| Setting | Default |
| --- | --- |
| `--context` | `0`: native context from model metadata, per session |
| `--enable-yarn` | Off; Flash-Next requires it for `--context` above 262144 |
| `--max-tokens` | `-1`: until EOS or remaining context is exhausted |
| `--sessions` | `1` |
| Thinking / reasoning effort | Enabled; Qwen `xhigh`, DeepSeek `high` |

Qwen chat prompts are bounded by the session context, not a fixed size: the
rendered template may use up to 128 bytes per context token (at least 1 MiB).

Clients can set a positive `max_tokens` / `max_completion_tokens` (Chat
Completions) or `max_output_tokens` (Responses). These include reasoning tokens.
Omitting the field uses the server default. A response cannot exceed remaining
context; exhaustion reports `length` or `incomplete`, without discarding earlier
conversation tokens. Reduce `--context` or `--sessions` if their state exceeds
available memory.

Text sampling follows each model's recommended defaults in `serve`, `prompt`
and `chat`, so these commands sample unless `--temperature 0` selects greedy
decoding. Model providers supply the defaults for the effective thinking mode.
Explicit server or command-line settings override them, and explicit request
values override both. Null request values inherit where supported; explicit
zero values, including `top_p: 0`, are preserved. Provider defaults never
replace a request's output grammar.
The startup sampling log reports server defaults; requests can override each
setting independently, including when changing thinking mode.

| Model / mode | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| DeepSeek V4 Flash 0731 (agentic) | 1.0 | 0.95 | 0 | 0 |
| Qwen3.8 27B / Flash-Next, thinking | 1.0 | 0.95 | 20 | 0 |
| Qwen3.8 27B / Flash-Next, thinking off | 0.7 | 0.8 | 20 | 1.5 |

Min-p and frequency penalty default to zero; repetition penalty is 1.0.
AR and DFlash2/MTP/DSpark use the same target defaults.
Use `--temperature 0` or request `"temperature": 0` for greedy
output; `bench` remains greedy by default. Audio and image generation retain
their own settings.
Use `--think off` or request `"reasoning_effort": "none"` to disable thinking.
DeepSeek maps `minimal`/`low` to `low`, `medium`/`high`/`xhigh` to `high`,
and `max` to `max`.
The [functional suite](../../tests/functional/README.md) with
`--suite sampling-defaults --sampling-preset qwen38` (or
`deepseek4`, or `provider` for a model with its own defaults) compares omitted
and explicit settings, including C2 replay.

Sources: [Qwen27B](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices),
[Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices),
[DeepSeek 0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/README.md),
[DeepSeek thinking defaults](https://api-docs.deepseek.com/guides/thinking_mode).
DeepSeek's 0.95 top-p is its agentic recommendation; neutral penalties and
disabled unspecified filters are Gufo defaults.

```sh
nix build

./result/bin/gufo serve \
  --host 127.0.0.1 \
  --port 8080 \
  --sessions 1 \
  llm \
  --model models/qwen.gguf \
  --context 4096
```

Cancellation preserves successfully executed state for continuation; failed
model operations invalidate mutable state. Model replacement is transactional,
so active requests retain their original model until their lease ends.
Generation responses include:

```text
Server-Timing: ttft;dur=<milliseconds>, inter_token;dur=<milliseconds>
```

When `stream_options.include_usage` is enabled, the terminal Chat Completions
usage chunk also includes a namespaced `usage.gufo` object. It reports
privacy-safe scheduler and stage metrics used by
`tools/serving/gufo-serving-bench.py`: queue, prefill, decode, TTFT and ITL timing;
actual prefill work; cache use; logical concurrency; physical execution width;
and the executed plan. Prompts, generated text, local paths, request IDs, and
token IDs are excluded.

DeepSeek V4 Flash batches up to eight active requests. Each request owns its
attention caches, compressor state, position, and sampling state. Dense and
expert projections share weight reads across the batch; one request uses the
single-session path.

With `--dspark-model <support.gguf>`, DSpark is selected automatically unless
`--speculative off` is explicit. Greedy and sampled requests keep independent
samplers, cache state and draft policies. C1 uses point-mass proposals and
retains seeded AR token identity; filtered sampled C>1 can use compact
probabilistic proposals with exact p/q acceptance and residual correction.
That route preserves the target distribution with its own seeded trace.
Request decoding leaves EOS and later speculative tokens out of the reusable
checkpoint. Fixed-length benchmarks may continue through EOS.
See the [DS4 benchmark and quality contract](models/deepseek-v4-flash/BENCHMARKS.md).

Qwen3.8-Flash-Next uses the same scheduler, with independent recurrent, KV,
indexer, sampling and MTP state per session. Prefix snapshots retain complete
state; `--cache-disk` adds restart-safe reuse. MTP draft length adapts within the
configured ceiling. Sampled MTP proposals use p/q acceptance and residual
correction; greedy verification follows target argmax. Draft and verification
work can batch across ready requests. See the
[Flash-Next benchmark and quality contract](models/qwen3.8-flash-next/BENCHMARKS.md).
Flash-Next's native context is 262144. `--context` above it requires
`--enable-yarn`, which enables YaRN up to factor context / 262144; the
server refuses to start without the flag, and the flag is an error at or below
262144. A session keeps the native rotation while it holds at most 262144
tokens and takes the smallest whole factor covering its positions past that,
re-rotating its cached keys when the factor changes; see the
[measurements](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323981940),
the
[opt-in proposal](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323982386),
the
[accuracy check](https://github.com/gufo-org/gufo/pull/350#issuecomment-6234093998)
and [Qwen3.8 Flash-Next](../models/qwen3.8-flash-next.md) for the memory
cost.

Each model chooses its prefill chunk. Every text runner declares a scheduling
profile: beside decoders, the host keeps the profile's pass width and splits
each pass by layers, with a decode round between groups (one group runs it
unsplit). A lone request keeps the model's own pass width. `--prefill-chunk`
is deprecated: it is accepted, ignored with a `event=deprecated_option`
warning, and will be removed at the next breaking release.

Qwen image requests reuse decoded and resized RGB pixels using a fast lookup
hash and exact encoded-byte comparison under the preprocessing version and
whether the `low` dimension bound applies. `high`, `original`, and `auto` share
entries. Each loaded Qwen runner retains up to 128 MiB of encoded bytes and
resized pixel vectors combined, evicting least-recently-used images; entry
metadata is also bounded. `cache_prompt: false` bypasses this reuse as well as
continuation reuse.
Requests share immutable buffers, so eviction does not invalidate an in-flight
request. This CPU cache is separate from the snapshot budget below and is not
written to disk. A resized 1920×1080 screenshot takes about 6 MiB of RGB storage,
plus its encoded bytes. The compressible test screenshots fit 21 entries in
this budget; larger encoded files reduce that count. Warm history still pays
for prompt rendering, tokenization and the existing pixel/position identity
hash; a new screenshot still needs vision encoding and prefill. Debug logs
expose `event=image_cache` with whether reuse is enabled, entries, retained
pixel/encoded bytes, hits, misses and evictions.

`--cache-ram-bytes 0` (the default) selects an automatic snapshot budget capped
at 32 GiB and half the available host RAM after model/state allocation, respecting
container limits. Available RAM is `MemAvailable` minus `CmaFree`: free CMA
pages, such as the kernel's KHO scratch area on Ubuntu 26.04, only hold
movable pages, not GPU allocations. 27B also checks HIP free memory. A
positive value sets a byte cap that may exceed the automatic budget, up to the
available host RAM minus 4 GiB; the startup line reports both as
`automatic_bytes` and `max_bytes`.
The pinned disk staging buffer comes out of that ceiling, and `max_bytes`
excludes it.
The 128 checkpoint records are independent of `--sessions`; more than one can
belong to a conversation.
Qwen27B and Qwen3.8-Flash-Next pin pages for up to about 89% of its budget as captures
need them, about 1 GiB at a time, and keeps them; the rest covers cache metadata as
it grows. The first step runs at startup and later ones on a background thread
ahead of need. Each takes about 200 ms while the host has free pages and longer
when the kernel must reclaim page cache. Segments use ordinary pages that are
registered with HIP: `hipHostMalloc` asks for high-order pages, and compacting
host memory for them stalled decode for seconds when most RAM belonged to the GPU.
Growth stops early while the host would keep less than 4 GiB available. The pages hold checkpoint state and KV rows, partial
tails and idle-session spill; there is no separate spill option.
Under pressure, optional copies give way before another conversation's last useful checkpoint.

`--cache-ram-bytes off` keeps no RAM cache. The server retains and captures no
checkpoint in RAM and pins no cache memory, except up to 512 MiB of backing that
Qwen and Flash-Next use for captures when `--cache-disk` is set. Each session
still reuses its own live state, and `--cache-disk` keeps working. See
[the cache reference](cache.md#limits) for what off keeps and drops.

Qwen27B uses component-cache slots in both AR and DFlash2 modes. A checkpoint
includes target KV and recurrent state, image-prefix identity, sampled frontier
and pending output tokens. DFlash2 also retains its independently positioned
ring KV, pending target features and draft controller state. Completed prefill
steps can be retained after cancellation. MTP is unsupported on Qwen27B.

Prompt reuse is enabled by default; how the cache finds, retains and
evicts that state is described in [the KV cache](../cache.md).
`cache_prompt: false` on
`/v1/chat/completions`, `/v1/responses`, `/v1/completions` or `/completion`
bypasses memory and disk lookup for that request; the result can still
populate the cache. `null` keeps the default, `true`. DeepSeek and Qwen tool
requests retain a checkpoint before the assistant-generation suffix, including
when a client drops the interrupted assistant and appends `"."` after a tool result. DeepSeek
also accounts for tokenization changes where adjacent user/tool turns join.
Qwen requests retain this checkpoint with thinking enabled or disabled.
Warm continuations preserve the reused frontier before prefill and save the
new stable boundary too. A second full-prompt checkpoint enables exact retries
without prefill; all copies share the same snapshot-memory budget.
Exact live continuations reuse generated tokens. The server reports cached
and newly processed tokens separately; resuming from the checkpoint processes
the short suffix. System instructions, tool definitions and image identities
must match the retained prefix.

`cache_persist: false` on the same endpoints keeps the request's own
checkpoints off [`--cache-disk`](cache.md#the-disk-tier): they stay in RAM
and leave with RAM eviction or a restart. The request can still restore disk
checkpoints that other requests wrote, and a later request without the flag
that sends the same prefix can write its own. `null` keeps the default, `true`.
Each response echoes the value it applied as a top-level `cache_persist`
boolean, `true` by default, so a client can confirm that the server honoured
the flag. Streams carry it on the finishing chunk and the usage chunk (Chat and
text completions) or on the final `response` object (Responses), never on a
content delta.

Qwen image identity is checked only for images consumed before each checkpoint.
Appending an image reuses the preceding text/image state in RAM or on disk;
changing, removing or moving an earlier image invalidates checkpoints after it.
New images get a checkpoint before assistant framing so later turns do not
encode or prefill them again.
With `preserve_thinking=false`, a new user turn removes reasoning from the
preceding tool cycle. Gufo retains the state before that cycle and processes
its changed suffix again.

A loaded Qwen vision sidecar is prepared while the model loads, before the RAM
cache is sized and before readiness: Gufo hashes the complete sidecar for image
cache identities and uploads the encoder weights, so neither happens in the
first image request and admission's free device memory already excludes them.
The weights stay resident even if no image arrives, including a sidecar
auto-discovered as `mmproj-BF16.gguf` in the model's directory or its parent.
The startup line `event=vision_prepared` reports `resident_bytes`,
`identity_ms` and `upload_ms`. Startup fails if the upload does not fit. Image
encoding scratch is still allocated per image.

`SIGINT` and `SIGTERM` cancel active requests and drain accepted disk writes
before exiting. `--cache-disk DIR` defaults to 8 GiB retained on disk.

`--cache-disk-bytes` counts every file the cache manages,
including temporary files of unfinished writes and files a crash left
unreferenced. Restarting with a lower budget removes those first, then the
oldest checkpoints by creation order, until the directory fits; use history does not
survive a restart. One server owns the directory: a second one fails
at startup, after loading its model but before committing its RAM budget, with
an ownership error naming the directory. The lock does not wait: a restarted
server fails if its predecessor is still draining disk writes when the new one
finishes loading its model.
Do not share a directory with another model server; the component cache removes
their checkpoint and temporary files too, including writes in progress.
The server ignores `--cache-disk-staging-bytes` and logs
`event=option_ignored`. Writes and restores stream each checkpoint through an
internal 1 MiB pinned buffer, piece by piece; a larger buffer did not change
restore or write speed and took pinned RAM and device heap from the cache and
the sessions. Remove the option from Qwen27B and Flash-Next command lines.

For DeepSeek, `--cache-disk-staging-bytes 0` (the default) selects the
smaller of one eighth of available host RAM after model/session loading
(including cgroup limits) and the disk budget. This bounds queued
captures/writes and each disk read separately; it allocates nothing upfront.
Live model state and retained RAM snapshots have separate budgets.
Snapshots that exceed either limit are skipped with their required size and
available budget logged; live conversation reuse remains available. Existing
files that exceed the current staging limit are preserved subject to disk LRU
eviction and can be reused after restarting with sufficient staging.
Qwen27B streams large checkpoints through the same fixed 1 MiB staging buffer;
`--cache-disk-bytes` still needs to fit the retained checkpoints.

For a focused cancellation check, run
`python3 tests/functional/continuation.py --output /tmp/cache-check.json`
against a private server named `cache-test` on port 5815.
It checks interruption during reasoning and visible output, with and without
reasoning replay, and greedy/seeded sampling. Use
`--tools --discard-assistant` to exercise interrupted agent tool turns; add
`--prefix-repetitions 5500` for a roughly 50K-token prefix.
For persistence, enable `--cache-disk` before the check, restart the same server,
and add `--restore /tmp/cache-check.json`.
Use `--image /path/to/image.png` for Qwen image conversations.
Add `--append-image` to introduce the image after a cached text turn, and
`--reasoning-effort high` to check a specific thinking effort.
Each case continues for a third turn; repeat `--case NAME` to select only the
cases needed for a change.
The check requires exact snapshot and matched-history replay in memory. After a
restart, sampled output may vary when a disk restore re-prefills a gap; greedy
and zero-prefill restores still require equality. The report separates successful
validation (`status`) from observed assistant-message equality (`exact`) and its
requirement (`exact_required`). The SDK conversation suite checks cache bypass.

### Hardware compute queues

The gfx1151 command processor keeps eight compute queues mapped at once,
counted across every process on the device. Past that total the firmware
scheduler time-slices them even when all of them are empty: the GPU then
reports a busy engine at its top shader clock and draws about 26 W above idle
for as long as the processes live. Queues are claimed on a process's first HIP
dispatch and never released — neither `hipStreamDestroy` nor `hipDeviceReset`
gives one back — so the count is fixed at startup, and the first dispatch costs
two queues whatever the configuration. Four HIP processes is therefore the
ceiling on one device, gufo or otherwise.

Each server reads the queues already in use from
`/sys/class/kfd/kfd/proc/*/queues/*/type`, which is world-readable and so
includes processes gufo does not own, then exports `GPU_MAX_HW_QUEUES` before
loading a model and logs a `queue_budget` event. That event is INFO-tier and
follows `--log-level` like the rest of the startup diagnostics; the
`queue_budget_exceeded` warning below is WARN-tier:

| Server | `GPU_MAX_HW_QUEUES` | Resident compute queues |
| --- | ---: | ---: |
| `serve llm` | 2 | 3 |
| `serve tts` | 1 | 2 |
| `serve asr` | 1 | 2 |
| `serve image`, `serve video`, `serve embedding` | runtime default | up to 5 |

Text and audio caps are measured to cost no throughput: `serve llm` is flat from
the runtime default down to a single queue at one and at four concurrent
requests, and both audio servers are flat within run-to-run noise. Image,
video, and embedding are unmeasured, so they keep the runtime default
unless the device is too busy to hold it.

The cap is only ever lowered to fit the free slots, never raised to fill them,
so a server's throughput does not depend on the order the servers started. A
`GPU_MAX_HW_QUEUES` set by the operator is always left alone, but it is still
checked: a cap of N resolves to at most N + 1 resident queues, so a value that
will not fit is reported even though it is honoured. When a server cannot fit,
it logs a `queue_budget_exceeded` warning and starts anyway.

### Reasoning controls

`--think auto` uses the model's default. Qwen27B and Flash-Next match the
official Jinja: thinking enabled, `xhigh` effort, prior reasoning preserved.
Use `--think off` or `chat_template_kwargs.enable_thinking=false` for direct
answers. DeepSeek defaults to thinking with `high` effort. Quality comparisons
must use the same reasoning mode and effort.

`--reasoning-budget N` caps reasoning at N tokens on Chat, Responses and
Messages requests, as in llama.cpp: `-1` (the default) is unlimited and `0`
ends reasoning at once. Chat and Responses override it per request with
`reasoning_budget_tokens` (`-1` keeps the server default), and Messages with
`thinking.budget_tokens` when `thinking.type` is `enabled`. Tokens are counted
from the reasoning start, including the newline after Qwen's `<think>`. Once
the budget is spent and the last token completes its UTF-8 character, the
model's reasoning end is forced: `\n</think>` for Qwen, `</think>` for DeepSeek.
For an ASCII Qwen response that reaches the cap, N generated reasoning tokens
precede `</think>`. A natural end can use fewer tokens, and completing a UTF-8
character can require more. A Qwen `<tool_call>` also ends reasoning. The budget
covers the initial reasoning phase. Later `<think>` spellings remain literal
answer or tool-argument data, consistent with Gufo's response framing.

Chat and Responses also accept llama.cpp's older `thinking_budget_tokens`
spelling for existing clients; a non-null `reasoning_budget_tokens` takes
precedence. Request budgets must fit a signed 32-bit integer; Messages budgets
must also be positive. The server does not automatically reserve part of
`max_tokens` for the answer: clients must set a smaller reasoning budget when
they need that room.

Keep `reasoning_effort` (Chat) or `output_config.effort` (Messages) consistent
across turns while thinking is enabled: Qwen and DeepSeek render the effort
instruction into the prompt, so changing it changes the prompt prefix and can
force a full conversation prefill.

`POST /v1/chat/completions` accepts top-level `reasoning_effort` (`none`,
`minimal`, `low`, `medium`, `high`, `xhigh`, or `max`) and Pi/llama.cpp-style
`chat_template_kwargs`:

```json
{
  "reasoning_effort": "high",
  "chat_template_kwargs": {
    "enable_thinking": true,
    "reasoning_effort": "high",
    "preserve_thinking": false
  }
}
```

Pi's native DeepSeek request shape is also accepted:

```json
{
  "thinking": {"type": "enabled"},
  "reasoning_effort": "high"
}
```

`thinking.type` accepts `enabled` or `disabled`. DeepSeek also accepts
`thinking_mode` (`thinking`, `chat`, or `auto`) in `chat_template_kwargs`.
Conflicting controls return `invalid_reasoning`. In template kwargs,
`enable_thinking=false` suppresses the configured effort, matching Qwen's
Jinja; a non-off top-level `reasoning_effort` explicitly enables reasoning.
Generated reasoning is returned as `reasoning_content` in ordinary and
streaming Chat Completions responses. Per-model effort mappings and history
policies are documented in the model cards under `docs/models/`.

The server uses compiled model-specific formatters and validates recognized
artifact template hashes during model loading. It does not accept custom Jinja
or claim to enforce a reasoning-token budget.

Diagnostic telemetry is limited to status, token counts, timing, and
cancellation state. It must not contain prompt text, model paths, machine
identity, request IDs, or token IDs.

Pass the supported GGUF or safetensors directory through `--model`, with the
matching projector or speculative sidecar where needed. Loaders validate
tensor inventory, dimensions, quantization and tokenizer metadata. Model
artifacts supply weights and metadata; executable kernels and templates are
compiled into Gufo. See [model cards](../models/README.md) for concrete paths
and supported modes.

## Process and State Ownership

HTTP workers submit requests through `TextGenerationBackend`. The text
scheduler owns request state and serializes model execution. Model runners own
weights, tokenization, prefill/decode, speculative verification and complete
cache snapshots. HTTP handlers do not implement model kernels.

## Model router

`gufo router` exposes one OpenAI-compatible front door for several preset
models across the `serve` modalities. It spawns `gufo serve
<modality>` workers (or, for `[external/<id>]` sections, any other
program) on loopback on demand, reverse-proxies HTTP, SSE, WebSocket and
multipart traffic to them, and unloads workers that have been idle or are
displaced by `--models-max`.

The options as `gufo router --help` of 2.0.4 prints them:

```text
gufo router [OPTIONS]

Router:
  --models-preset <FILE>        Preset file listing the models to multiplex (required)
  --models-dir <DIR>            Base directory that resolves relative model paths
  --pages-dir <DIR>             Serve static pages: GET /<name>/ returns DIR/<name>/index.html;
                                GET / redirects to /start/ when DIR/start/index.html exists
  --comfy-dir <DIR>             Serve a ComfyUI-compatible API (/prompt, /history, /view,
                                /upload/image, /ws); DIR holds input/, output/, temp/ and history.json
  --comfy-ffmpeg <FILE>         ffmpeg for the ComfyUI API: FLAC audio, PNG frames from videos,
                                non-WAV voice references; also POST /v1/videos/concat
                                (ffprobe is expected next to it)
  --comfy-parallel <N>          ComfyUI prompts running at the same time (default: --jobs-parallel)
                                on this machine; a reachable pool partner adds its own free number
  --names-file <FILE>           Serve GET /v1/names and /v1/names/origins from FILE
                                (UTF-8 lines kind<TAB>name<TAB>origin<TAB>gender, kind nach|vor)
  --ccip-model-dir <DIR>        CCIP character fingerprints for POST /v1/figuren "verfahren": "ccip"
  --ccip-face-dir <DIR>         Anime face detector for "verfahren": "ccip"
  --ccip-threads <N>            CPU threads for "verfahren": "ccip" (default: 8)
  --vision-dir <DIR>            Models for POST /v1/vision/detect (tasks person, head, face, hand,
                                pose, pose_wholebody, ocr, wd14_tags: <model>.safetensors + .json, ocr also
                                ch_PP-OCRv4_rec.dict.txt, "rec": "latin_v5" the three
                                latin_PP-OCRv5_mobile_rec files; each loaded on first use)
  --vision-threads <N>          CPU threads for /v1/vision/detect (default: 8)
  --vision-queue <N>            Requests of the shared CPU queue (/v1/vision/detect, /v1/figuren
                                ccip) that may wait behind the running one before 503 busy (default: 4)
  --remote-allow <LIST>         Remote routers [remote/<id>] sections may name: IPv4 addresses or
                                a.b.c.d/n ranges, each with an optional :port. Default: none,
                                remote sections are refused
  --models-max <N>              Maximum concurrently loaded workers (default: 2; 0 = unlimited)
  --sleep-idle-seconds <SEC>    Unload a worker idle for this long (default: 900; 0 disables)
  --load-timeout-seconds <SEC>  Bound for one full cold load (default: 600; 0 = unlimited)
  --autoload                    Preload preset models in the background after startup, in
                                section order (with --memory-guard only the first one); a failed
                                load is listed as failed and retried
  --autoload-retry-seconds <LIST>  Waits before retrying a failed --autoload, comma separated;
                                the last one repeats (default: 30,60,120,300)

Jobs:
  --jobs-dir <DIR>              Serve the job API (/v1/jobs): wrapped image, video, audio and
                                chat requests run in the background; DIR holds jobs.json and
                                the results
  --jobs-parallel <N>           Jobs running at the same time (default: 1)
  --jobs-webhook-allow <LIST>   Webhook targets jobs may name (host names, IPv4 addresses or
                                a.b.c.d/n ranges, each with an optional :port, or *).
                                Default: none, webhooks off
  --jobs-webhook-secret <SECRET>  Sign webhooks like Standard Webhooks (HMAC-SHA256)
  --jobs-webhook-retry-seconds <LIST>  Waits before retrying a failed webhook (default: 5,30,120,600)
  --jobs-webhook-timeout-seconds <SEC>  Time one webhook attempt may take (default: 10)
  --jobs-expire-hours <N>       Delete the result media of a finished job N hours after it
                                finished unless it is kept (PATCH /v1/jobs/{id} {"keep": true});
                                the record, request.body and response.json stay. 0 = never
                                (default: 12)

Memory:
  --memory-guard                Admit cold loads by live free GPU/host memory: keep loaded
                                models beside a new one while it fits, evict idle ones least
                                recently used first, wait for busy ones, and stop a load when
                                memory runs critically low. Combine with --models-max 0. Preset
                                keys router-gpu-gb, router-host-gb, router-exclusive and
                                router-idle-seconds tune single models
  --memory-report               Print one memory probe sample as JSON and exit
  --memory-file <FILE>          Learned per-model memory peaks (JSON; default: the preset path
                                with .memory.json)
  --memory-factor <X>           Safety factor on estimates and learned peaks (default: 1.15)
  --memory-learned-factor <X>   Safety factor on measured (learned) peaks (default: 1.05)
  --memory-reserve-gpu-gb <GB>  GPU memory always kept free (default: 3)
  --memory-reserve-host-gb <GB>  Host RAM always kept free (default: 4)
  --memory-abort-host-gb <GB>   Watchdog: stop the newest load below this free host RAM (default: 1.5)
  --memory-abort-gpu-gb <GB>    Watchdog: stop the newest load below this free GPU memory
                                (dedicated + shared; default: 0.5)
  --memory-reserve-commit-gb <GB>  Windows commit (RAM + page file; GPU memory counts too)
                                always kept free below the commit limit (default: 3)
  --memory-abort-commit-gb <GB>  Watchdog: stop the newest load below this free commit
                                (Windows; default: 1)
  --memory-wait-seconds <SEC>   With --memory-guard: how long a cold load waits for another
                                model that is busy or loading and holds the memory, then
                                answers 503 memory_busy with Retry-After (default: 60; 0 = wait
                                until --load-timeout-seconds)

Server:
  -i, --host <IP>               Bind address
  -p, --port <N>                Port to listen on
  --max-connections <N>         Maximum simultaneous HTTP connections
  --max-request-bytes <N>       Maximum HTTP request body bytes

Logging:
  --log-level <LEVEL>           error, warn, info or debug (default: info)
  -v, --verbose                 Shorthand for --log-level=debug
```

Front server options use the same names and defaults as `serve`, including
the `HOST`, `PORT`, `GUFO_HOST` and `GUFO_PORT` environment fallbacks. The
router injects `GUFO_HOST=127.0.0.1` and a reserved loopback `GUFO_PORT`
into every child, so workers bind loopback and run keyless. The router has
no `--api-key`: access control is the preset's `[router]` section
([Users and access](#users-and-access)), which reads `Authorization:
Bearer gufo_...` as an API token; a client `Authorization` header is never
forwarded to a worker.
`gufo router --help` prints the preset grammar plus, per modality, the
accepted keys generated from the same option registrations that render
`gufo serve <modality> --help`.

### Preset file

Plain UTF-8 text. Full-line `#` comments and blank lines are ignored; a
value runs to the end of the line (no inline comments, no escapes).
Each model is one section:

```ini
# Full-line comments only (leading '#'). Blank lines ignored.

[llm/qwen3.8-27b]
model        = /models/llm/Qwen3.8-27B-UD-Q4_K_XL.gguf
speculative  = dflash2
dflash-model = /models/llm/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
sessions     = 2
cache-disk   = /var/cache/gufo/qwen27b

[asr/qwen3-asr]
model = /models/qwen3-asr
```

- The section header is `[<modality>/<model-id>]` with modality in
  `llm|image|video|tts|asr|embedding|omni|external|remote`
  (`src/cli/serve/router/preset.cpp`, `kModalities`); the keyless
  `[router]` section is the access-control block (see
  [Users and access](#users-and-access)). `llm|image|video|tts|asr|
  embedding|omni` start a `gufo serve <modality>` worker of this
  executable (`omni` only in a fork build with `gufo serve omni`; on the
  plain upstream base such a section is refused at startup).
  `external` starts another program (below), `remote` names a model
  of another router ([Remote models](#remote-models)). `model-id` is the
  routing key, must be unique across the file, and becomes the worker's
  `--served-model-name` default except for `video`, whose server has no
  such option, and for `external`.
- A body line `key = value` maps to worker argv `--key value` verbatim.
  Boolean flags use `key = true|false`: `true` passes the bare flag,
  `false` omits it. Keys are validated against that modality's registered
  long options only, so a new `gufo serve` option becomes available in the
  preset file without any router change.
- `host`, `port` and `api-key` are router-managed and rejected in
  sections (`IsReservedKey`).
- Keys starting with `router-` are not passed to the worker; they are
  residency hints for the router itself (below).
- Relative path values resolve against `--models-dir`, or against the
  router's working directory when it is unset. In a `<x>-model = NAME=DIR`
  value (`depth-model = large=...` of `gufo serve vision`) only `DIR` is a
  path; `NAME` is letters, digits, `.`, `_` and `-` (2.1.6).
- Startup validation feeds every section through the modality's real
  argument parser; unknown keys, bad values, empty bodies and duplicate
  ids abort with the same message `gufo serve <modality>` would print,
  prefixed with the section name. `--models-max` must be `0` or at least
  `1`; with `--autoload`, presets beyond the limit are not an error: the
  first `--models-max` sections preload in section order and the rest load
  on demand.

### External sections and router hints

`[external/<id>]` (gufo-studio-windows) runs any program as the worker of
a model id: another gufo build, a `gufo` of this build with a modality
this binary does not start itself, or a foreign server such as
`llama-server`. The production preset of the two Strix Halo machines
consists almost only of such sections. Rules from
`src/cli/serve/router/preset.cpp`:

```ini
[external/qwen3-tts]
command = gufo-data\app\gufo-2.0.4-2026-11-13\gufo.exe
args = serve tts
model = models\Qwen\Qwen3-TTS-12Hz-1.7B-CustomVoice
served-model-name = qwen3-tts
max-request-bytes = 67108864
router-gpu-gb = 1
router-host-gb = 1
```

- `command` (required) is the program; a relative value resolves against
  `--models-dir` like a `model` path, and the router refuses to start
  when the file does not exist (`command '...' not found`).
- `args` holds leading positional arguments, space separated, no
  quoting (`serve tts`, `serve llm`, `serve upscale --device gpu ...`).
  They go in front of the generated options.
- Every other `key = value` becomes `--key value` as in a normal
  section (`true` = bare flag, `false` = omitted; `host`, `port`,
  `api-key` rejected). The keys are **not** validated against a
  modality's option registry: the program's options are its own
  business. For the same reason the router does not add
  `--served-model-name <id>` on its own and does not turn
  `served-model-name` values into alias ids; put the id in the section
  explicitly, as above. The router still injects `GUFO_HOST`/`GUFO_PORT`
  for the worker's bind address.
- `GET /v1/models` reports such a model with the modality its leading
  `args = serve <modality>` names, `llm` for a `llama-server` command
  without such `args`, and `"external"` only when the command line does
  not say (the `modality` paragraph under the front's endpoints below).

**Worker environment (2.2.34).** Every worker inherits the router's
environment. Two keys change it for the worker of one section only (any
local section, `[external/<id>]` and the `gufo serve` ones; not
`[remote/<id>]`); the router's own environment and the other workers stay
as they are, and neither key reaches the worker's command line:

| Key | Value | Effect |
| --- | --- | --- |
| `env` | `NAME=value` | Sets `NAME` for this worker (an inherited variable of that name is replaced). One line per variable, as many lines as needed. The value is everything after the first `=`, as written: spaces, `;`, `=` and backslashes stay, only the spaces around it are dropped, there is no quoting and a relative path is not resolved. `{exe-dir}` in the value becomes the folder of the worker's program (the section's `command`, or this router's executable for a `gufo serve` section), without a trailing separator. An empty value sets an empty variable (on Windows that is the same as removing it). |
| `env-unset` | `NAME[,NAME...]` | Removes inherited variables for this worker. |

```ini
[external/muse-glimmer-1.5]
command = M:\gufo-muse\gufo.exe
args = serve llm
env = HIP_DEVICE_LIB_PATH={exe-dir}\lib\llvm\amdgcn\bitcode
env-unset = HIP_PATH,ROCM_PATH
```

Rules, each a preset error that stops the start (`[external/x] env:
...`): a name is letters, digits, `_`, `.`, `-`, `(`, `)` and does not
start with a digit; the same name twice in one section (compared without
case), or in both `env` and `env-unset`, is refused; so are the names the
router sets itself for every worker or reads as its own (`HOST`, `PORT`,
`GUFO_HOST`, `GUFO_PORT`, `GUFO_ROUTER_WORKER_EXE`). An existing preset
that used `env` or `env-unset` as an option of an external program (it
became `--env value`) must pass that option another way.

The start of such a worker logs `event=spawn_env model=<id> set="A=1;
B=<hidden>" unset="X,Y"` (values after `{exe-dir}`), and `GET /v1/models`
shows `status.env` (as written in the preset) and `status.env_unset`
beside `status.args`, for the same readers (users and service accounts
get neither). The value of a variable whose name contains `KEY`,
`SECRET`, `TOKEN`, `PASSWORD`, `PASSWD` or `CREDENTIAL` (any case) is
never printed: log and status say `NAME=<hidden>`. The preset file itself
holds the value in clear text; a real secret is better left in the
router's environment, which the worker inherits. On Windows names are
compared without case when a variable is replaced or removed; elsewhere
the case counts.

**Experiment, not a default: `GPU_RESOURCE_CACHE_SIZE=0` (Windows).** The
HIP runtime keeps freed device blocks in a per-process resource cache.
Upstream measured on Windows (gufo-org/gufo#2271, TheRock 10.1.0, gfx1151)
that after `hipFree` a block of up to 12 GiB stays charged to the process
("GPU Process Memory"), whichever allocation call made it; only blocks of
14 GiB or more, or a process started with `GPU_RESOURCE_CACHE_SIZE=0`, give
the memory back to the system. The same report notes that `hipMemGetInfo`
on Windows leaves out other processes' memory, so a worker can count memory
as free that another worker holds. With several workers on one device this
can explain commit pressure that the workers' own numbers do not show.
Nothing in this fork sets the variable, and its effect here (memory
returned, allocation time, speed) is not measured. To try it for one
worker only:

```ini
[llm/<model-id>]
env = GPU_RESOURCE_CACHE_SIZE=0
```

Compare, for the same requests with and without the line: the worker's
"GPU Process Memory" and system commit after a model or a large scratch
block was freed (idle unload of a second worker is the clearest case), load
time, first-request time and tok/s. Run it with the commit watchdog, on one
section at a time, and remove the line afterwards; `event=spawn_env` in the
router log confirms the worker got it.

Router hints `router-*` are read by the router itself in every local
section (`ParseHint`) and never reach the worker. They tune
`--memory-guard` and the idle unload per model:

| Key | Value | Effect |
| --- | --- | --- |
| `router-gpu-gb` | number >= 0 | Expected GPU memory of the loaded worker in GB; replaces the memory guard's estimate for this id (it wins over the `estimate_*` values of `.memory.json`, not over the learned ones, see below). |
| `router-host-gb` | number >= 0 | Expected host RAM in GB; used together with `router-gpu-gb` (without it the value is not applied). |
| `router-exclusive` | `true` or `false` | `true`: nothing else may stay loaded beside this model; the guard evicts the others first. |
| `router-idle-seconds` | number >= 0 | Idle unload for this model instead of `--sleep-idle-seconds`. |
| `router-load-fair-seconds` | number >= 0 | Load fairness (2.2.9, `0` or unset = off): while a cold load waits for this busy model, its new pool requests are held, in phases of this many seconds (held, free, held, ...). See [Load fairness](#load-fairness-229). A router older than 2.2.9 refuses the key at start. |

Any other `router-*` key is `unknown router key` and stops the start.
In `[remote/<id>]` sections router hints are rejected.

`router-gpu-gb` / `router-host-gb` only set the estimate. What the memory
guard reserves for an id comes from the memory file (`--memory-file`,
`MemoryBook::Need`), per GPU layout (dedicated GPU memory):

- a complete learned peak for this layout (`learned_complete: true`):
  that peak times `--memory-learned-factor`; the estimate, and with it the
  preset value, is ignored;
- a learned peak that is not complete yet: the larger of estimate times
  `--memory-factor` and peak times `--memory-learned-factor` (a learned
  peak only raises the reservation);
- no peak for this layout, but one in `learned_layouts` from another
  layout: that peak scaled to this layout, times `--memory-learned-factor`;
- nothing learned: estimate times `--memory-factor`.

So lowering `router-gpu-gb` does not lower the reservation of a model that
already has a learned peak. To drop a stale peak (after a fix that made the
worker smaller, or one measured in a different setup), stop the router (it
keeps the book in memory and writes it back), remove `learned_gpu_gb`,
`learned_host_gb`, `learned_shared_gb`, `learned_commit_gb` (2.2.29),
`learned_at`, `learned_complete`,
`learned_layout_gb` and, if present, `learned_layouts` from that id's entry
under `models` (or delete the whole entry), and start the router again.
The preset values then apply until the next load measures a new peak.

### Model path check (2.2.28)

Right after the front listens, the router looks up once (one `stat` each,
no hashing, in a background thread) every local file or folder the preset
names, so a moved model folder shows up at the start and not only when a
job fails with `cannot stat ...` (6 Dec: Wan2.2-TI2V-5B moved on one
machine, six bundle files still pointed at the old place for six days).
`src/cli/serve/router/model_paths.cpp`:

- Checked: every local section, and the local section of a switchable
  model; a `[remote/<id>]` section alone is skipped. The router has no
  preset reload, so the check runs once per start.
- Preset values: every `--key value` of the section's worker argv,
  including the options inside `args` (`serve upscale --model X`). `a;b`
  lists, `NAME=PATH` entries (`lora = turbo=...;pi4=...`, `voice =
  erzaehler=...`, `--depth-model large=...`) and a `,steps=8` suffix are
  split off. A value counts as a path when it is absolute or contains `/`
  or `\` or ends in a model extension (`.gguf`, `.safetensors`, `.bin`,
  `.pt`, `.pth`, `.onnx`, `.ckpt`, `.json`, `.wav`, ...); numbers, words
  (`sft`, `1.7b`, `medium`, `german`) and URLs are not. Relative values are
  taken as the worker gets them (`--models-dir` is already joined for the
  path keys) and resolve against the router's working directory, which the
  worker inherits. Not checked: `root`, `cache-disk` and `expert-profile`
  (the worker creates them) and `command` (the start already refuses a
  missing one). A relative `Org/Name` without an extension that does not
  exist is taken for a Hugging Face repo id, not a missing path.
- Bundle files: in every folder among those values, only the bundle files
  a Wan worker loads, by their fixed names directly inside the folder
  (`gufo-camera.json`, `gufo-talk.json`, `gufo-vace.json`,
  `gufo-vace22.json`, `gufo-i2v22.json`, `gufo-animate.json`,
  `gufo-funcam.json`: `models/wan22/request.cpp` `Is*Directory`,
  `runners.cpp` `ReadManifest`). Copies beside them
  (`gufo-i2v22.vom_198.json`, `gufo-talk.bak-1.json`,
  `gufo-talk.json.bak-...`, `gufo-vace22.alt.json`), other `gufo-*.json`
  names and files in subfolders are not read: no worker loads them (2.2.29;
  before, every `gufo-*.json` was read and the .56 reported 8 false alarms
  from unused `*.vom_198.json` copies). Each top-level string value is
  checked when its key is one the Wan workers resolve as a path (`base`,
  `wan21`, `t5`, `vae`, `clip`, `dit*`, `lora*`, `vace*`, `talk*`, `uni3c`,
  `moge`, `wav2vec2`, `relight_lora`) or when it looks like a path as
  above; keys starting with `_`, URLs and texts with spaces that are not
  absolute paths (`"source"`) are skipped. A relative value resolves
  against the bundle's folder, as `runners.cpp` `Part` does
  (`model_root / value`, so `C:\m\wan21-talk\../Wan-AI/...`); the path is
  reported lexically normalised (`C:\m\Wan-AI\...`). Of a folder only
  its existence is looked up, except for a `t5` or `base` folder: there
  `tokenizer/tokenizer.json` is looked up too, the file the Wan pipelines
  open (`pipeline21.cpp`, `talk21.cpp`, ...; the 6 Dec failure was
  `cannot stat <t5>\tokenizer\tokenizer.json`). A bundle that does not
  parse is reported as `invalid_json`.
- Report only: a model with a missing path is still offered, listed and
  loaded as before (and fails at its load or job as before).
- Log: one line per problem, `event=model_path_missing model=<id>
  source="<--key | gufo-talk.json t5>" path="<path>"` (`model_path_unreadable`
  when the stat fails otherwise, `model_path_invalid_json` for a broken
  bundle), at warn level, then `event=model_paths_checked models=<n>
  paths=<m> problems=<k> ms=<t>` at info level.
- `GET /router/status`: `"path_check": {"done", "models_checked",
  "paths_checked", "problems", "ms"}` (`done` is false while the check
  still runs) and `"path_problems": {"<id>": [{"source", "path",
  "reason"}, ...]}` with only the models that have problems.
- `GET /router/placement`: a switchable model with problems gets the same
  list as `"path_problems"` in its entry.

### A client that leaves (2.2.28)

The front sees a client that closed its connection through
`req.is_cancelled` (a zero-byte peek on the client socket). Then:

- While the worker has not answered: the relay ends with `502
  client_disconnected` ("client disconnected while waiting for the
  worker"), closes its worker connection (the worker's own `is_cancelled`
  sees that; `gufo serve image` hands it to the generation) and the
  model's busy count ends at once. The worker is not restarted for it.
- During a cold load or a memory wait: the load goes on (other requests
  may wait for it), but once it is done the request is **not** handed to
  the worker any more (`event=client_left_before_relay`, `502
  client_disconnected`). Before 2.2.28 it was, and the worker generated an
  image nobody read, so the GPU stayed taken for the whole generation.
- `placement = pool`, sent to the partner: a 502 of the relay because the
  client left is no partner failure any more. The request is not started
  on this machine again (`event=pool_client_left`). Before 2.2.28 it was
  (with a cold load if needed), without a client.

Report .56, 14.12. (2.2.27): curl gave up on `POST /v1/images/generations`
after 30-90 s, the router logged the 502, and qwen-image-2.1 stayed busy
for about 10 minutes; `POST /models/unload` answered 409 `model is busy`.
`/models/unload` has no `force` option: the router ignores the field, and
its 400 `model is not running` only says that no worker of the model ran at
that moment. A model that is busy cannot be unloaded through the API; it
unloads after its work (idle unload, memory guard). Regression test:
`tests/cli/router_client_abort_test.cpp`.

### The image worker after a cancelled request (2.2.28)

`gufo serve image` runs one generation at a time. A request that finds
another one running logs `event=queued reason=another_generation_running`
and, when it starts, `event=dequeued waited_ms=N`; while it waits it ends
as soon as its client leaves. A generation stopped because its client left
(the `is_cancelled` check between layers and steps) answers `499` with
error code `cancelled` (before 2.2.28: `500 image_generation_failed`, as if
the model were broken). Every error answer of the image API puts its reason
into the request line: `event=completed ... status=499 ... detail=image
request cancelled error_code=cancelled`; a real failure stays `500
image_generation_failed` with its `detail=`.

The hang reported on 14.12. (2.2.27, .56 and .198): after a cancelled
Qwen-Image-2.1 request every later request of the same worker waited
forever (`event=received`, then nothing; GPU idle; router `busy` until the
worker was killed). Cause: on Windows the HIP sources (`*.hip`, the
`hip/` sources of the models) are compiled by clang-cl, and CMake adds
`/EHsc` for C++ but not for HIP. Without it a `throw` still leaves a HIP
source and is caught in host code, but the frames in between run neither
destructors nor `catch` blocks. `qwen_image_21::Model::Generate` held its
model mutex in a `std::unique_lock`, so the cancelled request left it
locked (and skipped its stream synchronize and pool trim). Reproduced on
the .198 with the 2.2.27 exe: request A cancelled after 6 s, request B 15 s
later and a request sent while A ran both hung for 180 s. Since 2.2.28
`CMAKE_HIP_FLAGS` carries `/EHsc` on Windows (root and SDK
`CMakeLists.txt`), as clang++ on Linux does by default; this applies to
every HIP source, not only Qwen-Image. Tests: `hip_exception_unwind_test`
(HIP builds: a throw through a HIP source unlocks its mutex and runs its
cleanup) and `image_api_test` (a request queued behind a cancelled one
completes; 499 and `detail=`).

### Routing and proxying

| Endpoint | Model source |
| --- | --- |
| `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/images/*`, `/v1/audio/speech`, `/v1/audio/music`, `/v1/videos`, `/v1/embeddings` (also `/embeddings`, `/embedding`), `/completion`, `/apply-template`, `/v1/systemone` | JSON `model` field |
| `/v1/audio/transcriptions` (multipart) | `model` form field |
| `/v1/realtime`, `/v1/audio/speech/stream` (WebSocket) | `model` query parameter; the router opens the worker WebSocket on the same path and query and forwards `Sec-WebSocket-Protocol` (realtime sessions of `gufo serve asr` require `realtime`) |
| `GET /v1/audio/voices`, `GET /props`, `GET /sdapi/v1/loras` | `model` query parameter (loads the model) |
| `/v1/videos/<id>` status/content | router job table |
| `GET /v1/audio/music/<id>` status/content (`"async": true`) | `model` query parameter, else router job table |

A missing model field or query parameter returns 400
`invalid_request_error` naming the missing field; an unknown model id
returns 404 `model_not_found` listing the preset ids. The front answers
`GET /health` and `GET /ready` (with the `/healthz`, `/readyz` and
`/v1/...` aliases) once preset validation passed and the listener is up,
independent of workers. `GET /v1/models` lists every preset model in
OpenAI list shape with the extension field `"loaded": true|false`. Its
`"modality"` (also in `/router/capabilities`) is the section's; an
`[external/<id>]` section reports the modality its leading `args = serve
<modality>` names (`llm`, `image`, `tts`, ...), `llm` for a section
whose `command` is a llama.cpp `llama-server` without such `args` (2.1:
the production preset's GGUF chat models), and `external` only when the
command line does not say (2.0.5).
`GET /v1/slots` and `GET /v1/metrics` require `?model=<id>`: they proxy to
that worker when loaded and return 409 `model_not_loaded` otherwise.
Unknown paths return 404 `not_found`, and video routes keep `serve`'s verb
and job-id precedence (405 `method_not_allowed`, 404 `video_not_found`).

Response bodies relay without re-serialization: SSE bytes pass through
verbatim, WebSocket upgrades complete against the worker and frames relay
in both directions until either side closes, and multipart bodies stream
to the worker under the front's `--max-request-bytes` bound. Closing the
front connection closes the worker connection, propagating cancellation.
A worker body that stops before its end of message (connection closed or
receive error mid-body, chunk framing that does not line up) is never
relayed as a clean end (after 2.1.6): the router logs `[router] event=relay_end
reason=upstream_closed|upstream_receive_failed|upstream_bad_framing` with
the socket error, the upstream bytes and the time since the last byte,
the request ends with `outcome=stream_error error_code=<reason>`, text
routes (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/v1/messages`, `/completion`) with an SSE body get a `data:
{"error":{...,"code":"<reason>"}}` event (`event: error` first for
messages and responses), and the chunked response closes without its
final `0` chunk, so plain HTTP clients see a truncated body. A client that
left logs `reason=client_disconnected` at INFO and `outcome=disconnected`.
Up to 2.1.6 all of these ended with `0\r\n\r\n` and `outcome=completed`
(15.11.: two qwen streams on the .56 stopped mid-answer that way). The
relay waits for upstream bytes with poll(), not with SO_RCVTIMEO, which
Winsock leaves "in an indeterminate state" after a timeout.
Video job ids returned by `POST /v1/videos` are recorded with their
model: while a tracked job is non-terminal its worker is exempt from
eviction and idle unload. Since 2.2.12 a status or content read of a
recorded local job that is finished on disk (`<root>/<id>/job.json`
`completed`, `failed` or `cancelled`) is answered by the router from that
folder without loading the worker (see "Finished jobs are read from the
job folder"); a read of a job that is not finished on disk still goes to
the worker, which answers from its persisted `--root` state.
Async music job ids (`POST /v1/audio/music` with `"async": true`) are
recorded the same way and keep their worker busy until a status read
reports `completed` or `failed` or the audio is downloaded. Music jobs live
only in the worker's memory, so a read for a job whose worker is no longer
loaded returns 404 `not_found` instead of starting the model. With
`--comfy-dir`, ComfyUI's `GET /embeddings` answers `[]`; a `POST
/embeddings` goes to the embedding model named in its body.
ComfyUI Qwen-Image graphs (2.2.8): a `KSampler` / `KSamplerAdvanced` may
carry gufo's own optional input `guidance_steps` (whole number 0..100, a
value or a Primitive), sent as `gufo.guidance_steps` (CFG on the first N
steps only, see [Qwen-Image-2.1](../models/qwen-image-2.1.md)); other
values fail validation at the sampler, and on video or music samplers the
input is ignored with a `gufo_warning`. A worker that does not know the
field fails the task with its message (no fallback to full CFG). The
`UNETLoader` `unet_name` / `CheckpointLoaderSimple` `ckpt_name` of an image
graph picks the gufo image model (one table in
`src/cli/serve/router/comfy_image_models.cpp`; a new model is one more row):

| Name contains (folders, extension, case and `_` `-` `.` ignored) | Model | Runs |
| --- | --- | --- |
| `qwen image` | `qwen-image-2.1` | everything below |
| `qwen image` + `turbo` / `lightning` / `distill` | `qwen-image-2.1-turbo` | exactly 8 steps, no denoise < 1 |
| `moss image` | `moss-image` | text to image only, sides 256..2048 |

The router id itself (`qwen-image-2.1-turbo`) selects its row too, and
`/object_info` offers the served ids as the `unet_name` / `ckpt_name`
combo. A name of no row, or of a model the preset lacks, fails validation at
the loader like ComfyUI: `value_not_in_list` with "Value not in list:
unet_name: 'flux1-dev.safetensors' not in ['qwen-image-2.1',
'qwen-image-2.1-turbo', 'moss-image'] (...)". A graph the model cannot run
fails at the sampler with the reason (MOSS-Image: reference images,
denoise < 1, masks, ControlNet, regions, LoRAs, `guidance_steps`), never on
another model; MOSS-Image ignores a negative prompt and a cfg other than its
own 3.0 with a `gufo_warning`. gufo always runs its registered weights: a
Qwen-Image name without 2.1 warns, and a precision tag (`int8`, `fp8`,
`gguf`, `Q4_K_M`, `convrot`, `fp16`, ...) runs with a `gufo_warning` that the
file's weights are not loaded, so `qwen_image_2.1_bf16.safetensors` and
`..._int8_convrot.safetensors` give the same image. Video and music graphs
do not read this table.
ComfyUI Wan 2.2 Animate chains (2.2.9): `WanAnimateToVideo` chunks
chained the ComfyUI way (Regie 19.11., `pipeline/mehrsprecher.py`: each next
node takes the previous chunk's decoded frames as `continue_motion` and its
output 5 as `video_frame_offset`, `TrimVideoLatent` / `ImageFromBatch` on
`trim_image` / `ImageBatch` join the parts, `ImageFromBatch(0, n)` before
`SaveImage`) run as one `wan2.2-animate-14b` job: gufo chains the chunks
itself (`gufo.animate.length` = the chunk length, `continue_frames` = the
later chunks' `continue_motion_max_frames`). Frames = length + (chunks - 1)
x (length - continue_frames), cut to the output's n (rendered as the next
4k+1, a `SaveImage` keeps exactly n), at most 481 (30 s at 16 fps). The
chunks must agree in every other input (prompts, size, length, sampler,
pose / face / background / mask / reference); another seed is a
`gufo_warning` (the first chunk's seed is used). An output of one chunk
alone fails validation. Without `wan2.2-animate-14b` in the preset the
chain still fails (no VACE fallback). `comfy_graph.cpp` `AnimateChain`,
`ApplyAnimateChain`, `ChainOutputCut`.
Wan 2.2 Animate relight LoRA (2.2.12): `gufo.animate.relight_lora` (`true`
= the bundle's `relight_lora_strength`, or a strength -10..10; default
none) adds Kijai's `WanAnimate_relight_lora` (path `relight_lora` in
`gufo-animate.json`) on top of the lightx2v LoRA; where both touch a matrix
their low-rank factors are concatenated (`Transformer21::Load` with several
`Transformer21Lora`). A `LoraLoaderModelOnly` whose name contains `relight`
on the Animate model path sends its `strength_model` as `relight_lora`
(before 2.2.12: ignored with a `gufo_warning`). A request for it on a bundle
without `relight_lora` fails the job.
Wan 2.2 Animate input frame rates (2.2.12): the pose, face, background,
mask and continue_motion videos are resampled by time to
`gufo.animate.fps` (default 16 = the model's rate; 0 = every frame as it
is, the behaviour before 2.2.12) the way VHS_LoadVideo's `force_rate` does
it (cv_frame_generator: frames dropped or repeated, then
`skip_first_frames`, `select_every_nth`, `frame_load_cap`; frame times
summed as doubles in VHS's order; `AnimateFrameIndices`). Per input
`gufo.animate.video_load` = {"pose_video": {"fps", "skip_first_frames",
"select_every_nth", "frame_load_cap"}, ...} overrides it. The Comfy adapter
sends `fps` 0 (ComfyUI takes LoadVideo frames and frames built in the graph
as they are) and a VHS_LoadVideo's options as `video_load` (before 2.2.12
they were ignored with a `gufo_warning`). The result stays 16 fps.
An `ImageFromBatch` between such a VHS_LoadVideo and the Animate input
cuts the resampled frames as in ComfyUI: gufo folds the cut into
`video_load` (skip + batch_index x select_every_nth, cap = length) instead
of cutting the file; a batch_index behind `frame_load_cap` is refused.
With default VHS options the cut stays a file cut (`FileRef::cuts`).
ComfyUI Wan I2V chains (after 2.2.9): `WanImageToVideo` chunks chained the
ComfyUI way (Regie 19.11., FilmStudio `mehrsprecher.py` bewegung_wf: Wan
2.1 I2V 480p + lightx2v, e.g. 81 + 81 + 25 frames; each next
`WanImageToVideo` takes `start_image` from `ImageFromBatch` over the
previous chunk's `VAEDecode`, `ImageBatch` joins the decodes, one
`SaveImage`) run as one task of separate jobs: the adapter renders chunk 1,
takes the chosen frame of its video (ffmpeg) as `first_frame` of chunk 2,
and so on. Each chunk keeps its own prompt, negative prompt, seed, length,
steps, LoRA check and camera (routed as a lone `WanImageToVideo`:
`wan2.1-uni3c`, or `wan2.2-i2v-a14b` for KSamplerAdvanced stages / a Wan
2.2 checkpoint); the chunks must share the model and size. The outputs
receive exactly the frames ComfyUI's `ImageBatch` (image1 + image2 + ...)
and `ImageFromBatch` (`[min(n-1, batch_index), +min(n-index, length))`)
give, so `ImageFromBatch(batch_index 1)` that drops a repeated start frame
drops it here too; image outputs are joined losslessly, video outputs as
H.264 (crf 18). A `start_image` must be exactly one frame; at most 16
chunks and 4096 frames; outputs of the first chunks alone share the task.
Every chunk is requested with `gufo.lossless: true` (Wan 2.1 Uni3C and Wan
2.2 I2V A14B: the worker writes libx264rgb `-qp 0` rgb24 instead of crf 18
yuv420p), so the next start frame and the joined frames are the decoded
pixels; crf 18 start frames had shifted colour and sharpness at every seam
(Regie 19.11.). A worker without the option refuses it with HTTP 400; the
adapter then logs `event=i2v_chunk_lossy` and renders the rest of the chain
at crf 18 as before. A single video request is unchanged.
Branches (two chunks continuing one) and independent videos joined in one
output fail validation, as do RIFE / upscale nodes behind a chain and sound
outputs. Needs `--comfy-ffmpeg`. `comfy_graph.cpp` `I2VChain`,
`ApplyI2VChain`, `ChainFramesOf`; `comfy_adapter.cpp` `RunI2VChain`.
Every ffmpeg run of the adapter (joins, cuts, scaling, start frames;
2.2.18 `RunFfmpegTool`) writes ffmpeg's stdout/stderr (`-loglevel
error`) to a work file (`temp/.gufo-work/work-N-*.ffmpeg.log`, removed
right after); a failure ends in "ffmpeg exited with N: <last 2 KB of that
output, lines joined with ` | `>" in the task's error (the prompt's
`execution_error` `exception_message`) and in the log line
`event=ffmpeg_failed error="..." args="..."` (arguments cut at 1500
bytes). Before, a join that failed under parallel load said only the exit
code (21.11.: `-542398533` = `AVERROR_EXTERNAL`).
Seam smoothing (2.2.16, off by default = ComfyUI's plain `ImageBatch`):
`extra_data.gufo_seam` on `/prompt` = `true` (both tools, 8 blend frames)
or `{"color_match": bool, "blend_frames": 0..32}` (400 `invalid_prompt`
otherwise). Each chunk after the first is decoded to RGB right after it is
rendered and corrected towards the start frame it was given, then stored
again losslessly (libx264rgb `-qp 0`), so the next start frame and every
output see the corrected pixels. `color_match`: one per-channel gain /
offset for the whole chunk that gives its frame 0 the mean and standard
deviation of the start frame (gain 0.75..1.333). `blend_frames` N: the
per-pixel rest `start - frame 0` (after the colour match) is added with
weight (N-k)/N to frame k < N, so frame 0 equals the start frame and the
difference fades out over N frames instead of jumping. The frame count is
unchanged. Each chunk logs `event=i2v_seam ... drift=A->B seam1=C->D
typical=E gain=.. offset=..` (`video_seam.hpp`: D(a,b) = mean |a-b| over
all pixels and channels, 0..255; drift = D(start, frame 0), seam1 =
D(start, frame 1), the visible seam when `ImageFromBatch(batch_index 1)`
drops the repeated start frame; typical = median D of neighbour frames 1..17
of the uncorrected chunk). A chunk that cannot be corrected (other size,
ffmpeg error) stays as rendered with a `gufo_warning`
(`event=i2v_seam_skipped`). `comfy_adapter.cpp` `SmoothSeam`,
`video_seam.cpp`; tests `router_video_seam_test`.
ComfyUI Wan 2.2 I2V A14B and Fun VACE A14B LoRA per expert (2.2.9): the
step-distill LoRA (lightx2v / Lightning) is taken per expert from the
`KSamplerAdvanced` stages: the high-noise expert has it when a stage
before the switch has a LoRA, the low-noise one when a stage from the
switch on has one. The Regie's "anti_talk" graph (19.11.: lightx2v on the
high-noise stage at cfg 1, steps 0..3 of 6; the low-noise stage without
LoRA at cfg 3.5 with the anti-talk negative prompt) runs with the LoRA on
the high-noise expert only; before, gufo applied it to both. Equal
experts are sent as `gufo.i2v.lora` / `gufo.vace.lora` (false when
neither has one), different ones as `lora_high` / `lora_low` (booleans;
each defaults to `lora`, a worker before 2.2.9 rejects them with
`invalid_i2v` / `invalid_vace`). A high-noise LoRA file on a low-noise
stage (or the reverse) runs as gufo's LoRA of that stage's expert, with a
`gufo_warning`; stages of one expert that differ warn and get the LoRA.
With `experts_resident` (I2V) another LoRA choice reloads only the expert
that changed; the room check counts each expert's LoRA file (its factors
stay on the device), so an expert without LoRA needs a little less.
ComfyUI frame cuts on loaded videos (after 2.2.11): wherever the adapter
reads a loaded video (`GetVideoComponents` <- `LoadVideo`, or
`VHS_LoadVideo`), a chain of `ImageFromBatch` nodes may sit in between:
the InfiniteTalk video-to-video `VAEEncode` pixels (Regie 19.11., Weg 2:
`ImageFromBatch(0, 285)` -> `VAEEncode` -> `SamplerCustomAdvanced` from
`SplitSigmas`), its `start_image` (`ImageFromBatch(i, 1)` straight on the
video or on that cut), VACE control video / mask, Animate pose / face /
background / continue_motion (also with `ImageScale` before or after the
cut), the Uni3C `render_video`, an H3 guide clip and the MMAudio `images`.
The graph keeps the cut chain on the file (`FileRef::cuts`, nearest the
video first); `comfy_graph.cpp` `VideoFile` / `SkipFrameCuts` is the one
check for all of them. Before a task runs, the adapter counts the file's
decoded frames (`ffprobe -count_frames`), resolves the chain exactly as
ComfyUI's `ImageFromBatch` does (`ResolveFrameCuts`: index =
min(n-1, batch_index), length = min(n-index, length), so an index past the
end keeps the last frame), and: a cut that keeps every frame (e.g. 285 of
a 285-frame video) sends the file unchanged; any other cut becomes a work
file in `temp/.gufo-work` (ffmpeg `trim=start_frame:end_frame`, libx264rgb
`-qp 0` rgb24, the file's own frame rate, the sound trimmed to the same
time as AAC), removed when the task ends (`comfy_adapter.cpp` `CutVideo`,
log `event=video_cut`). Frame numbers are the file's own frames in decode
order (ComfyUI does not resample either); a video with a variable frame
rate cuts its sound at frame / r_frame_rate. Needs `--comfy-ffmpeg`
(ffprobe and ffmpeg), also for a whole-video cut. MMAudio refuses a cut
behind `VHS_LoadVideo` frame options (`force_rate`, `skip_first_frames`,
`select_every_nth`, `frame_load_cap`). An I2V start frame cut from a
loaded video and the RIFE / upscale delivery of a `LoadVideo` are not
covered.
ComfyUI live previews (2.1): each image or video task of a `POST /prompt`
previews under an id known from the answer on: `extra_data.gufo_preview_id`
(1..128 characters `[A-Za-z0-9._-]`, else 400) or the prompt id, with
`_<node id>` appended when the prompt has more than one image or video
task. `GET /v1/previews/<id>/events` (SSE: `event: preview` with `mime`,
`data`, `step`, `steps`, `seq`; `event: done` at the end) may be opened
right after `/prompt`; `?model=` is not needed. While the prompt waits
in the queue (or the pool has not placed the request, or the worker
loads) the router keeps the stream open with `: waiting` comments and
then relays the worker's stream; a prompt that ends without the task
(deleted from the queue, failed earlier) ends it with `event: done` and
`"state": "failed"`; after 30 min of waiting it ends the same way. Only
an id this router knows waits (a ComfyUI prompt's, a pool request's, an
open job's); any other id is `404` at once even with `?model=` of a model
that is not loaded (a page connects again), and at most 4 such streams
wait at the same time (`kMaxWaitingPreviews`; the next one: `503 busy`).
With users, a preview id belongs to the user whose prompt (or pool image
request) registered it: another signed-in user who is no admin can neither
take it while that prompt lives (`/prompt` answers `400`, a pool request's
side is not overwritten) nor reach that preview through the id (`404`);
the router's own and loopback's prompts stay readable for everyone. A
worker's preview read directly with `?model=` has no owner check (as
before 2.1). A
plain read answers `pending` (204, or JSON for `format=json|frame-json`)
meanwhile. For a video task the id leads to the video job's preview
(H3: a WebP loop with a JPEG middle frame for `format=frame`). The worker
renders previews only while someone watches (an open stream, a read in
the last 10 s, or the adapter's relay for a `/ws` client), so an idle
graph costs nothing.
A ComfyUI graph that loads a video (`LoadVideo` -> `RIFE VFI`) takes
the RIFE rate from the file's probed frame rate (ffprobe next to
`--comfy-ffmpeg`; 24 fps assumed when it is missing): x5 of a 12 fps shot
is 60 fps, so a `CreateVideo` at 60 fps and a `SaveImage` of the same
graph name one output. Outputs of one video job must share the RIFE
multiplier and the upscale; target frame rates only have to agree with
each other within 0.5 % (59.94 ~ 60), and the error names what differs.
ComfyUI `MMAudioSampler` with a video (after 2.2.9, Regie 19.11.): from
`LoadVideo` -> `GetVideoComponents` and from a `VHS_LoadVideo` without
frame options the worker gets `frame_mode` `resample` (frames by time at
the file's own rate), so `duration` holds up to the video's length; before,
every video went as `consecutive` (ComfyUI-MMAudio: the IMAGE batch taken
as 25 fps), which cut 81 frames at 16 fps to 3.25 s. A `VHS_LoadVideo` with
`force_rate`, `skip_first_frames`, `select_every_nth` or `frame_load_cap`
stays `consecutive` (only that mode applies those options; `force_rate` 25
is then exactly the video's timing, another rate is a `gufo_warning` that
the sound runs off the picture). A sound more than 0.1 s shorter than
`duration` is a `gufo_warning` in `/history` (`FoleyShortWarning`).

**Parallel prompts and the pool view (2.1).** The adapter runs up to
`--comfy-parallel` prompts at once (default: `--jobs-parallel`, at least
1; with 1 everything behaves as before), first in, first out: a prompt
starts as soon as a slot is free. Each running prompt has its own
cancel flag, live state and preview id; `/history`, the `/ws` events
(every event names its `prompt_id`) and the previews never mix two
prompts. `GET /queue` lists every running prompt in `queue_running`
(oldest start first) and `queue_remaining` counts running plus waiting.
`POST /interrupt` with `{"prompt_id": id}` stops only that prompt, an
empty body stops every running prompt (ComfyUI's global interrupt);
waiting prompts are removed with `POST /queue {"delete": [...]}` as
before. With users (`[router] auth`), a signed-in user who is no admin
stops, clears (`{"clear": true}`) and deletes only the own prompts (the
adapter keeps each prompt's `X-Gufo-User`); the admin, loopback and the
router itself act on all of them. `GET /filmstudio/progress` keeps its top-level fields for the
oldest running prompt (or the one `?prompt_id=` names) and adds
`"running"`: the same fields for each running prompt; `GET
/filmstudio/preview?prompt_id=` answers that prompt's newest preview
(204 while it has none).

**Parallel per machine (2.2.6).** `--comfy-parallel` counts per machine
(owner 18.11.: "wenn wir je Rechner parallel 2 haben, dann sollen 4
laufen"). The adapter runs up to *own + the partner's free share* prompts
at once (`comfy_parallel.hpp`, `ComfyParallelLimit`): the share is the
partner's `comfy_parallel` minus its `comfy_queue_remaining` (its own
prompts make it GPU-busy for the pool, so a slot it uses itself is none
of ours), 0 while it drains. Both numbers come from the partner's
`GET /router/capabilities` (new fields `comfy_parallel` and
`comfy_queue_remaining`, only with `--comfy-dir`), read through the
router's capabilities cache (30 s, 3 s limit); the adapter asks every 5 s
on its own thread. No partner, an unreachable one or an older one
without the field: own number only. When the limit grows the adapter
adds worker threads; when it sinks (partner gone) running prompts go on
and spare workers start nothing until the running count is below the
limit. Each change logs `event=comfy_parallel limit=<n> own=<a>
partner=<b> partner_parallel=<p> partner_queue=<q>`; `/router/status`
shows `"comfy_parallel": {"own", "partner", "limit", "waiting_in_pool"}`
(`waiting_in_pool`: adapter requests waiting in the pool for a machine now).
The prompts beyond the own number are not sent anywhere themselves: their
requests go through the pool like any other (`X-Gufo-Origin: comfy`), so
they compute wherever the pool decision puts them. The pool runs one
request per model per machine (`kPoolRemoteCapacity`) and keeps GPU work
off a machine that has other GPU work, so with four image/video prompts
of one model only two compute at once. Two rules keep the others from
failing:
- *Hold before start:* a prompt beyond the own number starts only when
  the router says its first task's model finds a machine
  (`AdapterOptions::model_free` -> `ComfyModelFree`: a pool model with no
  other request of it waiting and `PoolCanStartSoon`, i.e. the pool
  decision with the hysteresis wait passed would not say "both busy";
  local, remote or unknown models start at once). Until then it stays
  first in the adapter queue (checked every second, logged once as
  `event=comfy_parallel_hold`); first in, first out is kept.
- *No queue timeout for the adapter:* a request with `X-Gufo-Origin:
  comfy` (here or relayed to the partner) that still waits in the pool or
  for a remote GPU slot / busy check does not end after
  `queue-timeout-seconds` (pool.hpp `ComfyOriginWait`, `PoolQueueTimeout`;
  cap 30 days). Only the prompt's cancel flag (`/interrupt`, adapter
  stop), the router stopping or a client that left end the wait. Film
  clips of 7-27 min on both machines no longer end a waiting prompt with
  503 `pool_busy` / `remote_busy`.
- *Parked prompts and forwarded requests (2.2.13):* a running prompt whose
  current request waits in this router's pool, is relayed to the partner,
  sleeps in the adapter's memory wait (`memory_free_wait`,
  `video_poll_memory_wait`) or polls a video that runs on the partner is
  *parked*: it does not make this machine "GPU busy" for the pool
  (pool.hpp `ComfyQueueLoad` / `ComfyQueueGpuBusy`; counters
  `Adapter::RunningPrompts` / `ParkedRunning` and the router's
  `comfy_own_parked_`, all RAII). A waiting prompt counts only when a slot
  is free for it. The first time the rule ignores a non-empty queue it
  logs `event=comfy_queue_parked`. In addition a request the partner
  relayed here waits at most `kForwardedGpuBusyCap` (60 s) for this
  machine's GPU work, also with origin `comfy`; then it gets 503
  `pool_busy` (`event=pool_forwarded_gpu_busy`) and the partner decides
  again: a 503 `pool_busy` of the partner, like `memory_busy`, means
  nothing started there, so also a video/music/3D create runs on the
  partner's own machine or waits there. 20.11. 03:10-05:30: the .198
  adapter's H3 request waited on the .56 behind the .56's ComfyUI queue
  while the .56 adapter's MMAudio request waited on the .198 behind the
  .198's queue; each queue was held by the prompt whose request waited on
  the other machine, and both stood for over two hours.
- *A partner's "nothing started" never reaches the client (2.2.13, Regie
  #56-1277):* a 503 `memory_busy` or `pool_busy` of the partner (load
  yield "makes way for loading", forwarded GPU busy, no machine there) is
  read for every relayed request, also after an earlier partner failure
  and for requests that may retry anyway; the request decides again
  without the partner and may go there again `kPartnerBusyRetry` (30 s)
  later (`event=pool_partner_retry`). Before, the second such answer, or
  the first one for a request pinned to the partner, went to the client
  (a Wan 2.1 uni3c chain got "makes way for loading
  'wan2.2-fun-vace-a14b'"). The job store waits on a repeated
  `pool_busy` like on `memory_busy` (after its one immediate requeue),
  and the ComfyUI adapter's `MemoryWaitOf` counts `pool_busy` as a wait
  (Retry-After 30 s).
- *Large cut videos (2.2.13, Regie #56-1287):* a cut (ImageFromBatch) or
  scaled video input is first written lossless (libx264rgb); above
  `video_input_budget` (40 MiB) the adapter encodes it again visually
  lossless (libx264 yuv444p, crf 12, then 16/20/24 until it fits;
  `event=video_cut_reencode` with the sizes). The workers decode to rgb24
  with ffmpeg, any pixel format reads. The router's own calls
  (`X-Gufo-Internal` with this process's key) are held to 1 GiB
  (`kInternalBodyMax`, `HttpServerOptions::body_limit`) instead of the
  front's `--max-request-bytes`: a 285-frame cut went past 64 MiB as
  base64 and the front refused the adapter's own `/v1/videos`. A front
  or worker that refuses a body now reads it away (up to 1 GiB) and
  answers 413 `payload_too_large` "request body is too large (N bytes,
  limit M)"; before, it closed at once and the sender got "502 receive
  failed (socket error 10054)".
`/v1/jobs` needs no such change: with the shared queue (1.4.20) a free
runner of the partner pulls this router's queued and pool-waiting jobs,
so `--jobs-parallel 2` on both machines already runs up to four jobs.

The prompts' requests go through the router like any client (origin
`comfy`), so with placement = pool each request is placed on its own:
while the first prompt's image or video model works here (`gpu_busy`:
another GPU model of this machine is busy), the second prompt's request
of another pool model goes to a free partner, and two requests of the
same model take the warm machine first and spill to the partner after
`kPoolSpillAfter` (10 s), like any two pool requests. A model in use is
never evicted: when the partner is busy too, the request waits in the
pool (`choice=wait reason="both busy"`); a model that is not a pool
model loads here only when the memory guard finds room (evicting idle
models only) and otherwise waits for it within `--load-timeout-seconds`,
so two long prompts with different large local-only models can time out
the second one's load. The adapter's queue counts as GPU work for the
partner's view either way (`activity.gpu_busy`), so pool requests of
other clients avoid a machine with running ComfyUI prompts.

`GET /queue?pool=1` (also `?scope=pool`) adds the partner router's
ComfyUI queue (the pool partner as for `GET /v1/jobs?scope=pool`; its
`GET /queue`, 3 s to connect and answer): its items follow this router's
in `queue_running` and `queue_pending`, every item of the pool view
carries `extra_data.gufo_router` (`"local"` or the partner's
`http://host:port`), and `"partner"` says what was read: the partner's
address, `"unreachable"` (the local queue still comes; the partner is
not asked again for 10 s), `"no_comfy"` (its router answers 404, no
`--comfy-dir`) or `"none"` (no partner). `GET /prompt?pool=1` adds the
partner's running and waiting prompts to `exec_info.queue_remaining`
and names `"partner"` the same way. A request with `X-Gufo-Relay` or
`X-Gufo-Forwarded` is answered locally, so the two routers never ask
each other in a loop. A pipeline that waits until both machines are free
of ComfyUI work polls one router's `GET /queue?pool=1` until both lists
are empty and `"partner"` is not `"unreachable"`.

Every item of `GET /queue` (plain and pool view, 2.2.17) also carries
`extra_data.gufo_host`: the machine the prompt computes on, `"local"`
or the partner's `http://host:port` (`"remote"` on a router without a
partner name). A waiting prompt is `"local"` (it waits in this
machine's queue). A running prompt names the machine of its newest
started image or video task (where its live preview renders): a video
job created through the partner, or an image request the pool sent
there, is the partner; everything else, and a prompt whose current
request still waits in the pool or has no image/video task, is
`"local"`. In the pool view the partner's items are turned around
(its `"local"` becomes its address, its partner's address becomes
`"local"`); a partner older than 2.2.17 sends no `gufo_host`, then its
items say the partner. `gufo_router` still names the queue a prompt is
in; only fields were added.

`GET /history` (2.2.18) keeps the answer once a prompt ended: its entry's
`prompt[3]` (`extra_data`) carries `gufo_host`, the machine of its newest
started image or video task by the same rule (`"local"`, the partner's
`http://host:port`, `"remote"` without a partner name; `"local"` when no
image/video request went out), and `gufo_hosts`, `{node id: host}` for
every image or video task whose request went out. Both are written when
the prompt ends (success, error or interrupt), before its preview ids are
released, and stay in `history.json`; the client's own `extra_data`
fields are kept. A video counts as the partner's when it was created
through the partner (`Registry::JobRemote`, kept for the last 1024
finished jobs), an image when the pool sent its request there
(`preview_sides_`, kept an hour). `comfy_adapter.cpp` `TaskHosts`.

### Translation layer (`gufo.translate_*`, `POST /v1/translate`, 2.2.30)

Agent harnesses talk to a model in English while the person writes German
(often without punctuation). The front translates on request
(`src/cli/serve/router/translate.hpp`). A request to `/v1/chat/completions`,
`/v1/responses` or `/v1/messages` may carry

```json
"gufo": {"translate_user": "de->en", "translate_answer": "en->de",
         "translate_model": "qwen3.8-27b"}
```

- `translate_user`: the text parts of `role: user` messages are translated
  before the request goes on. System, developer, assistant and tool
  messages, tool results (`tool_result` blocks, `function_call_output`),
  images and audio stay as they are. Only the **last** user message with
  text is sent to the translation model; earlier user messages are
  replaced from a cache (model, direction and text; 512 entries, in memory)
  when they were translated before, and otherwise stay as written (after a
  router restart older turns of a running conversation therefore stay in
  the original language). Fenced code (```` ``` ````) and inline code
  (`` `...` ``) are replaced by markers (`[[C0]]`, ...) before the
  translation and put back afterwards; when a marker is missing or doubled
  the original text goes on. Texts of only code or without letters and
  texts over 64 KiB are not translated.
- `translate_answer`: the text content of the answer is translated back
  (`message.content` of every choice, `output_text` parts and the
  `output_text` field of a response, `text` blocks of a message).
  `reasoning_content` / reasoning items / `thinking` blocks and tool calls
  stay as the model wrote them.
- `translate_model`: the translation model; default `[router]
  translate-model`, else `qwen3.8-27b`. It is asked through the router's own
  `/v1/chat/completions` (gate and Dispatch, under the caller's
  `Authorization` / `Cookie`; the pool or a `[remote/...]` section applies,
  the caller's `X-Gufo-Pool` does not) with a fixed system prompt
  ("translate exactly ... do not answer"), `temperature` 0,
  `chat_template_kwargs.enable_thinking = false` and
  `max_tokens` = bytes of the text + 256 (at most 16384). Its wait and
  generation clocks are those of the vision chats (300 s each; a
  `503 memory_busy` is waited for). When the translation model and the
  chat model cannot be resident together, every translated request swaps
  models; place the translation model on the other pool machine or pick
  one that fits beside the chat model.
- The `translate_*` keys are removed before the request goes on (and
  `gufo` with them when nothing else is left in it); the request then runs
  as an inner request through the gate and the normal routing.

Streaming: `"stream": true` with `translate_answer` on
`/v1/chat/completions` asks the model **without** streaming; the client gets
SSE comments (`: translating`, every 5 s) while the model and the
translations run, then one `chat.completion.chunk` with the whole translated
message (role, content, `reasoning_content`, `tool_calls` with `index`), one
finish chunk per choice (it carries `gufo.translation`), the usage chunk when
`stream_options.include_usage` was set, and `data: [DONE]`. An error of the
model arrives as `data: {"error": {...}}` before `[DONE]` (the headers are
already sent). `/v1/responses` and `/v1/messages` answer `400`
`translate_stream_unsupported` for a stream with `translate_answer`. A stream
with only `translate_user` goes back as the model sends it.

A failed translation never stops the request: the original text goes on
(or comes back). Every answer has the header
`X-Gufo-Translation: user=ok|failed|skipped; answer=...; ms=...`; a
non-streamed JSON answer also gets

```json
"gufo": {"translation": {"user": "ok", "answer": "ok", "ms": 812,
         "model": "qwen3.8-27b", "user_texts": 1, "user_cached": 0,
         "answer_texts": 1, "error": "..."}}
```

`skipped`: nothing was asked or nothing needed translating; `failed`: at
least one text stayed as written (`error` names the first reason). The
router logs `event=translate path=... model=... user=... answer=... ms=...`
(Warn with `error="..."` when something failed). An invalid direction
(`translate_user: "deutsch"`) is `400 invalid_translate`.

`POST /v1/translate` translates one text the same way (area `text`, not
counted, not filtered; the model call is checked as an inner chat):

```json
{"text": "Die Nachrichten die im Chat landen ...", "from": "de", "to": "en",
 "model": "qwen3.8-27b"}
-> {"text": "...", "model": "qwen3.8-27b", "from": "de", "to": "en",
    "ms": 1840, "cached": false}
```

`from` / `to` default to `de` / `en`; `model` to the default above. A
failure is `502 translation_failed` with the reason, a text over 64 KiB
`400 text_too_long`. Test: `tests/cli/router_translate_test.cpp` (scripted
router path; `GUFO_TRANSLATE_LIVE=<port>` adds real translations through a
running router).

### Figure check (`POST /v1/figuren`)

The front answers `POST /v1/figuren` itself and asks the vision model
through its own `/v1/chat/completions` (default `qwen3.8-27b`, `"modell"`
overrides). The default method lists the people of a frame with the model,
assigns them by badge or position and rates each head against the figure's
reference (request and answer fields: header comment of
`src/cli/serve/router/figuren.hpp`).

`"verfahren": "ccip"` (1.4.5, opt-in) assigns by appearance instead and never
by position or badge: the anime face detector (YOLOv8n) finds the heads,
CCIP (deepghs CAFormer character fingerprints, CPU) compares each head with
every reference image of every figure (`kopf`, `front`, `bilder`, plus
`galerie` crops from other shots), the 27B only reads hard features
(moustache, full beard, glasses, hair) from the head and from each
`steckbrief`, and a candidate whose features contradict is dropped. A figure
is named only when its diff is below `ccip_cap` (default 0.05) and the next
remaining figure is at least `ccip_abstand` (default 0.0125) farther; otherwise the
person is `"unbekannt"`. Each person returns `name`, `box` (face),
`kopf_box`, `beste`, `zweitbeste`, `abstand`, `diff` per figure, `merkmale`,
`llm_gefragt` and a German `begruendung`. The models are converted once with
`src/models/ccip/reference/convert_weights.py`; the router finds them through
`--ccip-model-dir` and `--ccip-face-dir` (no default; set both), loads them on the first
ccip request (~165 MB host RAM) and answers 503 `ccip_unavailable` when they
are missing. `--ccip-threads` (default 8) bounds the CPU threads. The CPU part
waits in the queue shared with `/v1/vision/detect` and follows the same pool
rule (see [CPU queue and pool](#cpu-queue-and-pool-for-the-router-services)); the
27B questions run after it, outside the queue. A ccip request the partner relays
here (`X-Gufo-Forwarded`) names its chat model in `modell`: when this router
does not serve that model or has it drained for the partner (preset
`pool-accept-remote = false` or `POST /router/pool/drain`), it answers `503`
`model_drained` and the partner runs the request itself (2.2.25).

### Image recognition (`POST /v1/vision/detect`)

The front answers `POST /v1/vision/detect` itself with the detectors of
dghs-imgutils 0.19 (`detect_person`, `detect_heads`, `detect_faces`,
`detect_hands`), its OCR (`imgutils.ocr.ocr`, task `ocr`, see
[Text recognition](#text-recognition-task-ocr)) and its WD14 tagger
(`get_wd14_tags`, task `wd14_tags`): same models, same default thresholds and
the same pre- and post-processing, natively on the CPU (`gufo_ccip`
`YoloDetector`, `TextOcr`, `Wd14Tagger`, OpenMP), without Python or ONNX at
run time. Every task of the API runs; an unknown name is `400`. Public page
with request and answer: [docs/models/vision-detect.md](../models/vision-detect.md).

| task | model (Hugging Face) | conf | iou |
|---|---|---:|---:|
| `person` | `deepghs/anime_person_detection` `person_detect_v1.1_m` (YOLOv8m) | 0.3 | 0.5 |
| `head` | `deepghs/anime_head_detection` `head_detect_v2.0_s` (YOLOv8s) | 0.4 | 0.7 |
| `face` | `deepghs/anime_face_detection` `face_detect_v1.4_s` (YOLOv8s) | 0.25 | 0.7 |
| `hand` | `deepghs/anime_hand_detection` `hand_detect_v1.0_s` (YOLOv8s) | 0.35 | 0.7 |

Processing as `imgutils.generic.yolo.YOLOModel.predict` with
`allow_dynamic=False`: the image is stretched to the export's `imgsz`
(640 x 640, no letterbox) with Pillow's BICUBIC filter (`ResizeBicubic`,
bit-exact fixed point), divided by 255; anchors whose best class score is
`> conf` are kept, class-agnostic NMS with imgutils' `+1` pixel areas drops
boxes with IoU `> iou`, and the corners are scaled back, clipped and rounded
half to even. The `/v1/figuren` face detector differs on purpose (letterbox,
BILINEAR, `face_detect_v1.4_n`, from `ccip_ref.py`).

`"brighten_dark": true` (or `{"below", "gamma"}`) reproduces the film
pipeline's `erkennung.py`: when Pillow's mean `L` (`MeanLuma`, fixed-point
weights 19595/38470/7471) is below 70, the detectors see a copy with
`round(255 * (v/255) ** 0.5)` per channel (`ApplyGamma`); the answer carries
`mean_luma` and `brightened`. Mapping to `erkennung.py`'s keys: `person`,
`kopf`, `gesicht`, `hand` = `detections.person|head|face|hand` as
`box + [round(score, 2)]`.

`wd14_tags` is `imgutils.tagging.get_wd14_tags` with its default
`SwinV2_v3` (`deepghs/wd14_tagger_with_embeddings`
`SmilingWolf/wd-swinv2-tagger-v3/model.onnx`, tags from
`SmilingWolf/wd-swinv2-tagger-v3/selected_tags.csv`), natively on the CPU
(`gufo_ccip` `Wd14Tagger`, `extensions-ours/ccip/wd14.hpp`,
`cpu/swinv2.cpp`): the RGB picture centred on a white `max(w, h)` square
(offsets floored), Pillow BICUBIC to 448 unless already 448, float 0..255 in
BGR order; SwinV2-B (window 14, stages 2/2/18/2, 128..1024 channels, cosine
attention with the export's constant-folded relative position bias and logit
scale, shift 7 with the -100 mask in odd blocks of stages 0-2, post-norm,
GELU-tanh), final LayerNorm, mean pool, linear + sigmoid. Linear layers use a
packed AVX2/FMA GEMM (B in 16-column panels, 6x16 tiles), attention runs per
(window, head) with OpenMP. Tags in csv order: rating (category 9) always,
general (0) `> general_threshold`, character (4) `> character_threshold`,
compared in double. Regions follow `erkennung.py`: the box plus
`margin * max(w, h)` per side, clipped, then Pillow `crop`'s `round()` (half
to even, `MarginCropBox`); `regions: "person"` uses this request's person
boxes (detected on the brightened copy when `brighten_dark` applies) and adds
the `person` task; the tagger always reads the original pixels. Explicit
`regions` are at most `kWd14MaxRegions` = 64 boxes with values within
+-1e6 (each is one SwinV2 run on the shared CPU queue; else 400), and a caller that disconnects stops
the tagging between two pictures (499). Further
pictures (`wd14_tags.images`, at most 16) are read like `image` (Ablage path
through the gate) and inlined as data URLs when the request goes to the pool
partner. Code: `src/cli/serve/router/vision_wd14.{hpp,cpp}`. Weights:
`--vision-dir/wd-swinv2-tagger-v3.{safetensors,json}` from
`extensions-ours/ccip/reference/convert_wd14.py <model.onnx>
<selected_tags.csv> <dir>` (every value read off the ONNX graph by node
name; tag names and categories in the JSON), ~462 MB, loaded on first use.
Measured on the EVO-X2 (8 threads): ~0.58 s per picture or cut-out
(imgutils with onnxruntime: ~1.2 s).

The detectors live in
`--vision-dir` (no default; set it) as
`<model>.safetensors` + `.json` from
`extensions-ours/ccip/reference/convert_weights.py yolo <model.onnx> <dir> <model>`
(class names and `imgsz` from the ONNX metadata); each loads on first use
and stays (~100 MB host RAM for the m model, ~43 MB per s model); a missing
file is `503 vision_unavailable` naming it. One request computes at a time in
FIFO order with `--vision-threads` threads in the CPU queue shared with
`/v1/figuren` ccip; up to `--vision-queue` more wait (their connection stays
open; a caller that disconnects leaves the line), the next one gets
`503 busy` with `Retry-After: 5`. An Ablage path
`/v1/jobs/{id}/files/{name}` is read through the gate with the caller's own
`Authorization` or session cookie (as the MCP tools do; another user's job is the gate's 404,
relayed), at most 20 MB. RGBA input loses its alpha channel (imgutils puts it
on white). Area `bild`; the request is not counted against `tageslimit`.
Pool: see below; the relayed body carries the image and the further
`wd14_tags.images` inline (an Ablage path is read here first) and every other
member as sent (`thresholds`, `ocr` passes, `wd14_tags` options). A missing
OCR or tagger file counts as missing models, so the partner gets the request.
All tasks share one input reader (`ReadInput` for every picture before the
queue, `DecodeRgb` to RGB8 only once the request has its CPU turn, so a
waiting request holds encoded bytes only); detectors may see the brightened
copy, OCR and tags always the original pixels. Limits per request, `400`
beyond: all pictures together (image and `wd14_tags.images`, whatever their
source) at most 64 MiB encoded (`kMaxRequestBytes`, one shared
`ImageReadBudget`; each https read keeps its own 15 s) and 64 megapixels
decoded (`kMaxRequestPixels`, about 192 MB RGB8). With the brightened copy,
the OCR enlargements and the tagger's cut-outs a request stays well below
1 GB of pictures; waiting requests (at most `--vision-queue`) hold no pixels.
Tests: `router_vision_test` (parsing and errors, ocr passes, the relayed ocr
options; with `GUFO_VISION_DIR` and `GUFO_VISION_FRAME` real detections, the
Ablage path, the queue, `ocr` plain, under `brighten_dark` (same texts) and
as two passes with `scale` 3, and `wd14_tags` on the whole frame, the person
cut-outs, a region and a further picture), `ccip.vision_oracle` (`vision_oracle_test` against
`reference/make_vision_oracle.py`, which runs imgutils itself) and
`ccip.wd14_oracle` (`wd14_oracle_test` with `GUFO_VISION_DIR` and
`GUFO_WD14_ORACLE` against `reference/make_wd14_oracle.py`: keyframes and the
pipeline's person cut-outs, 448 input bit-exact, all 10861 probabilities
within 1e-3, same tags; measured max diff 4.1e-6 on 7 keyframes + 33
cut-outs).

#### Poses (`pose`, `pose_wholebody`)

Port of the film pipeline's `posen_erkennung.erkenne` (transformers 5.18 with
torchvision, onnxruntime, OpenCV 5): RT-DETR r50vd COCO+O365 (`RtDetr`, input
resized to 640 x 640 with torchvision's uint8 antialiased bilinear kernel,
reproduced bit for bit by `ResizeBilinearTorchAA`; post-processing sigmoid, top 300
of queries x classes, score > `min_score`) finds the persons (label 0, `max_persons`
by score). ViTPose base (`VitPose`: UDP warp with scipy `affine_transform`
semantics, round half up to uint8; DARK refinement with an 11-tap reflect
gaussian) gives 17 points, DWPose dw-ll_ucoco_384 (`DwPose`: the converted ONNX
node list run in order; cv2-style warp of the float image, SimCC arg-max / 2) 133.
Files from `reference/convert_pose.py` and `reference/convert_dwpose.py` in
`--vision-dir`; host RAM after loading: about 170 + 345 + 135 MB. The film
pipeline's body-point merge (per point the surer of ViTPose and DWPose) and the
mouth measurement stay with the caller. `"pose_boxes": [[x0, y0, x1, y1], ...]`
(1 to `kMaxPoseBoxes` = 16, each with x1 > x0, y1 > y0 and |v| <= 1e6, only
with a pose task; else 400) skips RT-DETR (not even loaded): ViTPose and
DWPose run in exactly these boxes, in the caller's order, with the same
preparation (box x 1.25 at 192:256 / 288:384), as `mundmessung.py`'s
`wholebody(img, box)` with the first frame's box for every frame of a shot.
Those poses carry no `score`; `models.pose_detector` is
`{"model": "pose_boxes", "boxes": n}`. Test: `ccip.pose_oracle`
(`pose_oracle_test` against `reference/make_pose_oracle.py`, including the
reference boxes) and `router_vision_test` (the RT-DETR boxes given back as
`pose_boxes` give the same points).

#### Hand check (`hand_fingers`)

For the film direction's hand check. Since 2.2.6 it is an anatomy check per
hand ("Ist diese Hand so möglich?"), not a finger count: a thumb hidden behind
the other fingers, fingers behind an object or outside the frame are no error
(owner: "einfach nur Finger zählen ist auch nicht die Lösung"). `hand_fingers`
adds the `hand` task (same thresholds, also answered) and, after the CPU part,
releases the CPU turn and asks a vision chat model once per hand box, in score
order, one hand after the other, at most `max_hands`: the box plus `margin` x
its width left and right and x its height above and below (floor / ceil,
clipped; `FingerCropBox`), from the original pixels (never the brightened
copy), enlarged with LANCZOS to at least 224 px on the short side (at most
1024 px on the long side), PNG data URL. The chat goes through the gate and
`Dispatch` (`vision::Options::serve`, as the Ablage reads) as
`POST /v1/chat/completions` under the caller's own `Authorization` / cookie:
the caller needs the `text` area and the chat counts like any other. Body:
`model` (default `qwen3.8-27b`), the image and the prompt `kFingerPrompt`
(hidden or cut-off fingers are no error; only clearly impossible things are
findings; in doubt none; `sicher` false for hidden fingers, a fist, blur, a
small hand), `temperature` 0, `max_tokens` (8192 since 2.2.13, before 4096; thinking included), `stream` true,
`chat_template_kwargs.enable_thinking` = `thinking` (default true) and
`response_format` `json_schema` (strict) `{fingers_sichtbar: integer 0-10,
verdeckt: [daumen|zeigefinger|mittelfinger|ringfinger|kleiner_finger],
befunde: [{art: kBefundArten, stelle: string}], plausibel: boolean, sicher:
boolean, befund: string}` (the order is the order the model writes).
`ParseFingerAnswer` joins the streamed deltas (or takes a plain answer's
message content; tolerates a `<think>` block, code fences, text around the
object) and checks every field and enum.

Two clocks per hand (the first 2.2.5 run lost its hands with "timeout after
120 s": the 27B was waiting to load behind an exclusive minimax-h3 video,
the router answered 503 `memory_busy` after `--memory-wait-seconds`, the
hands themselves were already asked one after the other): until the first
generated token (queue, load, prefill) the hand may wait
`wait_seconds` (600); a 503 `memory_busy` is asked again after its
`Retry-After` (1-30 s) while that clock allows. From the first token on the
generation has `timeout_seconds` (600 since 2.2.13, before 300). `GenerationStarted` decides on whole
`data:` lines: a non-empty `content` / `reasoning_content` / `tool_calls`
delta, a `finish_reason`, an error or `[DONE]`. The role chunk
(`{"delta": {"role": "assistant"}}`) and `prompt_progress` do not count: the
worker's `TextGenerationScheduler` starts the stream (role chunk) after
`stream_start_delay` (5 s) even while the request still waits in its queue
behind another chat, so keepalives can run. Up to 2.2.10 any `data:` chunk
started the generation clock; with the 27B busy the direction's hands ended
with "timeout after 300 s of generation" while they were still queued. Both are polled through the inner
request's `is_cancelled` (the proxy drops the generation) and the stream
writer. A hand that did not get the model within `wait_seconds` ends the
asking: the later hands answer `"fehler": "not checked: model ... not free
..."` instead of waiting again. A refused chat (its `error.message` is kept),
a timeout, a cut answer or bad JSON give that hand `"fehler"` instead of the
verdict, never a 500. Hands beyond `max_hands` answer `"fehler": "not
checked: ..."`; a caller that disconnects ends the request with 499.
`seconds` is the hand's whole time, `waited_seconds` the part before the
first chunk; `hand_fingers_seconds` is the chat time, `models.hand_fingers`
`{"model", "detector": "hand", "thinking", "max_hands", "margin",
"timeout_seconds", "wait_seconds"}`. Prompt test (2.2.6, 27B, the
direction's 12 cut-outs in `work\finger-test`,
`prompt-test.md`): only with `thinking` (default since 2.2.6) the four good
hands had no finding and the see-through ghost arm (fehler_07) was found,
40-170 s per hand; without thinking (5 s) the ghost arm was missed and a good
hand got "zu_viele_finger". The border cases were `sicher` false either way.
LFM3-VL-2B (1 s, 7.7 GB) keeps the schema but found nothing and said
`sicher` true on most border cases: no use as a pre-filter. Pool: such a request is relayed only when the
models are missing here (`kPartnerOnly`); a busy CPU here does not send it to
the partner, whose older build would answer the unknown task with a 400 that
counts as its answer. Code: `src/cli/serve/router/vision_fingers.{hpp,cpp}`.
Test: `router_vision_test` (`TestHandFingers`: options, crop, chat body and
schema, answer parsing plain and streamed, `CountFingers` with a scripted
chat: streamed verdict, 503, no JSON, `max_hands`, no chat, cancelled caller,
token passed on, 503 `memory_busy` retried, wait clock spent, generation
timeout). The chat itself (body, data URL, answer text, the two clocks) is
shared with `person_count`: `src/cli/serve/router/vision_chat.{hpp,cpp}`
(`VisionChatBody`, `ImageDataUrl`, `ChatAnswerObject`, `AskVisionChat`,
`GenerationStarted`), so the generation clock starts at the first token for
`person_count` too.

#### Person check (`person_count`)

For the film direction's person check (2.2.10): ghost arms, the same person
twice, more or fewer persons than the shot needs. The ghost double of
fehler_07 (a see-through second Bernd with an extra arm) is no hand error,
and the hand detector need not find it at all; this check looks at the whole
picture. `person_count` adds the `person` task (same thresholds, also
answered; its box count is `detektor_personen`, not shown to the model),
releases the CPU turn after the CPU part and asks one chat for the picture
(after `hand_fingers` when both are asked), through the same path as
`hand_fingers` (`AskVisionChat`: caller's token, `wait_seconds` /
`timeout_seconds`, 503 `memory_busy` retried). Content: text `Szene:`, the
original picture (never the brightened copy, at most 1536 px long side),
per reference `Referenz <name>:` and its picture (at most 768 px; read like
`image`, inside the request's byte and pixel budget, inlined as data URLs
when relayed), the question `PersonPrompt` last. The question lists the
persons first, then the findings `extra_limb`, `duplicate_person`,
`count_mismatch` (with `expected`: "exactly N persons"; without: "do not use
it"), `sonstiges`, each with `sicherheit` hoch / mittel / niedrig. It says
hidden body parts are NOT an error (the hand_fingers lesson: the hidden
thumb), excludes posters, screens, reflections and a drawn face on a
monitor, and asks to report a see-through ghost figure instead of listing
it. Schema (strict): `{personen: [{stelle, wer}], befunde: [{art, stelle,
sicherheit}], sicher: boolean, befund: string}`; no `plausibel` from the
model: `CheckPersonCount` adds `count_mismatch` (`quelle` `gufo`) when
`expected` differs from the listed persons and the model reported none
(drops the model's without `expected`), `PersonUrteil` gives `fehler` for a
`hoch` finding, `pruefen` for other findings or `sicher` false, else `ok`.
A failed chat gives `"fehler"`, never a 500. Options in
`person_count_options`: `model`, `thinking`, `expected` / `erwartet` (0-20),
`references` / `referenzen` (up to 4, `{"name", "image"}` or a string; names
1-64 characters without quotes, unique), `timeout_seconds`, `wait_seconds`,
`max_tokens`. Pool: like `hand_fingers`, relayed only when the models are
missing here. Code: `src/cli/serve/router/vision_persons.{hpp,cpp}`. Test:
`router_vision_test` (`TestPersonCount`: options and aliases, refused
options, question with and without expected / references, chat body and
schema, answer parsing, count check and verdict, `CheckPersons` with a
scripted chat). Prompt test: `work\finger-test\personen-test.py`
(the direction's good pictures, fehler_07, count and duplicate cases; run in
a pause, not yet run).

### CPU queue and pool for the router services

`/v1/vision/detect` and `/v1/figuren` `"verfahren": "ccip"` compute on the
router's CPU, not in a worker, so the model pool (`placement = pool`) does not
cover them; `src/cli/serve/router/cpu_pool.hpp` does. Both share one FIFO
queue (one request computes, `--vision-queue` wait). A request goes to the
pool partner first when this machine is busy (something computes or waits)
or lacks the models, unless it was relayed already (`X-Gufo-Forwarded`) or is
pinned (`X-Gufo-Pool: local`, also set by the gate for users with
`pool = false`). It travels with the partner key and `X-Gufo-If-Idle: 1`; a
partner whose queue is not idle answers `503 busy` at once. A partner that
is unreachable or answers anything but a success or `400` (a wrong pool key
401/403, 404 of an older router, 429, any 5xx such as an OOM) does not count:
the request queues here; a `400` (the request itself is wrong) is the answer. `X-Gufo-Pool: remote` sends it without the idle
condition (`503 remote_unavailable` without a partner). A partner's answer
carries `X-Gufo-Ran-On: partner`. Images must be inline in the relayed body:
`/v1/vision/detect` inlines an Ablage path itself; `/v1/figuren` takes only
data URLs, base64 and https anyway.

#### Text recognition (task `ocr`)

`ocr` is `imgutils.ocr.ocr` with its defaults: PaddleOCR PP-OCRv4 mobile from
`deepghs/paddleocr` (`det/ch_PP-OCRv4_det`, DBNet with a PP-LCNetV3 backbone,
4.7 MB; `rec/ch_PP-OCRv4_rec`, SVTR-LCNet with CTC over `<blank>` + 6623
`dict.txt` symbols + space, 10.8 MB; PaddleOCR Apache-2.0). It is not part of
the default task list. `thresholds.ocr` takes `heat` (0.3) and `box` (0.7)
as the defaults of every pass; the member `"ocr"` is one pass's options or a
list of up to 4 passes (`Request::ocr`, `OcrPass`): `heat_threshold`,
`box_threshold`, `unclip_ratio` (2.0, the growth factor of step 2) and
`scale` (1-4). A pass with `scale` s reads `ResizeLanczos(image, s*W, s*H)`
(Pillow `Image.resize(..., LANCZOS)` bit for bit: sinc windowed by sinc,
support 3, Pillow's fixed-point passes like BICUBIC/BILINEAR in
`image_ops.cpp`) and answers its boxes and corners divided by s as decimals;
one enlargement per scale is made per request. Every pass, `scale` 1
included, is at most 24 megapixels (`kMaxOcrPixels`, else 400): imgutils
itself has no limit (it pads to a multiple of 32 and runs DBNet on the whole
picture), but the detector's float32 feature maps of a larger input need
several GB of host RAM; gufo refuses rather than shrinking, so the boxes
never differ from imgutils. This is `erkennung_schrift.py`
(`ocr(im, box_threshold=0.5)` and the same on a 3x LANCZOS copy, boxes / 3)
in one request; with a list, `detections.ocr` and `models.ocr` are lists per
pass. OCR always reads the original pixels, never the `brighten_dark` copy.
Steps (`gufo_ccip` `TextOcr`, `extensions-ours/ccip/ocr.hpp`):

1. Detector input at full resolution, padded right/bottom with zeros to
   multiples of 64, `x/255`, then normalised with the CLIP mean/std (an
   imgutils choice, computed in float64 like numpy).
2. Heat map cropped to the image; `heat >= 0.3` gives the bitmap; contours as
   OpenCV `findContours(RETR_LIST, CHAIN_APPROX_SIMPLE)`; per contour (at most
   1000) `minAreaRect` (short side >= 3), score = mean heat inside the box
   (`fillPoly` mask), dropped below 0.7; the box grows by
   `area * 2.0 / perimeter` with a Clipper round offset, `minAreaRect` again
   (short side >= 5), corners rounded half to even and clipped to the image.
3. Per box the axis-aligned rectangle is cropped, turned by Pillow's
   `rotate(90)` without expand when its height is >= 1.5 x its width (the
   picture keeps its size, so tall boxes mostly read as empty text, as in
   imgutils), resized to height 48 with BICUBIC, `(x/255 - 0.5)/0.5`; CTC
   greedy decoding drops blanks and keeps repeats (imgutils'
   `is_remove_duplicate=False`); text score = mean of the step maxima.
4. `score = box score x text score`, sorted descending.

The networks run on a small graph runtime (`cpu/ocr_net.cpp`, NCHW fp32,
OpenMP) over the node list that `reference/convert_ocr.py` writes from the
paddle2onnx export (float constants to `<stem>.safetensors`, int64 constants
and nodes to `<stem>.json`; ops the runtime lacks are refused at conversion).
The geometry of step 2 is ported line by line from OpenCV 4.11 (contours,
convex hull, rotating calipers, `boxPoints`, `fillPoly`) and Clipper 6.4.2
(round offset), so on the same heat map the boxes equal imgutils'. Files in
`--vision-dir`: `ch_PP-OCRv4_det.{safetensors,json}`,
`ch_PP-OCRv4_rec.{safetensors,json}`, `ch_PP-OCRv4_rec.dict.txt` (~16 MB,
loaded on the first ocr request; missing: `503 vision_unavailable`). An
empty rectangle gives empty text with score 0 (imgutils would raise).
German (2.1.6): a pass with `"rec": "latin_v5"` (`OcrPass::rec`, default
`"ch_v4"`) keeps the detector and recognizes with PP-OCRv5 latin mobile
(`latin_PP-OCRv5_mobile_rec`: PP-LCNetV3 + SVTR neck, CTC over `<blank>` + 502
symbols + space, umlauts and `ß` included, 7.8 MB). Source: the community ONNX
export `monkt/paddleocr-onnx` `languages/latin/rec.onnx` + `dict.txt`
(Apache-2.0, revision 7b02d0a3; opset 14, so `ocr_net.cpp` gained HardSwish,
Unsqueeze, Squeeze/Unsqueeze axes as an input and the opset-13 Softmax rule),
converted with `convert_ocr.py <rec.onnx> <vision-dir> latin_PP-OCRv5_mobile_rec
<dict.txt>`. Its CTC decoding merges repeated symbols like PaddleOCR's
`CTCLabelDecode` (without that 11 of 160 German lines are right, with it 159).
The current `PaddlePaddle/latin_PP-OCRv5_mobile_rec` inference model on Hugging
Face is a later training with 836 symbols; on the same 160 lines it read 156
(Paddle 3.3.1 CPU), so the 502-symbol export stays. Each recognizer loads once
(`VisionState::ocrs`); one request may mix them per pass. `models.ocr` names
`rec`, `rec_repo` and `rec_model`. Test: `ccip.ocr_latin` (`ocr_latin_test`,
env `GUFO_OCR_DIR`, `GUFO_OCR_LATIN_ORACLE` from
`reference/make_ocr_latin_oracle.py`): logits within 2e-3 of onnxruntime on 30
rendered German lines (worst 8.7e-5), the same greedy text, at least 29 of 30
exactly right (30), and the whole pipeline on four rendered signs (latin_v5 11
of 12 lines exact, ch_v4 0; the v4 detector finds no box for the twelfth).

Test: `ccip.ocr_oracle` (`ocr_oracle_test`, env `GUFO_OCR_DIR`,
`GUFO_OCR_ORACLE`) against `reference/make_ocr_oracle.py`, which runs
imgutils itself (`--render` draws German and English name plates, signs and
screens): detector input and recognizer crops bit-exact, boxes on the
onnxruntime heat map identical, end to end same texts, rectangles within
2 px, scores within 1e-3; per image also the `erkennung_schrift.py` pass
(manifest `scaled`: the 3x LANCZOS pixels by hash, then `box_threshold` 0.5
on them, rectangles within 2 px x 3) and six small LANCZOS resizes (up, down,
mixed; `lanczos.safetensors`) bit for bit.
Measured on the six rendered images (640x480 to 1344x768, 8 threads, Ryzen AI
Max+ 395): 0.56-1.76 s per image, mean 1.06 s; imgutils with onnxruntime
0.63 s. Rectangles were identical, scores within 5e-6.

### Vision worker (`gufo serve vision`)

`POST /v1/vision/depth`, `/v1/vision/find` and `/v1/vision/segment` are worker
routes: the router proxies them by the JSON `model` like `/v1/images/upscale`
(`IsJsonModelPost`), so pool, memory guard, idle unloading and jobs apply. The
worker is a media service (`src/cli/serve/media/vision_api.cpp`,
`vision_backends.cpp`) started from an `[external/<id>]` section with
`args = serve vision` and `--depth-model NAME=DIR`, `--find-model [NAME=]DIR`
(both repeatable, the first is the default; requests choose with `size` /
`depth_model` and `detector`), `--segment-model DIR`. Public page with requests, answers and licences:
[docs/models/vision-dsg.md](../models/vision-dsg.md).

The models (`src/models/vision_dsg`, HIP only, FP32 rocBLAS SGEMM, weights read
from the Hugging Face `model.safetensors` without conversion) follow
transformers 5.18.0:

- Depth Anything V2 (`depth_anything.hip`, `depth_preprocess.cpp`):
  DPTImageProcessorPil (518, keep aspect, multiples of 14 rounded half to even,
  Pillow BICUBIC via the ccip extension's `ResizeBicubic`), DINOv2 with bicubic
  position interpolation, DPT neck and head, bicubic to the image size.
- Grounding DINO (`grounding_dino.hip`, `grounding_cpu.cpp`): image processor
  (800 / 1333, Pillow BILINEAR), BERT WordPiece (ASCII lower-casing), the
  phrase-block text mask and position ids
  (`generate_masks_with_special_tokens_and_transfer_map`), Swin-B with shifted
  windows, BERT-base, six encoder layers (bi-attention fusion, text enhancer,
  multi-scale deformable attention), two-stage top-900 query selection, six
  decoder layers with box refinement, `post_process_grounded_object_detection`.
  One image and one prompt, no padding masks. MM-Grounding-DINO checkpoints
  (`model_type` `mm-grounding-dino`, e.g. LLMDet base) use the same code with
  contrastive logits / sqrt(256) plus the learned class bias and one box head
  per decoder layer (`bbox_embed.0`, `model.decoder.bbox_embed.1..5`).
  transformers 5.18 ties these heads wrongly without a warning (Grounding DINO:
  the shared decoder head stays randomly initialised from the process's RNG
  state; MM-Grounding-DINO: head 0 and class bias 0 in every layer); gufo and
  `make_find_oracle.py --file-bbox` use the heads in the file.
  Distill-Any-Depth Large is a Depth Anything V2 checkpoint and needs nothing
  extra.
- SAM ViT-H (`sam.hip`, `sam_cpu.cpp`): SamImageProcessorPil (longest side 1024,
  BILINEAR, zero padding), ViT-H with 14 x 14 windows, global layers and
  decomposed relative positions, neck, prompt encoder, two-way mask decoder,
  `post_process_masks` (> 0). Each box is decoded on its own, as transformers
  does for a batch of boxes.

`hip_ops.hip` holds the shared pieces (weight store, linear / convolution /
attention, layer and group norm, window partition, resampling). Requests run one
at a time (`VisionModelService::run_mutex_`); each model loads on first use under
its own mutex and stays until the worker exits.

Oracle: `src/models/vision_dsg/reference/make_{depth,find,segment}_oracle.py`
run transformers on the CPU (venv with transformers 5.18.0, torch 2.13,
numpy 2.5.3, pillow 12.3.0, `python -I`); `vision-dsg-probe depth|find|segment`
(build target, not shipped) writes the same raw tensors;
`compare_depth.py` (cosine >= 0.9999, max-abs <= 1e-3 of the range) and
`compare_find_segment.py` (detections paired by nearest box: boxes +-1 px,
scores +-1e-3, same labels; mask IoU >= 0.999) decide. Near-equal encoder
scores can swap places in the top-900 selection; `GUFO_VISION_TOPK=<file>`
(one token index per line) forces the reference order and
`GUFO_VISION_DUMP=<dir>` writes intermediate tensors of the find model. Request handling without a GPU: `vision_api_test`.

### Video concat (`POST /v1/videos/concat`)

The front joins several finished clips into one mp4 itself, with the ffmpeg
given by `--comfy-ffmpeg` (ffprobe is expected next to it). The body names
2 to 20 inputs: `{"videos": ["/v1/jobs/{id}/files/video.mp4", ...],
"output_format": "mp4", "reencode": false}`. Each input is a result file of
a completed job of this router (the path, or the same URL with scheme and
host; the job id is resolved locally and anything else is `400
invalid_input`) or a `data:video/mp4;base64,...` URL of at most 64 MiB
(the request body still has to pass `--max-request-bytes`). The front
probes every clip; when all share codec, size, frame rate, pixel format and
audio layout they are joined without re-encoding (concat demuxer, `-c
copy`), otherwise, or with `"reencode": true`, every clip is scaled and
padded to the first one, re-encoded with libx264 (`-crf 18`) and AAC, and a
clip without audio gets silence so the sound of the others is kept. The
direct call answers the mp4 (`Content-Disposition: attachment;
filename="video.mp4"`); wrapped in `POST /v1/jobs` (no `model` needed) the
result file is `video.mp4` and `response.json` lists the mode and the probed
inputs. Errors: `400 invalid_input` (bad list, unknown job, unreadable
clip), `500 concat_failed` with ffmpeg's last stderr lines. Temporary files
live under `<jobs-dir>/temp/` and are removed after every call.

Seam smoothing (2.2.16, for chains of the /video/ page whose next part
started from the last frame of the one before): `"seam": true` (colour
match + 8 blend frames) or `{"color_match": bool, "blend_frames": 0..32}`;
absent / false = off, as before. Every clip after the first is decoded to
RGB24, corrected towards the (corrected) last frame of the clip before as
described for the ComfyUI I2V chain above (same code, `video_seam.cpp`),
stored losslessly with its own sound copied, and the join re-encodes
(`mode` `reencode`). All clips must have one size (else 400
`invalid_input`). Frame and sample counts are unchanged; the repeated
start frame stays (now identical to the frame before it with
`blend_frames`). `response.json` gains `"seam": {"color_match",
"blend_frames", "seams": [{"video": i, "frames", "drift_before",
"drift_after", "seam1_before", "seam1_after", "typical", "gain",
"offset"}]}` and the log `event=concat_seam`.

### Job progress (`progress`, `progress_detail`, 2.2.15)

A running job's `"progress"` (0..99, 100 once the result is stored) comes
from a live source where there is one: image generations and image edits
poll the worker's live preview (`/v1/previews/<id>?format=json`, step of
steps; the router adds `gufo.preview.id` = the job id to a JSON body, or the
form field `gufo.preview` to a multipart edit, and polls the client's own
preview id when the request brings one), video, music and 3D jobs copy the
worker's job status. Only paths without such a source (speech,
transcription, chat, upscale, ...) are estimated from the learned duration
(`"progress_estimated": true`, at most 95). `"progress_detail"` says what
the number rests on while the job runs: `{"source": "preview" | "worker" |
"estimate", "phase", "completed", "total"}`; `phase` is `"denoise"` for a
preview, the worker's phase for a worker status (the video worker reports
`progress_detail` `{phase, completed, total}` of its `event=progress` in
`GET /v1/videos/{id}`: `inventory`, `prompt`, `denoiser`, `video_vae`,
`audio_vae`, `media`), `null` for an estimate; `completed`/`total` are the
step counts when the source names them, else `null`. Outside `in_progress`
and while nothing is known `"progress_detail"` is `null`. A worker without
live previews answers the added preview with `400`; the job then runs once
more without it, as before.

### Job thumbnails (`GET /v1/jobs/{id}/thumb`)

A small preview of a job's result so a gallery page does not download the
full image or video for every card. `?w=` sets the width (64..1024, default
256), `?file=` picks another of the job's files than the first image, video
or audio file. Images and videos answer a JPEG of that width with the aspect
kept (a video gives the frame at 10 % of its length, or at 0.5 s when the
length is unknown); audio answers a waveform PNG of w x w/3 (ffmpeg
`showwavespic`, colour `#5b4fc4`, transparent background). The picture is
made with the ffmpeg from `--comfy-ffmpeg` and kept next to the job's files
as `thumb-<w>.jpg` / `.png` (`thumb-<w>-<name>` for `?file=`), so every
later call is served from disk (`X-Gufo-Thumb: cached` instead of
`generated`), with `Cache-Control: public, max-age=86400`. The thumbs
expire with the job's media (`--jobs-expire-hours`). Without ffmpeg the
route answers `501 thumb_unavailable`; an unknown job or file `404`, a
file that is no image, video or audio `400 thumb_unsupported`, an ffmpeg
failure `500 thumb_failed`. The job JSON (`GET /v1/jobs`, `GET
/v1/jobs/{id}`) carries `"thumb_url": "/v1/jobs/{id}/thumb"` when the job
has such a file and `null` otherwise.

### Pool relay (`GET /v1/jobs?scope=pool`)

With placement = pool the two routers hold separate job stores; one page
reads both through either router. `GET /v1/jobs?scope=pool` (or `pool=1`)
merges this router's list with the partner's (the remote twin of the pool
presets, asked with the same filters and a 3 s limit), newest first, each
job with `"owner": "local"` or the partner's `"http://host:port"` as
`/router/status` names it; the answer's `"partner"` field is that address,
`"unreachable"` when the partner did not answer (the local jobs still
come), or `"none"` without a partner. A job id this router does not know
is asked from the partner for `GET /v1/jobs/{id}`, `GET
/v1/jobs/{id}/files/{name}`, `GET /v1/jobs/{id}/thumb`, `PATCH`/`DELETE
/v1/jobs/{id}` and `POST /v1/jobs/{id}/keep|cancel`; the answer streams
through with its headers (10 s for JSON, 10 min for files), a partner that
cannot be reached is `502 partner_unreachable`. Relayed thumbs are kept
under `<jobs-dir>/relay-cache/<id>/` and removed a day after their last
use. Every relayed request carries `X-Gufo-Relay: 1`; a request with that
header (or `X-Gufo-Forwarded`) is answered locally and never relayed on,
so the two routers cannot loop.

### Shared queue (placement = pool, 1.4.20)

The two routers still hold separate job stores, and the router a job was
submitted to stays its owner (files, result, progress, webhook, relay);
since 1.4.20 the two queues behave as one: the execution of a job may
move to the partner, the oldest job of both routers runs first, and a
job only goes to a machine that can run it.

**Capabilities.** `GET /router/capabilities` answers what this router
can run: `{"router_id", "self", "partner", "models": {"<id>":
{"modality", "placement": "local|remote|pool", "switchable", "status",
"loaded", "loras": ["winkel", ...]}}, "features": ["print_ready"],
"draining", "comfy_parallel", "comfy_queue_remaining"}` (`features`
since 2.2.19, see *Router features* below; the last two only with
`--comfy-dir`, 2.2.6:
the partner's ComfyUI adapter adds the free share to its limit). A local
section's entry also carries `"vision"`, `"thinking"` and, when known,
`"context"` and `"quantization"` (from its command line, for the partner's
Ollama `/api/show`; see [Ollama-compatible routes](#ollama-compatible-routes-apitags-apishow-apichat)). The LoRA names come from the
preset: every `lora =` line of the section, split at `;` (`lora =
a=p1;b=p2`, the one-line form gufo 2.0's image worker needs), the name
before `=` of each entry. The placement follows `POST /router/placement`. A job needs its model and the LoRA
names of its body (`loras[].name` for images, `gufo.lora` for videos);
the router reads the partner's capabilities through the same route
(cached 30 s, 3 s limit). When only one router can run a job, the
job's request carries `X-Gufo-Pool: local` or `remote` and the pool
decision keeps to that side (it waits there when that machine is busy
instead of taking the other); when neither can, `POST /v1/jobs` answers
`400 no_capable_router` with a message naming what each router has
(`this router has no LoRA 'nix' for model 'qwen-image' (registered:
anime); partner http://10.100.0.56:8081 has no LoRA 'nix' ...`). A
direct request (not a job) to a pool model is checked the same way. A
partner whose capabilities cannot be read (unreachable, older version)
counts as "may have it". An explicit `X-Gufo-Pool: local|remote` on a
request is never overridden by the LoRA check: when the side it names
lacks a LoRA of the request the answer is `400 pool_side_cannot_run`
(message names the LoRA and what that side has), never a silent relay
to the other side.

**Router features (2.2.19).** Some request fields are read by the
router or its worker of a newer version only; an older partner takes such
a request without an error and runs it without the field. 25.11. 19:21: a
trellis2 job with `print_ready: true` on the .198 (2.2.18) could not load
there (`gave up loading trellis2: memory busy`), the pool sent it to the
.56 (2.2.17b), and the job completed without `print.stl`/`print.glb`.
Since 2.2.19 `/router/capabilities` lists `"features"` (jobs.cpp
`RouterFeatures`, now `["print_ready"]`), and a request needs a feature
by its body (`FeatureNeeds`: `print_ready: true`, or any other non-null
`print_*` member unless `print_ready` is `false`). The partner list is
the cached capabilities read above (30 s, 3 s limit), no new probe. Such
a request goes only to a router that lists every feature it needs; a
partner without the array (older than 2.2.19) has none, and unknown
capabilities (unreachable, no route) never count as "has it":

- Job store (`SideFor`): a job the partner cannot run gets `X-Gufo-Pool:
  local` and waits here like any pinned job: a `503 memory_busy` puts it
  back in the queue (see *Memory busy*), it is not relayed. When this
  router cannot run it either (model placed remote here), `POST
  /v1/jobs` answers `400 no_capable_router` with `partner ... does not
  support 'print_ready' (router older than 2.2.19 ...)` or `... (capabilities
  unknown)`; a job that meets this only when it starts fails with the
  same error. The job view and `jobs.json` carry `"request": {"features":
  [...]}` (only when not empty).
- Shared queue: the owner hands a job out (`POST /router/pool/pull`)
  only when the requester's capabilities in the pull body list its
  features (a 2.2.17b requester sends none: it gets no print job); a
  requester skips a partner job whose `request.features` it lacks.
- Direct pool request (not a job, `DispatchPoolLocked`): without
  `X-Gufo-Pool` it is kept on this machine (`forced = "local"`,
  `event=pool_feature_local feature=print_ready partner=lacks it|unknown`)
  and waits here for the machine; `X-Gufo-Pool: remote` to a partner whose
  capabilities lack the feature is `400 pool_side_cannot_run`; with
  unknown capabilities a remote pin holds (a pulled job, which the pull
  already checked).
- Model placed `remote` (on the pool partner): `400 feature_unsupported`
  when the partner's capabilities lack it, `503
  partner_capabilities_unknown` with `Retry-After: 30` when they cannot be
  read (`event=remote_feature_refused`). A `remote` section that is not
  the pool partner is not checked.

A new feature is one more name in `RouterFeatures` and one more rule in
`FeatureNeeds`. Requests the partner relays here (`X-Gufo-Forwarded`) are
not checked again.

**Order.** A free runner (a job slot of `--jobs-parallel`) compares its
oldest queued job with the partner's (`GET /v1/jobs?status=queued` and
`?status=in_progress` for the waiting ones, cached 2 s). When the
partner's is older and this machine can run it,
the runner calls `POST <partner>/router/pool/pull` with `{"from":
"http://host:port", "router_id", "job": <the id it wants>,
"capabilities": <its own>}`. The partner, under its lock, hands out its
oldest queued job the requester can run (never a job a runner already
took, never a concat job, only models the partner has in the pool),
answers `{"job": id, "model", "created_at", "queued": n}` or `{"job":
null, "queued": n}`, and executes the job on a thread of its own with
`X-Gufo-Pool: remote`, so its pool decision relays the request to the
requester, whose worker does the work; the owner keeps files, result,
progress and webhook as for any job. The requester's runner waits for
that job (polling the owner every 2 s) before it takes the next local
job. A pulled job that finds no machine (`503 pool_busy`,
`remote_unavailable`) goes back to the owner's queue once, like any
job. Every pull and poll carries `X-Gufo-Relay: 1`. A partner that
answers `404` on the pull route (older than 1.4.20) pauses pulling for
60 s (logged once, `event=pool_pull_unsupported`); an unreachable
partner means "as before" (local jobs run locally). Log events:
`pool_pulled` (requester), `pool_pushed` (owner), `pool_pull_failed`,
`pool_pull_lost`.

**3D jobs (1.4.23).** `POST /v1/jobs` with `request.path`
`/v1/3d/generations` wraps a `gufo serve objekt` worker: the router posts
the request, polls `GET /v1/3d/generations/{id}` every `video_poll`
(progress copied, `DELETE` on cancel) and stores `model.glb`
(`model/gltf-binary`), `preview.png` and `response.json` as the job's
files. `GET /router/capabilities` reports `"capability": "image_to_3d"`
for presets whose command line is `serve objekt`, so the pages can tell
which router runs the worker.

Print-ready (druckfertig, 2.2.18): when the worker's completed status names
`data[0].print.stl_url` / `glb_url` (request `print_ready: true`), the router
also fetches `GET /v1/3d/generations/{id}/print.stl` and `.../print.glb` and
stores them as `print.stl` (`model/stl`) and `print.glb`
(`model/gltf-binary`) between `preview.png` and `response.json`. A failed
read leaves the job completed with the normal GLB. The print reads route like
`/preview` (by `?model=` or the job owner) and record nothing.

1.4.23c: status, content, preview reads and the cancel on `/v1/3d/generations/<id>` resolve the worker by the `model` query or, without it, by the recorded job owner (the router used to know that only for music jobs and answered 404).
1.4.24 (2.0.1): the router records the job owner of a direct `POST /v1/3d/generations` like a video job: reads without `?model=` find the worker, the open job keeps the worker busy (not stopped for another model while it computes), the job sweep asks the 3D status path, and a 3D job stays on the machine it runs on when the placement changes. The job store's polls carry the job and pool-side headers, tolerate up to 5 transient answers in a row (5xx, connection error, no JSON) and give up after 30 minutes (`objekt_timeout`, the worker job is cancelled).

**Waiting jobs (1.4.21).** With `--jobs-parallel 2` a job is
`in_progress` at once, and its request may then wait in the router's
pool for a free machine (`event=pool ... choice=wait reason="both
busy"`), so the queue alone would rarely hold anything to pull. Every
request of a job carries `X-Gufo-Job: <id>`, and the pool records per
job where the request went: `wait` (nothing started), `local` or
`remote`. A waiting job counts as queued for the shared queue (position,
`pool_queue`), shows `"running_on": null` and `"pool_wait": true`, and
is a pull candidate: the owner marks it, the pool loop answers the
waiting request `503 pool_redirected` instead of taking a machine
(`event=pool_redirected`), and the owner's runner sends the same request
again with `X-Gufo-Pool: remote` (`event=job_redirected`). A request
that already reached a worker is never redirected, so nothing runs
twice. The pull answer says `"was_waiting": true|false`.

**Priority (2.0.3).** Every job has `"priority"`: an integer 0..9, 0
(normal) by default, a higher value runs first. Given on `POST
/v1/jobs` as the header `X-Gufo-Priority` (wins when both are there),
the member `"priority"` of the submit body, the member `"priority"` of
the wrapped request body or a multipart form field `priority`; any
other value (not an integer 0..9, as a number or a digit string) is
`400 invalid_priority`, nothing is queued. Order: the queue of each
router runs the highest priority first and, among equal priorities,
the oldest job (first in, first out, as before); a job put back after
`remote_unavailable`/`pool_busy` returns to the front of its priority.
Pull: a free runner takes the partner's first job (priority, then age)
only when it runs before its own next job, i.e. `(priority desc,
created_at asc)` replaces the plain `created_at` comparison; the owner
hands out its best candidate in the same order and names `"priority"`
in the pull answer. `"position"` follows the same order. Every request
of a job carries `X-Gufo-Priority` (only when > 0), so the pool
decision on both routers knows it. `jobs.json` keeps `"priority"`; a
file from before 2.0.3 reads as 0; a partner older than 2.0.3 lists no
priority and its jobs count as normal, and its own queue stays by age.

Direct (synchronous) requests to a pool model take the priority from
the header or the body member too (`400 invalid_priority` as above;
the body is passed on unchanged, workers ignore the member). The pool
loop forms no order among several waiting requests: each polls every
200 ms and takes the first free machine it sees. The precedence rule
is therefore small: a request that sees a free machine (local or
remote) and finds a waiting request of the same model with a higher
priority lets it go first (`event=pool_yield`, `choice=wait
reason="yields to a higher priority"`), for at most 2 s per higher
priority (`kPoolYieldMax`, booked per priority over the whole wait, so a
waiter that stays or alternating waiters never get more) and at most 6 s
in all (`kPoolYieldTotalMax`): the higher one polls within 200 ms and
takes the machine; if it does not (pinned to the other side, gone), the
lower one takes it, so nothing waits longer than before (B5 holds; the
yield counts against the request's `queue-timeout-seconds`). A relayed
request (`X-Gufo-Forwarded`) never yields; the partner decided already.
Not covered: priorities across different models (a free GPU still goes
to whichever model's request sees it first), the worker's own queue
once a request reached it, and ComfyUI graphs. `/router/status` shows
per pool model `"waiting_priority"` (the highest waiting priority, -1
when none) and `"yields"`.

**View.** Every job carries `"request": {"loras": [...]}`, `"priority"`,
`"pool_wait"` and `"running_on"`: `"local"` while it runs on the owner's
worker, the partner's `http://host:port` while the partner's worker runs
it (pulled, or the pool sent the request there), `null` while it waits
in the pool or is not running. `GET /v1/jobs?scope=pool` adds
`"position"`: the rank among the queued and waiting jobs of both routers
by priority, then `created_at` (1 = next to run), `null` for the others;
the partner's `running_on` is translated to this router's point of view. `GET
/router/status` gets `"pool_queue": {"local": queued or waiting here,
"local_waiting": of those waiting in the pool, "partner": queued or
waiting there (null while unknown), "pulled": jobs this router fetched
from the partner, "pushed": jobs handed to the partner, "pulling": [ids
being run here for the partner], "pushed_active": [ids the partner runs
for this router], "pull_hold_s" (only while pulling is paused),
"partner_name", "enabled"}`.

**Self URL (1.4.22).** A pull's `"from"` and `/router/capabilities`
`"self"` never name `0.0.0.0`: a router bound to all interfaces names
the local address of the route toward the partner (else the computer's
name), and the pull owner replaces an unreachable `"from"` with the
partner URL it knows from its `[remote/...]` section (`running_on`,
log).

Limits: the pool has exactly one partner; the image preview of a pulled job runs on the requester's
worker, so the owner shows no live step for it; a job with a multipart
body states its LoRAs only through a `loras` JSON part.

**Previews (2.1).** When the pool picks a side for an image request, it
records the request's preview id (`X-Gufo-Preview-Id`, which the ComfyUI
adapter sets, or a JSON body's `gufo.preview.id`; a direct multipart
request is not read) for an hour. `GET /v1/previews/<id>[/events]` of a
pool model then goes to that side, with `?model=` added for the partner
when the client left it out. Before 2.1 the read went to the local
worker, so a ComfyUI graph on one router whose image the pool sent to the
partner never showed a preview (14.11.: Qwen-Image keyframes of the .56
adapter rendered on the .198 with `preview_published=0`).

### Pool failures (after 1.4.24)

**Partner failure.** When the partner answers a relayed pool request
`502` (its worker did not start), `503` (`upstream_unavailable`,
`pool_busy`, ...) or `504` (its load timed out), nothing has reached the
client yet, so the pool decides once more without the partner (this
machine, or wait for it), like it already did for `507` and for `503
remote_unavailable`. Video, music and 3D creates are not retried, except
after `503 memory_busy` (2.2.12, see [Memory busy is waited
for](#memory-busy-is-waited-for-2212)) and, since 2.2.33, after the
partner's load refusal or when nothing was sent (see "The partner
refuses the load" below): nothing started on the partner;
requests pinned with `X-Gufo-Pool: remote` only when this router has
the model and every LoRA they name (2.0.2). The partner then gets no
pool request of that model for 60 s, also when it could not be reached
at all (connect refused, timeout; 2.0.2) (`event=pool_remote_failed`;
pinned requests ignore the hold); `/router/status` and
`/router/placement` show `"remote_failed_s_ago"` and `"remote_failed"`
(status and detail) in the model's `pool` block.

**The partner refuses the load (2.2.33).** A `507 insufficient_memory`
made by the partner router's own admission (`cannot load '<m>': not
enough free memory yet ...` after its 45 s wait for memory held outside
the router, or `loading '<m>' was stopped because memory ran low`) means
its worker never saw the request: nothing started there and no job
exists (the job id of a video, music or 3D job is made by the worker and
recorded by the routers only from its 2xx create answer). pool.hpp
`PartnerLoadRefused` recognises it by status, `error.code` and the start
of `error.message`; a worker's own 507 (a text model whose prompt state
does not fit) is not meant.

- *Runs here at once.* The request is decided again without the partner
  and runs on this machine, also a video, music or 3D create
  (`/v1/videos`, `/v1/audio/music`, `/v1/3d/generations`, `/v1/3d/rig`,
  `/v1/3d/paint`), which no other partner failure retries. The client
  only sees the delay. Logged as `event=pool_retry_local` and
  `event=pool_fallback reason="partner out of memory"`, counted in
  `retried_local` and `fallbacks`. A request pinned with `X-Gufo-Pool:
  remote` falls back only when this router has every LoRA it names, as
  before. When the load fails here too, the local failure is the answer.
- *Cooldown.* The partner gets no unpinned request of that model for
  `pool-partner-cooldown-seconds` (`[router]` section, default 300, `0` =
  off): `event=pool_partner_refused model=<m> status=507 cooldown_s=<n>`
  when it starts, and each request kept here in that time logs
  `event=pool model=<m> choice=local reason="partner_cooldown"` (when
  this machine is busy with the model it waits for it, `choice=wait`).
  Not held by the cooldown: requests pinned to a side (`X-Gufo-Pool`),
  requests the partner relayed, requests this router cannot run (a LoRA
  only the partner has), and a request whose load failed here (the
  partner is its last chance). The cooldown lives in memory; a router
  restart ends it. `/router/status` and `/router/placement` show in the
  model's `pool` block `"partner_refused"` (count) and, while the
  cooldown runs, `"partner_cooldown_until"` (Unix seconds),
  `"partner_cooldown_s"` (seconds left) and `"partner_cooldown_reason"`.
- *A create never runs twice.* Besides the load refusal only a request
  that was never sent may run here as a create: the partner was known
  unreachable, or the connect or name lookup failed (`503
  remote_unavailable`, log details end with `sent=0`; pool.hpp
  `PoolCreateRetrySafe`). Every other failure of a create is passed on
  as before, because the partner may have started the job: a lost
  answer (connection closed before the head, head timeout), a
  `502`/`503`/`504` of the partner other than `memory_busy` /
  `pool_busy`, a 507 that is not the admission's. An answer that has
  begun to stream (2xx) is never dropped.
- *The partner says so beforehand.* The `"activity"` of a model in `GET
  /v1/models` carries `"load_blocked": true` (with
  `"load_blocked_reason"`) when the model is not loaded here and the
  memory guard could not load it now even with every worker of this
  router gone (`Residency::LoadBlockedOutside`: the admission plan on
  the last memory sample, GPU, host RAM and commit as in the admission,
  no new sample, nothing recorded; not while a stopped worker still
  returns its memory, never without `--memory-guard`). The partner then
  does not count this machine as idle for a cold load of that model
  (pool.hpp `RemotePoolSide`): the request runs on the asking machine,
  or waits for it and falls back after `pool-wait-seconds`. With the
  asking machine out (its own load failed) the blocked partner is still
  tried. `/router/status` copies `load_blocked` into each remote
  router's `activity`. A partner older than 2.2.33 sends no such field
  and is asked as before; the fallback and the cooldown above then act
  after its first 507.

23.12., twice: one machine sent 3D rig and paint requests to the partner
(`event=pool ... choice=remote reason="load"`), the partner answered
each after ~45 s with the 507, the 507 went to the client, and the next
request picked the partner again, forty times in a row, while the same
request ran locally in 32 s. Two gaps: a 3D create was never tried here
after a partner failure (only after `503 memory_busy`), and a 507 put no
hold on the partner (only 502/503/504 and "unreachable" did, for 60 s);
the probe said nothing about the partner's memory.

**Never stuck (2.0.2).** A pool request that this router can run (it
serves the model with every LoRA the request names) waits on the partner
at most `pool-wait-seconds` (remote section, default 60): after that the
partner drops out of its decision and a pin to it (`X-Gufo-Pool:
remote` after a pull or redirect) no longer holds. The request then runs
here as soon as this machine can load or run the model (evicting idle
models; a busy local worker is still waited for, oldest first), and
`queue-timeout-seconds` (900) is only the last resort. Relayed requests
(`X-Gufo-Forwarded`) are left to the partner. Every switch to this
machine because of the partner (waited too long, unreachable, failed,
out of memory) logs `event=pool_fallback reason="..."` and counts in the
`pool` block's `"fallbacks"`.

The fallback does not tie the request to this machine (2.2.14): while it
still waits (this machine cannot take it yet), the pool keeps looking at
both machines every 200 ms and sends it to the partner as soon as the
partner can take it right now (pool.hpp `PoolPartnerFreedFirst`). Since
2.2.17 such a pick logs `event=pool choice=remote reason="partner freed
after fallback"` (also `"last"` in the `pool` block). A request still
picks a side exactly once: the decision and the dispatch run in the one
request thread under the state mutex, a local pick holds a
`local_claims` claim until its busy count is armed, a relay counts in
`remote_inflight` while it is open, and a job the shared queue hands to
the partner while it waits ends here with 503 `pool_redirected` before
anything started.

**Relayed jobs end when the partner lost them (2.2.17).** A video, music
or 3D job created through the partner counts as this router's open relay
of its model (`remote_inflight`, the pool's "ours") until it ends. The
remote probe thread now asks the partner about every such job every 5 s
(`PollRemoteJobs`, pool.hpp `RemoteJobEndOf`), not only about jobs that
hold a GPU slot: a terminal status (`completed`, `failed`, `cancelled`)
or 404 (unknown there) ends it here, `event=remote_job_end job=<id>
model=<m> reason=<why> slot=none`. An unreachable partner ends only a
slot-holding job (as before); a job without a slot waits for the partner
to answer again. Before, only a client's 2xx terminal status read ended
such a job. 22.11. 18:18 on the .56: the .198 worker crashed under a
relayed minimax-h3 clip, the status read answered 404 from then on, the
.56 kept counting the partner as busy with that clip, and an H3 request
waited `"both busy"`, fell back after 60 s and ran only 11 min later
behind the .56's own clip while the .198 stood idle. A late read of an
ended job still goes to the partner (`JobRemote` keeps it).

**Partner out: no idle wait (2.2.0).** With the partner out of the
decision (gone, draining, or dropped by the fallback above) a cold load
of a pool model here no longer waits for an idle machine: it goes to the
local admission (`choice=local reason="load beside busy models, partner
out"`), which still evicts idle models only and waits for room within
`--load-timeout-seconds`. Only a request of the same model in flight or
loading here is waited for. Before, the request waited for "idle", which
other models' work and other pool models' waiting requests never gave
(Regie #56-1003, 15.11.: qwen-image-2.1 from ComfyUI prompts, hemmingway
and Whisper waited 900 s each on the .56 beside the busy 27B while the
.198 drained). A ComfyUI prompt's own calls (origin `comfy`) already
ignore the adapter queue (1.4.20); `/router/placement` still shows
`local_gpu_busy` with `"comfy queue N"`, which is the view of other
clients.

**CPU-only models (2.2.0).** A pool model whose preset says
`router-gpu-gb = 0` (Whisper/ASR on CPU threads) is never "GPU busy" on
either machine, and a machine counts as idle for it as soon as no
request of the model itself runs there: ComfyUI work and other models'
requests do not hold it back, and its `"activity"` reports
`"gpu_busy"`/`"others_busy"` false, so an older partner sends it here
too (Regie #56-1002).

**Waiting is not busy.** The `"activity"` object of a pool model in `GET
/v1/models` (what the partner's probe reads) reports `"busy"` only for
work of the model that runs or loads here (a request, socket or job, or
a pool request that picked this machine), and apart from it `"waiting"`:
the number of pool requests of the model that wait for a machine. The
partner counts only `busy` as occupied, and `"others_busy"` leaves out
other models' waiting requests too, so two requests pinned to the other
side (`X-Gufo-Pool: remote`) no longer wait for each other until the
queue timeout (12.11.: 900 s). A router older than this reports waiting
requests as busy; the field is then missing and reads as 0.
`/router/status` copies `waiting` into each remote router's
`activity`.

**Text models run up to `sessions` at once (2.2.7).** A pool model counted
"free" on a machine only while nothing of it was in flight there, so a
text model with `sessions = 2` still ran its requests strictly one after
the other (Regie, .56, 18.11.: two 400-token requests of qwen3.8-27b with
`X-Gufo-Pool: local` took 36.6 s together, 17.4/19.3 s alone, while
`/router/placement` showed one running and three waiting). Now a text model
(modality `llm`, or `args = serve llm`) is free on a machine while fewer
than its `sessions` (the preset key, i.e. `--sessions N`; default 1)
requests, sockets, jobs or pool claims of it are in flight there, and the
worker's scheduler batches them. Everything else (image, video, music, 3D,
TTS, ASR, a text model without the key) stays at one. A pool claim of such
a model ends as soon as its request's busy count is armed, so one request
never counts twice. Unchanged: GPU work of an image/video/music/3D model or
the ComfyUI queue keeps text requests off the machine (`local_gpu_busy`
counts only that GPU work, never text sessions), and a running text request
still keeps a cold load of another model and a job pull off it (the machine
is not idle). The `"activity"` of each model in `GET /v1/models` adds
`"inflight"` (requests, sockets, jobs and claims of it here) and
`"sessions"`; the partner relays up to `sessions` requests at once and
counts the larger of its own open relays and the reported `inflight` as
occupied (a relay newer than the last probe may overshoot by one until the
next probe; the worker queues it). A partner older than the fields counts
as one session (`busy` = occupied), as before. `/router/placement` shows
`"local_sessions"` in the model's `pool` block, and `/router/status`
copies `inflight` and `sessions` into each remote router's `activity`.
Relayed requests (`X-Gufo-Forwarded`) are served here as before.

**Pull only with a free GPU.** A free job runner pulls a partner job
only when this machine's GPU can take it now: the job's model is not
busy here, no other GPU work runs (ComfyUI queue, an image, video, music
or 3D model with work in flight) and no pool request is claimed or
waiting here. Before, an idle runner was enough, and a machine busy with
ComfyUI pulled jobs that then waited in its pool.

**Load failures in the capabilities.** Each model in `GET
/router/capabilities` carries `"available": true|false`; `false` with
`"unavailable": "local load failed"` while a pool load or admission
failure holds (60 s) or `"autoload failed: <error>"` while a failed
autoload waits for its retry. Pulls honour it on both ends: the
requester does not pull such a model and the owner hands it no job for
it. Submitting a job and the pool's LoRA check stay capability-only, so a
passing failure never turns into `400 no_capable_router`. A router older
than this sends no field, which counts as available.

### Maintenance drain (2.1.8)

A machine in the pool never became quiet for a maintenance pause while
the partner kept sending it work: `pause-run.ps1` waits for 30 quiet
seconds, and on 15.11. the .56 sent pool requests (qwen-image) to the
.198 without a break for over 40 minutes. The drain stops new partner
work without touching the placement (which only an admin may change).

- `POST /router/pool/drain {"an": true|false, "grund": "..."}` turns it
  on or off; `GET /router/pool/drain` reads it. Both answer `{"an",
  "grund", "seit" (unix seconds, null when off), "seit_s", "abgelehnt"
  (relayed requests refused since the start)}`; `/router/status` carries
  the same object as `"pool_drain"`. Switching is admin control (the
  gate's `kAdminControl`, like `/router/placement`): an admin, loopback
  (with the CSRF rule for browsers), never the partner and never a
  user (`403`); reading is open to any user. Bad body: `400
  invalid_drain`. Logged as `event=pool_drain an=1 grund="..."`.
- While on, a `POST` the partner relays here (`X-Gufo-Forwarded`) that
  would start new work (a pool model request, `/v1/figuren`,
  `/v1/vision/detect`) gets `503 pool_busy` with `Retry-After: 30`
  (`event=pool_drain_refused`). That is the answer every partner
  version already handles without an error at its client: its pool
  takes a `503` as "partner failed" and runs the request itself at once
  (and keeps the model off this machine for 60 s, see *Pool failures*);
  its CPU queue runs anything but a success or `400` itself; its job
  store puts a job that got `pool_busy` back at the front of its queue.
  Video, music and 3D creates relayed in the few seconds before the
  partner's probe sees the drain are the exception: its pool does not
  retry those, so the client gets the `503`.
- Passes as before: every request that does not come from the partner,
  reads (`GET`: job status, `/v1/models`, previews), job relays
  (`/v1/jobs/...`), the pool's own paths (`/router/pool/pull`,
  `/router/pool/filter`, ...), model control, and the requests of a job
  this router pulled from the partner before the drain (`X-Gufo-Job` in
  its `pulling` list): work already running here always finishes.
- The probe sees it: each model's `"activity"` in `GET /v1/models` adds
  `"draining": true` and reports `"busy"` and `"others_busy"` as true
  (an older partner, which does not know the field, then sees the
  machine occupied and does not pick it); a partner of 2.1.8 treats a
  draining machine as gone (`RemotePoolSide`: not available), so it also
  runs its own requests beside its own GPU work instead of waiting.
  `GET /router/capabilities` adds `"draining": true` and marks every
  model `"available": false, "unavailable": "draining"`, so the owner
  hands this router no job to pull; this router's own runners pull
  nothing while draining (`may_pull` answers "draining"). The partner may
  still pull jobs from here: that only takes work away.
- Memory only: a restarted router starts with the drain off.
  `pause-run.ps1` turns it on at the start of its wait for quiet (`grund
  = "pause <name>"`), turns it off again when it gives up before the
  pause, and leaves it to the restart otherwise. A router older than
  2.1.8 answers `404` to the POST; the script then waits as before.

#### One model (2.2.17)

The same drain for a single model: the partner's new work of it stays
off this machine, everything else (its other models, and this machine's
own requests of the drained one) runs as before. Made for a model that
does not fit this machine but does fit the partner: on 23.11. the .56
(111 GB) relayed one `wan2.2-fun-vace-a14b` job after another to the .198
(need 53.6-54.7 GB, 47.8 + 7.8 GB GPU, 63.6 GB commit), the .198 ran them
`alone (estimate exceeds the machine)` at 0.4 GB free commit, and on
22.11. 19:12 the machine went down.

- `POST /router/pool/drain {"model": "<id>", "an": true|false, "grund":
  "..."}` drains or releases one model served here (`404
  model_not_found` for any other id, `400 invalid_drain` for a
  non-string id). Same gate as the machine drain (admin or loopback,
  never the partner). The answer and `GET /router/pool/drain` add
  `"modelle": {"<id>": {"grund", "seit", "seit_s", "abgelehnt"}}`, also
  in `/router/status` `"pool_drain"`. Logged as `event=pool_drain
  model=<id> an=1 grund="..."`.
- The remote section key `pool-accept-remote = false` starts the model
  drained (`grund = "preset pool-accept-remote = false"`); default
  `true`. The POST overrides it until the next restart.
- While drained: a `POST` of that model the partner relays here
  (`X-Gufo-Forwarded`, pool or remote placement there) gets `503
  pool_busy`, `Retry-After: 30` (`event=pool_drain_refused model=...`);
  the model's `"activity"` in `GET /v1/models` reports `"draining": true`
  (and busy, for older partners), so the partner's pool leaves this
  machine out for that model; this router pulls no job of it from the
  partner (`may_pull`: "<id> drained"). Reads of jobs that already run
  here, and this router's own requests, pass. `/router/capabilities` is
  unchanged (this router's own job store keeps using the model).
- Keep Fun-VACE off the .198 for the partner without a restart:
  `POST http://127.0.0.1:8081/router/pool/drain {"model":
  "wan2.2-fun-vace-a14b", "an": true, "grund": "commit"}` on the .198;
  permanently with `pool-accept-remote = false` in its
  `[remote/wan2.2-fun-vace-a14b]` section.

### Memory busy (2.2.3)

With `--memory-guard` a cold load whose memory is held by another model
of this router that is **busy** (a request, socket or video job in
flight) or **loading** waits at most `--memory-wait-seconds` (default 60;
0 = until `--load-timeout-seconds` as before). Then the request gets:

- HTTP `503`, header `Retry-After: 30`, body
  `{"error": {"code": "memory_busy", "type": "server_error", "message":
  "cannot load 'X' now: memory is in use by Y (busy); retry in 30 s",
  "retry_after_s": 30, "blocked_by": "Y (busy)", "model": "X"}}`;
- the event `gave up loading X: memory busy, ...` in `/router/status`
  and `event=memory_busy model=X blocked_by="..."` in the log.

The busy model is never stopped. An **idle** holder is evicted as before
(`evicted Y to fit X`); since 2.2.3 that also holds for an idle worker
without a memory sample, which the planner used to credit with nothing
and then waited for "memory held outside the router". Memory that really
is held outside the router still ends in `507 insufficient_memory` after
45 s, now also for `router-exclusive` models (they waited for the load
timeout). The wait kinds and their bounds are `AdmissionPlan::Wait` and
`MemoryWaitClock` in `memory.hpp`.

Job API (`/v1/jobs`): a job whose request gets `503 memory_busy` is not
failed. It goes back to the front of the queue (status `queued`, nothing
was started) with `"memory_wait": {"code": "memory_busy", "message",
"since", "retry_in_s"}` in its view, and is tried again after 30 s
(`Options::memory_busy_retry`); jobs behind it that are ready may run
meanwhile. Only after 6 hours of such waits in a row
(`memory_busy_limit`) does it fail with `memory_busy`. Reason: a job is
already asynchronous; failing it would only make every client re-submit,
and holding its request open would block the runner and end in 504.

ComfyUI adapter (`/prompt`):

| When | What the client sees |
| --- | --- |
| `POST /prompt` while no prompt of the adapter runs or waits, and the router's plan for the prompt's first model waits for a busy or loading model (`RouterState::MemoryBusyFor`; not for loaded, remote or pool models) | HTTP `503`, `Retry-After: 30`, `{"error": {"type": "memory_busy", "code": "memory_busy", "message": "...", "retry_after_s": 30, "details": "", "extra_info": {}}, "node_errors": {}}`; nothing is queued |
| A task's request gets `503 memory_busy` while the prompt runs (also a prompt accepted behind others) | Since 2.2.12 the task waits and sends it again (see [Memory busy is waited for](#memory-busy-is-waited-for-2212)). Only after `memory_free_limit` (6 h) of such answers in a row: `/history/<id>`: `status.status_str` `"error"`, message `execution_error` with `"exception_type": "GufoBusy"`, `"code": "memory_busy"`, `"retry_after_s": 30`, `"error": {"code": "memory_busy", "message", "retry_after_s"}`, `exception_message` = the router's message, `node_id` = the task's node; the same over `/ws` |

Nothing of a GufoBusy prompt's failing task ran; outputs of earlier
tasks of the same prompt are kept in the history entry as usual.

**Full video queue (2.2.8).** A video worker (`gufo serve video`) runs one
job and lets `--video-queue` more wait (default 8, 1-64; it was a fixed 1,
which with four ComfyUI prompts of `wan2.2-i2v-a14b` from the partner
gave 429s, Regie 19.11.). A waiting job holds its request (prompt and
inputs, at most the worker's request size) in host memory and a small
JSON record on disk; GPU memory only while it runs. The router passes a
worker's `429 video_queue_full` on unchanged (it does not hold the request
open, which would cost a connection for as long as the queue stays full).
The callers wait instead:

- ComfyUI adapter: a video task whose `POST /v1/videos` gets `429
  video_queue_full` or `503 overloaded` (a router's connection limit)
  sends it again every 10 s (`AdapterOptions::video_busy_retry`) for at
  most 6 h in a row (`video_busy_limit`), as long as the prompt is not
  interrupted; logged as `event=video_wait` / `event=video_wait_end`.
  A status poll of a running video that fails with no answer, 429, 502,
  503 or 504 is tried again for 10 min (`video_poll_grace`,
  `event=video_poll_retry`) before the prompt fails.
- Job API: `429 video_queue_full` and `503 overloaded` put the job back
  like `memory_busy` (`memory_wait.code` names which); the video status
  poll has the same 10 min grace (`Options::video_poll_grace`).

**Memory not free yet (2.2.9).** The router's `507 insufficient_memory`
whose message says `not enough free memory yet (held outside the router
or still being released)` (`AdmissionPlan::Wait::kOutside`, answered after
the router's own 45 s wait) is passing: nothing was started and the load
may fit a little later (Regie 19.11.: vace over the .56 on the .198, four
such 507s after 14 memory_busy, then the prompt was given up). The
callers wait (`comfy::IsMemoryNotFreeYet`):

- ComfyUI adapter: any task's request (image, video, music, ...) that gets
  it is sent again every 30 s (`AdapterOptions::memory_free_retry`) for at
  most 6 h in a row (`memory_free_limit`), as long as the prompt is not
  interrupted; logged as `event=memory_free_wait` /
  `event=memory_free_wait_end`. Since 2.2.12 a `503 memory_busy` waits
  on the same clock (see below).
- Job API: the job goes back like `memory_busy`, `memory_wait.code` is
  `insufficient_memory`.

Since 2.2.34 the reason (the `event=residency waiting to load ...` /
`gave up loading ...` lines and the 507 message) ends with what is short
and by how much, by the checks of the admission: `; short: host 0.7 GB`,
or several of `gpu`, `host`, `commit` in that order (`short: gpu 5.5 GB,
host 8.5 GB`). The room it lists (`free gpu ..., host ..., commit ...`) is
already the room after every idle model of this router is gone: when the
load would not fit even then, nothing is evicted and the load waits.
23.12.: a 27B load beside an idle model gave up with `need 42.5 GB gpu +
5.2 GB host; free gpu 46.8+7.7 GB, host 6.5 GB, commit 39.3 GB`, which
read like a refusal to evict; only the host RAM was short (5.2 GB above
the 2 GB reserve). The start of the message is unchanged, so
`IsMemoryNotFreeYet` and the pool's `PartnerLoadRefused` still match.

#### Memory busy is waited for (2.2.12)

Measured 19.11. (2.2.11, four `wan2.2-i2v-a14b` prompts at once over the
.56 adapter, the model needs about 54.8 GB and loads alone): a 27B
request relayed by the partner evicted the idle I2V model on the .198
(`memory_evict model=wan2.2-i2v-a14b for=qwen3.8-27b`). The next read of
a finished clip (`GET /v1/videos/<id>/content`, which reloads the owner
worker) waited `--memory-wait-seconds` for the busy 27B and got `503
memory_busy`; the prompt ended as GufoBusy at the client (twice), and the
clip ran only about 690 s later. An answer `memory_busy` means: nothing
started, the memory may be free later. So nobody hands it on while the
request may still wait:

- ComfyUI adapter (`Adapter::Call`, every task request: image, video,
  music, 3D creates and the video `/content` read): `503 memory_busy` is
  handled like the passing 507 (`comfy::MemoryWaitOf`): sent again every
  `memory_free_retry` (30 s), or after the answer's `retry_after_s` when
  that is longer, for at most `memory_free_limit` (6 h) in a row; the
  prompt's `/interrupt` ends the wait. Logged as `event=memory_free_wait
  code=memory_busy` / `event=memory_free_wait_end`. Each new try goes
  through the router's pool again, so it may run on the partner then. A
  video status poll that gets `memory_busy` or the passing 507 waits on
  the same limit instead of the 10 min poll grace
  (`event=video_poll_memory_wait`). Only after the limit does the prompt
  end as GufoBusy. Unchanged: `POST /prompt` with an empty adapter queue
  may still answer `503 memory_busy` at once (the pre-check; never for
  pool models).
- Job API: the job's requeue after `memory_busy` honours a longer
  `retry_after_s` (`Options::retry_after_unit`). Once the worker job exists
  (`upstream_id`), the job cannot go back to the queue: a status poll or
  `/content` read (video, 3D, music) that gets `memory_busy` or the
  passing 507 now waits in place (`JobQueue::Call`, `memory_busy_retry`,
  `memory_busy_limit`; `event=job_memory_wait`) instead of failing the
  finished work.
- Pool: a video, music or 3D create that the partner answers with `503
  memory_busy` is decided again without the partner, like other requests
  after a partner failure (`event=pool_fallback reason="partner memory
  busy"`): this machine, or wait in the pool for it. The router reads the
  small error body for that (`ReadSmallBody`, lock released) and still
  hands an unchanged answer on in every other case. Other 503s of a create
  are passed on as before (the create may have started there). Pinned
  requests (`X-Gufo-Pool: remote`) only when this router can run them. A
  local `memory_busy` already let the pool try the partner when it is
  available (`pool_local_failed`, 60 s hold); with the partner out the
  request gets the `memory_busy` and the caller waits as above.

Not built (only described): a relayed partner text request (here the 27B)
could leave an idle large video model alone while a request of that video
model waits on this machine, to avoid the ping-pong evict/reload. The
residency planner (`PlanAdmission`) does not know whether a load serves a
relayed request, and a waiting `/content` read is not a pool waiter; it
would need the forwarded flag through `AdmitLocked` into the plan and a
"wanted soon" mark per model (pool waiters, adapter tasks, recent job
reads). The cheaper fix for the case above is built in 2.2.12 (next
section): the `/content` of a finished video job no longer needs its
worker, so an evicted video model is not reloaded for it at all.

#### Finished jobs are read from the job folder (2.2.12)

`gufo serve video` and `gufo serve objekt` keep each job in
`<root>/<id>/` (`root` of the preset section, the worker's `--root`):
`job.json` and, once completed, the result (`output.mp4` or `output.ppm`;
`model.glb` and `preview.png`). Nothing there changes after the job ended.
The router (`router/job_files.cpp`, `FinishedJobReadLocked` in
`router.cpp`) therefore answers these reads itself and never loads the
worker for them:

- `GET /v1/videos/<id>` and `GET /v1/videos/<id>/content`,
- `GET /v1/3d/generations/<id>`, `.../content`, `.../preview`,
  `.../print.stl` and `.../print.glb` (print-ready jobs).

Conditions, all of them: the id has the worker's shape (`video_` or
`obj_` + 24 lowercase hex digits; anything else never becomes a path and
takes the old route, which answers 404); the registry knows the job as
this model's job created **on this machine** (`JobOwner`, not
`JobRemote`: a job on the pool partner is relayed there as before); the
preset section runs `serve video` (or is a `[video/<id>]` section) or
`serve objekt` and has `root`; `job.json` is a plain file inside the
root (no symlink or junction, real path below the root), at most 1 MiB,
with the worker's schema (`gufo.video-job.v1`, `gufo.3d-api.v1`), the
same `id`, a finished `status` (`completed`, `failed`, `cancelled`) and
an `expires_at` not yet reached.

Answers are the worker's: the video status object (`video_api.cpp`
`SnapshotValue` shape) or the stored 3D job object; the file with the
worker's headers, for video with the same single `Range` support (206,
416); content of a failed or cancelled job is 409 `video_not_ready` /
`objekt_not_ready`; a completed job whose result file is gone is 404
(`video_not_found` / `objekt_file_missing`). An answered read closes the
open-job record (`CompleteVideoJob`), like a relayed status read that saw
the end. Logged as `event=job_file_read model=... job=... part=status|
content|preview status=<http>`.

When the folder holds no finished job (no folder, still running,
expired, unreadable): with a worker process present (loaded, loading or
stopping) the read goes to the worker as before; without one the router
answers 404 `video_not_found` / `objekt_not_found` at once, which is what
a reloaded worker would answer (it drops unfinished and expired jobs when
it starts) - without the load.

Why always from the folder and not only when the worker is gone: one path
for every finished read, no race with an eviction between "is it loaded"
and the relay, and a client that polls a finished job does not keep a
large model busy or resident. The worker's in-memory state of a finished
job is exactly what it wrote to `job.json` (written atomically before the
state changes; a `DELETE` removes the folder).

Access is unchanged: the read reaches `FinishedJobReadLocked` only after
the gate (`Gate::Refuse`) passed it, with the same owner check as a
relayed read (a direct video job's owner from the create answer,
`video:<id>`; another user gets 404, admins and the router's own calls
pass) and the area/model rights. 3D reads had and have no per-owner check
in the gate, only the area (unchanged). Music jobs are not affected: they live
only in the worker's memory and were already answered with 404 without a
load. DELETE and every create still go to the worker.

**Making way for a load (2.2.4).** While a cold load of Y waits for a busy
model X (`LoadWaitBook` in `memory.hpp`, kept 120 s after its last plan, so
across the 503 and the client's retry), pool requests of X relayed by the
partner are turned back with `503 pool_busy` (`event=pool_yield_for_load
side=partner`; the partner runs them itself), and this router's own pool
requests of X go to the partner when it has X warm and free right now
(`side=own`). Own requests otherwise still start on X. `/router/status`
counts both in the pool model's `"load_yields"`.

#### Load fairness (2.2.9)

Regie 19.11. 09:57 (.56, 2.2.8): a `minimax-h3` job was put back 12 times
with `memory_busy`, each time after 0-3 min of "running". That time was
waiting, nothing ran: the job's request waited in the pool
(`pool-wait-seconds`, 60 s, while the 27B had requests in flight the
machine was not idle, and the partner most likely was not idle either), then the cold load
waited `--memory-wait-seconds` (60 s) for the busy 27B, then 503 and the
job's 30 s retry. With `sessions` = 2 and many agents the 27B was never
idle: every new agent request started beside the running one.

`router-load-fair-seconds = W` in the busy model's section (e.g. the 27B
on the .56) turns on a hold: while a cold load is **actively** waiting
for that model (its admission planned within the last 5 s,
`LoadWaitBook::WaitingSince`), new own pool requests of the model do not
start on the local worker (`event=load_fair_hold`, decision `wait`
"makes way for a load (load fairness)", counted in `"load_fair_holds"`).
They still go to the partner when it has the model warm and free (2.2.4),
otherwise they wait in the pool. Running requests finish; the model
becomes idle and the waiting load evicts it as any idle holder. While one
of its blockers is held the waiting load does not give up after
`--memory-wait-seconds`.

Bound against the other starvation (the chat): the hold runs in phases
counted from the start of the load's wait (`router::LoadFairHold`): held
for W, free for W, held for W, ... So the model is never held more than W
in a row, and a load that waits longer than W gets its next chance after
another W. The start survives the job's retries (the wait lingers 120 s);
a load that gave up and waits for its retry holds nothing (nobody would
take the memory then). Held time does not count toward the pool's B5
fallback (`pool-wait-seconds`), so a held request still looks for the
partner afterwards.

Cost: once the load got the memory, the held model is evicted; its next
requests go to the partner (pool) or wait for the memory like any cold
load (503 `memory_busy` after `--memory-wait-seconds`). Only pool requests
are held (placement `pool`); a model placed `local` and requests relayed
by the partner (those are turned back anyway) are not. Leave the key off
where an interactive chat must keep its model (the .198).

Other 507s still fail at once: `loading 'X' was stopped because memory ran
low` (the load was aborted) and a worker's own refusal. A model larger than
the machine never gets the passing 507: the planner spawns it alone
(`alone (estimate exceeds the machine)`), except one that is too large by
its measured commit while that commit is not free (2.2.33, below).

#### GPU committed memory counts against the commit (2.2.29)

On Windows (WDDM) the GPU allocations a worker **commits** are charged to
the system commit (RAM + page file), apart from its private bytes; PDH
shows them per process as `GPU Process Memory(*)\Total Committed`. How much
of a model's GPU memory that is differs per model: `inkling-2-mini`'s KV
sessions are committed 1:1 (measured on the .198), dwm holds 4.8 GB
dedicated with 0.3 GB committed, and qwen-image-2.1 (48.6 GB gpu need) and
the 27B load at ~43 GB free commit. Before 2.2.29 the admission check
(`Fits` in `router/memory.cpp`) counted only the host need and the spill
into shared against the free commit. Case: `inkling-2-mini` with 8 sessions
x 32768 logged `fits; need 49.4 GB gpu + 2.3 GB host; ... commit 43.3 GB`,
committed ~44 GB with 42.6 GB free, and was stopped midway by the watchdog
(`memory_abort`, `commit memory critical`).

Now (`MemoryPolicy::gpu_in_commit`, on by default on Windows, off
elsewhere):

- The probe reads each worker's GPU `Total Committed` beside its private
  bytes (`ProcessMemory::gpu_committed`; optional, without the counter
  nothing changes). The memory book learns the peak of private bytes + GPU
  committed per model like its GPU and host peaks (`learned_commit_gb`,
  per layout `commit_gb` in `.memory.json`); `Need()` returns it times
  `--memory-learned-factor` as `MemoryNeed::commit`.
- A load fits the commit when free commit - `--memory-reserve-commit-gb`
  (3 GB) >= max(host need + spill, learned commit). The plan text shows the
  learned value: `need 49.4 GB gpu + 2.3 GB host (commit 48.4 GB); ...`.
  When it does not fit, idle residents are evicted (least recently used
  first) or the load waits, as for GPU or host memory, instead of starting
  and being aborted. A model without a learned commit (first load, or no
  counter) is checked as before; its load teaches the value (also an
  aborted load: `OnAborted` raises it by what was missing).
- The GPU need as such is **not** counted against the commit: that would
  refuse the 27B (40.5 GB need) and qwen-image-2.1 on an empty .198 (42-43
  GB free commit), which run there every day, and it kept qwen-image-2.1
  waiting for 10 minutes on 03.11.
- A resident holds private bytes + GPU committed: an evicted one gives that
  back; a kept one owes only its learned commit minus that (a loaded
  model's GPU memory is no longer owed a second time). A loading resident
  without a learned commit still owes its whole GPU + host need.
- Against the **free** commit right now. Only a learned commit above the
  whole commit limit (- reserve) counts as "larger than the machine" and
  starts alone, guarded by the watchdog; a machine with a large commit
  limit (the .56) is checked against its free commit.
- A learned commit only grows. After lowering `sessions`/`context` (for
  example inkling 8 -> 4 sessions) remove `learned_commit_gb` from the
  model's entry as for a stale peak (see "router-gpu-gb", above), or the
  old peak keeps the model waiting.
- `/router/status`: `policy.gpu_in_commit`; per resident `commit_gb`
  (held), `gpu_committed_gb`, `need_commit_gb` (null until learned).
- Linux has no commit reading: nothing changes there. Tests:
  `TestGpuChargedToCommit`, `TestCommitLearned` in
  `tests/cli/router_memory_test.cpp`.

#### Commit learned against the system, no hopeless start alone (2.2.33)

22.12.2026, .198 (commit limit 53.6 GB, 34-36 GB free without a model): the
27B carried `learned_commit_gb` 63.18, more than the machine can commit at
all, while a load took about 35 GB off the system. Its need (`commit 69.5
GB`) counted as larger than the machine, so every request spawned it
`alone (estimate exceeds the machine)` and the watchdog stopped it 12-16 s
later (`memory_abort`, `memory_abort_busy`): 22 starts and 21 stops that
day, 5 of them within 105 s. Changes:

- **Bounded reading.** Private bytes + GPU `Total Committed` can count the
  same memory twice. The router keeps the system commit in use while no
  worker runs (`memory.commit_idle_used_gb` in `/router/status`; it only
  goes down for 5 s after a worker left, and while a release is pending).
  The sampled workers together hold at most `commit in use now - that
  baseline + 1 GB`; what the sum exceeds this by comes off the GPU
  committed bytes, largest first (`BoundWorkerCommit`). Learned peaks,
  the credit of an eviction and `commit_gb` all use the bounded reading.
- **Repair.** A `learned_commit_gb` above the commit limit is replaced by
  the learned GPU + host peak (`event=memory_commit_repaired`).
- **No start alone without the commit.** A model that would start alone
  because of its commit (learned peak above limit - reserve) starts only
  when the free commit covers its measured peak above
  `--memory-abort-commit-gb`; otherwise it waits like any load for memory
  held outside the router and gets the 507 (`measured commit peak does not
  fit the free commit`), so a pool request goes to the partner. Models
  that start alone for their GPU estimate only (the Wan 2.2 A14B workers,
  which adapt to the free commit) start as before.
- **Complete peaks without the factor.** A complete learned commit peak
  counts as measured, `--memory-reserve-commit-gb` is its headroom;
  `--memory-learned-factor` still applies to a peak in the making or one
  raised by an abort, and to GPU and host needs.
- **Watchdog, first step.** Below 2 GB free commit
  (`MemoryPolicy::relieve_commit`) with a worker loading or busy, the idle
  resident holding the most commit is stopped (`event=memory_evict ...
  commit memory low`). The order below `--memory-abort-commit-gb` is
  unchanged: newest load, then idle, then the largest busy worker.

A router started with an empty `.memory.json` (a test router) has no
learned commit and admits a first load on its host need alone; copy the
production file for tests on a machine that is short of commit. Tests:
`TestBoundWorkerCommit`, `TestRepairCommit`, `TestAloneNeedsMeasuredCommit`,
`TestCompleteCommitWithoutFactor`, `TestResidencyBoundsLearnedCommit`,
`TestCommitWatchdog` in `tests/cli/router_memory_test.cpp`.

#### Commit beside a model spawned alone (2.2.17)

Once a worker runs alone, the router has nothing left to give: the
watchdog only stops loads and idle workers (`commit memory critical ...
(nothing idle to stop)`), and the memory a job takes inside a running
worker is decided by the worker. On the Strix Halo APU every device
allocation is charged to the Windows commit, also while the DXGI budget
still shows room, so the Wan 2.2 A14B workers (Fun VACE and I2V) count
the free commit in their own residency checks:

- The room they count on (`free_gib` in `event=resident_check`,
  `experts_resident`, `job_memory_*`) is the device reading capped by the
  free commit less 3 GB (`VaceCommitCappedFree`,
  `kVaceCommitMarginBytes`); `commit_free_gib` is logged beside it. Linux
  has no commit reading and keeps the device reading.
- Both experts stay resident only when experts + the largest job phase
  + 1.5 GB fit in that room; before a job beside resident experts the
  largest phase (umT5 8.6 GB, VAE 4.5, sampling ~5-6) + 1.5 GB must fit,
  otherwise the experts are released first
  (`experts_released reason=low_memory_before_job`) and the worker runs
  one expert at a time from then on (as for short device memory since
  2.2.6). 22.11. 19:12 (47.8 GB device, ~36-40 GB commit free): one at a
  time instead of 35.3 GB resident; 23.11. 07:18 (10.4 GB device, ~9 GB
  commit free): experts released before umT5.
- Cost on the .198: each job loads its two experts again (one after the
  other) instead of reusing them. The .56 (enough commit) keeps them.
- The per-model drain above keeps the partner's jobs of such a model off
  the machine entirely.

### Lifecycle

A worker spawns on the first request for its model; requests for the same
model queue behind readiness, which is the worker's `/health` answering
200 (anything else, including a refused connection, means still loading). A
worker becomes unloadable
`--sleep-idle-seconds` after its last activity, measured from both
request start and request end, including full SSE streams and open
WebSocket sessions; unload is SIGTERM followed by SIGKILL after a 10
second grace. At `--models-max` the least-recently-active unloadable
worker is evicted for a new load; when every worker is busy, the
new-model request waits in a FIFO queue for the next freed slot instead
of being refused. Workers set `PR_SET_PDEATHSIG`, so they die with the
router even after an unclean exit.

| Condition | Behavior |
| --- | --- |
| Bad preset (unknown key, bad value, duplicate id, reserved key) | Startup abort, exit 2, section-prefixed parser message |
| Worker load fails (non-zero exit) | Held requests 502 `upstream_unavailable`, model unloaded, next request retries |
| Worker dies mid-request | Streams close as with today's `serve` crash; model unloaded |
| `--models-max` reached, nothing unloadable | New-model requests queued FIFO for the next freed slot |
| Cold load (queue + spawn + readiness) exceeds `--load-timeout-seconds` | Held and queued requests 504 `load_timeout`, worker killed, model unloaded, next request retries |
| `--memory-guard`: the load needs memory that another model holds while it is busy or loading, for `--memory-wait-seconds` (60) | 503 `memory_busy` with `Retry-After: 30`; `error.retry_after_s`, `error.blocked_by` ("id (busy)", comma separated) and `error.model`; the busy model is never stopped. An idle holder is evicted as before. Jobs and ComfyUI prompts: see [Memory busy](#memory-busy-223) |
| `--memory-guard`: the memory is held outside the router for 45 s | 507 `insufficient_memory` (also for router-exclusive models since 2.2.3) |
| Idle timeout / eviction | Drain-then-kill; no in-flight request is ever cut |
| GPU `device_lost` in a worker | Existing worker exit path; the router treats it as death |

On `SIGINT`/`SIGTERM` the front stops accepting, refuses new loads, keeps
proxying loaded models while in-flight work drains for up to 10 seconds,
then terminates every worker and exits 0.

### Remote models

A `[remote/<model-id>]` section names a model that another gufo router
(1.2 or newer, for the async music routes) serves under the same id, for
example a second machine on a direct cable. The local router starts
nothing for it: it relays the requests and leaves loading, unloading and
memory to the remote router.

```ini
[remote/qwen-image-2.1]
url = http://10.100.0.56:8081
modality = image
api-key-env = GUFO_REMOTE56_KEY
connect-timeout-seconds = 3
gpu-slot = studio56
busy-check-url = http://10.100.0.56:8085/queue
queue-timeout-seconds = 900
max-request-bytes = 67108864
```

| Key | Meaning |
| --- | --- |
| `url` | `http://<IPv4>:<port>` of the remote router; no host names, https or path. Required |
| `modality` | `llm`, `image`, `video`, `tts`, `asr`, `embedding` or `omni`, as `/v1/models` lists it. Required |
| `api-key-env` | Environment variable with a bearer key for a 1.x remote router (those had `--api-key`); sent as `Authorization: Bearer`. Unset variable: exit 2. A 2.0.3+ partner is reached with the shared pool secret (`[router] pool-secret-env`) instead |
| `connect-timeout-seconds` | Connect bound (default 3, 1..300) |
| `head-timeout-seconds` | Response-head deadline after the request is sent (default 0 = none) |
| `gpu-slot` | Remote models sharing the name run one GPU-starting request at a time |
| `queue-timeout-seconds` | Longest wait for the slot and the busy check (default 900) |
| `pool-wait-seconds` | placement = pool: longest wait on the partner before a request this router can run falls back here (default 60) |
| `pool-accept-remote` | `false`: this router starts with the model drained for the partner (its relayed POSTs get 503 `pool_busy`, it runs them itself); own requests stay. Default `true`; `POST /router/pool/drain {"model"}` switches it at runtime (2.2.17) |
| `busy-check-url` | Optional `http://<IPv4>:<port>/path` (a ComfyUI `/queue`); wait while it reports running or pending work |
| `max-request-bytes` | 413 `request_too_large` above this body size |

The router refuses to start (exit 2) unless `--remote-allow` covers every
`url` and `busy-check-url`: comma-separated IPv4 addresses or
`a.b.c.d/n` ranges, each with an optional `:port`, or `*`; the default is
empty. Router hints (`router-*`), worker options, `api-key` and
`remote-model`/`served-model-name` are rejected in remote sections; the
id must be the same on both routers.

- Requests resolve to the model as in the table above and relay with the
  body unchanged; the client's `Authorization` is never forwarded. Video
  and async music job ids are recorded, so status, content and DELETE
  reads route back. Previews (`/v1/previews/...`) and `/models/load|unload`
  go to the remote router; the ComfyUI API and the job API use remote
  models like local ones. ComfyUI `/free` stays local.
- A remote model is always `unloaded` locally: it never counts for
  `--models-max`, LRU, idle unload, the memory guard or `memory.json`, and
  `--autoload` skips it. `/v1/models` lists it with `"remote": {"url",
  "reachable"}`, empty args and the state the remote last listed.
- A background probe asks every remote router for `GET /v1/models` every
  5 s (2 s bound). A failed connect or probe answers further requests
  with 503 `remote_unavailable` and `Retry-After: 30` at once until a probe
  works again; nothing local restarts.
- With `gpu-slot`, every POST (and `/models/load`) waits for the slot in
  arrival order; a video or async music job keeps it until it ends (the
  probe polls its status). After `queue-timeout-seconds` the answer is 503
  `remote_busy`. With `busy-check-url` the request also waits while that
  queue is busy; an unreachable check counts as free.
- WebSocket routes (`/v1/realtime`, `/v1/audio/speech/stream`) answer 501
  `remote_websocket_unsupported`.
- Two routers may name each other (load sharing both ways). Every relay
  (requests, previews, `/models/load|unload`, probes, job polls) carries
  `X-Gufo-Forwarded: <router id>` (random per process, shown as
  `remote.router_id` in `/router/status`). A request that arrives with this
  header and names a model that is remote here as well is not relayed again:
  it gets 508 `remote_loop`; local models serve it normally. A client that
  sets the header itself only refuses its own relay. Probes mark ids the
  other router lists as remote: `/v1/models` shows them unloaded with
  `"remote": {"loop": true}` and `/router/status` lists them as `remote`.
- `GET /router/status` adds a `remote` block: routers (reachable, error,
  last check, model states), models (url, busy, gpu slot, placement),
  relays in flight, gpu slots (holder, waiting), jobs holding a slot and
  the last busy-check answers.

#### Switching a model between local and remote

A local section and a `[remote/<id>]` section with the same id make the
model *switchable*: it can run here or on the other router, and
`POST /router/placement` moves it while the router keeps running. In the
remote section `modality` may be left out (it must match the local one
when given) and `placement` sets the start value:

```ini
[llm/qwen3.8-27b]
model = models/qwen3.8-27b.gguf

[remote/qwen3.8-27b]
url = http://10.100.0.56:8081
api-key-env = GUFO_REMOTE56_KEY
gpu-slot = studio56
placement = local        # local (default) | remote
```

```sh
curl -X POST http://127.0.0.1:8081/router/placement \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.8-27b", "placement": "remote"}'
curl -X POST http://127.0.0.1:8081/router/placement -d '{"all": "local"}'
curl http://127.0.0.1:8081/router/placement      # current placements
```

The answer lists every switchable model (`placement`, `local_status`,
`local_busy`, `remote_busy`, `remote_url`, `remote_reachable`) and the
ids that `changed`. Errors: 400 `invalid_placement`, 404
`model_not_found`, 409 `not_switchable`. The endpoint is protected like
`/models/load`: with `[router] auth = lan|all` only an admin (or the
machine itself with `auth-loopback = admin`) may post it; see
[Users and access](#users-and-access).

- New requests follow the placement at once. Nothing running is cut off:
  local requests, WebSockets and jobs finish on the local worker, relays
  finish on the remote router.
- Moved to `remote`: once no local request, socket or job has been open
  for 2 s, the supervision tick unloads the local worker (a worker that
  is still loading finishes its load first). Relays to the other router
  never count as local work.
- Moved to `local`: the model loads on the next request as usual
  (`--autoload` only loads switchable models that start `local`).
- Video and async music job reads (status, content, DELETE) and job
  previews follow the job to where it was created, whatever the
  placement is now.
- While a model is `remote`, everything above applies: gpu slot, busy
  check, 503 `remote_unavailable`, 508 `remote_loop` (a relayed request
  for a model that is `remote` here as well). `/v1/models` shows
  `"switchable": true`, `"placement"` and `"remote_url"`; the `remote`
  block (which other routers read as "relayed here") appears only while
  the placement is `remote`.
- Switchable models count for the memory guard and `memory.json` like
  local ones. The placement is not saved: after a restart the preset's
  `placement` applies again.

### Users and access

Since 2.0.3 the router front can require a login (gufo-studio-windows
only; upstream gufo has no authentication). Everything lives in the
preset's optional `[router]` section and is off by default, so an
existing preset behaves exactly as before.

```ini
[router]
auth            = off        # off | lan | all
auth-loopback   = admin      # admin | login
users-file      = nutzer\nutzer.json
pool-secret-env = GUFO_POOL_SECRET
```

| Key | Default | Meaning |
| --- | --- | --- |
| `auth` | `off` | `off`: everyone may use everything (today's behaviour); the users API and `/verwaltung/` answer from `127.0.0.1` only. `lan`: `127.0.0.1` is admin (see `auth-loopback`), everyone else logs in. `all`: the machine itself logs in too (strangers at the keyboard). |
| `auth-loopback` | `admin` | With `auth = lan`: whether `127.0.0.1`/`::1` counts as the admin `lokal` without a login (`admin`) or must log in like the LAN (`login`). With `admin` the users API and `/verwaltung/` are open from `127.0.0.1` without a login (emergency path: a forgotten admin password is reset at the machine); with `login` they need an admin session like everything else, and the emergency path is the preset (set `auth-loopback = admin`, restart). |
| `users-file` | `nutzer\nutzer.json` next to the preset | The users file; a relative path resolves against the preset's directory. `nutzer\filter-woerter.txt` and `nutzer\zugriff.log` live beside it. |
| `csrf-allow-origins` | none | Comma list of origins (`http://host:port`) whose pages may make browser writes besides this router's own address: pages served from another port of this machine (8096, 8090) and reverse proxies that rewrite `Host`. Spelling is normalised (case, default port, trailing slash). |
| `pool-secret-env` | none | Environment variable holding the secret both routers share. Every router-to-router call (model probe, relay, capabilities, job relay, `/router/pool/pull`) carries it as `X-Gufo-Pool-Key`; a request with a wrong or missing key is answered `401 pool_key_invalid`, which the partner's probe reports as unreachable (the B5 fallback then runs the work locally). Set the same value in both presets and both environments. |
| `proxy-login` | `off` | `on`: a trusted sign-in proxy in front of the router names the signed-in person in request headers, and accounts can be linked to it (2.2.33, see [Proxy login](#proxy-login-2233)). Needs `auth = lan` or `all` and a key. |
| `proxy-login-key-env` | none | Environment variable holding the key the proxy sends with every request, at least 32 characters. Missing or shorter: proxy login stays off and the router warns at start. Never written to the preset or a log. |
| `proxy-login-key-file` | none | Instead of the environment: a file whose first line is the key (a relative path resolves against the preset's directory). Excludes `proxy-login-key-env`. |
| `proxy-login-peers` | `127.0.0.1,::1` | The addresses the proxy connects from (the direct TCP sender, never a forwarded-for header). Only they are believed, and only with the key. |
| `proxy-login-user-header` | `X-Auth-Request-User` | The header with the person's identifier. |
| `proxy-login-email-header` | `X-Auth-Request-Email` | The header with the person's address (shown masked, never used to match). |
| `proxy-login-key-header` | `X-Gufo-Proxy-Key` | The header with the key. |
| `proxy-login-logout-url` | none | An `http(s)` address the pages go on to after a logout of a person the proxy signed in (the proxy's own sign-out); without it the proxy signs the browser in again at once. |
| `proxy-login-admins` | `off` | `off`: accounts of the role `admin` are left out of the proxy login and always need the gufo password or an API token, so a lost proxy key opens no admin account. `on`: a linked admin is signed in like everyone else. |
| `proxy-login-provider-name` | none | What the pages call the sign-in service (1-40 characters, no markup), for example in "use another ... account". Without it the pages use a neutral wording. |
| `proxy-login-auto-create` | `off` | `on`: a sign-in the proxy names that is linked to no account gets an account made (no password, the role and rights below); see "Automatic accounts". Needs `proxy-login = on`. |
| `proxy-login-auto-role` | `nutzer` | The role of an automatic account. Only `nutzer` is accepted; `admin` (or any other value) is a preset error. |
| `proxy-login-auto-areas` | `text` | Comma list of the areas an automatic account may use. |
| `proxy-login-auto-models` | every model | Comma list of the model ids an automatic account may use. |
| `proxy-login-auto-daily-limit` | `20` | Media jobs per day of an automatic account (0 = no limit). |
| `proxy-login-auto-pool` | `off` | `on`: an automatic account may send work to the pool partner. |
| `proxy-login-auto-per-hour`, `proxy-login-auto-per-day` | `3`, `10` | How many automatic accounts may be made per hour and per day (0 = no limit). |
| `pool-partner-cooldown-seconds` | `300` | placement = pool (2.2.33): after the partner refused to load a model (`507 insufficient_memory` of its admission), unpinned requests of that model stay on this machine this many seconds (`0` = no cooldown, 0..86400); the refused request itself runs here either way. See [Pool failures](#pool-failures-after-1424), "The partner refuses the load". A router older than 2.2.33 refuses the key at start. |
| `mcp` | `on` | The MCP endpoint `POST /mcp` (2.1, see [MCP endpoint](#mcp-endpoint-post-mcp)); `off` answers it `404`. |
| `mcp-inline-mb` | `4` | Whole MiB up to which the MCP tool `ablage_lesen` embeds an image or audio file as base64 on request (`0` = links only); a call's `max_bytes` can lower it, never raise it. |
| `translate-model` | `qwen3.8-27b` | The translation model of `POST /v1/translate` and `gufo.translate_user` / `translate_answer` when the request names none (see [Translation layer](#translation-layer-gufotranslate_-post-v1translate-2230)). |

Order per request: free paths (`/health`, `/ready`, `/login/` and its
files, `/gemeinsam/` files, the favicons) are served to anyone. Then the
router's own calls (jobs runner, figure check, ComfyUI adapter: a 256-bit
per-process key, whatever address `--host` makes them arrive from), the
partner (pool key: without `X-Gufo-User` it is the partner router
itself, trusted for work, jobs, `/router/pool/pull` and status but no
admin: the users API answers it `404`, model control and bulk delete
`403`; with `X-Gufo-User`, the relayed user),
`Authorization: Bearer gufo_...` (API tokens), the `gufo_sitzung` cookie (HttpOnly,
SameSite=Lax, 12 h; "stay signed in" 30 days, stored hashed in the users
file so it survives a restart), then the sign-in proxy's headers when
they name a linked account ([Proxy login](#proxy-login-2233)), and
finally loopback as admin. Anything
else gets `401 not_authenticated` (JSON) or, for a page, `302` to
`/login/?zurueck=<page>`. A bearer that does not match any token is `401
invalid_token`; a bearer value without the `gufo_` prefix (an SDK's
placeholder key such as `LLAMA_API_KEY`) sent from `127.0.0.1`/`::1`
counts as no header at all (2.0.4: the machine's own programs stay
loopback admin, the log line carries `bearer_ignored=1`), from any other
address it is `401 invalid_token` as well. After 5 failed logins from one
address within a minute that address waits 60 s (`429
too_many_attempts`, `Retry-After`).

Roles: `admin` (everything, including the users API, model load/unload,
`POST /router/placement`, `/router/pool/pull` and every job), `nutzer`
(the enabled areas, own jobs only) and `dienst` (programs: tokens only,
no password login, rights like `nutzer`). Rights per user, all optional:

| Field | Default | Effect |
| --- | --- | --- |
| `bereiche` | all | Subset of `text`, `bild`, `video`, `stimme`, `musik`, `3d`, `ablage`, `pool`, `status`. A request outside the user's areas is `403 forbidden` ("Bereich bild ist für diesen Nutzer nicht freigegeben"); a page of a closed area is a small 403 page. |
| `modelle` | all | Allowed model ids; another model is `403 model_forbidden`. |
| `filter` | role (admin off, others on) | Word block on the prompt and negative prompt of `/v1/images/*`, `/v1/videos*` and the ComfyUI `/prompt` graph (JSON and multipart), and since 2.0.5 on the user texts of a chat (`POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`: `prompt`, the last `user` message of `messages` and the last `user` item of `input`, as a string or `text` parts; earlier turns, system and assistant texts are not read, so a refused question left in the history does not block the next one), and since 2.1.8 (decision e48) on music (`POST /v1/audio/music`: `tags`, `prompt`, `style`, `caption`, `lyrics`) and speech (`POST /v1/audio/speech`: `input`, `instructions`), each a string or an array of strings, direct or wrapped in a `POST /v1/jobs` (so the MCP tools `musik` and `stimme` too); voice names, reference audio and other fields are not read: `400 content_filtered`, logged `abgelehnt:content_filtered`, before any stream starts. Since 2.1.8 the list lives in `nutzer\filter.json` (per word `aktiv`, `geaendert_ms`, `von`; deleted words stay as tombstones) and is maintained on `/verwaltung/` through `GET/PUT /router/filter` (see the word list section below); `nutzer\filter-woerter.txt` stays as a mirror of the active words, one entry per line, `*` at the end matches word forms. A first start without `filter.json` takes the text file over; a default list (~28 words, de/en) is written when neither file exists; a hand edit of the text file is still picked up without a restart (as a change of this machine). |
| `tageslimit` | 0 (unlimited) | Media jobs per UTC day, videos count twice: `429 daily_limit`. Since 2.1.8 (decision e47) only media count: `POST` on `/v1/images/*` (generation, edits, upscale), `/v1/videos*`, `/v1/audio/speech`, `/v1/audio/convert`, `/v1/audio/separate`, `/v1/audio/music`, `/v1/audio/foley`, `/v1/3d/*`, the ComfyUI `/prompt` graph and a `POST /v1/jobs` wrapping one of them (also the MCP media tools). Chat and text (`/v1/chat/completions`, `/v1/completions`, `/completion`, `/v1/responses`, `/v1/messages`, embeddings, rerank, `/v1/systemone`, the MCP `chat` tool) and speech recognition (`/v1/audio/transcriptions`) never count and still pass once the limit is reached. Counted in memory (a restart resets it). |
| `pool` | true | `false` pins the user's requests to this machine (`X-Gufo-Pool: local`); a job submitted so is marked `pin_local` (view `"pinned": "local"`), runs here only, is never handed to the partner and is refused `400 pool_not_allowed` when only the partner could run it. |

Areas by endpoint: text = chat, completions, responses, messages,
embeddings, rerank, realtime, `/v1/figuren`, `POST /v1/systemone` (it loads
its JSON `model`: the model list applies; not counted since 2.1.8); bild = `/v1/images/*`,
`/v1/vision/*` and the ComfyUI adapter (`/prompt`, `/upload/*`, `/history`, `/view`, `/ws`,
...); video = `/v1/videos*`; stimme = speech, transcriptions, convert,
voices, separate, isolate; musik = `/v1/audio/music*`, `/v1/audio/foley`; 3d =
`/v1/3d/*`; ablage = `/v1/jobs*`; `/v1/previews/*` needs bild or video.
`GET /v1/models`, `/router/status`, `/router/capabilities`, `GET
/router/placement`, `/v1/names` and `GET /v1/systemone` are open to every signed-in user (the
pages need them); `pool` and `status` gate the pages of those names
(`/pool/`, `/speicher/`, `/status/`, ...). Two of them say less to a
`nutzer` or `dienst` than to an admin or the machine itself (2.0.5):
`GET /v1/models` leaves the worker command lines out (`status.args`,
paths on this machine), and `GET /router/status` keeps in
`pool_queue.pulling`, `pool_queue.pushed_active`, `remote.jobs` and
`async_jobs` only the caller's own jobs (counts and everything else stay).

`GET /router/status` `"async_jobs"` (2.2.5): the worker jobs open on this
machine (video, async music, 3D) as `{"<id>": {"model", "kind":
"video"|"music"|"3d"}}`, whoever created them: a direct `POST /v1/videos`
(ComfyUI adapter, pages), a pool relay from the partner, or the job API
(then a `/v1/jobs` entry carries the same id as `video_id` / `music_id`).
The pool page counts the ones no job lists.

Jobs belong to a user: the job API stamps `metadata.nutzer` from
`X-Gufo-User` (set by the gate on every request it lets through; a
client's own copy is dropped), a job's inner request is checked like a
direct one (area, model, filter, limit; a `body_base64` multipart body is
decoded for that), `GET /v1/jobs` lists only the user's jobs, a read,
file, patch or delete of another user's job is `404`, bulk delete is
admin only. Admins see everything. Relayed and pulled requests carry
`X-Gufo-User` and `X-Gufo-Rights` (`rolle=...;bereiche=...;modelle=...;
filter=...;tageslimit=...;pool=...`) set by the entry router; the partner
trusts the rights when the pool key is valid (no second copy of the users
file), stores a job it takes under that user, and applies the own-jobs
rule to the relayed user's job requests itself (a relayed `nutzer` sees,
cancels or deletes only its own jobs there too; a relayed `admin` sees
all). The entry router's own jobs runner runs each job as its owner (the
job header). A `webhook_url` in a job is for admin, `dienst` and the
machine itself: a `nutzer` gets `403 webhook_not_allowed` (2.0.5; the
router would otherwise call any address of `--jobs-webhook-allow` for
it). A router started with `--jobs-webhook-allow` but without
`--jobs-webhook-secret` logs `event=jobs_webhook_unsigned` at start:
receivers cannot verify such calls.

Endpoints (JSON):

| Endpoint | Who | What |
| --- | --- | --- |
| `GET /router/me` | anyone | `{auth, name, rolle, quelle, bereiche, modelle, filter, tageslimit, pool, verwaltung, setup, setup_api, proxy_login, konto_loeschen}` (`konto_loeschen` since 2.2.35: `{moeglich, passwort, letzter_admin, partner}`, see [Account deletion](#account-deletion-2235)); `401` with `setup: true` while no admin exists. `setup_api: true` says the router knows `/router/setup/*` (2.1), so a `404` there means "hidden", not "too old". `proxy_login` (2.2.33, also in the `401` body) is `{aktiv}` and, when on, `{verknuepft, email, seit, admins, kopfzeilen, kopfzeilen_email, kopfzeilen_konto, admin_ausgenommen, sitzung, abmelden_url}`, see [Proxy login](#proxy-login-2233). |
| `POST /login` | anyone | `{"name", "passwort", "bleiben"}` -> `200` + `Set-Cookie`, `401 login_failed`, `403 login_not_allowed` (dienst), `429 too_many_attempts`. |
| `POST /logout` | anyone | Ends the session, clears the cookie. With proxy login the answer carries `"weiter": <proxy-login-logout-url>` when the proxy would sign the browser in again. |
| `POST/DELETE /router/me/verknuepfung` | a signed-in account | Links the own account to the identity the sign-in proxy names on this request, or removes the link (2.2.33, [Proxy login](#proxy-login-2233)). |
| `DELETE /router/users/<name>/verknuepfung` | loopback or admin | Removes an account's link; `404 not_linked`. |
| `POST /router/pool/verknuepfungen` | the pool partner (pool key, no relayed user), else `404` | The link exchange between the partners (2.2.33). |
| `POST /router/verknuepfung/aufloesen` | a program on this machine (not forwarded), else `404` | `{"kennung"}` -> `{linked, name, rolle, gesperrt, anmeldung}` (2.2.33). |
| `GET /router/partner/status`, `GET /router/partner/capabilities` | any signed-in user | The partner router's own `/router/status` / `/router/capabilities`, fetched over the pool link with the pool key (3 s) and passed through as it came (status code, JSON); `503 remote_unavailable` without a partner or when it does not answer (2.0.4: the pages read the partner this way when a browser cannot reach it directly: https, a cookie of another site, a closed port). |
| `GET /router/partner/jobs?status=…` | area `ablage` | The partner's `/v1/jobs` list with the same query, passed through; a `nutzer` sees its own jobs in it, an admin all. |
| `POST /router/me/passwort` | signed-in admin or nutzer | `{"alt", "neu"}` (2.0.4): checks the current password, sets the new one (same rules as the users API, at least 4 characters), ends the account's other sessions (this one stays, a remembered one is written again), logs `passwort_geaendert`. `403 wrong_password` (counts as a failed login), `400 invalid_password`, `403 no_account` for loopback/partner, `403 password_change_not_allowed` for `dienst`; the CSRF rule applies like to every browser write. The pages offer it as "Passwort ändern" beside "Abmelden". |
| `GET/DELETE /router/me/chats`, `GET/PUT/DELETE /router/me/chats/<id>` | a signed-in account (any role) | The chat history of the own account (2.1.8, decision e51). `GET` lists `{konto, chats: [{id, titel, modell, zeit, bytes}] (newest `zeit` first), max: 100, max_bytes: 2097152, max_bild_bytes: 262144}`; `PUT …/<id>` stores a conversation (a JSON object as the /chat/ page keeps it; `id` 1-64 of `A-Z a-z 0-9 _ -`) and answers `{ok, id, entfernt: [ids]}`: at most 100 per account, the oldest `zeit` go; `GET …/<id>` returns it, `DELETE …/<id>` removes one, `DELETE /router/me/chats` all (logged `chats_geloescht:<n>`). Files: `nutzer\chats\<konto>\<id>.json` plus `index.json` (rebuilt from the files when missing). A conversation is at most 2 MB (`413 chat_too_large`); the page stores image data up to 256 KB per image with the conversation and only a placeholder `[Bild]` for larger ones, so big pictures are never kept twice. Only the own account: another user's id is `404 chat_not_found`, admins see only their own. Loopback as admin, `auth = off`, the router itself and the pool partner have no account: `403 no_account` (the page then keeps the browser's localStorage). Nothing goes to the pool partner: each router keeps its own accounts' chats. `400 invalid_id`, `400 invalid_request` (no JSON object), `405`; the CSRF rule applies like to every browser write. |
| `POST /router/me/loeschen` | a signed-in account (admin or nutzer) | Deletes the own account with its chats, sessions, link, jobs and results, here and on the pool partner (2.2.35, see [Account deletion](#account-deletion-2235)). `{"bestaetigung": "<own name>", "passwort": "..."}` -> `{ok, geloescht, entfernt: {chats, auftraege, auftraege_abgebrochen, comfy}, partner: "erledigt"|"offen"|"kein_partner", weiter}` + a cleared cookie. |
| `POST /router/pool/konto-loeschen` | the pool partner (pool key, no relayed user), else `404` | The partner's account deletions (2.2.35). |
| `GET /router/filter` | loopback or admin (another user `403`) | The word list (2.1.8): `{woerter (active), eintraege: [{wort, aktiv, geaendert_ms, von}], geloescht, kommentare, max: 500, rechner, datei, abgleich: {partner, offen, zuletzt_ok_ms, zuletzt_versuch_ms, fehler}}`. |
| `PUT /router/filter` | loopback or admin | `{"woerter": [...]}` (or `{"text": "one word per line"}`): the new active list. Empty lines and `#` lines are skipped; a word has no space, no control character, `*` only at the end, at most 100 bytes; at most 500 words (`400 invalid_word` naming the line). New words become active, missing ones tombstones, stamped now by this router; `filter.json` is written atomically (temporary file + rename) after a backup `filter.json.bak-<time>` (the last 10 stay), the text mirror is rewritten, the list is in force at once (no restart), the access log gets `filter_geaendert:+<new>-<removed>`, and the change goes to the pool partner at once. JSON only (`415`), CSRF rule as for every browser write. |
| `POST /router/filter/pruefen` | loopback or admin | `{"text"}` -> `{gesperrt, wort}`: whether this prompt would be blocked and by which entry. |
| `POST /router/pool/filter` | the pool partner (pool key, no relayed user), else `404` | The word list exchange between the partners (2.1.8): `{rechner, voll, eintraege: {wort: {aktiv, geaendert_ms, von}}}`; the receiver merges (per word the newer entry) and answers `{ok, rechner, uebernommen, eintraege}`: on `voll` its whole merged list, on a push the entries of the pushed words that are newer there. |
| `GET/POST /router/users` | loopback or admin | List (no hashes) / create `{"name", "rolle", "passwort", "rechte"}`. Per user since 2.2.33 `verknuepft` and `extern: [{anbieter, email (masked), seit}]`, never the identifier; the list also carries `proxy_login` (on here), `proxy_login_admins` and `verknuepfung_abgleich` (state of the link exchange). |
| `GET/PUT/DELETE /router/users/<name>` | loopback or admin | Read / change `{rolle, rechte, passwort, gesperrt}` / block; `?loeschen=1` removes the user. |
| `POST /router/users/<name>/tokens` | loopback or admin | `{"name", "tage"}` -> the token `gufo_<64 hex>` once; only its SHA-256 is stored. |
| `DELETE /router/users/<name>/tokens/<token>` | loopback or admin | Revokes the token. |
| `GET /router/zugriff?n=N` | loopback or admin | Last N lines of the access log. |

Everyone else gets `404` on the users API and on `/verwaltung/`, so the
pages are invisible from outside. Writes to the users API must come as
`application/json` (`415 json_required`). Every request that changes
something (not GET/HEAD) from a browser identity, a cookie session or
loopback-as-admin, must come from this router's own pages:
`Sec-Fetch-Site: cross-site`, or an `Origin` that is not exactly the
`Host` header (scheme, host and port: the router's scheme is `http`
unless a proxy says `X-Forwarded-Proto: https`, and the `Host` is read
with that scheme so a TLS proxy's `Host: host:443` matches
`https://host`; pages on another port of this machine need
`csrf-allow-origins`, and the router logs `event=auth
csrf_allow_origins=0` at start when the list is empty) and not in
`csrf-allow-origins`, is `403 csrf_rejected` on any endpoint (users
API, model control, generation, jobs), so a web page opened on the
router machine cannot act through the
loopback admin path or a signed-in session; tokens, the partner and the
router's own calls are no browsers and pass. With `auth = off` the same
rule guards loopback writes to the users API, `/router/zugriff`,
`/models/*`, `POST /router/placement` and `/router/pool/pull` (the
stage in which the first admin is created). The names `lokal` (the
router itself, loopback) and `partner` (the partner router) are
reserved: `400 name_reserved` on creation; a users file from before
that still loads, such an account is blocked with a warning unless no
other admin would be left (then the first such admin is kept,
`action=kept`). The
router itself, loopback-as-admin and the partner router name no user:
a job they submit has no owner, their prompts and videos are not
remembered (open to everyone).
With `auth = off` the gate still drops a client's `X-Gufo-User`,
`X-Gufo-Rights`, `X-Gufo-Internal` and `X-Gufo-Pool-Key` headers (not
the partner's, which carry a checked pool key).

ComfyUI graphs (`POST /prompt`) are resolved to the adapter's tasks
before they run: each task is checked like a direct request (its area
and model, the word filter on every text the plan carries: image, video
and foley prompts, speech texts and instructions, dialogue lines, music
tags and lyrics, and as the floor every string of the graph) and all of
them count against the daily limit (videos twice; every task of a graph is media). A client-chosen
`prompt_id` that belongs to another user's history entry is `409
prompt_id_taken` for everyone, admins included; the id is taken for the
submitter once every other check passed (a refused submit reserves
nothing), shared by that user's requests in flight, confirmed by the
adapter's answer that carries it and given back otherwise (another id,
a refusal, an exception). The first owner of an id keeps it. `/props`,
`/sdapi/v1/loras`, `/v1/slots` and `/slots` load the model they name
(`?model=`) and count as work of that model's area (text, bild, text);
without a model the router answers `400 missing_model` as before. Beyond the job store the
gate remembers for a day who submitted each ComfyUI prompt and each
direct video job (from the answers, in memory, up to 20 000 entries:
beyond that, confirmed owners older than an hour go first, reservations
and fresh owners never, so the table may grow past the limit for a
while): `GET /history` shows a
user its own prompts, `POST /history` deletes only its own,
`/v1/videos/<id>[/content]` and the job files a `POST /v1/videos/concat`
names answer `404` for another user's; an id the gate never saw (before
a restart, or created by the router itself) is open. `GET /view` (2.0.5)
asks the ComfyUI adapter which finished prompt lists the file in its
outputs (`history.json`, by filename, subfolder and type) and answers
`404` unless that prompt's owner is the caller; a file no history entry
names (an upload, a file of a deleted entry) stays open, and a prompt
whose owner the gate never saw (before a restart) is closed to users
like its history entry. Idempotency keys are per owner. The users file (`{"version": 1,
"nutzer": [...]}`) holds per user the name, role, PBKDF2-SHA256 hash
(600 000 rounds, 16-byte salt), rights, token hashes with name and
expiry, remembered session hashes, timestamps and `gesperrt`, and since
2.2.33 the optional `extern` list (linked sign-in identities, see
[Proxy login](#proxy-login-2233)); it is
written whole after every change (temporary file + rename). Files from
older builds without some fields load with defaults. The access log
`nutzer\zugriff.log` has one tab-separated line per login, refusal and
generation request (UTC time, user, address, method and path, model,
result) and never a prompt; it rotates daily to `zugriff-<day>.log` and
keeps 30 days.

First setup: with `auth = lan` and no admin in the file the LAN gets the
login page with the hint "no admin yet"; create the first admin from the
machine itself (`/verwaltung/` on `http://127.0.0.1:<port>/` or `POST
/router/users`), then create the users and the `dienst` tokens for the
film pipeline and the watchdogs, set the pool secret on both machines and
switch `auth` on in both presets. Stages: `off` (today), `lan`, `all`;
TLS stays a reverse proxy's job.

Pages: `/login/`, `/verwaltung/` (users, rights, passwords, tokens, log;
de/en, dark mode) and `gemeinsam/anmeldung.js`, which every page loads
after `sprache.js`: it reads `/router/me`, shows the name and "Abmelden",
hides tiles and menu entries of closed areas and goes to `/login/` on
`401`. Since 2.2.35 it also sends every request to this router with
`redirect: "manual"`: a redirect answer (the sign-in proxy sends one when
its own session ran out) is an `opaqueredirect` that the page answers with
`location.reload()`, so the proxy signs the browser in again instead of
the page showing a network or JSON error. A second redirect within 10
seconds is handed to the page as it is (no reload loop). Requests to the
pool partner's address and requests that set `redirect` themselves are
left alone; `EventSource` and `WebSocket` cannot see redirects and are not
covered.

### Account deletion (2.2.35)

A signed-in account deletes itself: `POST /router/me/loeschen`. The pages
offer it as "Konto löschen" beside "Abmelden" with a dialog of their own
(no browser `confirm`). Only the own account, never another one; an admin
deletes other accounts in the users API as before.

| Answer | When |
| --- | --- |
| `200 {ok, geloescht, entfernt, partner, weiter}` | Deleted. The answer clears the session cookie. `weiter`: the sign-in proxy's sign-out (`proxy-login-logout-url`), when the account came through the proxy, so it does not sign the browser in again. |
| `400 confirmation_mismatch` | `bestaetigung` is not the account's own name (case and spaces around it do not matter). |
| `403 wrong_password` | The account has a password and `passwort` is missing or wrong (counts as a failed login: `429 too_many_attempts` after five a minute). An automatic account without a password confirms with its name only. |
| `409 last_admin` | The last admin (not blocked, with a password) cannot delete itself. |
| `403 account_delete_not_allowed` | A `dienst` account (the admin deletes it). |
| `403 no_account` | Loopback as admin, `auth = off`, the router itself, the pool partner. |
| `401`, `405` | Not signed in; another method than `POST`. |

The CSRF rule applies as to every browser write.

**What goes.** On this router, in this order:

1. The link to the sign-in proxy (it travels to the partner as a tombstone,
   so the sign-in ends there too).
2. The account in the users file with its password hash, tokens and
   remembered sessions; every session in memory.
3. The chats (`nutzer\chats\<name>\`).
4. Every job whose `metadata.nutzer` is the account, kept jobs included,
   with its folder under `--jobs-dir` (results, request body, thumbnails);
   a running job is cancelled and removed as soon as it ends (no result is
   kept, no webhook).
5. The ComfyUI adapter's history entries of the account and the output
   files they list (inputs stay: other prompts may use an upload);
   waiting prompts are dropped, running ones stopped without a history
   entry.
6. What the gate keeps in memory for the name (owners of prompts and
   direct videos, the daily count) and the account's lines in
   `neue-nutzer.jsonl` (they hold the whole address of an automatic
   account).

The access log gets `konto_selbst_geloescht` with the account name and no
address; the router log `event=account_deleted user=<name> by=self
chats=<n> partner=<state>`.

**What stays.** The access log of the past 30 days (one line per request:
time, account name, address, path, model, never a prompt; it rotates out),
results a direct, synchronous request returned to the browser (the router
never stored them), files of a direct `POST /v1/videos` on the worker (the
worker's own expiry removes them), the thumbnails of the partner's jobs in
`relay-cache` (a day), and for an automatic account the SHA-256 of its
sign-in identifier in `auto_angelegt`: as after an admin's delete the
sign-in gets no new account by itself (`DELETE
/router/users/<name>/autosperre` allows it again).

**Both machines.** Each router keeps its own users file; accounts are not
copied, only links, and they are matched by name (automatic accounts only
with automatic ones). The deletion therefore goes to the pool partner by
name: `POST /router/pool/konto-loeschen` over the pool link with the pool
key, `{"rechner", "konten": [{"name", "auto", "seit_ms"}]}`. Nothing else
crosses: no password, no address. The partner answers per name with
`konto`:

| `konto` | The partner |
| --- | --- |
| `geloescht` | had an account of that name and the same kind (automatic or hand-made), no admin, made before the deletion: deletes it here exactly as above, with its chats, jobs and ComfyUI history. |
| `kein_konto` | has no such account: deletes the jobs and ComfyUI history its relays stored under that name (made before the deletion). |
| `anderes` | has an account of that name of the other kind: a different person, nothing is deleted. |
| `admin_behalten` | the account there is an admin: nothing is deleted (delete it by hand there). |
| `neuer` | the account there was made after the deletion (`seit_ms`; the machines' clocks decide): nothing is deleted. |

The entry router tries the partner once during the request (10 s) and
answers `partner: "erledigt"` when it confirmed every name. When it does
not answer (or answers `404`: a build older than 2.2.35), the deletion
waits in `konto-loeschungen.json` next to the users file (names and times
only) and the answer says `partner: "offen"`: the page tells the person
that the second machine follows. The router sends the waiting deletions
again when its partner probe reaches the partner (at most once a minute)
and at every start, until the partner confirms them; a partner that
answers `404` is asked again only after the next start. `GET /router/users`
shows the state as `konto_loeschung: {partner, offen: [names],
zuletzt_ok_ms, zuletzt_versuch_ms, fehler, partner_ohne_loeschung}`; the
router log notes
`event=account_delete_sync_failed`. Without a pool partner the answer says
`partner: "kein_partner"`.

A user who signs in on both machines with different accounts (another name
on each) has to delete each one on its machine.

### Proxy login (2.2.33)

A **sign-in proxy** is a reverse proxy in front of the router that signs
people in elsewhere (for example oauth2-proxy with Google) and tells the
router who they are in request headers. With `proxy-login = on` an account
can be **linked** to such an identity once; from then on a request that
arrives through the proxy for that identity runs as the account, without
the gufo password. Rights, areas, model list, word filter and daily limit
are the account's own. Off by default; nothing changes for a preset
without the keys.

```ini
[router]
auth                   = lan
proxy-login            = on
proxy-login-key-env    = GUFO_PROXY_KEY
proxy-login-peers      = 127.0.0.1,::1
proxy-login-logout-url = https://gufo.example.org/oauth2/sign_out?rd=https%3A%2F%2Fgufo.example.org%2Fstart%2F
```

**When the headers count.** All of these must hold, otherwise the three
headers are ignored completely (no error; the request is treated as if
they were absent):

1. `proxy-login = on`, `auth` is `lan` or `all`, and the key has at least
   32 characters.
2. The direct TCP sender is one of `proxy-login-peers`.
3. The key header is present exactly once and equals the key (compared in
   constant time).
4. The user and email headers appear at most once each (a second copy
   means the proxy did not strip what the client sent).
5. The identifier is not empty, has at most 256 characters and no control
   character.

A request that passes 1 to 4 is a **forwarded** request: it never counts
as loopback admin, even when the proxy runs on the router's machine and
`auth-loopback = admin`. The three headers are removed before a request
goes on to a worker or the pool partner.

**Linking.** `POST /router/me/verknuepfung` links the signed-in account to
the identifier on the same request. It needs both a gufo login with the
account's own password or API token and the proxy's headers:

| Answer | When |
| --- | --- |
| `200 {ok, verknuepft: true, email}` | Linked (the same identifier again only refreshes the address). For an admin account with `proxy-login-admins = off` the answer also carries `admin_ausgenommen: true`: linked, but the proxy login will not sign this account in. |
| `401 not_authenticated` | No gufo login: the headers alone never link. |
| `400 proxy_headers_missing` | The request did not come through the proxy with a signed-in person. |
| `403 link_needs_login` | The session was issued by the proxy login itself. |
| `403 link_not_allowed`, `403 no_account` | A `dienst` account; loopback, the partner. |
| `409 link_taken` | The identifier belongs to another account. |
| `409 already_linked` | The account holds another identifier; remove that link first. |
| `404 proxy_login_off` | Proxy login is off. |

`DELETE /router/me/verknuepfung` removes the own link (`404 not_linked`),
ends the sessions the proxy login issued and answers `{ok, verknuepft:
false, abgemeldet, weiter}`. An admin sees per user only `verknuepft` and
the masked address and removes a link with `DELETE
/router/users/<name>/verknuepfung`; an admin cannot create one. The CSRF
rule applies as to every browser write.

**Pass-through.** A request without a gufo session whose identifier is
linked runs as that account (`quelle: "proxy"`). A blocked account stays
blocked and a `dienst` account has no browser login: both get the
ordinary `401` or login page. So does an account of the role `admin`
unless `proxy-login-admins = on` (see below). For `GET` requests of a page or of
`/router/me` the router also sets a session cookie (12 h, in memory,
never "stay signed in"). A password session or API token wins over the
headers. An identifier that is linked to no account gets the ordinary
login page (or an account of its own, see "Automatic accounts");
`/router/me` then says `proxy_login: {kopfzeilen: true, kopfzeilen_konto:
"frei"}` and the page shows how to link. Like a cookie session, a proxy
identity falls under the CSRF rule and cannot use `/mcp`.

**A proxy session is bound to its sign-in.** The session the proxy login
issued counts only on a request that carries the proxy's valid headers
for the identifier it was issued for:

- The headers name **another** identifier (the person switched accounts
  at the sign-in service in the same browser): the session ends
  (`event=proxy_session_ended`), and the new identifier decides: its
  linked account, an automatic account, or the login page. Nobody keeps
  working as the previous person.
- The request carries **no** valid proxy headers (the cookie taken
  straight to the router's port, past the proxy): the session does not
  count; the request is answered as not signed in. Access withdrawn at
  the sign-in service therefore ends with the next request. The proxy
  must add its headers to every request it forwards.
- A session from a password login and an API token are not touched by
  either rule. With such a session `/router/me` still reports the
  identity in the headers (`kopfzeilen_konto: "frei"` or `"anderes"`), so
  the pages can say that the person arrived with another sign-in.

**Admin accounts.** With `proxy-login-admins = off`, the default, the
proxy login never signs in an account of the role `admin`: the identity
is answered like one without an account (`401`, or the login page, no
session), and `/router/me` says `proxy_login: {admin_ausgenommen: true}`
so the login page can tell the person that admin accounts sign in with
the gufo password. The password and API tokens work as always, also
through the proxy. Details:

- An admin may still link the own account; the link is stored and
  exchanged with the pool partner but signs nobody in. Switching to
  `proxy-login-admins = on` later needs no new link. The check sits at
  the sign-in, not at the link, because a link can also arrive from the
  partner and a linked account can become an admin afterwards.
- The role is read on every request. A session the proxy login issued
  for an account ends with the next request after that account became an
  admin; its password sessions and tokens stay.
- The logout of an admin's password session carries no `"weiter"`: the
  proxy would not sign that account in again.
- The lookup below answers `{"linked": false, "admin_ausgenommen": true}`
  for such an identity.
- The setting is per router and not exchanged: set it the same on both
  pool machines.

`proxy_login` in `/router/me`: `aktiv` (on), `verknuepft`, `email`
(masked), `seit` for the own account; `admins` (`proxy-login-admins`);
`kopfzeilen` (this request carries a trusted identity),
`kopfzeilen_email` (masked), `kopfzeilen_konto` (`frei`, `eigenes`,
`anderes`), `admin_ausgenommen` (only when `true`: the identity belongs
to an admin account the proxy login leaves out); `sitzung` (signed in
through the proxy); `abmelden_url`; `anbieter_name`
(`proxy-login-provider-name`, only when set: what the pages call the
sign-in service, for example in "use another ... account"); `auto`
(automatic accounts are on), `automatisch` (only when `true`: the own
account was made automatically; `passwort` then says whether an admin has
given it a password) and `auto_status` (`"limit"` or
`"entfernt"`: why the identity in the headers got no automatic account).

**Logout.** `POST /logout` answers `"weiter"` with
`proxy-login-logout-url` when the session came from the proxy login or
the request carries a linked identity the proxy login would sign in
again; the pages go there.

**Log.** The access log notes `login_ok_proxy`, `verknuepft`,
`verknuepfung_geloest[:<name>]` and `verknuepfung_abgleich:<n>`; lines of
a proxy identity end in `art=proxy`. The key is never logged; the
identifier appears in the router log only as the first 8 hex digits of
its SHA-256, the address never.

**Users file.** Per user `"extern": [{"anbieter": "proxy", "kennung",
"email", "seit", "geaendert_ms"}]`, written only when there is an entry.
A removed link stays as a tombstone `{"anbieter", "geloest": true,
"geaendert_ms"}` without identifier or address. Files without the field
load unchanged. A build before 2.2.33 ignores the field and drops it the
next time it writes the file, so the links are lost after a downgrade.
Automatic accounts add, only when there is one, per user `"auto":
{"seit", "partner"}` and at the top `"auto_angelegt": [{"kennung_sha256",
"name", "zeit", "partner"}]`; a build without them drops both the next
time it writes the file (the accounts stay, as ordinary accounts without
a password, and removed ones are forgotten).

#### Automatic accounts

With `proxy-login-auto-create = on` a person the proxy signed in whose
identifier is linked to no account gets an account made and is signed in
with it. Off by default: without the key an unlinked identifier gets the
login page as before.

```ini
[router]
proxy-login-auto-create      = on
proxy-login-auto-role        = nutzer   ; the only value; admin stops the router
proxy-login-auto-areas       = text     ; comma list of areas
proxy-login-auto-models      = a,b      ; default: every model of those areas
proxy-login-auto-daily-limit = 20       ; media jobs per day, 0 = no limit
proxy-login-auto-pool        = off      ; on: may use the pool partner
proxy-login-auto-per-hour    = 3        ; accounts made per hour, 0 = no limit
proxy-login-auto-per-day     = 10
proxy-login-provider-name    = Example  ; optional, for the pages' wording
```

**When.** Only on a `GET` of a page or of `/router/me`, only for a
request whose proxy headers count exactly as described above (peer, key,
each header once, a usable identifier), only when the request shows no
credential of its own (a refused token or pool key stays refused) and
only once an admin account exists. A work request, a write or a request
that did not come through the proxy never makes an account.

**What is made.** An account of the role `nutzer` with the configured
areas (default `text`: the chat page and the text endpoints), model list,
daily limit, the word filter on and, by default, no use of the pool
partner. It has **no password**: the password login does not work for it
and it cannot set one itself; an admin can set one, change the rights or
the role, block or delete it in the users API like any account. It holds
no API token, so `/mcp` is closed to it; the job API needs the area
`ablage`. The role is never `admin` and never `dienst`:
`proxy-login-auto-role = admin` is a preset error, and the router code
refuses any other role as well.

**Name.** The part of the address before the `@` (of the identifier when
the proxy names no address) without a `+tag`, lower case, every character
outside `a-z 0-9 . _ -` replaced by `-`, at most 24 characters; `gast`
when nothing usable is left or the name would read as the router or an
administrator (`lokal`, `partner`, `admin`, `administrator`, `root`,
`system`). A name that is taken, by an account or by an earlier automatic
account, gets `-2`, `-3` and so on.

**Limits.** At most `proxy-login-auto-per-hour` and
`proxy-login-auto-per-day` accounts are made (counted from the users
file, so a restart does not reset them). Beyond that, and for an
identifier whose account was removed (below), a page is answered `403`
with a short page in both languages; `/router/me` keeps its `401` with
`proxy_login.auto_status` (`"limit"`, `"entfernt"`) so the login page can
say why and a gufo password still signs in. The router log notes
`event=proxy_user_refused reason=<limit_hour|limit_day|limit_total|removed>`,
the access log `abgelehnt:proxy_auto_limit` or
`abgelehnt:proxy_auto_removed`.

**Removed accounts stay removed.** The users file keeps, per automatic
account, the SHA-256 of its identifier (`auto_angelegt`). An identifier
found there that holds no account now, because an admin deleted the
account or removed its link, gets no new account by itself. A blocked
account stays blocked (it is still linked). `GET /router/users` lists
those entries as `proxy_login_auto.entfernt` (`name`, `angelegt`,
`partner`, `konto`: an account of that name still exists), without
identifier or address; `DELETE /router/users/<name>/autosperre` drops
them, and the next visit of that sign-in makes a new account.

**Notification.** For every account made the router writes
`event=proxy_user_created name=... role=... email=<masked> id=<8 hex>
areas=... source=proxy|partner` to its log and appends one JSON line to
`neue-nutzer.jsonl` next to the users file: `{id, zeit, zeit_text, name,
rolle, email, rechte, quelle, rechner}`. The whole address stands in this
file only (the users file holds it as well). The router never reads the
file and sends nothing itself; a notifier outside the router reads it,
keeps its own record of what it reported and, for example, sends a mail.
A write failure is logged (`event=proxy_user_notify_failed`) and does not
undo the account.

**Users API.** Per user `automatisch`, and for an automatic account
`automatisch_seit` and `automatisch_partner`; at the top
`proxy_login_auto: {aktiv, rolle, rechte, pro_stunde, pro_tag,
warteschlange, angelegt_stunde, angelegt_tag, entfernt}`.

**Two machines.** An automatic account's link is exchanged like every
link, marked `"auto": true`. A partner that has automatic accounts on
makes the account too when the entry arrives: the same name, **its own**
configured role and rights (rights never travel), no password, not
counted against its limits, noted in its own `neue-nutzer.jsonl` with
`quelle: "partner"`. A partner with automatic accounts off reports the
name as unknown and makes nothing. Further rules:

- An automatic account's name comes from the visitor's address and proves
  nothing about a hand-made account of the same name. An entry marked
  `auto` is therefore taken only for an account that is automatic too,
  and an entry of a hand-made account never for an automatic one; a
  mismatch counts as an unknown account. A person who visits the other
  machine then gets an automatic account of its own there (with the next
  free name).
- Entries marked `auto` are sent only after the partner has said it knows
  them (`"auto": true` in its request or answer); a build without
  automatic accounts never sees one. `verknuepfung_abgleich` shows this
  as `partner_kennt_auto`.
- Deleting an automatic account removes its link first and sends the
  tombstone: the sign-in ends on the partner as well and makes no new
  account on either machine. The partner's copy of the account itself
  stays (without link and password) until an admin deletes it there.
  Blocking, rights and `autosperre` are per machine.

**What you trust.** Whoever the sign-in service lets through gets an
account here. Restrict the service itself (allowed addresses or domains);
the limits above only bound how many accounts appear, not who.

#### Links in the pool

Link once, valid on both machines: pool partners exchange the link
entries over the pool link (`POST /router/pool/verknuepfungen`, pool key).

| Exchanged | Not exchanged |
| --- | --- |
| Per account name and provider: identifier, address, `seit`, `geaendert_ms`, tombstones | Accounts themselves, passwords, tokens, roles, rights, `gesperrt`, sessions |

- A link or removal is pushed at once. A full exchange runs at the start,
  when the partner is reachable again and every 10 minutes.
- Entries are matched by account name. A name the receiver does not have
  is logged (`event=link_sync_unknown_accounts`, names only) and skipped;
  no account is created, except an automatic account on a partner that
  has automatic accounts on (see "Automatic accounts").
- Per account the entry with the newer `geaendert_ms` wins; a removal
  travels as a tombstone, so an older copy never brings the link back.
  The machines' clocks decide what is newer.
- An identifier stays with one account: when two accounts claim it, the
  newer link gets it and the other becomes a tombstone
  (`event=link_sync_conflict`).
- A change that arrives from the partner ends the sessions the proxy
  login issued for that account.
- A partner without the endpoint (older build, or `auth = off`) answers
  `404` and is not asked again until the next start.
- The exchange runs whenever both routers have a pool partner and `auth`
  on, also on a router with `proxy-login = off`.

`GET /router/users` shows the state as `verknuepfung_abgleich: {partner,
offen, partner_ohne_abgleich, partner_kennt_auto, zuletzt_ok_ms,
zuletzt_versuch_ms, fehler, unbekannt}`.

#### Lookup for programs on the same machine

`POST /router/verknuepfung/aufloesen` with `{"kennung": "<identifier>"}`
answers `{"linked": false}` or `{"linked": true, "name", "rolle",
"gesperrt", "anmeldung"}` (`anmeldung`: the proxy login would sign this
account in). A program behind the same sign-in proxy (a chat server) uses
it to map a visitor to the gufo account.

An identity that is linked to an admin account is answered as
`{"linked": false, "admin_ausgenommen": true}`, without name or role,
while `proxy-login-admins` is `off`: a caller that reads only `linked`,
`name` and `gesperrt` then does not let an admin in on the proxy's word,
and a caller that wants to explain why can read `admin_ausgenommen`. With
`proxy-login-admins = on` an admin is answered like every other account.

The endpoint answers only

- a request from `127.0.0.1`/`::1`, or one with the valid key from one of
  `proxy-login-peers`,
- that carries none of `X-Forwarded-For`, `X-Forwarded-Host`,
  `X-Forwarded-Proto`, `Forwarded`, `X-Real-IP`, `Via`,
- as `POST` with `application/json` and no foreign `Origin`;

everyone else gets `404`. Nothing of a lookup is logged.

```sh
curl -s http://127.0.0.1:8081/router/verknuepfung/aufloesen \
  -H 'Content-Type: application/json' -d '{"kennung": "108234567890123456789"}'
```

#### What you trust

> **Warning:** Whoever holds the proxy key and can connect from one of
> `proxy-login-peers` can act as every linked account the proxy login
> signs in. Treat the key like a password to all of them.

- **Admin accounts are left out by default.** With `proxy-login-admins =
  off` a lost or leaked proxy key opens ordinary accounts only: no admin
  session, no user management, no word list, no lookup answer naming an
  admin. An admin always proves the gufo password or an API token. Turn
  `proxy-login-admins = on` only when you accept that the key, the proxy
  and every linked admin's sign-in account are then each as strong as an
  admin password.

- **The proxy and its operator.** The router believes the identifier
  without seeing the sign-in. A proxy that forwards a client's own
  `X-Auth-Request-User` hands out accounts: it must delete the three
  headers from every incoming request and set the key itself.
- **The sign-in account.** Who gets into the linked sign-in account gets
  into the gufo account. Removing the link, blocking the account or
  turning `proxy-login` off closes that door; a password change does not.
- **The identifier.** Use a value the provider never reassigns (the
  subject id), not an address that can change hands.
- **Not covered:** the headers never create an account, never link one
  without a gufo login, never lift a block and never widen rights.
- **Transport.** The key and the identifiers cross the connection between
  proxy and router, and the link entries cross the pool link, in clear
  text: keep both on the machine or a trusted network.
- **Lookup.** `/router/verknuepfung/aufloesen` trusts the missing
  forwarded-for headers. A sign-in proxy that does not add
  `X-Forwarded-For` must not route that path.

#### Example: Caddy and oauth2-proxy

oauth2-proxy (provider Google, port 4180) with `--reverse-proxy=true`,
`--set-xauthrequest=true` and its own `--cookie-secret`; Caddy asks it for
every request and passes the router only what oauth2-proxy answered:

```caddyfile
gufo.example.org {
	handle /oauth2/* {
		reverse_proxy 127.0.0.1:4180
	}
	handle {
		route {
			# Never believe what the client sent.
			request_header -X-Auth-Request-User
			request_header -X-Auth-Request-Email
			request_header -X-Gufo-Proxy-Key
			forward_auth 127.0.0.1:4180 {
				uri /oauth2/auth
				copy_headers X-Auth-Request-User X-Auth-Request-Email
				@signin status 401
				handle_response @signin {
					redir * /oauth2/sign_in?rd={scheme}://{host}{uri}
				}
			}
			reverse_proxy 127.0.0.1:8081 {
				header_up X-Gufo-Proxy-Key {env.GUFO_PROXY_KEY}
				header_up X-Forwarded-Proto https
			}
		}
	}
}
```

Set `GUFO_PROXY_KEY` (for example `openssl rand -hex 32`) in the
environment of both Caddy and the router. When Caddy reaches the router
over the machine's LAN address instead of `127.0.0.1`, put that address
into `proxy-login-peers`. A proxy that rewrites `Host` also needs its
address in `csrf-allow-origins`. Check the stripping before you link an
account: a request with your own `X-Auth-Request-User` header must not
change who `/router/me` says you are.

### Word list in the pool (2.1.8)

Both pool routers keep the same word list: whoever changed a word last
wins, whether the change deleted or added it. Each entry of
`filter.json` carries `geaendert_ms` (unix milliseconds of the change)
and `von` (the address of the router that made it, e.g.
`http://10.178.0.198:8081`); a deleted word stays as a tombstone
(`aktiv: false`) so the partner's older copy never brings it back.
Merging takes per word the entry with the larger `geaendert_ms`; on the
same millisecond the larger `von` (a fixed order of the two routers),
then the tombstone. At most 5000 entries are kept (the oldest
tombstones go first).

There is no timer of its own:

- A change on `/verwaltung/` (or a hand edit of the text mirror) is
  pushed at once as one `POST /router/pool/filter` with the changed
  entries; the partner answers with its own newer entries for those
  words, so both agree after the one call.
- A full exchange (`voll: true`, both whole lists, merged on both
  sides) runs once at the router's start and whenever the remote probe,
  which runs anyway, sees the partner reachable again after an
  interruption.
- When a push or exchange does not reach the partner, the router notes
  "Abgleich offen" (`abgleich.offen`) and runs the full exchange at the
  next probe that reaches the partner. Each router works on with its own
  list meanwhile. A partner that answers but refuses (`404` from a
  router older than 2.1.8, no pool secret) is not retried until the
  next start or return.

The exchange needs the pool secret (`pool-secret-env`) on both
routers. The routers' clocks come from NTP; a skew of a few seconds
only matters for two changes of the same word within that skew: the
change stamped by the clock that runs ahead wins (with A 2 s ahead, a
delete on A and a re-add on B one second later both end deleted; the
tests run exactly this case). `GET /router/filter` shows the state as
`abgleich` and the page writes "abgeglichen mit <partner> um <time>".

### MCP endpoint (`POST /mcp`)

From 2.1 the router is an MCP server (Model Context Protocol, Streamable
HTTP transport) so Claude Code, the Regie and other agents use its
abilities as tools under their own token. It is a dual-era server in the
words of the 2026-07-28 specification (Versioning, "Backward Compatibility
with Initialization-Based Versions"): it speaks the legacy protocol
versions 2025-03-26, 2025-06-18 and 2025-11-25 with the `initialize`
handshake and the modern version 2026-07-28 without one. One JSON-RPC 2.0
message per `POST /mcp` (a batch is `400 -32600`), answered as
`application/json`; `GET` and `DELETE` are `405` (no server-initiated
stream, no sessions: `Mcp-Session-Id` is never issued and ignored when
sent); a body that is no `application/json` is `415`, an `Accept` without
JSON `406`. Malformed JSON is `400 -32700`, a frame without `jsonrpc:
"2.0"` or `method` `400 -32600`, an unknown or invisible tool and bad
arguments `200 -32602`, an exception `200 -32603`.

- Legacy (a request without `_meta` version): `initialize` answers the
  client's version when it is one of the three, else 2025-06-18 (the
  modern version is never echoed: it has no handshake), with
  `capabilities.tools` and `serverInfo.name = "gufo-router"` (the build's
  version); `notifications/initialized` and every other notification are
  `202`; `ping` answers `{}`; an unknown method is `200 -32601`. A
  missing `MCP-Protocol-Version` header counts as 2025-03-26.
- Modern (2026-07-28; the request carries
  `params._meta["io.modelcontextprotocol/protocolVersion"]`): served
  statelessly, every result gets `resultType: "complete"` and
  `_meta["io.modelcontextprotocol/serverInfo"]`, `tools/list` the cache
  fields `ttlMs` (5 min) and `cacheScope: "private"` (the list depends on
  the user's areas). `server/discover` (which the specification makes
  mandatory) answers `supportedVersions` (`2026-07-28, 2025-11-25,
  2025-06-18, 2025-03-26`), `capabilities.tools`, the server info in
  `_meta` and `instructions` that name the caller's tools; it is answered
  without `_meta` too (a probe). An unknown method of a modern request is
  `404 -32601` as that transport demands. The mirrored headers are
  checked when sent: an `MCP-Protocol-Version` that differs from the
  `_meta` version, or an `Mcp-Method`/`Mcp-Name` (Base64 sentinel
  `=?base64?...?=` decoded) that differs from the body, is `400 -32020
  HeaderMismatch`. Deviations from the letter of 2026-07-28: a request
  without `Mcp-Method`/`Mcp-Name` or without
  `io.modelcontextprotocol/clientCapabilities` is served, not refused
  (the endpoint needs no client capability, and dual-era probes send
  none); `ping` and `initialize` stay answered.
- Both: an unknown protocol version, in the header or in `_meta`, is
  `400` with `-32022 UnsupportedProtocolVersion` and `data {supported:
  [...], requested}`, so a dual-era client retries with a listed version
  instead of falling back blindly (Claude Code 2.1.325 opens with
  `server/discover` and the 2026-07-28 `_meta`). The router log notes
  each `server/discover` or `initialize` as `event=mcp_client era=modern|
  legacy client="<name/version>" user=<name>`.

Who: `Authorization: Bearer gufo_...` of any role (admin, nutzer,
dienst), loopback as admin and `auth = off`; a cookie session is `403
mcp_token_required` (a page must not drive the tools through a browser
session), the partner router `404`. The gate runs first, so an unsigned
call is `401` without a tool list, and `GET /mcp` is no page (no `302`).
An `Origin` header must pass the CSRF rule for every identity, tokens
included (`403 csrf_rejected`; MCP clients send none, browsers always
do), at `auth = off` as well. `[router] mcp = off` turns the endpoint off
(`404`).

Tools (`tools/list`, German names with an English sentence in each
description, JSON schemas for input and output), in the order of the
list:

| Tool | Area | Inner request | Answer |
| --- | --- | --- | --- |
| `modelle` | every signed-in user | `GET /v1/models` | `{modelle: [{id, modalitaet, geladen, ort}]}` |
| `chat` | text | `POST /v1/chat/completions` (synchronous, no stream) | `{text, gedanken?, model, usage, finish_reason}` |
| `bild_erzeugen` | bild | job around `/v1/images/generations` | job (`{auftrag_id, status, url, modell, position?, geschaetzt?}`) |
| `bild_bearbeiten` | bild | job around `/v1/images/edits` (multipart) | job |
| `video_erzeugen` | video (counts twice) | job around `/v1/videos` | job |
| `stimme` | stimme | job around `/v1/audio/speech` | job |
| `transkribieren` | stimme | job around `/v1/audio/transcriptions` (multipart) | job |
| `musik` | musik | job around `/v1/audio/music` | job |
| `objekt_3d` | 3d | job around `/v1/3d/generations` | job |
| `rig` | 3d | job around `/v1/3d/rig` (object generation worker) | job |
| `bemalen` | 3d | job around `/v1/3d/paint` (object generation worker) | job |
| `hochskalieren` | bild or video (by file type) | job around `/v1/images/upscale` or `/v1/videos/upscale` | job |
| `auftrag_status` | ablage | `GET /v1/jobs/{id}` | the job view (`status`, `fortschritt`, `dateien`, ...) |
| `auftrag_liste` | ablage | `GET /v1/jobs?limit=1000&status=&kind=&q=` | `{auftraege: [...]}` |
| `auftrag_abbrechen` | ablage | `GET` then `DELETE /v1/jobs/{id}` | `{auftrag_id, status, geloescht}` |
| `ablage_lesen` | ablage | `GET /v1/jobs/{id}` (+ `/files/{name}` when embedding) | `{auftrag_id, name, url, content_type, bytes, eingebettet}` + link or image/audio block |

A job tool submits `POST /v1/jobs` (which itself needs the ablage area)
and answers the job id. A user sees only the tools of its areas; the job
tools exist only with `--jobs-dir`. The `model`
field of a tool carries the preset's default and names the preset's
models of that modality in its description (no `enum`: a model the user
may not use is the gate's `403 model_forbidden` at call time). Files
travel as `/v1/jobs/{id}/files/{name}` links; `ablage_lesen` embeds an
image or audio file as base64 only on request and up to `[router]
mcp-inline-mb` (4 MiB unless set; `ablage_lesen`'s `max_bytes` default
is this cap, without a default at 0).

Every `tools/call` is one inner request through the same gate and
dispatch as an HTTP client's, under the caller's token (never the
router's internal key): area, model list, word filter, daily limit
(counted once, by the inner request, media tools only since 2.1.8;
`/mcp` itself and the `chat` tool count nothing), own
jobs, `X-Gufo-User` and the access log hold unchanged, and the inner
paths are a fixed list (`/v1/models`, `/v1/chat/completions`,
`/v1/jobs...`; never `/mcp`). Every successful result carries
`structuredContent` (the tool's `outputSchema`) and its JSON as
`content[0]` text for clients without structured content. A refusal or a
router error of the inner request (status >= 400) is a tool result with
`isError: true` and no `structuredContent` (it would not match the
`outputSchema`, and a client that checks it, such as the TypeScript SDK
of Claude Code, would throw a schema error instead of showing the
reason); its one text block is `<status> <code>: <message>` and on the
next line the JSON `{http_status, code, message, retry_after?}` (plus
`auftrag_id`/`status` where named below) with the router's error code
(`403 forbidden`, `403 model_forbidden`, `400 content_filtered`, `429
daily_limit` with `retry_after`, `404 job_not_found`/`not_found` for
another user's job,
`503 pool_busy`, ...); a 2xx that is not the expected JSON is
`unexpected_answer`. Missing or wrong arguments are JSON-RPC `-32602`
naming the field (`arguments.<name> ...`). The access log carries
`mcp:<tool>:ok` or `mcp:<tool>:abgelehnt:<code>` (`invalid_params` for
-32602) with the call's model beside the inner request's own line (a
`POST`, such as the chat; the gate logs no `GET`, so a model list, a job
read or a file read has only the mcp line). `retry_after` appears only
when the refusal carries a `Retry-After` header (the daily limit sends
none). An inner body the router builds (the chat request with its
images, a job submit with its input files as base64) is held to the
front's `--max-request-bytes` like a client's: above it the tool answers
`413 payload_too_large` without sending it.

The tools of 2.1 (`modelle`, `chat`, `auftrag_status`, `auftrag_liste`,
`auftrag_abbrechen`, `ablage_lesen` and the media job tools below):

- `modelle` `{modalitaet?}`: `GET /v1/models` reduced to
  `{modelle: [{id, modalitaet, geladen, ort}]}` with the German
  modality (`text` for llm/omni, `bild`, `video`, `stimme`, `musik`,
  `3d`, `hochskalieren`), `geladen` from `loaded` and `ort` `partner`
  for a relayed or remote-placed model, else `lokal`; a user sees only
  the models of its `modelle` right.
- `chat` `{nachricht, system?, verlauf?, bilder?, model?, denken?,
  max_tokens?, temperature?, json?}`: one synchronous `POST
  /v1/chat/completions` with `stream: false`, `chat_template_kwargs
  {enable_thinking: denken}` (as the chat page sends it), `response_format
  json_object` for `json`, the messages system -> verlauf -> user. An
  entry of `bilder` is a `data:` URL (sent as an `image_url` part) or an
  Ablage path `/v1/jobs/{id}/files/{name}`, which the router reads
  through the gate first (area ablage, own jobs) as the media tools read
  their input files (an empty file is `-32602`, the type loses its
  parameters) and sends as a data URL; all images together at most 20 MB
  (`-32602` naming the entry). A streamed worker answer is collected. The
  answer is
  `{text, gedanken?, model, usage {prompt_tokens, completion_tokens},
  finish_reason}`; `gedanken` is the message's `reasoning_content` or a
  leading `<think>...</think>` block split off the text.
- `auftrag_status` `{auftrag_id}`: `GET /v1/jobs/{id}` as `{auftrag_id,
  status, art (image|music|speech|video|other from the wrapped path),
  model?, titel?, fortschritt (0-100 or null), geschaetzt?, laeuft_auf?
  (`lokal` or the partner's url), position?, dateien [{name, url,
  content_type, bytes}], fehler?, vorschau_url?, erstellt, fertig?, url}`
  with ISO 8601 UTC times.
- `auftrag_liste` `{status?, art?, limit? (1-50, default 20), suche?}`:
  `GET /v1/jobs?limit=1000&status=&kind=&q=` (the gate keeps the
  caller's own jobs; `limit` is applied after that filter, so other
  users' newer jobs do not push the caller's out of a short list; only
  the store's 1000 newest matching jobs are looked at) as `{auftraege:
  [{auftrag_id, status, art, model?, titel?, fortschritt, erstellt,
  url}]}`.
- `auftrag_abbrechen` `{auftrag_id, loeschen? = false}`: reads the job
  first; a finished one (completed, failed, cancelled) is `isError 409
  job_finished` unless `loeschen` is true, then (or for a queued or
  running job) `DELETE /v1/jobs/{id}` cancels or removes it:
  `{auftrag_id, status, geloescht}`.
- `ablage_lesen` `{auftrag_id, datei?, inhalt? = false, max_bytes?}`:
  reads the job (own jobs only) and takes `datei` or its first image,
  audio or video file (`isError 404 file_not_found` without one, with
  the job's `status`), answering `{auftrag_id, name, url, content_type,
  bytes, eingebettet}` with `url = <self name>/v1/jobs/{id}/files/{name}`
  (the router's reachable address, never 127.0.0.1) and a second content
  block: by default a `resource_link {uri, name, mimeType, size}`; with
  `inhalt` an `image` or `audio` block (base64 `data`, `mimeType`) when
  the file is at most `min(max_bytes, [router] mcp-inline-mb)`, else the
  link; a video or any other type is always the link. Only an embedded
  file (or one the job's list does not name) is read through
  `GET /v1/jobs/{id}/files/{name}`, capped at that size: a streamed
  answer stops there, a larger file is not kept (the link without
  `bytes`).

Media job tools: each one `POST /v1/jobs` around the endpoint the
matching page uses, with the body that page sends (pages/bild, video,
stimme, musik, objekt, hochskalieren), so a job made through MCP is a
job of that page in the Ablage: `metadata {quelle: "mcp", seite, titel,
modell, prompt?, seed?, ...}`; `titel` is the caller's or built from the
model and the prompt (its first 60 bytes; `metadata.prompt` keeps at most
4000; a cut ends with `…` and never splits a UTF-8 character, whose lone
lead byte the job API's JSON parser would refuse as `400 invalid_json`). `vorrang` (0-9) goes as `X-Gufo-Priority` on the
submit (and as its `priority` member), replacing a priority header of the
`/mcp` request. `model` defaults to the preset's first model of the
modality (the schema's `default`; the preset's models are named in the
field's description). Input files (`startbild`, `probe`, `bild`, `datei`,
`bilder[]`, `maske`, `ton`, `endbild`) are an Ablage path
`/v1/jobs/{id}/files/{name}` (read through the gate: another user's job
is the gate's 404, so an agent can only use its own results) or a base64
`data:` URL (`-32602` for anything else, an empty file or one over 20 MB;
a streamed Ablage answer, e.g. the partner's, is read only up to that
cap, a larger file's bytes are not kept; a data URL's size is checked on
its base64 text before it is decoded);
the router sends them on as data URLs (the workers do not fetch router
paths). The answer is `{auftrag_id, status, url, modell, position?,
geschaetzt?}` from the job store's 202 and the text "Auftrag <id>
angenommen (Status queued), Stand mit auftrag_status, Ergebnis mit
ablage_lesen. Job accepted." followed by that JSON. The gate counts
every submit as the wrapped request (a video twice), checks area, model
and word filter on it, and its refusal (`403 forbidden`, `403
model_forbidden`, `400 content_filtered`, `429 daily_limit`) or the
router's (`507 insufficient_memory`, `503 ...`) is the tool's `isError`.
As for the pages, the submit itself needs the `ablage` area (`/v1/jobs`):
a user with `bild` alone sees `bild_erzeugen` but gets `403 forbidden`.
This stays on purpose (ultra review of 14.11., finding 5): `tools/list`
shows a tool by its own area, as the page menu does, and the 403 names
the missing area, so an admin grants `ablage` together with the media
areas instead of the list hiding why a tool is missing.

- `bild_erzeugen` `{prompt, negativ?, model?, breite?+hoehe? (multiples
  of 32, at most 4 MP), schritte?, seed?, anzahl? (1-4), lora? [{name,
  staerke}], titel?, vorrang?}`: `/v1/images/generations` `{model, prompt,
  size?, steps?, seed?, n?, loras? [{name, scale}], response_format
  b64_json, gufo {negative_prompt}?}`.
- `bild_bearbeiten` `{prompt, bilder [1-10], maske?, staerke? (0.01-1;
  before 2.2.29 the schema allowed 0, which the worker refuses),
  negativ?, model?, breite?+hoehe?, schritte?, seed?, titel?, vorrang?}`:
  the multipart body of `/v1/images/edits` (`comfy::BuildMultipart`,
  submitted as `request.body_base64` + `content_type multipart/form-data;
  boundary=...`): parts `model`, `prompt`, `size` (the given one, or
  `auto` with a start image), `steps`, `seed`, `response_format
  b64_json`, the images as `image[]` references, or, with `maske` or a
  `staerke` below 1, the first image as `init_image` plus `mask` and
  `gufo.strength`; `gufo.negative_prompt`. All files together at most
  20 MB. The Qwen-Image worker does inpaint with that mask (white, or
  transparent in a mask with alpha, = repaint; the rest is kept and
  copied back): see `docs/models/qwen-image-2.1.md` "Masks and start
  images" (that page said "no masks" before 2.2.29, which was wrong).
- `video_erzeugen` `{prompt, model?, startbild?, endbild?, ton?,
  sekunden?, breite?+hoehe?, schritte?, qualitaet? (genau|schnell|
  schnellste), guidance?, negativ?, seed?, titel?, vorrang?}`:
  `/v1/videos` with the body of the video page per model family:
  `minimax-h3` `{model, prompt, seconds (default 5, at most 14), size
  (default 512x512), first_frame?, last_frame?, audio_reference?, gufo
  {preset exact|fast|aggressive, seed?}}`; `wan2.2-*` `{model, prompt,
  seconds (at most 5), size (default 480x480), first_frame?, gufo {steps
  (default 20), guidance?, negative_prompt?, seed?}}`; `wan2.1-uni3c`
  (`startbild` required, size 832x480, 4 steps); `wan2.1-infinitetalk-14b`
  (`startbild` and `ton` required, no `seconds`: the length comes from
  the audio, size 832x480, 4 steps, `gufo.talk.audio [data url]`). An end
  frame for a WAN model, audio for WAN 2.2 or Uni3C and a missing start
  image or audio where required are `-32602`.
- `stimme` `{text, model?, stimme?, sprache?, beschreibung?, probe?,
  wortlaut?, format? (wav), seed?, titel?, vorrang?}`: `/v1/audio/speech`
  `{model, input, voice?, language?, instructions?, seed?,
  reference_audio? (raw base64, as the page sends it), reference_text?,
  response_format wav}`. The speech endpoint accepts only `wav`/`pcm` and
  speed 1.0 (otherwise 400 `invalid_response_format` / `invalid_speed`),
  so since 2.2.29 the tool offers no `tempo` and no `mp3` (before it
  offered `tempo` 0.25-4 and `mp3`, and such jobs failed); a `tempo` other
  than 1 or `format` `mp3` is `-32602` before a job is queued. `voice` is
  `stimme`, `voice-clone` when only a `probe` is given, `voice-design`
  for `qwen3-tts-voicedesign` (which needs `beschreibung`); `fish-drama-3`
  needs `wortlaut` with a probe; `voice_clone_mode` is left to the
  router.
- `transkribieren` `{datei, model? (default cohere-transcribe-2),
  sprache?, format? (json|text|verbose_json|srt|vtt), titel?, vorrang?}`:
  multipart `/v1/audio/transcriptions` with the parts `model`,
  `language?`, `response_format`, `file`.
- `musik` `{stil, liedtext? (default [Instrumental]), sekunden? (default
  30, at most 600), model?, format?, seed?, titel?, vorrang?}`:
  `/v1/audio/music` `{model, prompt, lyrics, task text2music, duration,
  seed?, response_format, bitrate_kbps 192 for mp3}`.
- `objekt_3d` `{bild, model?, schritte?, guidance? (1-15), seed?,
  aufloesung? (256|384|512|1024|1536|2048; the worker checks the model's
  list: TripoSG up to 2048, TRELLIS.2 512-1536, Hunyuan3D 256|384|512),
  weitere_ansichten? (up to 3 more views, trellis2), multi_modus?
  (stochastic|multidiffusion), max_dreiecke?, textur?, kein_metall? | metall?
  (0-1, trellis2 with textur), ansicht_links? | ansicht_rechts? |
  ansicht_hinten? (hunyuan3d-2mv only), druckfertig?, druck_augenhoehe_mm? |
  druck_hoehe_mm? (1-2000), titel?, vorrang?}`: `/v1/3d/generations`
  `{model, image (data url) or images (bild + weitere_ansichten), steps?,
  seed?, resolution?, multi_mode?, max_faces?, guidance?, texture?,
  metallic_scale? (kein_metall = 0, metall), print_ready?,
  print_eye_height_mm? | print_height_mm?, preview true}` for the `serve
  objekt` models. Since 2.2.32 `hunyuan3d-2mv` (gufo-3d.exe, `serve
  object-generation`; also listed in the tool's model hint) gets the
  object-generation shape instead: `{model, image, steps?, seed?,
  guidance?, response_format glb, gufo: {resolution?, max_faces?,
  view_left?, view_right?, view_back?}}`, no preview and no print step
  (`weitere_ansichten`, `multi_modus`, `textur`, `kein_metall`/`metall` and
  `druckfertig` are refused for it with invalid params). Not reachable over
  MCP: TRELLIS.2 `texture_size`, `print_format`, `print_eye_ratio`,
  `source_job`/`mesh` (Hi3D), the other models of the object generation
  worker through `objekt_3d` (rig and bemalen have their own tools).
- `rig` `{netz, model? (default unirig), skelett? (articulationxl|vroid),
  kopf_starr?, volle_haende?, kopf_art? (height|connected),
  kopfgelenk_korrigieren?, streuknochen_korrigieren?, wiederholungen?
  (0-10), seed?, titel?, vorrang?}`: `/v1/3d/rig`
  `{model, mesh (data url), seed?, gufo: {skeleton_class?, rigid_head?,
  full_hands?, rigid_head_mode?, fix_head_joint?, fix_stray_bones?,
  retry_implausible?}}`; the job keeps the rigged GLB as `model.glb`. Without
  `kopf_starr` the worker decides: since gufo3d 0.3 (2.2.32) on for vroid,
  off for articulationxl. `volle_haende` (2.2.33, needs a worker that knows
  `gufo.full_hands`) makes the worker follow the complete humanoid: 22 body
  and 30 hand joints; it needs `skelett` `vroid`, anything else is refused
  with invalid params before a job is queued. `kopf_art`,
  `kopfgelenk_korrigieren`, `streuknochen_korrigieren` and `wiederholungen`
  (2.2.34, need a worker that knows `gufo.rigid_head_mode`,
  `gufo.fix_head_joint`, `gufo.fix_stray_bones` and
  `gufo.retry_implausible`) are passed on only when given; left out, the
  worker's defaults for the class apply (vroid: connected, on, on, 3).
- `bemalen` `{netz, bilder (1-4), model? (default hunyuan3d-2.1-paint),
  schritte? (1-100), guidance? (1-15), ansichten? (6-9), aufloesung?
  (512|768), hochskalieren?, pbr?, seed?, titel?, vorrang?}`:
  `/v1/3d/paint` `{model, mesh (data url), images [data url, ...], steps?,
  guidance?, seed?, gufo: {views?, resolution?, super_resolution?, pbr?}}`;
  the job keeps the textured GLB as `model.glb`.
- `hochskalieren` `{datei, faktor? (2|4), variante? (allgemein|
  entrauscht|anime), ausgabe? (png|jpg), model?, titel?, vorrang?}`: an
  image (by content type) goes to `/v1/images/upscale` `{model, variant
  general|wdn|anime, image (data url), scale, output, response_format
  b64_json, quality 92 for jpg}`, a video to `/v1/videos/upscale`
  `{model, variant, video (data url), scale, keep_audio true, async
  true}` (area video, counts twice).

### Ollama-compatible routes (`/api/tags`, `/api/show`, `/api/chat`)

For clients that speak only the Ollama API (agent frameworks, Open WebUI,
LangChain's `ChatOllama`, ...) the router answers a subset of it natively
(`src/cli/serve/router/ollama.*`, no proxy process). Point the client's
Ollama URL at the router (`http://<host>:8081`) instead of
`http://localhost:11434`.

| Method | Path | Answer |
| --- | --- | --- |
| `GET` | `/api/version` | `{"version": "0.12.0"}` (the Ollama API level the routes follow) |
| `GET` | `/api/tags` | the chat models of `/v1/models` (modality `llm` or `omni`, local and remote): `{models: [{name, model, modified_at, size: 0, digest, details: {format, family, families, parameter_size, quantization_level}}]}` |
| `GET` | `/api/ps` | the loaded ones among them, most recently used first (`size_vram` 0, `context_length` when known) |
| `POST` | `/api/show` | `{model}` or `{name}` -> `{modelfile, parameters, template, details, model_info: {general.architecture, general.basename, <family>.context_length}, capabilities, modified_at}`; an unknown model `404 {"error"}` |
| `POST` | `/api/chat` | Ollama chat, NDJSON stream (default) or one object with `stream: false` |
| `POST` | `/api/generate` | `{model, prompt, system?, images?}` as a one-turn chat; answers carry `response` instead of `message` |

Every other `/api/*` path stays with the ComfyUI adapter (`/api/prompt`,
`/api/queue`, ...). `capabilities` is `completion`, `tools` for `llm`
models, `vision` when the section loads an image projector (`--mmproj`,
`--vision-projector`), `thinking` when the section sets `--think`,
`--reasoning-effort` or `--reasoning-budget` or its names suggest a
reasoning model (Qwen3/Qwen4, QwQ, DeepSeek, Gemma 4, Inkling, gpt-oss,
"think"/"reason"; never a captioner). For a remote-only section the router
asks the partner's `/router/capabilities`, whose model entries carry
`vision`, `thinking`, `context` and `quantization` for local sections from
this version on; when the partner does not report `vision` (an older
partner, or none reachable) a chat model (`llm`, `omni`) counts as able to
see images, as the earlier Ollama bridge reported it, and thinking follows
the name hint.

A chat is translated into one inner `POST /v1/chat/completions` through
the gate and the router (like the MCP tools), so placement, the pool,
model loading, area rights, the word filter, the daily rules and the
access log apply exactly as for a direct OpenAI request:

- `messages[].images` (raw base64 as Ollama sends it, or data URLs) become
  `image_url` parts with a data URL (type sniffed: JPEG, PNG, WebP, GIF);
  a model without a projector refuses them as for the OpenAI route (`400`).
- assistant `tool_calls` (arguments as a JSON object) become OpenAI tool
  calls with ids (`call_<n>` when the client sent none) and string
  arguments; a `role: "tool"` message gets the id of the earliest
  unanswered call with the same `tool_name`, else of the earliest
  unanswered call. Assistant `thinking` becomes `reasoning_content`.
  `tools` pass through unchanged (Ollama uses the OpenAI schema).
- `think: true|false` -> `chat_template_kwargs.enable_thinking`;
  `think: "low"|"medium"|"high"` -> `reasoning_effort`.
- `format: "json"` -> `response_format: {type: json_object}`; a schema
  object -> `json_schema`.
- `options`: `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
  `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `stop` pass
  on, `num_predict` > 0 becomes `max_tokens`; `num_ctx` (the preset fixes
  the context), `keep_alive` and every other option are ignored.
- `model: "<id>:latest"` is the preset id `<id>`.
- `messages: []` answers at once with `done_reason: "load"` (Ollama's
  preload request; the router loads on the first real request).

Answers: each NDJSON line is `{model, created_at, message: {role:
"assistant", content, thinking?}, done: false}`; tool call deltas are
collected and sent whole in one line before the end (`message.tool_calls:
[{id, function: {index, name, arguments: {...}}}]`, arguments a JSON
object as in Ollama; arguments that are no JSON object stay a string),
then the final line `{..., done: true, done_reason: "stop"|"length",
total_duration, load_duration: 0, prompt_eval_count,
prompt_eval_duration, eval_count, eval_duration}` (durations in
nanoseconds, from the worker's `usage` and `timings`). A worker error in
the stream becomes `{"error": "..."}` as the last line; a stream that
breaks off without a finish reason ends with such an error line too. An
inner error before the stream (`400`, `403`, `404`, `503` with
`Retry-After`, `508` for a model relayed twice) keeps its status with
Ollama's body `{"error": "<message>"}`. Content type
`application/x-ndjson` (no SSE pings: Ollama clients read lines).

Who: the same as the OpenAI routes. `GET /api/version` is free; the other
routes need any signed-in caller at the front (as `/v1/models`), and the
inner chat is checked as a direct `/v1/chat/completions` of that caller
(the caller's `Authorization` header and peer address, nothing else, go
along; a cookie session is not forwarded, so a browser session gets `401`
on `/api/chat`). With `auth = off` every client may use them; with `auth =
lan` the machine itself (`auth-loopback = admin`) may, and a LAN client
needs `Authorization: Bearer gufo_...` like for `/v1/chat/completions`
(Ollama clients that cannot send a header work only from the machine
itself or with `auth = off`). A refusal at the front (`401
not_authenticated`, `401 invalid_token`) keeps the gate's OpenAI error
object; a refusal of the inner chat (`403` area or model, `429`, `503`)
comes in Ollama's `{"error": "<message>"}`. The access log records the
inner request (`POST /v1/chat/completions <model> ok`).

### Setup assistant (`/einrichtung/`, `/router/setup/*`)

From 2.1 the router sets itself up (gufo-studio-windows only; plan
`EINRICHTUNG-ROUTER-PLAN-2026-11-13`): the page `/einrichtung/` walks six
steps (machine check, building blocks, folders, downloads, settings and
preset, self-test) and talks to the endpoints below. The code is
`src/cli/serve/router/einrichtung.*` (service, catalogue, machine check,
preset from the blocks: a port of `einrichtung/einrichten.py`, which stays
the reference and the unattended tool for a second machine),
`download.*` (Hugging Face downloads) and `selbsttest.*` (the self-test).

**Starting without a preset.** `gufo router --einrichtung --host
127.0.0.1 --port 8081 --pages-dir pages` runs the router with no models:
only the pages and `/router/setup/*` are served, nothing loads, the users
file is unknown until step 3 names the data folder (then
`<daten>\nutzer\nutzer.json`, `UserStore::Relocate`). `--einrichtung-dir`
names the folder with `katalog.json` and `bausteine\`; the default is
`examples\einrichtung` next to `bin\` (a build tree finds
`<repo>\einrichtung`). The package ships `gufo-einrichten.cmd`, which
starts this and opens the page in the browser. A router that runs a
preset serves the API too (blocks can be added later).

**Rights.** `Classify()` puts `/router/setup/*` into `kSetup` and
`/einrichtung/*` into `kAdminPage`: both answer only from loopback (with
`auth-loopback = admin`, not `auth = all`) or an admin session, everyone
else gets `404` like `/verwaltung/`. `POST` needs the CSRF check (same
origin), also with `auth = off`. `POST /router/setup/admin` is loopback
only and works only while `SetupPending()` (no admin yet).

| Endpoint | What |
| --- | --- |
| `GET /router/setup/katalog` | `einrichtung/katalog.json` as is, plus `katalog_datei` and `einrichtung_version`; read on every call. `404 katalog_missing`. |
| `GET /router/setup/pruefen` | Machine check: `ram_gb`, `app`, `rechner`, `adresse`, `worker` (folders of the worker builds), `gpu`, `laufwerke`, `pruefungen[]` (`gpu`, `treiber`, `ram`, `zuteilung`, `platte`, `windows`, `ffmpeg`, `tdr`, `port`, `auslagerung`; each `ok`/`warn`/`err` with a German text and what to do). `?port=` names the wanted port. |
| `POST /router/setup/pruefen` | `{"pfade": {"modelle", "daten"}}`: creates the folders, writes and removes a probe file, answers `ordner[]` with `schreibbar`, `frei_bytes`, `angelegt`; binds the users file. `400 invalid_path` for anything but an absolute local path without `..` or UNC. |
| `POST /router/setup/preset` | `{"antworten": {...}, "schreiben": bool}`: the preset text, `start_cmd`, `bericht`, `lizenzen_offen`, `dateien_fehlend`, `worker_fehlend`, `preset_datei`. With `schreiben` it writes `gufo-router.ini` (backup `.bak-<time>`, foreign sections kept), `start-router.cmd`, `einrichtung.json`, `einrichtung-bericht.md` and the data folders; before writing the text is parsed with `router::LoadPreset` (`422 preset_invalid`). `409 licenses_open`, `400 invalid_request`. Autostart and the firewall rule are not done yet (`autostart: "uebersprungen"`). |
| `POST /router/setup/admin` | `{"name", "passwort"}` -> `201 {name, rolle: "admin"}`; loopback only, `409 admin_exists`, `409 no_data_dir` before step 3; codes as `POST /router/users`. |
| `GET` / `POST /router/setup/downloads` | `POST {"aktion": "planen" \| "start" \| "pause" \| "weiter" \| "abbrechen", "modelle": [...], "ziel": "D:\\...", "hf_token"?}`. `planen` lists the files of the models (dependencies included) with their state on disk (`vorhanden` by size, `wartet`, `fehler` without a source); `start` fills the queue for two worker threads (`202`; `507 disk_full` with `fehlt_bytes`; `409 download_running`). `GET` is the live state (`laeuft`, `pause`, `rate_bytes_s`, `gesamt_bytes`, `geladen_bytes`, `dateien[]` with `status`, `geladen`, `sha256_status`, `fehler`). |
| `GET` / `POST /router/setup/selbsttest` | `POST {"aktion": "start" \| "abbrechen", "bausteine"?, "alle_modelle"?, "preset"?, "tests"?: [{"baustein", "modell"}]}`; `GET` the state (`laeuft`, `fertig`, `abgebrochen`, `ziel`, `ordner`, `kind {port, pid}`, `ok`, `fehler`, `tests[]` with `baustein`, `modell`, `art`, `status` `wartet\|laeuft\|ok\|fehler\|uebersprungen\|abgebrochen`, `dauer_s`, `hinweis`, `log`, `datei`). `409 no_preset` before step 5, `409 selbsttest_running`, `409 download_running`. |

**Downloads** (`router::Downloader`): libcurl, which `gufo.exe` already
links; `https://huggingface.co/<hf_repo>/resolve/<revision or
main>/<path>` from the catalogue entry (`hf_repo`/`hf_pfad`/`hf_revision`
per file when given, else the `quellen[]` folder); a `HEAD` compares the
size with the catalogue (`size_mismatch`), `401`/`403` is `gated` until a
token comes; the body streams into `<ziel>\<pfad>.part` and resumes with
a `Range` request; SHA-256 is computed while writing and compared with
the catalogue or, without one, the `X-Linked-ETag` (`sha256_status` `ok`,
`falsch`: the file stays as `.falsch`, `unbekannt`); five retries with
growing pauses; below 1 GB free the job pauses itself. The state is
written to `<ziel>\.einrichtung-downloads.json` after every change, so a
restarted router and the next `planen` find the digests of files loaded
earlier; files already present by size are not re-hashed. The Hugging
Face token lives only in the downloader's memory for the job and never
reaches the state file, the report or the log.

**Self-test** (`einrichtung::SelfTest`): one small request per chosen
block, one after the other (one model in memory), the requests of
`modell_pruefung.py`: chat `POST /v1/chat/completions` (one sentence,
160 tokens, thinking off), bilder `POST /v1/images/generations`
512x512 (the turbo model), stimme `POST /v1/audio/speech` (one sentence,
the first voice of `GET /v1/audio/voices?model=`), video `POST
/v1/videos` 640x352 1 s 20 steps, musik `POST /v1/audio/music` 5 s,
3d `POST /v1/3d/generations` and werkzeuge `POST /v1/images/upscale`
with a built-in 64x64 PNG, zweiter-rechner `GET <partner>/health`.
Models without a request (ASR, clone, voice design, Uni3C, InfiniteTalk,
RIFE, LoRAs) are `uebersprungen`, as is a model the target does not list
in `/v1/models`. After every case `POST /models/unload`. The cases come
from `einrichtung.json` next to the preset (`modelle`, `antworten`), or
the request names them in `tests`. A router in `--einrichtung` mode starts
the production router from the preset's `# start:` line (`# start-opt:`
and `# env:` applied to the child's environment only, `--host`/`--port`
replaced by `127.0.0.1` and a free port) as a child process
(`Worker::Spawn`, its output in the log as `model=selbsttest-router`),
waits for `/ready` (180 s), runs the cases over HTTP and stops the child
at the end; a router that already runs a preset is asked directly,
through its own loopback with its internal key (never a second router
from the same preset: worker ports and memory would collide). Each case has 15 minutes; red cases carry the
filtered cause in `hinweis` ("zu wenig Speicher" for `507` /
ResourceExhausted, the missing file, the worker error) and the target's
message in `log`. Results (txt, png, wav, mp4, glb) land in
`<daten>\jobs\selbsttest\`, with `selbsttest.json`; the report is also
written as `selbsttest` into `einrichtung.json`. A download that still
runs blocks the start (`409 download_running`); `abbrechen` stops the
running request (libcurl progress callback) and the child.

Live check 14.11.2026 (CPU build, `--einrichtung` on 8077, a preset with
only `[external/qwen3.5-4b]` on llama-server): the child router came up,
the chat case answered, the child was stopped; see the C5 commit.


## Endpoint Set

### Text endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/models` | List loaded model aliases and capabilities |
| `POST` | `/v1/responses` | Text/images, structured output, optional SSE streaming |
| `POST` | `/v1/chat/completions` | Main chat, streaming, image and tool API |
| `POST` | `/v1/completions` | Optional legacy text completion adapter |
| `GET` | `/health` | Process liveness and GPU context (aliases: `/v1/health`, `/healthz`, `/`) |
| `GET` | `/ready` | Model and backend readiness (aliases: `/v1/ready`, `/readyz`) |
| `GET` | `/metrics` | Prometheus-format operational metrics (text LLM serving only) |

### Other model services

| Method | Path | Condition |
| --- | --- | --- |
| `POST` | `/v1/embeddings` | EmbeddingGemma 2 serving is configured with `gufo serve embedding`.  A text server answers 501, and other servers answer 404 |
| `POST` | `/embeddings`, `/embedding` | llama.cpp's non-OpenAI embeddings form, on the same `gufo serve embedding` process; other servers answer 404 |
| `POST` | `/v1/rerank`, `/v1/reranking`, `/rerank` | Not implemented: a text server answers 501, and the router does not route these paths (no rerank model exists in gufo) |
| `POST` | `/v1/audio/transcriptions` | An STT implementation is compiled and loaded |
| `POST` | `/v1/audio/speech` | A TTS implementation is compiled and loaded |
| `POST` | `/v1/audio/music` | ACE-Step 1.5 music serving is configured with `gufo serve music` |
| `GET` | `/v1/realtime` | `serve asr`: transcription sessions, and spoken conversations for models that hear and speak |
| `GET` | `/voice` | `serve asr` with a conversational model: a browser client of `/v1/realtime` |
| `POST` | `/v1/systemone` | A decision model is configured with `gufo serve decision` |
| `POST` | `/v1/images/generations` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/images/edits` | Qwen-Image-2.1 image serving is configured |
| `GET` | `/sdapi/v1/loras` | Qwen-Image-2.1 image serving is configured; lists `--lora` adapters. A text server answers 501 |
| `POST` | `/v1/videos` | A validated operator-supplied MiniMax H3 checkpoint is configured |
| `GET` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |
| `GET` | `/v1/videos/{id}/content` | The requested MiniMax H3 job completed |
| `DELETE` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |
| `POST` | `/v1/images/upscale` | `gufo serve upscale` (Real-ESRGAN on the NPU, GPU or CPU); sync, or `"async": true` for a job read at `/v1/images/upscale/{id}[/content]` |
| `POST` | `/v1/videos/upscale` | `gufo serve upscale`: async video job (frames through FFmpeg, audio copied); status and MP4 (or with `"output_format": "png_zip"` a stored ZIP of lossless PNG frames) at `/v1/videos/{id}[/content]`, `DELETE` cancels. See [Real-ESRGAN](../models/realesrgan/README.md#images-and-videos-on-the-npu-gpu-or-cpu-gufo-serve-upscale) |
| `POST` | `/v1/3d/generations` | `gufo serve objekt` (TripoSG image-to-3D, 1.4.23): JSON `{model, image (base64 or data URL, PNG with alpha), steps, guidance, seed, resolution 256\|512, max_faces, preview}` answers 202 with a job snapshot and a `Location` header. TRELLIS.2 (`feat/trellis2-hq`) also takes `images` (1-4 views of one object instead of `image`), `resolution` 512\|1024\|1536 (cascade, needs the 1024 flows) and `multi_mode` `stochastic`\|`multidiffusion`; 400 `invalid_images`, `too_many_images`, `invalid_resolution`, `invalid_multi_mode` (see [trellis2.md](../models/trellis2.md)). The snapshot adds `views` and `multi_mode`, `data[0]` adds `resolution` (grid used) and `tokens`. The router relays the body unchanged |
| `POST` | `/v1/audio/isolate` | `gufo serve isolate` (inworld voice-isolator v1 on the GPU or CPU, [voice-isolator.md](../models/voice-isolator.md)): JSON `{model, audio (WAV / FLAC / MP3 / Ogg as data URL, base64 or https URL), response_format wav\|flac, sample_format s16\|f32 (WAV), background, async}` or multipart/form-data with the file in `file` and the same fields as text. Any rate and channel count in (mixed down, resampled with `core::Resample`); answers JSON `{id, object "audio.isolation", sample_rate 48000, channels 1, voice, background?: data URLs, input_seconds, input_sample_rate, seconds}`; `background` = input - voice. 400 `missing_audio`, `invalid_audio` (also: longer than `--max-seconds`), `unsupported_format`; 429 `queue_full` (8 waiting). The router relays it synchronously (`model` from the JSON or the form); for long files wrap it in `POST /v1/jobs` |
| `GET` | `/v1/audio/isolate/{id}[/content\|/voice\|/background]` | Worker only (direct port, after `"async": true`): status, the JSON result, or the raw `audio/wav` / `audio/flac` of one part; results stay an hour (16 at most) |
| `POST` | `/v1/audio/separate` | `gufo serve separate` (Mel-Band RoFormer vocals model on the GPU or CPU, [mel-band-roformer.md](../models/mel-band-roformer.md)): JSON `{model, audio (WAV / FLAC / MP3 / Ogg as data URL, base64 or https URL), stems ["vocals", "instrumental"] (aliases accompaniment, no_vocals, other), response_format wav, sample_format s16\|f32, async}` or multipart/form-data with the file in `file`, `stems` comma-separated. Any rate in (resampled to 44.1 kHz), mono answered in mono; answers JSON `{id, object "audio.separation", sample_rate 44100, channels, stems, <stem>: data URL per stem, input_seconds, input_sample_rate, input_channels, seconds}`; instrumental = mix - vocals; `seconds` is the job's wall time. 400 `missing_audio`, `invalid_audio`, `unsupported_format`, `unsupported_stem`, `invalid_stems`; 429 `queue_full`. The router relays it by `model`; for long files wrap it in `POST /v1/jobs`. Body limit (2.2.32): `serve separate` and `serve isolate` accept 256 MiB without `--max-request-bytes` (other workers 8 MiB; an explicit value wins), and the router front accepts at least 256 MiB on `/v1/audio/separate`, `/v1/audio/isolate` and `/v1/audio/convert` even when its own `--max-request-bytes` is lower (the section's `max-request-bytes` still applies at the worker) |
| `GET` | `/v1/audio/separate/{id}[/content\|/<stem>]` | Worker job reads (after `"async": true`): status, the JSON result, or the raw `audio/wav` of one requested stem; through the router with `?model=` or, without it, the one `serve separate` section; results stay an hour (8 at most) |
| `GET` | `/v1/3d/generations/{id}` | Snapshot `{status, progress, phase, data[0]: {vertices, faces, bbox, closed, volume, seconds, print?}}` |
| `GET` | `/v1/3d/generations/{id}/content` | The finished GLB (`model/gltf-binary`, `Content-Disposition: attachment`) |
| `GET` | `/v1/3d/generations/{id}/preview` | Three-view preview PNG of the mesh |
| `GET` | `/v1/3d/generations/{id}/print.stl` | Print-ready jobs: watertight binary STL in millimetres, Z up, feet at z = 0 (`model/stl`, attachment `{id}-druck.stl`); 404 `objekt_print_missing` otherwise |
| `GET` | `/v1/3d/generations/{id}/print.glb` | Print-ready jobs: the same body with vertex colours as GLB (Y up, metres, so it imports at its real size) |
| `DELETE` | `/v1/3d/generations/{id}` | Cancels or removes the job |

**Two request shapes for 3D: production `serve objekt` and the public
gufo3d provider.** The production worker (`gufo serve objekt`, the
`[external/triposg|trellis2|hunyuan3d-2.1|hi3d]` sections on both machines,
the `objekt_3d` MCP tool and the 3D page) takes its options **top-level**:
`{model, image | images, steps, guidance, seed, resolution, multi_mode,
max_faces, texture, texture_size, print_ready, print_eye_height_mm |
print_height_mm, print_eye_ratio, print_format, preview, source_job |
mesh}` (`media/objekt_service.cpp`).
Since 2.2.32: `resolution` follows the runner (TripoSG 256 / 512 /
1024 / 1536 / 2048, default 1024 (22.12.2026); above 512 a blockwise refinement, much
slower; from 1024 on TripoSG raises the surface level by up to +0.45 on
small flat plateaus just above 0, which closes rolled hems; worker
environment `GUFO_TRIPOSG_ISO_LOCAL=0` turns it off,
`GUFO_TRIPOSG_ISO_LOCAL_GRAD` / `GUFO_TRIPOSG_ISO_LOCAL_MAX` tune it, see
[triposg.md](../models/triposg.md); TRELLIS.2 256 / 512 / 1024 / 1536), and `metallic_scale` 0..1
(TRELLIS.2 with texture, factor on the predicted metallic, default 1;
400 `invalid_metallic_scale` otherwise). The public
extension gufo3d 0.3.0 (D3rPapst/3d-gufo-extension, `gufo serve
object-generation`, upstream object-generation contract) takes only
`image`, `seed`, `steps`, `guidance` and `response_format` top-level and
everything else under **`gufo`**: `gufo.resolution`, `gufo.max_faces`,
`gufo.view_2`..`gufo.view_4` (instead of `images`), `gufo.multi_mode`,
`gufo.texture`, `gufo.mesh` (instead of `source_job`),
`gufo.print_ready`, `gufo.print_height_mm` / `gufo.print_eye_height_mm`;
it returns one file per job (`response_format` `glb` or `stl`, no
preview) and refuses unknown fields with 400. A body written for one does
not work on the other: production reads only top-level fields and
ignores a `gufo` object (the job runs with default resolution, faces and
no print step; Hi3D answers 400 `missing_mesh` when the mesh is only in
`gufo.mesh`), the provider refuses top-level `resolution` & co. The
router relays both unchanged and does not translate; production keeps
the top-level shape (no behaviour change in 2.2.29), and a client must
send the shape of the server behind the model id.

**Rigging and texturing (2.2.31): `/v1/3d/rig`, `/v1/3d/paint`.** UniRig
(`unirig`) and Hunyuan3D-2.1 Paint (`hunyuan3d-2.1-paint`) run in the
object generation worker `gufo-3d.exe` (gufo3d 0.3 extension on the
upstream object-generation host, `args = serve object-generation`, own exe
next to `gufo.exe`). The router routes `POST /v1/3d/rig` and `POST
/v1/3d/paint` by the body's `model` like `/v1/3d/generations`, records the
worker's job id (`rig_...`, `paint_...`) and routes `GET|DELETE
/v1/3d/rig/{id}[/content]` and `/v1/3d/paint/{id}[/content]` to the
worker that owns the job (or by `?model=`); `/v1/jobs` wraps both paths
(the result is `model.glb` + `response.json`). Bodies:
`/v1/3d/rig {model, mesh (base64 GLB or data URL), seed?, gufo:
{skeleton_class?, rigid_head?, full_hands?}}` (`full_hands`, 2.2.33: the
complete humanoid with 22 body and 30 hand joints, only for
`skeleton_class` `vroid`; the worker answers 400 for a class without a
fixed joint list), `/v1/3d/paint {model, mesh, images
[1..4 data URLs] | image, seed?, steps?, guidance?, gufo: {views?,
resolution?, super_resolution?, pbr?, all_references?}}`. A paint body with
mesh and several images can exceed the default 8 MB: the worker section
sets `max-request-bytes`, the router's own `--max-request-bytes` (64 MB in
production) caps what it accepts. A `[remote/...]` section without a local
twin may name `modality = objekt`, `isolate` or `object-generation`.

**Print-ready 3D (druckfertig, 2.2.18, worker branch `feat/druckfertig-worker`).**
`POST /v1/3d/generations` takes, for TRELLIS.2 and TripoSG alike:

| Field | Default | Meaning |
|---|---|---|
| `print_ready` | `false` | Also build one watertight, smooth body for printing (CPU, after the GLB) |
| `print_eye_height_mm` | 28 when no height is sent | Figures: sole to eyes in mm; eyes sit at `print_eye_ratio` of the body height |
| `print_eye_ratio` | 0.93 | 0.5..1 |
| `print_height_mm` | – | Total height in mm instead (objects without eyes); not together with `print_eye_height_mm` |
| `print_format` | `both` | `stl`, `glb` or `both` |

Heights are 1..2000 mm; bad values answer 400 (`invalid_print_ready`,
`invalid_print_height`, `invalid_print_eye_ratio`, `invalid_print_format`).
Old clients are unchanged (`print_ready` is off), and workers without the
feature ignore the fields. The step (`src/core/mesh/print_ready.cpp`, a C++
port of the proven Python reference `reparatur.py` + `stl_miniatur.py`):
voxelise the surface (720 cells on the long axis, at most 48 M voxels; compact
objects get coarser voxels), close 2 voxels (dilate, fill holes per Z slice so
an open hem becomes solid; a slice whose ring is open at one spot, such as a
robe lapel, and whose filled area is below 0.6 × the running median over 41
slices gets a 2-D closing with a growing disk r = 2, 4, 6, 9, 12, 16, 22 until
the area reaches 0.8 × the median, so no crack runs through the body; fill
holes in 3-D, erode), keep the largest piece,
Gaussian σ 1 voxel, linear zoom ×1.3, marching cubes at 0.5, snap every vertex
within 2.5 voxels onto the original surface (face and finger detail), Taubin
6 iterations, colours from the nearest original surface point; then Z up, feet
at z = 0, centred in X/Y and scaled to the height. `print.glb` has a
double-sided material (the snapping leaves ~0.2 % tiny folds that would show
as see-through specks; reverting those snaps makes spikes). The snapshot
reports it in `data[0].print` `{status completed|failed, error?, stl_url?,
glb_url?, watertight, open_edges, bodies, faces, vertices, size_mm [x, y, z],
height_mm, volume_mm3, scale, grid, snapped, open_slices, patched_slices,
seconds, check}`; `check` is the output check `{watertight, boundary_edges,
nonmanifold_edges, winding_consistent, volume_positive, bodies, line}` with
`line` = "watertight yes, boundary edges 0, non-manifold edges 0, winding
consistent yes, volume > 0 yes, bodies 1" (a failed check keeps the files and
sets `error`). A failure of the step leaves the job completed with its normal
GLB. Phase `print` (98-99 %) while it runs.
Measured on a 1024 TRELLIS.2 figure (1 M faces): see
[TRELLIS.2](../models/trellis2.md#print-ready-druckfertig).

As in llama.cpp, vLLM, TEI and Ollama, these routes ignore request fields they
do not know, so a client that adds one still works. Known fields whose behavior
a route cannot provide, such as transcription timestamps or video
reference-image conditioning, are refused with 400 rather than dropped.

Use `gufo serve image --model SNAPSHOT_DIR` for
[Qwen-Image-2.1](../models/qwen-image-2.1.md). Generation accepts JSON;
editing accepts multipart PNG/JPEG references. Both return base64 PNG data
and work through llama-swap's image routes. LoRA adapters registered with
`--lora NAME=PATH` are selected per request with the `loras` field; see
[LoRA adapters](../models/qwen-image-2.1.md#lora-adapters).

Qwen3-TTS serving is enabled with a dedicated model process. All three 12Hz
1.7B variants are supported; the variant is detected from the checkpoint's
`tts_model_type` and determines both the advertised model id and the request
fields that are required:

```sh
./result/bin/gufo serve --port 8080 tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

Start ASR separately with `gufo serve asr --model DIR`. Both speech
commands accept `--model`, `--context`, and `--served-model-name`, plus the
shared HTTP options. Context defaults are 4096 for TTS and 1024 per chunk
for ASR. Route separate model processes through llama-swap when one public
API URL should offer both synthesis and transcription.

| Variant | Model id | Voices | Additional required fields |
| --- | --- | --- | --- |
| CustomVoice | `qwen3-tts-12hz-1.7b-customvoice` | `talker_config.spk_id` names | `voice` |
| VoiceDesign | `qwen3-tts-12hz-1.7b-voice-design` | `voice-design` | `instructions` |
| Base | `qwen3-tts-12hz-1.7b-base` | `voice-clone` | `reference_audio`, plus `reference_text` unless `voice_clone_mode` is `speaker_embedding_only` (`400 missing_reference_text` otherwise: the provider declares reference audio *required*) |

A provider that declares reference audio *optional* (VoxCPM2, Fish
Drama-3, Ming TTS: it can clone from the clip alone) takes
`reference_audio` without `reference_text` as `speaker_embedding_only`
cloning since 2.0.5, no error; `voice_clone_mode: "icl"` without a
transcript still answers `400 missing_reference_text`, and a transcript
with the clip is ICL cloning as before.

`GET /v1/audio/voices` lists the advertised voices. CustomVoice exposes the
speaker names in `talker_config.spk_id`, while VoiceDesign and Base expose a
single placeholder name because their timbre comes from `instructions` or
`reference_audio` per request.

A Base checkpoint can additionally advertise operator-registered named voices,
so clients select a speaker by name instead of uploading a reference clip on
every request:

```sh
./result/bin/gufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav
```

`--voice NAME=PATH` is repeatable. The reference transcript comes from
`--voice-text NAME=<transcript or path>`, which is also repeatable and may
appear before or after its matching `--voice`:

```sh
./result/bin/gufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav \
  --voice-text "narrator_ita=Questo racconto e' cresciuto..." \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice-text narrator_eng=/persist/models/audio/clear-english-voice.txt
```

A `--voice-text` value that names an existing file is read for its contents;
anything else is used as the transcript itself. Resolution order is
`--voice-text`, then a `.txt` sidecar beside the WAV
(`clear-english-voice.txt` for the example above), and with neither the preset
falls back to `speaker_embedding_only` cloning, which needs no transcript.

`--voice-lang NAME=LANGUAGE` binds a language to a voice. It supplies the
default when a request omits `language`, so a caller naming an Italian voice
does not have to repeat it -- without this the request would fall back to the
global `english` default and synthesize the voice in the wrong language. An
explicit request `language` still wins, so a voice can be driven in another
language deliberately.

A transcript that does not match its reference audio is worse than no
transcript: synthesis runs to the `max_new_tokens` cap, so a short input can
return several minutes of unusable audio. Preset names join
`voice-clone` in `/v1/audio/voices`, and a request naming a preset must not
also send `reference_audio`, `reference_text`, or `voice_clone_mode` --- the
preset already supplies them. Presets require a checkpoint that supports
reference presets (such as Qwen3-TTS Base); CustomVoice selects a trained
embedding and VoiceDesign is driven by `instructions`, so neither has anything
to apply them to. A request that omits `voice` gets the model's declared
default voice (such as `voice-clone`), falling back to the first name in
`/v1/audio/voices`; a preset is never chosen implicitly.

`POST /v1/audio/speech` accepts `model`, `input`, `voice`, `response_format`,
`speed`, `language`, `instructions`, `seed`, `max_new_tokens`, `greedy`,
`stream_format`, talker `temperature`/`top_k`/`top_p`/`repetition_penalty`, and
predictor `subtalker_dosample`/`subtalker_temperature`/`subtalker_top_k`/`subtalker_top_p`.
Checkpoints that support reference conditioning additionally accept
`reference_audio`, `reference_text`, `voice_clone_mode`.
Unknown fields are ignored. `response_format` supports buffered `wav` and
streaming `pcm`; `stream_format: "sse"` emits OpenAI audio events with base64
PCM. `speed` supports `1.0` only; input is capped at 16384 UTF-8 bytes and
`max_new_tokens` at 8192 (default 3000). Output is mono 16-bit PCM at the
model's output sample rate (24 kHz for Qwen3-TTS).

`POST /v1/audio/music` (`gufo serve music`, ACE-Step 1.5 XL) accepts `prompt`
(or `tags`), `lyrics`, `duration` (1--600 s, default 30; source tasks take
the source length instead), `seed`, `steps` (1--200), `shift` (1--5),
`guidance_scale` (1--15), `cfg_interval_start` / `cfg_interval_end` (0--1),
`bpm`, `keyscale`, `timesignature`, `language`, `audio_codes`, `lm_cfg`,
`lm_temperature`, `lm_top_p`, `task`, `source_audio`, `reference_audio`,
`repaint_start`, `repaint_end`, `repaint_mode`, `repaint_strength`,
`cover_strength`, `cover_noise_strength`, `track`, `track_classes`,
`vae_sample`, `dcw`, `dcw_mode`, `dcw_scaler`, `dcw_high_scaler`, `normalize`,
`normalization_db`, `response_format`, `bitrate_kbps` and `async`. `steps`,
`shift` and `guidance_scale` default to the loaded variant's official
values: turbo 8 steps, shift 3, no guidance (guidance is always 1 on turbo,
as the official pipeline forces it); sft 50 steps and base 32 steps, both
shift 3 and APG guidance 7 (two DiT passes per step, so about twice the
time per step). The status JSON reports `variant`, `task`, `steps`,
`shift`, `guidance_scale` and `duration` as used. `response_format` is `wav` (default, 48 kHz
stereo 16-bit PCM, `audio/wav`), `mp3` (`audio/mpeg`) or `aac` (alias `m4a`,
`audio/mp4`); anything else is a 400 `unsupported_format`. `mp3` and `aac`
are transcoded from the finished WAV by FFmpeg (`ffmpeg` on the PATH or
`GUFO_FFMPEG`, started directly without a shell) at the constant bitrate
`bitrate_kbps` (integer 96--320, default 192; `-codec:a libmp3lame` or
`aac`, `-b:a <kbps>k`). The answer, and `GET /v1/audio/music/<id>/content`
in async mode, carries the format's `Content-Type` and
`Content-Disposition: attachment; filename="output.<wav|mp3|m4a>"`, so a
router job stores it as `output.wav`, `output.mp3` or `output.m4a` (router
jobs name the file from the content type, `jobs.cpp` `ExtensionFor`:
`audio/mp4` and `audio/aac` map to `m4a`; an earlier version of this page
said `output.bin`). When FFmpeg is missing or fails the job ends `failed` with
`"<format> encoding needs ffmpeg: ..."` (HTTP 500 on the content read), one
error line is logged and the temporary WAV is left in the temp directory
(its path is in the message). The job status JSON reports `response_format`
and, for `mp3` / `aac`, `bitrate_kbps`.

Model variants and files: `gufo serve music --model DIR` reads
`DIR/dit.safetensors` (the ComfyUI `acestep_v1.5_xl_turbo_bf16` file or a
converted one), `text_encoder.safetensors`, `vae.safetensors` (the Diffusers
Oobleck file, encoder and decoder), `tokenizer.json`,
`silence_latent.safetensors` and, when present, `lm.safetensors`. `--dit
sft` / `--dit base` select `DIR/dit-sft.safetensors` /
`DIR/dit-base.safetensors`, `--dit FILE` any file; `--lm none|0.6b|1.7b|4b|FILE`
picks the 5 Hz planner (`DIR/lm-<size>.safetensors`). The sampler variant
comes from the DiT file's `gufo.variant` / `model_version` metadata, else
from its file name, else `--variant turbo|sft|base`; the default model id
is `ace-step-1.5-xl-<variant>`. `tools/ace_step/convert_hf_to_gufo.py dit
HF_DIR DIR/dit-sft.safetensors` merges the Hugging Face shards (F32) into
one BF16 file with that metadata; `... lm HF_LM_DIR DIR/lm-1.7b.safetensors`
does the same for the planners (0.6B, 1.7B, 4B; the geometry is read from
the weights). One worker serves one variant; expose three model ids with
three presets (`--dit turbo|sft|base` and `--served-model-name`).

Tasks (`task`, the official ACE-Step task types): `text2music` (default),
`repaint`, `cover` and `cover-nofsq` run on every variant; `extract`,
`lego` and `complete` need the base model (400 `unsupported_task`
elsewhere, sft included, as the official UI restricts them). Every task but
text2music needs `source_audio` (a data URL, raw base64 or a public https
URL, up to 256 MB and 600 s; WAV of any PCM / float depth and channel count
is decoded directly, other formats through FFmpeg, then resampled to 48 kHz
stereo like the official `_normalize_audio_to_stereo_48k`; 400
`missing_source_audio` / `invalid_audio`). The source is VAE-encoded
(`vae_sample`, default true, draws `latent_dist.sample()` from the seed
like the official pipeline; false uses the mean) and sets the duration (a
remainder below one 40 ms latent frame is dropped). `cover` quantizes the
source latents through the FSQ audio tokenizer and the detokenizer (the
official `is_covers` round trip), `cover-nofsq` conditions on the raw
latents; `cover_strength` (0--1, default 1) switches to the plain
text2music conditions after that fraction of the steps and
`cover_noise_strength` (0--1, default 0) starts from the renoised source at
the nearest schedule value. `repaint` regenerates `repaint_start` ..
`repaint_end` seconds (`repaint_end` < 0 = the end of the source; a start
below 0 or an end past the source extend the song with silence, i.e.
outpainting) with the explicit 0/1 chunk mask, silence in the span, the
official step injection, latent crossfade and waveform splice:
`repaint_mode` `conservative` / `balanced` (default, with
`repaint_strength` 0--1, default 0.5) / `aggressive`. `lego` keeps the
source inside the span and adds the `track` stem there (`repaint_start` /
`repaint_end` as for repaint, default the whole song); `extract` pulls the
`track` stem (`vocals`, `drums`, `bass`, `guitar`, `keyboard`, `strings`,
`synth`, `brass`, `woodwinds`, `percussion`, `fx`, `backing_vocals`) out of
the source; `complete` adds `track_classes` (array of stem names) to the
source. `reference_audio` (same forms as `source_audio`) gives the timbre:
three 10 s excerpts (chosen from the seed) are VAE-encoded for the timbre
encoder, as the official `process_reference_audio` does. The 5 Hz planner
runs for text2music only (the official pipeline skips it for cover,
repaint and extract; its lego / complete planning is not ported).
Differences from the official sampler: Euler only (no Heun, SDE, DCW
correction, velocity clamp / EMA, retake or flow-edit), APG guidance as
`apg_forward` (momentum -0.75, norm threshold 2.5), and one audio
tokenizer codebook convention (ComfyUI's symmetric FSQ, which gufo's
detokenizer already used).

Live preview of a running music job: `GET /v1/audio/music/<id>/preview`
answers the newest preview as `audio/wav` (mono 24 kHz 16-bit, about 6 s
around the middle of the song, or the whole song when shorter) with the
headers `X-Gufo-Preview-Step` / `X-Gufo-Preview-Steps` (the diffusion step
it was decoded from), `X-Gufo-Preview-Seconds` (where the window starts in
the song) and `X-Gufo-Preview-Window` (its length); 204 while there is none
yet, 404 for an unknown job. The status JSON carries `preview_url` (relative,
`/v1/audio/music/<id>/preview`, `null` before the job runs) and
`preview_step` / `preview_steps` / `preview_seconds` / `preview_window` /
`preview_at` once a preview exists (`preview_step` is `null` before). The
preview is the sampler's clean estimate `x0 = x_t - t * v` of the current
step (the same point the final Euler step reaches) decoded by the VAE for
the window only, so it sounds rough early on and like the result on the last
step. Previews cost nothing unless wanted: the request opts in with
`"preview": true` (also `"always"`, `{"always": true, "every": N}` or the
image form `"gufo": {"preview": {...}}`; `every` 1..50, default 2 = every
second step plus the last), or a client fetches `/preview`, which keeps
previews on for 10 s. A preview never renders while the previous one is
younger than 3 s; each one logs `preview step=... decode_ms=...`. The
router does not relay `/preview` yet (its music job reads know only the
status and `/content` paths), so ask the music worker directly; a router job
of a music request shows the worker's id as `music_id`.

`GET /v1/audio/speech/stream` upgrades to the vLLM-Omni incremental-text
WebSocket protocol. [TTS streaming examples](../models/qwen3-tts.md#sampling)
cover per-session configuration, audio events and optional sentence/clause
segmentation. Output streaming does not change model prompt construction.
HTTP/1.1 streams use chunked transfer encoding; failed generation omits the
terminal chunk so clients can detect truncated audio. SSE also reports an error
event, while WebSocket speech reports an error without `audio.done`.

Qwen3-ASR serving uses its own model process:

```sh
./result/bin/gufo serve asr \
  --model /var/llms/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/<revision>
```

`POST /v1/audio/transcriptions` accepts OpenAI-compatible multipart fields
`file`, `model`, `language`, `prompt`, `response_format`, `temperature`, and
`max_tokens`, and `stream`. The native route is deterministic (`temperature=0`)
and supports `json`, `text`, and `verbose_json`. `stream=true` with JSON emits
OpenAI transcript delta/done events. Long uploads are split within model
capacity; `max_tokens` applies per chunk. Logprobs (`include[]`) requests are
rejected; unknown fields are ignored.
A `file` the model cannot decode returns 400 `invalid_audio_input` (an
`invalid_audio_input` error event when streaming); other failures return 500
`transcription_failed`.

`timestamp_granularities[]` (one field per value, `word` and/or `segment`)
needs `response_format=verbose_json`; other formats answer 400
`invalid_response_format`, other values 400 `invalid_timestamp_granularity`.
`segments` is always listed. With `word`, the response also lists
`"words": [{"word", "start", "end"}]` (seconds from the start of the audio,
the word without surrounding spaces, punctuation attached as the model wrote
it). Only runners with word alignment fill it (the Whisper extension, from
extension API 0.3.9: `TranscriptionRequest::word_timestamps`,
`TranscriptionResult::words`); Qwen3-ASR and other runners answer
`"words": []`. The router passes the multipart body through unchanged.

`GET /v1/realtime?intent=transcription` upgrades to OpenAI's manual-commit
transcription WebSocket interface. [ASR streaming examples](../models/qwen3-asr.md#streaming-a-file)
describe PCM format, append/commit/clear, event IDs and limits. WebSockets use
the same connection limits as HTTP. Messages are
bounded to 4 MiB, queued input to 8 MiB/128 messages, and unconsumed output to
a five-second socket timeout. Native generation observes close/disconnect;
no per-server streaming flag or extra model is required.

Models with live transcription stream text deltas while audio is still being
appended, and `turn_detection: {"type": "server_vad"}` lets the server find
turns (`input_audio_buffer.speech_started`/`speech_stopped`, then the
commit). Without `intent`, models that hear and speak hold an OpenAI Realtime
conversation on the same path: audio and text input, streamed text and 24 kHz
speech replies, function tools, `response.cancel`, interruption by user
speech and `conversation.item.truncate`. The handshake selects the
`realtime` subprotocol a client offers. `GET /voice`, served when the model
holds conversations, is a browser client for it. Event-level behavior is
documented by the model's provider (for example the LFM3-Audio extension).

`POST /v1/systemone` (`gufo serve decision`) answers one JSON decision
request with the loaded model; a `model` field, when present, must name it.
Malformed JSON and requests the model rejects return 400, and requests are
serialized over the one loaded model.

The MiniMax H3 subset follows the asynchronous OpenAI-style video resource
shape and is versioned independently as `gufo.video-api.v1`. Its frozen
presets and numerical qualification are documented in the
[H3 upstream contract](models/minimax-h3/QUALITY.md).
Create requests accept both `application/json` and OpenAI-client-compatible
`multipart/form-data`; duplicate form fields, malformed boundaries, unsupported
media types, and reference-image parts fail explicitly.
Optional `first_frame` and `last_frame` anchors condition generation on a
keyframe, alone or together: a base64 PNG, JPEG or WebP data URL in JSON, or a
file part in multipart. Remote URLs are not fetched. With an anchor, `size`
sets the pixel budget and the first keyframe (or a lone last one) sets the
aspect ratio, so the video follows the keyframe's shape instead of being
squeezed into `size`; the job telemetry reports the generated canvas. A
keyframe outside 1:4 to 4:1 fails the job. An anchor that is not a
data URL or upload, is empty, exceeds 20 MiB, or does not decode returns 400
`invalid_frame_image`. `input_reference` and `references` remain unsupported
and return 400 `unsupported_input_reference`. See
[keyframe conditioning](models/minimax-h3/README.md#cli-and-server).
H3 accepts `seconds` as a JSON number or string (including multipart), at
`512x512` or `1344x768`. Durations from 5 seconds are converted to 24-fps frames
and rounded up to the official VAE grid (`17n + 5`), within upstream's
15-second ceiling: 5 → 124 frames, 10 → 243, 14 → 345. The maximum is
`14.375` seconds (345 frames); `15` would round to 362 frames and is rejected,
as upstream does. An explicit `gufo.frames` must match the aligned duration.
The one-second/22-frame diagnostic extension remains available.
The encoder accepts at most 4,096 tokens after tokenization and normalization.
There is no 4,096-byte prompt limit. HTTP request bodies remain bounded by
`--max-request-bytes`; token-limit violations fail the asynchronous job before
prompt-encoder weights or activations are allocated.
The bounded worker retains prompt text only in volatile queued or active
request memory, persists only its SHA-256 digest, and wipes both source and
active string storage after transfer and completion. Completed MP4s are probed
for H.264/AAC codec, geometry, rates, duration, and A/V synchronization before
atomic publication.

## Embeddings

EmbeddingGemma 2 (`google/embeddinggemma-2`) serves text, image, video and audio embeddings from its own model process.  It is a 768-dimension, BF16, 8192-token-context encoder:

```sh
./result/bin/gufo serve --port 8080 embedding --model /persist/models/embeddinggemma-2
```

`--model` must name an EmbeddingGemma 2 checkpoint directory, and `--served-model-name` overrides the default model ID `embeddinggemma-2`.  The process refuses to start on any other directory and in a build without the HIP backend.  There is no `--sessions` or `--context` option, because requests share one encoder.  Requests that wait for the device share batches of up to 8,192 tokens, except that a request with an image, video or audio runs in a batch of its own.  When the device is free, the oldest waiting request runs one batch for itself and the requests behind it.  The batch takes whole requests in arrival order until the next one does not fit or has an image, video or audio.  A lone request runs at once.  A request that fits in one batch never spans two.  A request larger than one batch is split, and after each of its batches it goes behind the requests that arrived meanwhile, so a short request waits for at most one batch of a long one.  Route this process through llama-swap when one public URL should offer embeddings alongside text, speech, or images.

**Production (fork, .198 and .56): no embeddings, no rerank.** Embeddings
exist only where a router preset has a section with `args = serve
embedding` and an EmbeddingGemma 2 checkpoint. None of the shipped presets
has one (the live presets of both machines, `einrichtung/bausteine/*.ini`),
so there `POST /v1/embeddings` finds no model: an unknown or missing
`model` is 404 `model_not_found`, a text model's id reaches its LLM worker,
which answers 501. Rerank (`/v1/rerank`, `/v1/reranking`, `/rerank`) is not
implemented at all (501 on a text server, not routed by the router); the
`text` area and the daily-limit exemption that name "embeddings, rerank"
only classify these paths. Agents and pages must not offer either unless
an embedding section is added.

`POST /v1/embeddings` follows the OpenAI request shape:

```json
{
  "model": "embeddinggemma-2",
  "input": ["task: search result | query: how do I cook rice?",
            "title: none | text: Rinse the rice, then simmer it covered."],
  "encoding_format": "float",
  "dimensions": 256
}
```

The response holds one embedding per input in request order:

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456, "..."]},
    {"object": "embedding", "index": 1, "embedding": [0.0098, 0.0311, "..."]}
  ],
  "model": "embeddinggemma-2",
  "usage": {"prompt_tokens": 41, "total_tokens": 41}
}
```

- `input` is required.  It is a string or an array of 1 to 2048 strings or typed content objects.  The server rejects empty strings.  Token-array input, meaning integers or arrays of integers, is not supported and returns 400 `unsupported_input`, so send text.
- `model` is optional.  When present it must equal the served model ID, or the request returns 404 `model_not_found`.
- `encoding_format` is `float` by default or `base64`.  Base64 carries the little-endian float32 bytes of the vector, as OpenAI's SDKs expect.  The server writes floats with enough digits to round-trip a float32 exactly.
- `dimensions` is optional and must be 128, 256, 512, or 768, which is the default.  Any other value returns 400 `invalid_dimensions`.  A smaller value keeps the leading components of the normalized vector, which is Matryoshka truncation, and renormalizes them to unit length.
- `user` is accepted and ignored when it is a string, and a non-string `user` returns 400 `invalid_parameter_type`.
- `prompt_name` is optional; see task prefixes below.
- `video_options` optionally selects video FPS, frame cap, overflow strategy, timestamps and the per-frame vision budget (`max_soft_tokens`: 70, 140, 280, 560 or 1120; 140 is the default); see [video inputs](models/embeddinggemma-2/README.md#video).
- `mm_processor_kwargs` is optional, as in vLLM.  Its only key, `max_soft_tokens`, selects the image budget of the checkpoint's `Gemma4ImageProcessor` for every image of the request: 70, 140, 280 (the default), 560, or 1120 soft tokens.  Absent, null or empty `mm_processor_kwargs` keeps the default. Any other key or value returns 400 `invalid_mm_processor_kwargs`, and a non-object returns 400 `invalid_parameter_type`. Video frames keep their separate budget, `video_options.max_soft_tokens`. The 32-image request cap is a server resource limit across all inputs, independent of the selected budget; see [image limits and memory](models/embeddinggemma-2/README.md#images).
- `truncate` is optional and `false` by default; see the token limit below.  A non-boolean `truncate` returns 400 `invalid_parameter_type`.  As in llama.cpp, TEI and vLLM, the server ignores members it does not know.
- As in llama.cpp, `embd_normalize` and `content` are accepted here too; see the native route below.  A request with `content` and no `input` gets the native response.
- Every vector is mean-pooled and L2-normalized, so the dot product of two vectors is their cosine similarity.
- Each input may hold at most 8192 tokens, counting the `<bos>` and `<eos>` markers the tokenizer adds.  By default the server refuses longer inputs instead of truncating them, with 400 `context_length_exceeded`, and the message names the input index.  With `"truncate": true` it keeps the first 8190 tokens of each longer input between the markers instead; only `--max-request-bytes` then limits a text input's length.  An input with images, video or audio is truncated only when all of its media tokens fit in the kept tokens; otherwise it is still refused.  `usage.prompt_tokens` and `usage.total_tokens` count every token embedded for every input, markers included.
- Errors use the standard error object.  Other 400 codes are `too_many_videos`, `invalid_video_input`, `invalid_video_options`, `too_many_audio`, `invalid_audio_input`, `too_many_images`, `invalid_image_input`, `parse_error`, `invalid_request_body`, `missing_input`, `empty_input`, `too_many_inputs`, `invalid_encoding_format`, `invalid_mm_processor_kwargs`, and `invalid_parameter_type`.  A client disconnect returns 499 `cancelled`, and a request whose client disconnects before its next batch does not use the device again.  A failed encode returns 500 `embedding_failed` to every request with inputs in the failed batch.  A service that is not ready returns 503 `embedding_service_unavailable`.  A GPU failure that the device probe confirms returns 503 `device_lost` and shuts the server down as described under [Lifecycle and limits](#lifecycle-and-limits).  The usual `--max-request-bytes` and request logging apply.

Typed items follow llama.cpp's form: `{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}},{"type":"text","text":"\n"}]}`. Each item produces one vector in the same space as text. Text parts retain their order and whitespace. PNG, JPEG and WebP use the existing image reader, including public-HTTPS checks and the shared 20 MiB / 15-second budget. Embeddings accept at most 32 images per request, 32 megapixels per image, and 32,768 pixels on either side. Image soft tokens and their markers count toward context and usage. A request with images runs in its own device batch, in arrival order, and its soft tokens count toward the 8,192-token batch. The first image request loads the vision weights in that batch. See [image embeddings](models/embeddinggemma-2/README.md#images) for exact preprocessing and index migration. Audio uses typed `input_audio` parts with raw base64, audio data URLs or public HTTPS URLs; WAV, FLAC, MP3 and Ogg are supported. Up to 32 clips of 30 seconds each share the image read budget. Actual subsampled audio tokens and their boundary markers count toward context and usage. See [audio embeddings](models/embeddinggemma-2/README.md#audio) for decoding, preprocessing, bounds and examples. Video uses typed `input_video` parts with raw base64, video data URLs or public HTTPS URLs, producing one jointly encoded vector per input. MP4/MOV and WebM/Matroska share the same media read budget. Defaults sample 1 FPS, uniformly capped at 32 frames with 140 soft tokens per frame; a request holds at most 64 selected frames and 8,960 video soft tokens. See [video embeddings](models/embeddinggemma-2/README.md#video) for `video_options`, timestamp framing, audio-track treatment and decoding limits.

**llama.cpp's `POST /embeddings`.** Clients written for llama-server's non-OpenAI route, such as Frigate 0.18's semantic search, can use `POST /embeddings` (or its older alias `POST /embedding`) on the same process.  It shares the model, tokenization, image reader, pooling, limits and errors of `/v1/embeddings`, and differs in two ways:

- The input is `input`, or llama.cpp's older `content` when `input` is absent.  Besides strings and typed content objects, an item may be `{"prompt_string": "...", "multimodal_data": ["<base64>", ...]}`: each `<__media__>` marker in the string stands for the next base64 file, in place.  As in llama.cpp, a file that starts like WAV, MP3 or FLAC is audio, as is Ogg here; anything else must be a PNG, JPEG or WebP image.  The number of markers must equal the number of files, or the request returns 400 `invalid_multimodal_data`.  Gufo always uses llama.cpp's default marker; it serves no `/props`, and clients such as Frigate fall back to that marker when `/props` is missing.
- The response is llama.cpp's bare array, one item per input in request order, with the pooled vector nested in a one-element list and no `model` or `usage`:

  ```json
  [{"index": 0, "embedding": [[0.0123, -0.0456, "..."]]}]
  ```

On both routes, `embd_normalize` is accepted only as `2`, the Euclidean default that every EmbeddingGemma 2 vector already has; other values return 400 `unsupported_embd_normalize`.  As in llama.cpp, the native form validates `encoding_format` but always returns floats.  `dimensions`, `mm_processor_kwargs`, `prompt_name`, `truncate` and `user` behave as on `/v1/embeddings`.  Token arrays and per-token (`--pooling none`) output stay unsupported, and unknown members are ignored.

**Task prefixes.** EmbeddingGemma 2 was trained with short task prefixes, and by default the server does not add them, so clients must.  Queries use `task: search result | query: {text}`, and documents use `title: none | text: {text}`, or `title: {title} | text: {text}` when a title is known.  Omitting the prefixes still works but lowers retrieval quality.  Embed a query and its documents with matching conventions.  A client that cannot change its input can send `"prompt_name"` with a name from the checkpoint's `config_sentence_transformers.json` `prompts` (for example `query` or `document`), and `--default-prompt-name NAME` applies one to requests that name none.  As the model card advises, the default skips inputs without text, so images and audio alone embed unprefixed; a requested `prompt_name` prefixes every input, as in sentence-transformers.  An empty `prompt_name` applies none, even with a default.  An unknown name returns 400 `invalid_prompt_name`, and an unknown `--default-prompt-name` fails startup.  `usage` counts the prompt's tokens.

## Internal Request Model

Text endpoints use `ChatRequest` and `SamplingConfig` at the
[backend boundary](../../src/cli/serve/text_generation_backend.hpp).
Chat messages retain roles, reasoning, tool calls and image content until the
model's tokenizer and template turn them into model input. The scheduler owns
request limits, cancellation, cache accounting and completion state.

## OpenAI input token counts

`POST /v1/chat/completions/input_tokens` and
`POST /v1/responses/input_tokens` accept the same request body and model
selection as their respective generation endpoints and return:

```json
{"object":"response.input_tokens","input_tokens":123}
```

Responses follows OpenAI's input-token-count response shape; Chat Completions
uses the equivalent llama-server extension. Counts include the model's chat
template, system/instructions, tools and tool history, reasoning settings,
structured-output instructions and supported image tokens. They describe the
complete prompt, independent of any cached prefix, and agree with Chat
`usage.prompt_tokens` or Responses `usage.input_tokens` for the same request.

Counting does not schedule inference, prefill or generation, and does not
update the continuation cache or generation metrics. It can count prompts
larger than the execution context so clients can decide how much to trim.
Image inputs still undergo the usual image loading and validation and may
populate the CPU image-preprocessing cache. Generation options are validated as
usual, but `stream: true` is accepted and still returns
one JSON count response. Output-token limits are not added to `input_tokens`.
Malformed requests return 400, a model that is not served returns 404, and a
backend without prompt-count support returns 501. As with generation, Responses
clients must supply the complete conversation; server-side history is not
resolved by these endpoints.

## Responses API Subset

`POST /v1/responses` accepts `model`, `input` as text or message arrays,
`instructions`, `max_output_tokens`, `stream`, `reasoning.effort`,
`text.format`, `tools`, `tool_choice`, `parallel_tool_calls`, `include`,
`top_logprobs`, and the shared
sampling controls. Message content supports
`input_text` and `input_image` with an `image_url` (HTTPS or a data URL).
Image uploads accept PNG, JPEG and WebP. Base64 data URLs also accept
`image/jpg`, mixed-case media types/`base64`, and parameters such as `name=`.
Clients supply the complete conversation, including prior Gufo `output` items
when retaining reasoning. Replay `function_call` items with their `call_id`,
then supply `function_call_output` items using the same ID. Function tools use
the flat `{type:"function",name,parameters,strict}` shape. The Responses API
also defines hosted tool types (`web_search`, `file_search`, `code_interpreter`,
`mcp`, ...) that only OpenAI can execute; they are accepted and skipped so
the function tools still reach the model. A `namespace` entry is not hosted:
it groups client-executed function tools for organization only, and its
functions are flattened into the function list. Their `function_call` items
keep the plain `name` and add the owning `namespace`, so clients can route
them. Function names that collide across namespaces or with top-level
functions are rejected. Mid-conversation `system` and `developer` message
items are accepted as in Chat Completions. Standard Responses request fields
with
no native effect are accepted and ignored so conforming clients interoperate
(for example Codex): `reasoning.summary`, `text.verbosity`,
`client_metadata` and `prompt_cache_key`.
`include: ["message.output_text.logprobs"]` enables generated-token scores;
other string entries in `include` are accepted without native effect.
`store` and `background` must be false when present; server-side conversations
and `previous_response_id` remain unsupported.

Function-call output accepts either a text string or an array of `input_text`
and `input_image` parts. Images stay inside the corresponding tool result;
image-only output and interleaved text/images are supported. Historical
`custom_tool_call` items and their `custom_tool_call_output` use the same
association and output parts; the custom call's free-form `input` is retained
as literal tool-history data. This does not enable custom-tool generation.
Chat Completions also accepts `image_url` parts in `role:"tool"` content.
Existing text-string outputs keep their prompt representation. Images remain
unsupported in assistant/system/developer messages. Image resolution is
model-owned: `detail` accepts `auto`, `low`, `high` and `original`. For Qwen
models, `low` scales the image down to fit within 512 × 512 pixels and keeps its
aspect ratio, so it uses at most 256 merged image tokens. The model's
65,536-pixel minimum still applies, so a very small or very narrow image can be
enlarged, but `low` never uses more pixels than `auto`. The other values behave
as `auto` and use the model's full resolution range. A `low` request and an
`auto` request for the same image share the cached prefix when both resize it to
the same size. Otherwise they share only the prompt text before the image. File
IDs and `input_file` parts remain unsupported.

Responses report `incomplete` with reason `max_output_tokens` when generation
hits its limit. Otherwise they report `completed`. `stream: true` sends typed
SSE events with consecutive `sequence_number` values: lifecycle, output items,
text/reasoning deltas and terminal status. Local reasoning is exposed as
`reasoning` items with `summary_text`; visible answers use `output_text`.
Disconnects cancel generation through the same scheduler as Chat Completions.

The official [OpenAI Python SDK](https://github.com/openai/openai-python) is
included in `nix develop`. Use the model name from `/v1/models`
(for example, `qwen` with `--served-model-name qwen`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
for event in client.responses.create(
    model="qwen", input="Hello", store=False, stream=True
):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "response.failed":
        raise RuntimeError(event.response.error.message)
```

The other compatibility routes are deliberately limited:

| Route | Supported request | Output limit |
| --- | --- | --- |
| `/v1/completions` | One prompt string, buffered or SSE completion | `max_tokens` |
| `/v1/messages` | Text, image, thinking and tool blocks, optional text system instructions and custom tools; buffered or SSE | `max_tokens` |
| `/completion` | One prompt string, non-streaming completion | `n_predict` |

All four routes validate the loaded model, positive integer limits and shared
sampling controls. `/completion` rejects streaming; all reject multiple
candidates. Streamed Messages send Anthropic SSE events: `message_start`,
`content_block_start`/`content_block_delta`/`content_block_stop` for
`thinking` (`thinking_delta`), `text` (`text_delta`) and `tool_use`
(`input_json_delta`) blocks, then `message_delta` with `stop_reason` and the
complete usage, and `message_stop`. `message_start` reports zero usage because
prompt accounting is final only at the end. A failure after the headers sends
an `error` event. Responses and Messages honor the server's thinking defaults.
Messages accepts `thinking.type` (`enabled`, `adaptive` or `disabled`);
`adaptive` keeps the server's thinking default. With `enabled`,
`budget_tokens` caps the reasoning (see Reasoning controls), and the answer
follows. The effort stays the server's unless `output_config.effort`
sets it. Reasoning is returned as a `thinking` block
before the `text` block, with an empty `signature`, for every accepted
`thinking.display` (`summarized`, `omitted` or `updates`). Replay assistant
`thinking` blocks unchanged so later turns reuse the cached prompt.
`output_config.effort` (`low`, `medium`, `high`, `xhigh` or `max`) sets the
reasoning effort used while thinking is on; it never enables thinking. Other
`output_config` members are rejected. Messages maps custom `tools`
(`input_schema`) and `tool_choice` (`auto`, `any`, `tool`, `none`, with
`disable_parallel_tool_use`) onto the Chat tool path, so framing, schema
constraints and cache reuse match Chat Completions. Calls are returned as
`tool_use` blocks with `stop_reason: "tool_use"`; replay them unchanged with
the following `tool_result` blocks. Server tools such as `web_search` are
rejected. Messages accepts `image` blocks in user turns and in `tool_result`
content, with a `base64` source (PNG, JPEG or WebP) or an HTTPS `url` source,
under the same limits and model requirements as Chat Completions images;
images in assistant turns, `file` sources and `document` blocks are rejected.
Completions routes accept `stop`;
Messages accepts `stop_sequences`. Responses has no stop-sequence field.
`POST /v1/messages/count_tokens` accepts the same text, images, system, thinking and
tool history as Messages and returns `{"input_tokens": N}` after rendering the
model's chat template. `max_tokens` is optional; `stream: true` is rejected.
The count includes cached prompt tokens and does not generate, prefill or
change the conversation cache. Prompts may exceed the configured execution
context so clients can size them before trimming; generation still enforces
the context limit. Images use the same resizing and visual token expansion as
generation, without running the vision encoder; the matching projector must
be loaded. Models without image support reject image counts with 400.
Backends without chat counting support return 501. `/infill` still returns 501 because
suffix-conditioned infill is not implemented.

Raw Completions accepts `stream: true` and
`stream_options: {"include_usage": true}`. The final usage event reports prompt,
cached and completion token counts before the `[DONE]` sentinel. Local benchmark
clients can set `ignore_eos: true` to generate exactly `max_tokens`; context
capacity remains the hard limit. Chat Completions, Responses, Messages and
`/completion` reject `ignore_eos`: Raw Completions owns the fixed-length
contract. `GET /v1/models` reports that configured limit as `context_length` on
the loaded text model.

`ignore_eos` measures decode past the model's stop tokens, which speculative
backends do not accelerate: verification ends its accepted run at every EOS it
emits, so each crossing clips the draft window. Expect decode near the
autoregressive rate in that region, not the rate the same model reaches on an
ordinary continuation.

## Chat Completions Adapter

`POST /v1/chat/completions` accepts the common compatibility subset:

- `model`
- `messages`: `system` and `developer` messages may appear at any position.
  Agent clients such as Codex send them mid-conversation after context
  compaction or when session settings change. DeepSeek renders them in place.
  Qwen's template accepts only one leading system turn, so Qwen models hoist
  them into it in their original relative order. That changes the prompt head:
  the request that introduces such a message is prefilled again, and later
  requests that keep it reuse the whole prompt
- `max_tokens` or `max_completion_tokens`
- `temperature`
- `top_p`
- `seed`
- `stop`: null, one string, or an array of up to four strings
- `stream`
- `stream_options.include_usage`
- `return_progress` (see [Prompt progress](#prompt-progress))
- `tools` and `tool_choice` when supported. Function tools accept the nested
  Chat Completions shape and the flat Responses-style `{type,name,parameters}`
  shape. Missing or null `parameters` become `{}`. `parametersJsonSchema` is
  accepted as an alias for `parameters`. Flat definitions retain all function
  fields, including `strict`. A function name holds 1-64 printable ASCII
  characters and may use any of them except a space, `<`, `>`, `"` and `\`,
  which frame a rendered call; dotted and namespaced names such as
  `github.create_issue` are accepted. OpenAI itself documents a narrower set
  for this field, so a name outside `[A-Za-z0-9_-]` is portable to gufo but not
  to every OpenAI-compatible service. Historical names in assistant
  `tool_calls` and Responses `function_call` items are preserved verbatim,
  including Unicode and names absent from the current tools. This does not
  authorize new calls to them. History still requires a non-empty string name and
  JSON-object arguments; embedded NUL names are unsupported. Malformed history
  and invalid declarations return 400 before generation.
- shared top-k, min-p, repeat, frequency and presence sampling controls

Streaming objects use `chat.completion.chunk` and end with the compatibility
sentinel expected by common clients.

### Prompt progress

Streaming `/v1/chat/completions`, `/v1/completions` and `/v1/responses` requests accept
llama-server's `return_progress: true`. Before the first token, the stream
carries chunks with an empty delta (Chat) or empty text (Completions) and a
top-level `prompt_progress` object:

```json
{"prompt_progress": {"total": 4096, "cache": 1024, "processed": 2048, "time_ms": 850}}
```

`processed` includes cached tokens; a full cache hit reports `processed == total`.
`time_ms` measures prompt-processing wall time. Updates follow prefill chunks;
a slow client receives only the newest pending update. Responses uses
`response.in_progress` events. Omitted, false or null disables progress;
other non-boolean values return 400. Buffered requests ignore the flag.
Disabled progress adds no progress queue updates or consumer wakeups.

The adapter must not implement a second inference path. It converts messages
into the same prompt and sampling structures used by `/v1/responses`.

Frequency and presence penalties count every committed token generated in the
current request, excluding its prompt. Repetition penalties use `repeat_last_n`
and may include prompt tokens. Setting that window to zero disables only the
repetition penalty. Speculative rejection discards tentative counts; seeded
sampling replay retains independent request histories.

API ranges: temperature `[0, 2]`, top-p/min-p `[0, 1]`, frequency/presence
penalties `[-2, 2]`. Top-p zero keeps the highest-probability token (or
`min_keep` tokens). Setting temperature to zero retains configured penalties;
omitted controls keep their model/CLI defaults.

Tool calls are emitted only for declared functions when `tool_choice` allows
calling tools. With `auto`, ordinary text and reasoning remain allowed; once a
call starts, decoding constrains its name and argument format. As in llama.cpp,
a DeepSeek call block ends the output: parallel calls share one block, and no
text follows it. Other DeepSeek output, including client call markup written in
place of a native call, is returned as content. Non-strict tools
keep optional arguments optional. Open nested objects retain native syntax and
declared requirements/types, including nested fields; unsupported schema
keywords remain guidance. Unsupported property-admitting rules, including
conditional branches, leave those objects open without discarding declared
requirements. Union and untyped arguments keep the native syntax, as in
llama.cpp: when the union admits strings the value is raw text, and its typed
alternatives (such as `null` or an object) are tried before the string, so Qwen
cannot return the literal string `"null"` for a string/null union.
A model with a native call syntax (Qwen, DeepSeek) never switches to a JSON
envelope, whatever the schema, strict flag or tool choice: as in llama.cpp
`common/parsers/qwen3-coder.cpp` and `deepseek.cpp`, every call uses the chat
template's syntax and no instruction is added to the prompt. Native tags enforce
what they can carry. A string parameter whose `pattern` cannot be enforced is
raw text; other values follow the supported parts of their schema, or any JSON
value of their types when nothing can be enforced. Qwen tags carry no type, so
Qwen generates declared parameters only; DeepSeek's `string` flag also carries
wildcard fields. A value that must contain the native closing tag cannot be
written natively. Only runners without a native syntax use the JSON envelope.
Historical calls render typed argument values with the chat template's
`tojson` spelling (`", "` and `": "` separators, raw UTF-8), as llama.cpp's
Jinja runtime does. Cache reuse requires identical tokens; normalizing an
assistant's formatting can require replaying that suffix.
Constrained JSON keys follow schema order, with additional
keys last. Impossible strict schemas are rejected before generation.
`tool_choice: "required"` and named choices constrain decoding to a declared
call, with the same argument syntax as `auto`. Where
the backend cannot constrain sampling, an unmet `required` choice still returns
`tool_choice_unsatisfied` (HTTP 502, or an SSE error after streaming starts).
Stops and token limits terminate normally. Responses streams may retain a partial
call with `status: "incomplete"`; clients must execute only completed calls.
With no tools or `tool_choice:"none"`, tool markers are ordinary text and do
not interrupt reasoning or delay streaming.

Stop sequences match accepted output bytes, including reasoning and tool
markup, before streaming or response parsing. Partial prefixes are buffered;
matched sequences and subsequent text are excluded. OpenAI reports
`finish_reason: "stop"`; Messages reports `stop_reason: "stop_sequence"` and
the matched `stop_sequence`. EOS and length limits flush unmatched prefixes.
Interrupted tool calls are omitted; complete preceding calls are retained.
Usage includes the token completing the match. Each request has independent
matching state, including speculative batches; caches retain only correctly
labelled executed model state. Stops must be nonempty, at most 4 KiB each and
16 KiB combined. Messages allows up to 64 sequences.

Nullable Chat Completions defaults retain server settings, including sampling
and token limits. `logprobs: false`, empty `logit_bias`,
`response_format: {"type":"text"}` and `modalities: ["text"]` are accepted.
Token biases and audio output remain unsupported and return explicit errors.

### Generated-token log probabilities

Chat Completions accepts `logprobs: true` and an optional `top_logprobs`
integer from 0 to 20 (default 0). Each choice returns `logprobs.content`,
with `token`, `logprob`, UTF-8 `bytes`, and `top_logprobs` for each generated
token. Streaming choices carry the same metadata beside `delta`.

Raw Completions accepts an integer `logprobs` from 0 to 20. Its choices
return parallel `tokens`, `token_logprobs`, `top_logprobs`, and `text_offset`
arrays. Offsets count Unicode characters and continue across streaming chunks.
Zero requests only the selected token. Omitted/null settings disable collection;
Chat also accepts `false`. Positive Chat `top_logprobs` requires `logprobs: true`.

Responses accepts `include: ["message.output_text.logprobs"]` with optional
`top_logprobs` from 0 to 20 (omitted/null defaults to 0). It returns scores on
each `output_text` content part and on streaming `response.output_text.delta`
and `response.output_text.done` events. Content parts include UTF-8 `bytes`;
text events carry `token`, `logprob`, and `top_logprobs`. Without the include
entry, collection stays disabled even when `top_logprobs` is set.

Responses scores only tokens contributing to visible output text. Reasoning,
tool arguments, hidden framing, and terminal stop tokens receive no text
scores. A token spanning visible text and hidden framing is reported once,
with its original token spelling, on the first text span it contributes to.
Tokens sharing a split UTF-8 character are retained together when that
character is emitted. Buffered results and completed streaming content parts
carry the same scores.

```json
{"model":"gufo","input":"Hello","include":["message.output_text.logprobs"],"top_logprobs":3}
```

The formats and candidate ordering follow [vLLM v0.32.0](https://github.com/vllm-project/vllm/tree/v0.32.0).
Values use the target
model's raw full-vocabulary log-softmax, before temperature, penalties,
constraints, or sampling filters. Speculative tokens use their target verifier
rows, including residual corrections. Values below -9999 are serialized as
-9999. Chat and Completions metadata includes sampled stop/control tokens even
when their text is hidden, so concatenating metadata tokens need not reproduce
visible content.
Existing usage accounting is unchanged.

Collection adds vocabulary transfers and CPU reduction only when requested.
Metadata counts toward streaming buffer limits but not `--max-output-bytes`,
which bounds generated text; `max_tokens` bounds its size. Prompt logprobs,
full-vocabulary output and token-ID extensions are not supported. For example:

```json
{"model":"gufo","messages":[{"role":"user","content":"Hello"}],"logprobs":true,"top_logprobs":3}
```

A buffered Chat choice contains metadata like this (with `top_logprobs: 0`):

```json
{"index":0,"message":{"role":"assistant","content":"Hi"},"logprobs":{"content":[{"token":"Hi","logprob":-0.5,"bytes":[72,105],"top_logprobs":[]}]},"finish_reason":"length"}
```

For streaming Completions:

```json
{"model":"gufo","prompt":"Hello","logprobs":3,"stream":true}
```

Each SSE payload's choice carries the arrays alongside its text, for example
with `logprobs: 0`:

```json
{"index":0,"text":"Hi","logprobs":{"tokens":["Hi"],"token_logprobs":[-0.5],"top_logprobs":[{"Hi":-0.5}],"text_offset":[0]},"finish_reason":null}
```

llama.cpp sampler fields that gufo does not implement (`mirostat`,
`mirostat_tau`, `mirostat_eta`, `typical_p`, `tfs_z`, `dynatemp_range`,
`dynatemp_exponent`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`,
`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n` and
`dry_sequence_breakers`) are ignored when absent, `null` or set to a value that
leaves llama.cpp's sampler chain unchanged: `mirostat <= 0`,
`typical_p >= 1`, `dynatemp_range <= 0`, `top_n_sigma <= 0`, XTC with a
clamped probability of 0 or a clamped threshold above 0.5, DRY with
`dry_multiplier` or `dry_penalty_last_n` 0. `tfs_z` (llama.cpp no longer
has TFS), the Mirostat rates and `dynatemp_exponent` take any number. A value
that would activate one of these samplers returns `unsupported_sampling`; a
non-numeric value, a `dry_allowed_length` or `dry_penalty_last_n` outside
`[0, 2147483647]` or an empty `dry_sequence_breakers` returns
`invalid_sampling`.

### Structured output

Chat Completions accepts `response_format: {"type":"json_object"}` or
`{"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":…}}`.
Responses uses `text: {"format":{"type":"json_schema","name":"Reply","strict":true,"schema":…}}`.
The official SDK supports typed parsing and streaming through
`client.chat.completions.parse/stream(response_format=Model)` and
`client.responses.parse/stream(text_format=Model)`.

Constraints apply before target sampling in AR, DFlash2, MTP and DSpark, including
streaming, images and concurrent requests. Reasoning stays separate from JSON
and counts toward the output budget. The schema instruction ("Respond with a
single JSON object matching this JSON Schema: ...", plus the optional
description and the JSON tool-call note) is server framing at the end of the
last user message (2.2.3; before, it led the system turn), so the system
prompt and the history before that message stay in the prefix cache when the
schema changes. A last user message with images, or a request without a user
message, keeps the instruction in the leading system turn.

Every schema and tool grammar uses one token vocabulary per loaded model.
Gufo prepares it automatically while the model loads, before readiness, and
every constrained request reuses it. This moves a one-time CPU cost from the
first constrained request to startup (Flash-Next: 248,320 tokens, about 30 ms).
The vocabulary stays resident even if no request is constrained. The startup
line `event=structured_output_prepared` reports `vocabulary_tokens`, `prepare_ms`
and `rss_delta_kib`. Runners without structured output skip preparation and
retain ordinary text serving; vocabulary build errors still fail startup.
Grammars and their masks are unchanged.

`</think>` ends reasoning before constrained JSON. Native tools also accept an
unquoted function header as the boundary when the model omits `</think>`.
Bare marker mentions and quoted examples remain reasoning; markers inside
arguments remain data. Buffered and streamed Chat Completions and Responses
use the same boundaries.

Parse the returned content: leading whitespace is valid JSON, and stops or token
limits can leave it incomplete. `finish_reason: "stop"` includes matched stop
sequences and does not guarantee complete JSON. Token limits return `"length"`
in Chat or `status: "incomplete"` with reason `max_output_tokens` in Responses.

Supported: objects, arrays, type unions (including nullable types), `enum`/`const`,
`anyOf`, recursive local
`$ref`/`$defs`, numeric bounds/`multipleOf`, string patterns/lengths/formats and
array length bounds. Formats include date/time, duration, email, hostname,
IP addresses and UUID. Annotations that do not constrain values (`$schema`,
`$comment`, `title`, `description`, `default`, `examples`, `deprecated`,
`readOnly` and `writeOnly`) are accepted and ignored, including in strict schemas.

The root must resolve to an object. As in llama.cpp, an object that declares
`properties` admits no other keys unless `additionalProperties` is `true` or a
schema for their values; extra keys then follow the declared properties. An
object without `properties` admits any keys unless `additionalProperties` is
`false`. Strict schemas require every property (use null for optional values).
Tool parameter schemas keep their separate rules below.
Unsupported keywords, external references and unusable cycles are rejected.
Schemas are limited to 2 MiB, 5,000 properties, 1,000 enum values and 120,000
characters in names and enum/const strings. Patterns use ECMA-262 Unicode
semantics; lookbehind, backreferences, inline flags and unbounded repetition
of assertions are unsupported.

Function `strict:true` constrains tool arguments independently of the response
schema. Chat Completions and Responses preserve the supplied parameter schema
when `strict` is omitted, `null` or `false`, matching llama.cpp's schema
handling. Optional fields stay optional; Gufo does not add them to `required`
or force the model to invent default values. To require every field, list them
in `required` and use `strict:true` with a closed object schema.
With `tool_choice: "auto"`, the model may call a tool or give a final answer;
the response schema constrains the latter. Use `"none"` for JSON answers only,
`"required"` to force a call, or select a named function.
`"required"` and a named function constrain decoding regardless of tool
strictness; `parallel_tool_calls:false` allows at most one call and constrains
it likewise. Interrupted calls are omitted.

References: [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[function calling](https://developers.openai.com/api/docs/guides/function-calling),
[structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs),
[JSON Schema patterns](https://json-schema.org/draft/2020-12/json-schema-validation#name-pattern)
and [llama.cpp grammar sampling](https://github.com/ggml-org/llama.cpp/blob/68d9053afd4f4d0752ced6187585f862355a40be/common/sampling.cpp).
Verify with `tests/functional/openai_sdk.py --suite tools`,
`--suite structured` or `--suite structured-limits`
(add `--vision` for an image-capable server).

## Model Discovery

`GET /v1/models` lists the configured text model and ready audio, video,
image, and embedding services. Entries provide `id`, `object`, `created` and `owned_by`; the text
entry also provides `context_length` and `architecture.input_modalities`: `["text"]`
for text-only serving or `["text", "image"]` when a vision encoder is loaded.
Image support reflects the loaded projector, not the model name; launching a
vision-capable model without its projector advertises text only. Audio/video
entries describe their capability. Send the returned model ID in requests.
Repeat `--served-model-name` to serve one model under several IDs; the
first is primary. Text routes report the ID the request named; the other
modalities report the primary ID, with video aliases acting as the root
`minimax-h3`. Every `gufo serve` modality accepts the repeated option, so
llama-swap `aliases:` entries can reach the process unchanged.
Requests naming another model return 404, except on audio and video routes,
which answer `400 invalid_model`.

## Errors

Return an OpenAI-style error object:

```json
{
  "error": {
    "message": "Unsupported field: logit_bias",
    "type": "invalid_request_error",
    "param": "logit_bias",
    "code": "unsupported_parameter"
  }
}
```

Use appropriate HTTP status codes:

- `400` invalid request or unsupported field
- `404` unknown model or endpoint object
- `409` incompatible session state
- `413` request or prompt too large
- `429` admission queue full or rate limit exceeded
- `499` internally recorded client cancellation
- `500` internal failure
- `503` model or backend unavailable, GPU context lost (`device_lost`), or a
  prompt whose host prompt-state bytes do not fit the admission budget
  (`insufficient_memory`, with `error.required_bytes` and
  `error.remaining_bytes` and the same values under `usage.gufo`)

The router front (gufo-studio-windows) adds these; the `code` strings
are from `src/cli/serve/router/{auth,router,jobs,remote}.cpp`:

- `401` not signed in (`[router] auth = lan|all`): `not_authenticated`
  (login required), `no_admin` (no admin user exists yet; create one
  from the machine itself), `invalid_token` (unknown or expired bearer
  token), `pool_key_invalid` (partner call with a missing or wrong
  `X-Gufo-Pool-Key`), `login_failed` (wrong name or password on
  `POST /router/login`). Type `authentication_error`.
- `403` signed in but not allowed: `forbidden` (area not enabled for
  the user), `model_forbidden` (model not in the user's list),
  `csrf_rejected` (browser write from another origin or scheme),
  `mcp_token_required` (`POST /mcp` with a cookie session instead of a
  bearer token);
  the password-change codes are listed under
  [Users and access](#users-and-access). Type `permission_error`.
- `415` `json_required`: a write to the users API without
  `Content-Type: application/json`.
- `502` `upstream_unavailable`: the worker failed to spawn or start, or
  the router is shutting down; `partner_unreachable`: a job relay to the
  partner router failed.
- `503` `memory_busy` (2.2.3): with `--memory-guard` the model could
  not load within `--memory-wait-seconds` because another model that is
  busy or loading holds the memory; `Retry-After` header and
  `error.retry_after_s` (30), `error.blocked_by`, `error.model`.
- `504` `load_timeout`: the worker did not load within
  `--load-timeout-seconds`; `objekt_timeout`: a 3D job exceeded its
  deadline.
- `507` `insufficient_memory`: `--memory-guard` stopped or gave up the
  load because free GPU, host or commit memory ran low (the message
  names what is needed and what is free).
- `508` `remote_loop`: a request relayed by the partner (`X-Gufo-Forwarded`)
  arrived at a router where the model is remote as well; it is not
  relayed again.

Generation stops at the request budget or context capacity and reports a
length finish reason when either limit is reached.

## llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) can launch Gufo on
demand. Use the model readiness endpoint for its startup check:

```yaml
models:
  gufo-model:
    cmd: >
      /path/to/gufo serve --host 127.0.0.1 --port ${PORT} llm
      --model /path/to/model.gguf --served-model-name gufo-model
    checkEndpoint: /ready
```

Replace the executable and model paths. llama-swap assigns `${PORT}` and
waits for `/ready` to return HTTP 200 before forwarding the triggering
request. Gufo returns 503 while the model loads. The served model name
matches the llama-swap model ID, so clients can request `gufo-model`
through the proxy. Gufo requires no credentials on any route, so llama-swap's
default `/health` probe works too. For long cold starts, increase llama-swap's
`healthCheckTimeout` to cover model and disk-cache loading.

Gufo answers the names passed to `--served-model-name` plus its built-in
identifiers: TTS also accepts `qwen3-tts`, ASR also accepts `qwen3-asr` and
`qwen3-asr-1.7b`, and video always accepts the canonical `minimax-h3` and
its preset names; requests naming another model return 404 (`400
invalid_model` for audio and video). Repeat the option for each llama-swap
`aliases:` entry — every `gufo serve` modality accepts the repeated option —
or set `useModelName` so llama-swap rewrites the request's `model` field
instead:

```yaml
models:
  gufo-model:
    aliases: [gufo-fast]
    cmd: >
      /path/to/gufo serve --host 127.0.0.1 --port ${PORT} llm
      --model /path/to/model.gguf --served-model-name gufo-model
      --served-model-name gufo-fast
    checkEndpoint: /ready
```

To load the model without generating a response, request its readiness
endpoint through llama-swap (assuming the router listens on port 8080):

```sh
curl --fail-with-body http://127.0.0.1:8080/upstream/gufo-model/ready
```

The browser Load action and startup preloading (`hooks.onStartup.preload`)
request the upstream root `/`. Gufo answers `GET /` with the `/health` body,
503 while the model loads and 200 once ready, so both actions report success.
`checkEndpoint` controls readiness polling, not the triggering
request.

## Exposure

The server binds to `127.0.0.1` by default and answers every route without
credentials: it has no authentication layer. Any process that can reach the listener can run inference and read
metrics, so keep the bind local or place a reverse proxy in front. Select
the listen address with `--host`; it must be a numeric IPv4 or IPv6 address,
not a host name. `--host ::` is dual-stack: it accepts IPv6 clients and IPv4
clients, and an IPv4 client keeps its IPv4 address as its client ID.
`--host ::1` accepts only IPv6 loopback clients. TLS termination and any
access control belong in a reverse proxy.

A stale `Authorization` header from an old client is accepted and ignored.

Request bodies, prompts and generated text are not logged.

Tool definitions and generated tool calls are treated as data. `gufo`
never executes tools, shell commands, URLs, or generated code.

The HTTP transport uses a wildcard CORS origin. Every `OPTIONS` preflight
answers 204 and allows the headers its `Access-Control-Request-Headers` names
when each is a valid token (browser OpenAI SDKs send `x-stainless-*`), with
`Vary: Access-Control-Request-Headers`; otherwise it allows
`Content-Type, Authorization, Range`. One listener serves inference and
metrics.

`gufo eval` sends `OPENAI_API_KEY` as a bearer credential to remote
endpoints that require one; the Gufo server itself ignores credentials.

## Lifecycle and limits

Qwen image inputs have no fixed image-count cap. Their expanded tokens must fit
the model context; image-byte, pixel, request-body and read-time budgets still
apply to the submitted history, including base64 images.

The HTTP transport bounds connection count and request-body size. The scheduler
bounds admission and output buffering and propagates client cancellation to
model runners. An in-flight GPU operation may finish before its request retires.
See the [command line](../cli.md) for supported configuration flags.

Admission groups text requests by client IP address across chat and
compatibility endpoints. The client is the socket peer, except that a loopback
peer is taken to be a reverse proxy on the same host: the client is then the
rightmost address in `X-Forwarded-For` that is not loopback, so chained local
proxies are skipped. Each proxy appends the address it received the connection
from, so entries a client wrote itself stay to the left and cannot select its
identity. Without the header, with only loopback entries, or when the rightmost
other entry is not an address, the peer stays the client. For any other peer
the header is ignored: clients behind a proxy on another host or behind NAT
share one quota. IPv4-mapped IPv6 addresses count as IPv4, and an IPv6 zone is
dropped. Local processes can set the header and choose their identity; without
it they share the loopback quota.

`gufo router` appends the address it received a request from when it relays to
a model server on its own machine, so the worker sees the router's client. The
router front itself always uses the socket peer: its access rules (loopback
only routes, sign-in proxy peers) are about the connection. Relays to a remote
router, webhooks and the router's own calls are sent unchanged.

This trusts every loopback forwarder to append the address it received the
connection from. A forwarder that passes the client's header through unchanged
(`ssh -L`, socat and other TCP-level tunnels) lets that client choose its
identity: it can take a fresh `--max-pending-per-client` allowance per request
and choose the address admission logs record. `--max-pending` still bounds the
queue. The router, llama-swap and Caddy append the header.

Cancellation retains the last successfully executed conversation frontier and
the immutable prompt snapshot. It does not execute a selected but unfinished
token to populate the cache. A failed model operation invalidates its mutable
state; the prompt snapshot remains available for safe replay. Image identity,
positions and speculative state participate in restoration and cache isolation.

`GET /health` reports process liveness. `GET /ready` returns 503 until a model
service is ready, then reports `status` and the active model. Both read the
recorded device state without performing GPU work on each poll. A server with
a video job queue (`gufo serve video`) adds `jobs_queued` and `jobs_running`
to both bodies, so a proxy or watchdog can see a job that runs after its
`POST` answered. The queue publishes the two counts as atomics whenever they
change; the health answer reads them without the queue's lock. `gufo router`
does not depend on them: it records a video job at its `POST` and keeps the
worker busy until the job is released. The fork's media services (music,
foley, upscale, 3D) do not report counts.

A health poll that arrives with the connection budget (`--max-connections`)
spent is answered anyway, outside the request pipeline: the accept loop hands
the connection to one of four short-lived threads, which reads just the
request line (at most 500 ms) and writes the same answer the dispatched route
gives, so a saturated server answers a poller like an idle one. A poll is
never admitted as a request and never waits for a connection slot. The
aliases `/`, `/health`, `/v1/health` and `/healthz` take that lane; `/ready`
does not, because readiness reads service state only the handler can see. The
out-of-pipeline answer carries no `X-Request-ID` and is not logged as a
request. Any other request at the limit keeps the 503 `overloaded` refusal,
written once its request line has been read or after 500 ms; when all four
threads are busy the refusal is immediate. The router front answers
`/health`, `/v1/health` and `/healthz` the same way (its `/` is a page).

HTTP model replacement and persistent Responses
conversations are not implemented.

While `gufo serve llm` loads its model and walks the disk cache tier, the port
already answers every request, `/health` included, with 503
`{"error":{"message":"Loading model","type":"unavailable_error","code":"loading"}}`
and `Retry-After: 1`, as llama-server does. A refused connection therefore
means the process is not running; supervisors such as llama-swap, which treat
only a 200 health check as ready, keep waiting until the model is loaded. If
the address cannot be bound early, the port stays closed until the load ends.

A GPU reset (for example `amdgpu` recovering from a MES hang) permanently
invalidates the process's HIP context. The text scheduler checks it after five
seconds of continuous idle time, then every five seconds while idle. The probe
uses a preallocated four-byte buffer and private stream. Submission and polling
never wait for completion; an outstanding probe is reused. Arriving requests
interrupt the idle wait and execute without waiting for that probe. Active
inference performs no periodic device checks.

After a generation failure the scheduler also runs a bounded device probe
(at most 5 s), before invalidating request state.
Only a hard HIP error from the probe
marks the device lost. A probe still pending after 5 s may be queued behind
long kernels, so it logs `event=device_probe_timeout` and counts as usable. A
usable device leaves the original failure unchanged. A lost device logs
`event=device_lost remedy=restart reason=<driver error>` once and makes the
loss permanent for the process:

- the failing request reports `device_lost`: a 503 with
  `GPU context lost; restart required` and no `Retry-After` before the
  response starts, or the same code in the stream's terminal error event
  after it started. `/v1/responses` streams end with `response.failed`
  carrying the Responses `server_error` code, since that code enum is closed;
  the message names the device loss;
- `/health`, `/ready` and their aliases return 503 with
  `{"status":"device_lost","error":{...,"code":"device_lost"}}`;
- every text-backend `POST` route, including unimplemented stubs that would
  otherwise answer 501, returns 503 `device_lost` without reaching the device;
- `gufo serve embedding` probes the same way after a failed device batch. It
  logs `event=device_lost` once, and its failing and later `/v1/embeddings`
  requests return 503 `device_lost`;
- `gufo serve` logs `event=device_lost_shutdown`, runs the `SIGTERM` shutdown
  and exits with status 75 (`EX_TEMPFAIL`), also when an external `SIGTERM`
  stops it after the loss. Teardown can block on the dead device, so the
  process exits with status 75 after 10 s regardless.

A device call that never returns is a different failure: nothing fails, so
nothing is probed, and the server keeps answering `/health` and sending stream
heartbeats while generation has stopped. `--stall-timeout-ms MS` bounds that.
Progress means a request being admitted, a work unit starting, a runner
polling a request's cancellation check, a pending checkpoint capture
completing, or the idle wait returning. Runners poll that check between the
device calls of a prompt pass. A pass over a long prompt keeps progressing
for as long as it runs, and a pass stuck in a device call does not. A runner
must therefore not poll the check while it waits for the device, or a hung
kernel would look like progress. When the scheduler has work but none of
those happens for `MS`, it logs
`event=device_lost remedy=restart reason=scheduler made no progress for <MS> ms`
and follows the lost-device path above, including the exit with status 75 and
the `gufo_device_lost_total` increment. This covers a hang on the scheduler
thread, in a capture the scheduler is waiting for, and in the idle device
probe. Detection takes between `MS` and about 1.5 times `MS`. Requests already
in flight end when the process exits. The default, 0, disables the check;
other values must be at least 60000, because a deep checkpoint capture or a
post-failure device probe can legitimately hold progress for tens of seconds.
An idle server and a queued request never count as stalled. While any other
request is still progressing, a hung capture is not reported; it is once
nothing else can run. A disk-cache write that never completes is not detected
while generation continues.

Text streams defer HTTP headers until the scheduler admits the request and
starts its prompt, or until the request has waited five seconds in the queue,
whichever comes first. Chat's initial role and Responses lifecycle events are
sent with them. Failures before that point return a JSON error with an
appropriate 5xx status; device loss is 503 `device_lost`. Later failures, even
before the first token, use terminal SSE errors. Heartbeats begin once headers
commit, so long prefills and queue waits keep sending bytes. Explicit
`return_progress: true` sends headers immediately and adds live prefill
progress.

`/metrics` exposes `gufo_device_lost_total`, incremented once per confirmed
context loss, including idle detection. It stays unchanged for recoverable
errors and pending probes. The counter resets when the process restarts; the
fatal loss log and supervisor exit status remain useful when a metrics scrape
misses the brief period before exit.

`gufo diagnose` inspects system availability in a separate process. It cannot
validate the serving process's existing HIP context; use the serving health
endpoints and a supervisor restart policy for this failure mode.

The listener observes the sticky loss independently of response writes, so
a blocked streaming client cannot delay arming that watchdog. Failed resident
requests retain their state and snapshot workers until process exit, avoiding
HIP resets, frees and transfer joins on the lost context. The watchdog is armed
before logging or shutdown; the fatal exit bypasses model destructors and log
flushing. The operating system reclaims those resources.

Run the server under a supervisor that restarts on failure, such as systemd
`Restart=on-failure` or a container `restart: always`/`on-failure` policy;
a restart is the only recovery.

## Metrics

`/metrics` exposes total prompt/generated tokens and the latest prompt/decode
speeds. The token counters advance as each prefill chunk and generated token
executes, so their rates show live throughput; prompt tokens exclude cache
hits. `llamacpp:requests_processing` counts admitted requests, including cache
preparation and cleanup; `llamacpp:requests_deferred` counts requests waiting
for a session. The speed gauges retain the latest nonzero request rates.
When the scheduler finishes or cancels a request, whether or not the client
reads the result, it adds the request's cached prompt tokens
(`llamacpp:prompt_tokens_cached_total`), prefill and decode seconds
(`llamacpp:prompt_seconds_total`, `llamacpp:tokens_predicted_seconds_total`),
speculative verification rounds (`llamacpp:spec_decode_num_drafts_total`),
proposed and accepted draft tokens
(`llamacpp:spec_decode_num_draft_tokens_total`,
`llamacpp:spec_decode_num_accepted_tokens_total`), proposed and accepted
prompt-lookup copies (`gufo_spec_lookup_tokens_total`,
`gufo_spec_lookup_accepted_tokens_total`), and raises
`llamacpp:n_tokens_max` to its prompt plus generated tokens. A request counts
even if the client disconnects before reading it; requests that fail in the
scheduler, such as on a deadline or a runner error, add none of these.
`llamacpp:kv_cache_usage_ratio` is the in-flight prompt and generated tokens
over sessions times context; retained cache entries are not counted.
`gufo_prompt_state_budget_bytes` is the host RAM prompt state may claim before
admission refuses, `gufo_prompt_state_reserved_bytes` the bytes charged to
in-flight requests, and `gufo_prompt_state_available_bytes` the remainder.
These gauges appear only for runners that claim prompt state, whose prompts
allocate host KV rows as they grow. Qwen and Flash-Next allocate full-context
KV when a session is created and admit it at startup through
`per_request_state_bytes`, so they claim no prompt state and omit the gauges.
A claimed charge covers the deterministic KV rows a prompt writes; outstanding
requests are subtracted conservatively, even if their rows have already
committed. The check does not reserve output-token growth, evict caches or
recheck during generation; other allocations can still exhaust memory after
admission.
`Server-Timing`, generation `timings`, and Chat Completions `usage.gufo`
provide request-level measurements.

`GET /slots` (alias `/v1/slots`) lists one llama-server slot per `--sessions`
entry. A session is processing from admission, including cache preparation,
until the request ends, so the processing slots match
`llamacpp:requests_processing`; queued requests do not appear.
`id_task` is the request id, or -1 when idle. `n_prompt_tokens` is the whole
prompt, `n_prompt_tokens_cache` the tokens restored from cache, and
`n_prompt_tokens_processed` the uncached tokens prefilled so far, as in
`timings.prompt_n`. `next_token[0].n_decoded` counts generated tokens and
`n_remain` the remaining token budget. Idle slots report zero counts and
`n_remain` -1. `task_id` and `state` (0 idle, 1 processing) remain for older
clients; `prompt` is always empty.
Slots and metrics are separate snapshots; requests can advance between polls.

`GET /props` reports what a text server runs, in llama-server's shape, so
llama-server tooling can record which model, build and settings answered it.
`?model=` is accepted and not required. `model_alias` is the served model
name, `model_path` is `--model`, `build_info`
the version and revision `gufo --version` prints, `total_slots` the
`--sessions` count, `default_generation_settings.n_ctx` the per-session context
and `default_generation_settings.params` the sampling a request without
sampling fields gets, with `n_predict` and `max_tokens` -1 when no default
limit is set. `modalities.vision` is true only when a vision encoder
loaded. Fields the server cannot report are omitted rather than sent as zero.

`POST /apply-template` takes a Chat Completions body and returns
`{"prompt": "..."}`, the text the model's compiled chat template renders it
to, as llama-server's route does, so tooling can inspect, count or fingerprint
what a request becomes. `model` is optional. The server's `--think` and
`--reasoning-effort` defaults apply as in Chat, so a body that sets neither
shows what such requests run at; tool and response-format constraints add the
same text they add before generation. Nothing is tokenized, prefilled or
cached. An image renders as its single placeholder, not its expanded visual
tokens. `stream` is ignored, as in llama-server; template errors return 400
as in Chat, and backends that cannot render a template as text return 501.

`POST /tokenize` takes `{"content": "..."}` and returns `{"tokens": [...]}`,
the loaded model's token IDs for raw text. Control-token spellings become their
special tokens and nothing is prepended, as in `/completion` and llama-server's
defaults (`add_special` false, `parse_special` true). Those two fields and
`with_pieces` are accepted only at their defaults; other values return 400.
Nothing is prefilled or cached. Backends that cannot tokenize return 501.

Tokenizing an `/apply-template` result counts the rendered text as a raw
prompt. It may differ from the Chat request's token count: literal control-token
spellings in message content are preserved as text by Chat, and images expand
to visual tokens. For the Chat count, send the original request to
`/v1/chat/completions/input_tokens`.

Streaming terminal chunks always include llama.cpp-compatible `timings`, even
without `stream_options.include_usage`. `prompt_n` counts newly processed
tokens; `cache_n` counts reused tokens. llama-swap uses these fields on every
turn. Gufo-specific details stay in `usage.gufo`.

Not implemented yet: retained-cache KV metrics, a validated administrative reload/drain
interface, and in-process recovery after device reset or suspend/resume.

## Troubleshooting logs

Server lifecycle and request logs go to stderr. Each request gets an
`X-Request-ID` response header matching its `request=rN` log entries. Inference
requests log receipt and completion; streaming completion is logged after the
stream ends. Successful health/metrics and video-status polls are quiet at the
default level.

Set verbosity with `--log-level <error|warn|info|debug>` (default `info`);
`-v`/`--verbose` is shorthand for `--log-level=debug` and cannot combine with
the canonical spelling — passing both is a usage error rather than a precedence
to guess at. Each tier is a threshold, not only an addition:
`--log-level error` shows ERROR lines alone, so a 5xx response or stream
failure still logs while a 4xx refusal, which logs at WARN (a 429 admission
refusal included), is filtered out.

The threshold also covers the lifecycle lines. `event=listening` (the bound
address, auth mode and connection limits) and `event=shutdown_requested` (the
signal that asked for a stop) are INFO-tier, so `--log-level=warn` and
`--log-level=error` start and stop with no output at all. Keep the default
`info` for systemd units and CI that read the startup banner, or confirm boot
with `GET /health` or `GET /ready`.

The `debug` tier adds:

- the resolved server options as `event=options` before the model opens.
  This line and the `event=listening` banner
  are separate on purpose: the banner only appears once the model has loaded and
  the listener is accepting, so a load that fails or hangs leaves
  `event=options` as the sole record of what was asked for;
- completion logs for the polls that are quiet by default, and `event=received`
  for GET requests;
- scheduler decisions: `event=admitted` with the pending queue depth and the
  per-client depth the request joined, `event=admission_refused` naming the limit
  that rejected it and the client, and `event=backpressure` once per stream
  naming which output budget refused a token (`request_buffer` or
  `total_buffer`) with the byte counts;
- cache candidate detail behind the summarised lines: `event=candidate_skip`
  gives the entry index, its token length and the first guard that failed
  (`unavailable`, `input_identity`, `stable_prefix_boundary` or
  `token_prefix`), and `event=capture_evicts` names the checkpoint a capture is
  about to overwrite. A request that finds every slot busy emits its skip
  records once, so a long wait does not repeat them on every 10ms poll.

Loader phases stay at INFO: the weight-mapping and session-preallocation work is
HIP-only code, so deeper sub-phases there need a GPU build to verify and are not
part of this tier. The imported DeepSeek V4 Flash runtime logs through the same
threshold rather than writing to stderr directly, so its informational startup
lines (the ROCm model-cache and managed-KV lines, DSpark attachment, the shared
batch workspace) are suppressed by `--log-level=warn`/`error` too.

Prompt text and message bodies stay unlogged at every level, and debug
lines use the same escaping and redaction as the rest of the log. Only the
opt-in [content trace](#content-trace), a separate file, records content. Client
identity is the exception: scheduler admission lines name a client by the peer
address of its socket (`client_id=127.0.0.1` on the default loopback bind), so a
public `--host` writes client IP addresses into the debug tier.

Pass `--log-progress` to `gufo serve llm` to log each prefill chunk, each
50-token decode boundary, and the final decode remainder. Each line includes the
request ID, completed and total tokens, percentage, current speed and average
speed. Speculative requests also include accepted and proposed drafts. Progress
lines are INFO-tier: `--log-level=warn` or `--log-level=error` would discard
them, so the server rejects that combination at startup instead of ignoring the
flag.

### Content trace

Some failures only show in the content itself, such as tool-call markup leaking
into `content` or a history that the template renders differently. For those,
start `gufo serve llm` with `--trace <PATH>`. The server appends one JSON
object per line to `PATH` and logs `event=trace_enabled` at WARN. A new file is
created readable and writable by its owner only; an existing file keeps its
permissions. A path that cannot be opened fails startup before the model loads.

Each request to `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/v1/messages` or `/completion` writes three records. Every record has `time`,
`event` and the `request` id shown in the `X-Request-ID` header and in the
`request=rN` log lines:

- `request`: `method`, `path` and the `body` as received.
- `generation`, written by the scheduler shared by every text model: its
  `generation` number (the `request=` value of scheduler debug and progress
  lines), `max_tokens` after clamping to the context, the effective `sampling`,
  `prompt_tokens`, `cache` (`memory`, `disk` or `miss`), `cached_tokens`, the
  miss detail the completion log also reports, `generated_tokens`, `finish`,
  `error` when generation failed, the `prompt` decoded from its tokens with
  special tokens spelled out, and the raw `output` before reasoning and
  tool-call parsing.
- `response`: `status`, `outcome`, whether the reply was a `stream`, and the
  `body` the client received. For a stream this is the event stream as
  written, `: ping` keepalives included, so a difference between streaming and
  non-streaming parsing shows up in the trace.

A request that fails before generation, for example with invalid JSON, has
no `generation` record. Requests refused before routing (malformed HTTP or an
oversized body) and other routes are not traced.
Malformed UTF-8 is replaced with U+FFFD. A record that cannot be written in
full, for example on a full disk, is cut from the file and the first failure is
logged as `event=trace_write_failed`; a file that cannot be cut back, such as a
pipe, stops tracing with `event=trace_disabled`. To read one request:

```sh
jq 'select(.request == "r12")' trace.jsonl
```

The file holds prompts, tool results and generated text in full: treat it
like the conversations themselves and delete it when done. It is never
rotated or truncated.

Text completion logs include stop/length/cancellation, queue and first-token
latency, prefill/decode speed, execution width, memory/disk cache hits and reused
tokens, plus accepted/proposed drafts and acceptance percentage. These metrics
are logged even when a streaming client does not request a usage chunk.
Errors include a stable error code; disconnects and stream failures are marked.
On a cache miss, `cache_miss_reason` distinguishes a missing checkpoint, changed
token prefix, changed image input, and explicit cache bypass. Common-prefix and
nearest-checkpoint token counts report token agreement even when image
identity differs; matching image-placeholder tokens do not imply matching
pixels. Prompt text is not logged. Adding tools or editing system/developer
instructions near the beginning invalidates the later state: keep those inputs
stable during an agent conversation. A disconnected SSE stream may never
deliver its terminal usage chunk; proxy counters can then show zero despite
generated tokens.
The server's cancellation log retains the actual token counts.

Routine cache replacement is quiet; failed captures, disk corruption and cache
capacity refusals produce warnings. Cache capacity is a budget, not allocated
memory.

Loading logs report elapsed time, model, context and session capacity,
speculative mode and memory. `rss_mib` is process resident memory;
`host_available_mib` is available system memory. At load completion,
`gpu_device_used_mib` is device-wide HIP usage. These overlap on unified memory
and must not be added together.
With disk caching enabled, `phase=artifact_identity` identifies full-file
SHA-256 work. Digests are cached against the open file's identity, size and
modification/change timestamps; unchanged artifacts avoid another scan.
Startup qualification measures process launch through first prefill and first
token, including work deferred until the first request.

Audio summaries include model, duration and generation/transcription timings.
Video requests log a job ID linking queue, start, throttled phase progress and
completion/failure events. Video startup validates inventory; weights load
lazily in the worker. Control characters are escaped in log lines.

## Focused checks

- `json_test`: number precision, Unicode escapes, malformed input and depth limits.
- `http_server_test`: transport framing, compatibility validation,
  sampling forwarding, request logs at the default and debug tiers, and streaming
  failures without loading a model.
- `serve_cli_test`: executable help, argument wiring and rejected configurations,
  including that `--log-level` and `-v` change the emitted log rather than only
  parsing.
- `openai_chat_test`: chat parsing, streaming, images, tools and sampling controls.
- Per-model serving tests: greedy/sampled decoding, batching, cache reuse and
  cancellation. Use the affected model's benchmark README for commands and limits.

For session-boundary changes, also run a six-turn conversation: remember a fact,
force one token-limit stop, recall the fact, update it and recall the update.
Compare greedy AR/speculative token traces and repeat each sampled mode with the
same seed. Mix EOS and token-limit stops rather than testing only fixed-length
generation. This is a session/replay check, not a capability or distribution test.

2026-09-19: six-turn greedy AR/speculative traces matched for DS4/DSpark,
Flash-Next/MTP and Qwen27B Q4/Q8 with the Q4 DFlash2 draft. Speculative runs
repeated exactly at temperature 0.6, seed 7, with a 32-token turn limit.
Two simultaneous Qwen27B Q4/DFlash2 HTTP conversations also retained independent
facts through six turns, with streaming and memory-cache reuse.

DSpark's short boundary check is available without the complete serving suite:

```sh
# Set GUFO_DEEPSEEK_V4_FLASH_MODEL and GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL first.
nix develop -c build/gpu-test/tests/models/deepseek_v4_flash/ds4_serving_test --dspark-eos
```
