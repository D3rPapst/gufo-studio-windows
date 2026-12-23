# Muse Glimmer 1.5 30B as an external worker

Muse Glimmer 1.5 30B (INT4) is not built into gufo-studio-windows and is not part of its
package. It can be served next to the fork by a second executable: upstream Gufo built with
the registry extension `muse_glimmer`, started by the fork's router as an `[external/...]`
section. The fork's own code is not changed.

This page records how that was set up and what was measured on a 64 GB Strix Halo
(48 GB GPU share, Windows 11) on 2026-12-23. AI-assisted (Claude Code).

## Why a separate executable

The extension needs extension API 0.3.116 or later. The fork's host provides 0.3.15 of its
own series and lacks several host interfaces the extension uses (safetensors reader,
directory models, tool grammar hooks, per-session cache resources). An upstream build
provides them.

## Sources

| Part | Revision |
| --- | --- |
| Upstream `gufo-org/gufo` | `4b1f17a787abfdcc1aac56cbaa06ac0ec175249c` (`v0.44.0-43`, includes #2329; extension API 0.3.123) |
| Registry extension `muse_glimmer` | `2b067a3f3fe2279bc024fa2383b7382178287048` (0.2.0 plus Windows support, MIT) |
| Weights `meta-models/Muse-Glimmer-1.5-30B-INT4` | `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` (16.05 GB, Apache-2.0 plus usage policy) |
| Drafter `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` | `1966a87abdb368b106ae19d1382667ecf6d0b928` (1.75 GB) |

`v0.44.0` itself is not enough on Windows: the extension's Windows support was tested with
the device `-g0` fix that entered main as #2329.

## Toolchain

Upstream builds on Windows with TheRock 10.1.0 for gfx1151 (clang-cl 24), patched once with
`tools\windows\patch_sdk_math.py`. This differs from the fork's own executables, which use
TheRock 10.0.0. With clang 24, `clang-cl /O2` no longer reaches the device compile; upstream
and the extension add `/clang:-O3` to every HIP source. Check `compile_commands.json` after
configuring: a HIP source without it runs hundreds of times slower.

Further prerequisites as in upstream's `BUILD-WINDOWS.md`: MSVC x64, CMake, Ninja, Rust
(version from `rust-toolchain.toml`), vcpkg with `VCPKG_ROOT`, the XRT SDK. IRON is not
needed.

## Device library

The ROCm 10.1 runtime of this executable needs the device library of the 10.1 toolchain at
run time: the bitcode files under `lib\llvm\amdgcn\bitcode`. `HIP_DEVICE_LIB_PATH` names
the folder. When the files are missing, or the variable points at the bitcode of another
ROCm version (the machine-wide setting of the fork's 10.0 workers), the runtime's setup
fails without a message and the worker ends at its first copy with `0xC0000005` in
`amdhip64_7.dll`. To diagnose, start the worker with `AMD_LOG_LEVEL=3`: the log then says
`cannot find ROCm device library` or `Couldn't create blit kernels`.

Keep a copy of the 10.1 bitcode folder next to the executable and give this worker its own
value in the preset (router 2.2.34, `env` / `env-unset`, see `docs/internal/server.md`,
"Worker environment"); every other worker of the router keeps the machine's setting:

```ini
[external/muse-glimmer-1.5]
command = M:\gufo-muse\gufo.exe
env = HIP_DEVICE_LIB_PATH={exe-dir}\lib\llvm\amdgcn\bitcode
env-unset = HIP_PATH,ROCM_PATH
```

`{exe-dir}` is the folder of `command`. `env-unset` keeps the worker from picking up the 10.0
toolchain through `HIP_PATH` or `ROCM_PATH`; leave it out when the machine does not set
them. For a diagnosis run add `env = AMD_LOG_LEVEL=3`.

## Build

```cmd
set HIP_PATH=<TheRock 10.1.0 root>
set VCPKG_ROOT=<vcpkg root>
tools\windows\vs-env.cmd cmake --preset windows-release -B <build> ^
  -DGUFO_EXTENSION_DIRS=<extension checkout> -DGUFO_EXTENSIONS=muse_glimmer
tools\windows\vs-env.cmd cmake --build <build> --parallel 2 --target gufo
```

`-DGUFO_EXTENSIONS=muse_glimmer` builds only this extension; upstream's own models are left
out, which keeps the executable small (18 MB) and the build short (about 13 minutes of
compile time in this build).

The extension's CPU tests need a second tree with `-DBUILD_TESTING=ON`, target
`muse_glimmer_tests`, then `ctest -R "^muse_glimmer\." -L cpu`. `muse_glimmer.tokenizer` is
skipped unless `MUSE_GLIMMER_MODEL` names the weights directory.

## Folder rule

Copy `gufo.exe` together with every DLL beside it into a folder of its own, for example
`M:\gufo-muse\`:

`amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll` (TheRock 10.1.0), `icuuc78.dll`,
`icudt78.dll`, `libwebp.dll`, `libsharpyuv.dll`, `opus.dll` (vcpkg).

Do not put the executable into the folder of the fork's `gufo.exe`: the DLL names are the
same, the versions are not (`amdhip64_7.dll` of TheRock 10.0.0 there). The Windows loader
takes the DLLs beside the executable first, so a folder of its own is enough; no `PATH`
entry is needed. The executable imports neither rocBLAS nor hipBLAS.

## Preset

```ini
[external/muse-glimmer-1.5]
command = M:\gufo-muse\gufo.exe
args = serve llm
model = M:\models\muse-glimmer-1.5\INT4
served-model-name = muse-glimmer-1.5
context = 65536
sessions = 1
speculative = dflash2
dflash-model = M:\models\muse-glimmer-1.5\assistant
router-gpu-gb = 22
router-host-gb = 2
max-request-bytes = 67108864
cache-ram-bytes = 536870912
```

- `model` is the directory with the publisher's INT4 safetensors, not a file. There is no
  `mmproj`: the vision encoder's weights are in the same directory and are uploaded with the
  first image.
- `dflash-model` is the drafter's directory.
- The router appends `--host` and `--port` after `serve llm`; the upstream CLI accepts them
  there.
- A pool partner lists the model as `[remote/muse-glimmer-1.5]`, as for every model.
- `router-gpu-gb = 22` is the measured text-plus-drafter peak plus the measured growth with
  the first image (see below), rounded up.

## Measurements

64 GB machine, 48 GB GPU share, context 65536, one session, 2026-12-23.

Worker alone, text only:

| | With DFlash2 drafter | Without drafter |
| --- | ---: | ---: |
| Load until `/ready` | 51.2 s | 43.5 s |
| GPU memory (counter peak) | 17.8 GB | 15.9 GB |
| Commit peak | about 18.1 GB | about 16.1 GB |
| German prose (140 tokens) | 19.4 tok/s | 15.4 tok/s |
| Code (200 tokens) | 80.6 tok/s | 15.2 tok/s |
| One tool call (81 tokens) | 74.1 tok/s | 15.2 tok/s |

The tool call ran with `reasoning_effort: "low"`.

Free Windows RAM fell from 5.27 to 4.08 GB while loading. Replies with and without the
drafter were identical word for word. No graphics driver event was recorded in this run.

Through the fork's router (2.2.33, a test router with this model and Qwen3.8-27B):

| Step | Result |
| --- | --- |
| Model list | `muse-glimmer-1.5` and `qwen3.8-27b` listed |
| Cold load plus first reply | 55.6 s; GPU counter 17.4 GB, commit 18.1 GB |
| Chat, warm | 181 tokens in 4.9 s |
| Streaming | 125 data lines, `[DONE]` and `usage` at the end |
| Tool call | correct call, 74.2 tok/s |
| Image input | test image described correctly; GPU counter 17.4 → 21.1 GB (+3.7 GB for the vision encoder) |
| Cancelled stream | the router logs `client_disconnected`; a following request answers after 1.1 s |
| Switch to Qwen3.8-27B | the router evicts Muse (`event=memory_evict`); first reply after 12.3 s and 12.0 s |
| Switch back to Muse | the router evicts the 27B; first reply after 50.1 s and 48.9 s |
| Idle unload | with `router-idle-seconds = 60` the router logs `event=idle_unload model=muse-glimmer-1.5` (seen in two earlier runs of the same test that day; the last run ended this step before the idle time had passed) |

Muse and Qwen3.8-27B do not fit together on the 64 GB machine. The router unloads one to
load the other.

## Limits and open points

- Images only; no video, no audio.
- Fork features of the text workers (pool sessions, the fork's lookup rules) do not apply to
  this worker.
- `gufo --version` of this executable prints `development (unknown)`.
- A new extension revision needs a new build and a new folder.
- During the router run Windows recorded live kernel events of the graphics driver; they were
  not attributed to a worker, and every request of the run was answered.
- A 128 GB machine (larger context) is not measured.
