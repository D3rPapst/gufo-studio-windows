# MiniMax H3 in gufo-studio-windows

Options, request fields and frame details of the fork's `gufo serve video`,
moved here from the [public model page](../../../models/minimax-h3.md#gufo-studio-windows-additions).
[Implementation notes](README.md) · [Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

## Options

The fork's `gufo serve video` takes these options (`gufo serve video
--help`, 2.0.4) and request fields (`src/models/minimax_h3/request.cpp`):

| Option | Enables |
| --- | --- |
| `--lora <NAME=PATH[,steps=N][,strength=S][,video_shift=X][,audio_shift=X][,base=PATH][,max_t=X]>` | A transformer LoRA for requests, `"gufo": {"lora": NAME}` (and `lora_strength`); repeatable. A LoRA registered with `steps=N` sets the step count unless the request sends `gufo.steps`, and then runs every step on every block: a step-distilled LoRA (the 8-step turbo LoRA) cannot afford the `fast`/`aggressive` step reuse and block skipping. `video_shift=` / `audio_shift=` (0.01 to 100) are the [flow shifts](#flow-shifts-and-the-audio-noise-mask) the adapter was distilled with (lightx2v's 768p turbo LoRAs: 6 / 3); they apply unless the request sends `gufo.sigma_shift`. A [pi-H3](#pi-h3-2-and-4-steps) adapter is detected from its tensors; `base=` and `max_t=` only apply to it. |
| `--vision-projector <GGUF>` | Qwen3-VL vision tower for keyframe prompt blocks. |
| `--h3-sparse <on or off>` | [Block-sparse attention](#block-sparse-attention-on-by-default) for long videos (default `on`); `off` keeps every job dense, whatever the request asks. A request turns it off with `"gufo": {"sparse_attention": false}`. |
| `--rife-model <SAFETENSORS>` | RIFE 4.7 weights; `"gufo": {"interpolate": N}` or `{"interpolate": {"fps": N}}` and `source_video` jobs. See [RIFE](../../../models/rife/README.md). |
| `--upscale-model <[NAME=]SAFETENSORS>` | Real-ESRGAN SRVGGNetCompact weights (converted); `"gufo": {"upscale": {"width", "height", "fit", "model"}}`; repeatable, the first is the default. See [Real-ESRGAN](../../../models/realesrgan/README.md). |

## pi-H3 (2 and 4 steps)

Branch `feat/pi-h3` (stage A, 29.11.2026): the step-distilled
[Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) VAE adapters
`pi_h3_2step_adapter` and `pi_h3_4step_adapter` (MiniMax H3 Community
License; never mirror them). The DWD adapters (pixel refiner instead of the
VAE decoder) are refused: that is stage B.

```text
--lora pi4=D:\llm-modelle\gufo\modelle\Lakonik\pi-H3\pi_h3_4step_adapter\diffusion_pytorch_model.safetensors
--lora pi2=D:\llm-modelle\gufo\modelle\Lakonik\pi-H3\pi_h3_2step_adapter\diffusion_pytorch_model.safetensors
```

Request: `"gufo": {"lora": "pi4"}` (or `"pi2"`). Nothing else changes in the
request; the server picks the sampler from the adapter.

- **Detection.** A LoRA file with `norm_out.linear.weight` is a pi-H3
  adapter (`LoraAdapter::IsPiFlowFile`, header only). `steps` defaults to 2
  when the path names `2step`, else 4; `max_t` defaults to 0.93 (2 steps) or
  0.96 (4 steps), as LakonLab's `example_pih3_vae_pipeline.py`. Strength must
  be 1 (registration and `gufo.lora_strength`), `gufo.steps` may pick 2..16.
- **Adapter.** Rank-64 LoRAs on `attn.to_out.0`, `ff.net.0.proj` and
  `ff.net.2` (diffusers names, no `alpha`, scale 1) are merged into
  `blocks.N.attn.out_proj`, `mlp.fc1` and `mlp.fc2` at load like any LoRA.
  diffusers stores the SwiGLU rows of `ff.net.0.proj` as [up | gate], the
  checkpoint as [gate | up], so the two halves of its `lora_B` are swapped
  (checked: Pruned `ff.net.0.proj` row 0 equals our `fc1` row 14336). The
  factors are rounded to BF16 first (LakonLab loads the adapter as BF16).
  The adapter's `norm_out.norm.weight`, `proj_out` and `audio_proj_out`
  replace `final_layer.norm.weight`, `final_layer.video_out` and
  `final_layer.audio_out` (same row order as ours, checked).
- **Rank-8 AdaLN.** The adapter brings all 51 AdaLN projections in the
  pruned rank-8 form (`[96768, 8]`, final `[10752, 8]` + bias). The
  modulation of a time row t is `W8 · lerp(table, t·1024) + folded_bias`
  (BF16 rounding as LakonLab / h3-ncnn-vulkan), computed on the host per
  block (`PiFlowModulation`). The time MLP, the 24 GiB AdaLN stream and the
  AdaLN stage cache are skipped. The table `time_embedder.table` [1025, 8]
  and the 50 block biases `b + W·mean` (F32) come from
  `pi-h3-base.safetensors` (19 MB, read by HTTP range from
  `multimodalart/MiniMax-H3-Pruned`; `base=` or beside the adapter / one
  folder up). The biases match our own weights to 2.5e-8 (relative L2),
  the table matches `silu(time_embedder(t))` of our weights to 1.5e-4 at
  worst.
- **Sampler.** `BuildPiFlowSchedule`: per stream
  `raw = linspace(max_t, max_t·0.6/(N−1+0.6), N)` (float32 as numpy),
  `σ = shift·raw/(1+(shift−1)·raw)` with video shift 12 and audio shift 3
  (or `gufo.sigma_shift`), then 0. Video 4 steps: 0.9965, 0.9645, 0.8993,
  0.6957, 0; audio 0.9863, 0.8715, 0.6907, 0.3636, 0. 2 steps: video
  0.9938, 0.8653, 0; audio 0.9755, 0.6164, 0. Same Euler step as H3, no
  CFG, every step on every block (no reuse, no block skipping). The start
  noise is unscaled `randn`, as the diffusers pipeline.
- **Refused with pi-H3:** `gufo.control` (its AdaLN needs the full time
  MLP), Ref2VA references (the adapters are distilled for T2VA / FL2VA
  only), MiniMax-H3-Image.
- Telemetry: `lora_full_tensors` (108) and `lora_max_raw_t`.

The page `/video/` offers "pi-H3 (4 steps)" in its Turbo list when the router or
its partner has the LoRA `pi4` (`GET /router/capabilities`).

## LoRA loader and MiniMax-H3-Image adapters (2.2.31)

**Names** (`lora.cpp`, video and image). Besides `X.lora_A.weight` /
`X.lora_B.weight` and `X.lora_down.weight` / `X.lora_up.weight` the loader
reads PEFT/DiffSynth `X.lora_A.default.weight` / `X.lora_B.default.weight`,
the prefix `base_model.model.` and kohya modules
`lora_unet_blocks_N_{attn_qkv_proj,attn_out_proj,mlp_fc1,mlp_fc2}` and
`lora_unet_token_refiner_blocks_N_...` (`MapKohyaLoraModule`). Before, kohya
files loaded but matched no weight, so they changed nothing. One module under
two spellings in a file is an error.

**Coverage.** `MergeLoraModule` is called per transformer weight, so adapter
modules that name no weight were skipped without notice. `CheckLoraTargets`
compares every module with the patchable projections (`FindLoraTarget`:
`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2` of the 50 DiT blocks
and the 2 token-refiner blocks, with their shapes):

- no module matches, or one matches with another shape: error;
- some do not match (for example `audio_patch_proj`, `final_layer.audio_out`):
  warning with the count and the first names, the others merge.

**AdaLN factors (2.2.32).** lightx2v's turbo 8-step v1.2 (768p) also adapts
`blocks.N.adaln_proj.linear` (96,768 × 2,688, rank 16) and
`final_layer.adaln_proj.linear` (10,752 × 2,688). Before, they counted as
unmatched and were dropped with a warning. `FindLoraTarget` now accepts both;
`ComputeModulation` merges them into the freshly loaded projection before the
time-embedding GEMM (`MergeLoraModule`, control blocks untouched), and the
AdaLN stage cache key adds the file identity and strength of every adapter
part when one has AdaLN factors (`LoraPatchesAdaLn`), so a cached modulation
of the plain checkpoint is never replayed for it. pi-H3 keeps its own
rank-8 AdaLN path.

Token-refiner modules were already merged by `LoadRefinerBlock` (same shapes
as the DiT projections) and count as covered. `serve video` checks every
`--lora` at startup and logs problems as warnings without stopping the
worker; a request that selects an adapter without a single match fails with
the error. Video telemetry adds `lora_merged_modules` and
`lora_unmatched_modules`.

**MiniMax-H3-Image** (`image_lora.cpp`, `image_provider.cpp`). The generic
image-server API of Qwen-Image-2.1: `--lora NAME=PATH[;...]`, `--lora-default
NAME:SCALE[;...]`, request `"loras"` (generations and edits), `GET
/sdapi/v1/loras`; see the [model page](../../../models/minimax-h3.md#minimax-h3-image).
Startup reads every file and stops on a missing file, a pi-H3 adapter, a
misshaped module or zero coverage. Per request the selected adapters are
opened with their scale as strength and passed as one `LoraAdapter::Stack`
in `DenoiserOptions::lora`; `MergeLoraModule` merges each part in order.
The image DiT is created from the checkpoint for every request, so there is
no switching state: a request without adapters gets `lora = nullptr` and the
unmodified weights. Router preset:

```ini
[external/minimax-h3-image]
lora = style=D:\models\loras\style.safetensors;detail=D:\models\loras\detail.safetensors
lora-default = style:0.8
```

Not measured on the GPU yet (merge time per request, image quality).

## First and last frames

`first_frame` and `last_frame` (or OpenAI's `input_reference` for the first
frame) go to `POST /v1/videos` as multipart file parts or base64 `data:`
URLs; gufo-studio-windows adds `gufo.keyframes` for frames in between and
`gufo.guide_video`. The `gufo video` CLI of this build has no keyframe flags.
The server never fetches remote URLs. PNG, JPEG and WebP work.

The first frame (or a lone last frame) sets the video's aspect ratio, between
1:4 and 4:1; the preset sets its size. A 1664 × 928 frame gives a 1376 × 768
video with `exact-1344x768` and 672 × 384 with `exact`. A last frame next to a
first one is cropped to fit. With `dev`, keyframes far from square are refused
because the video would be too small. `fast` and `aggressive` follow the frames
less closely than `exact`.

## Keyframes

`first_frame` (or OpenAI's `input_reference`, the same anchor; both together
are `400 invalid_input_reference`) and `last_frame` anchor the first and the
last frame of the video, as JSON image values or multipart files of those
names. `"gufo": {"keyframes": [{"frame": N, "image": ...}]}` and multipart
files `keyframe_<N>` add guide frames at frame N (negative N counts from the
end); each frame may carry one image and must lie inside the video. `exact`
at a canvas other than `512x512`/`256x256` runs as `exact-<W>x<H>`; a canvas
has sides of 256 to 1344 pixels in multiples of 32 and at most 768 × 1344
pixels.

## Production preset

The production preset of the two Strix Halo machines registers the
`turbo` LoRA with `steps=8`, the vision projector and the RIFE weights
(`gufo-router-combo7.ini`, `[external/minimax-h3]`).

## Flow shifts and the audio noise mask

Two request fields of `gufo.` mirror ComfyUI nodes (feature branch
`feat/h3-knoten`):

| Field | ComfyUI | Effect |
| --- | --- | --- |
| `"sigma_shift": {"video": 12, "audio": 3}` | `MiniMaxH3SigmaShift` (`shift_video`, `shift_audio`) | Flow shift of the video and the audio sigma schedule, each 0.01 to 100; a missing one keeps its trained value (12, 3). |
| `"audio_mask": {"audio": <audio>, "mask": [2N numbers]}` | `LTXVConcatAVLatent` with `SetLatentNoiseMask` over `VAEEncodeAudio` | The audio (WAV, FLAC, Ogg or MP3 as a base64 `data:` URL) and two mask rows of N values each, one per stereo track, 0 = keep, 1 = generate. Each row is stretched over the audio's length; where it is below 0.5, the video's audio track is that audio, held clean on every step (as an audio guide) while the picture is generated with it. A clip shorter than the video generates the rest. |

Values between 0 and 1 are rounded at 0.5: gufo has no partial strength yet.
A silent or room-tone clip with the mask `[0, 0]` keeps the whole track
quiet, the lever against invented speech in shots without dialogue.

The ComfyUI adapter (`gufo router --comfy`) maps these nodes, also
`EmptyMiniMaxH3LatentAV` with a `CLIPTextEncode` prompt, and lists their
inputs in `/object_info` as ComfyUI does. The sampler's `cfg`, the negative
conditioning and `denoise` have no effect on H3 (the weights are
CFG-distilled); the adapter warns when they differ from 1. `sampler_name`
and `scheduler` are not used: gufo samples with its own Euler steps on the
shifted linear schedule.

## MiniMax-H3-Image edits

`serve image` with the MiniMax-H3-Image release (provider `minimax-h3-image`)
answers `/v1/images/edits` when `--h3-vision-projector` (or
`GUFO_H3_VISION_PROJECTOR`) names the Qwen3-VL mmproj GGUF of the H3 text
encoder, the same file as the video's `--vision-projector`. The recipe follows
the diffusers `MiniMaxH3ImageBlocks` "image_conditioned" path (checked against
commit `c215605a`):

| Step | Reference | gufo |
| --- | --- | --- |
| Sizes | `bound_short_edge`: VAE copy keeps a short edge in [1024, 2048], vision copy 1024; PIL Lanczos, no crop; Qwen's `smart_resize` on the vision copy | `PlanImageEditReferences` (`image_edit.cpp`) with `ResizeRgb8Lanczos` |
| Text encoder | per reference `Picture i: ` (no angle brackets) + `<\|vision_start\|>`, (h/32)(w/32) `<\|image_pad\|>`, `<\|vision_end\|>`, then the prompt; vision rows tagged image | `BuildImageEditPresentation`; vision tower and layer 50 in the isolated prompt child |
| VAE | top-left crop to 16 px, ImageNet normalization, tiled CNN encoder (same weights layout as the H3 VisualVAE encoder), posterior sample, float16, crop to whole 2x2 patches, `latents_mean/std` | `EncodeKeyframeMoments` on the image inventory (now 16-px sides), `BuildImageEditConditioning` |
| Layout | `[text \| refs \| image]`, reference j on rotary time text + j with its own aspect grid, the image on text + n | `BuildImageEditLayout` (video condition segment) |
| Steps | references held at t = 0.999 (AdaLN time row), only the image rows step | the denoiser's condition rows, now allowed in image mode |

Deviation: gufo's `NormalRng` replaces the torch generator (posterior and
anchor noise per reference under seeds derived from the request seed, the
image noise under the seed itself), so seeds are reproducible in gufo only.

Status 20.11.2026: CPU unit tests (`minimax_h3_image_test`) compare the sizes,
the layout, the presentation and the conditioning with the reference. Memory:
each 1024 × 1024 reference adds 1,024 DiT rows plus 1,031 text rows, a
2048 × 2048 one 4,096 + 1,031.

GPU test 21.11.2026 (2.2.15 test build, 2048 × 2048, seed 42): the release
example with one reference 160 s (prompt 58 s for 1,757 tokens, vision tower
3.8 s, DiT 84 s); three 1024² references 433 s (prompt 287 s for 3,202
tokens, vision 5.6 s, DiT 122 s, peak 40.1 GB). Three references with wide
images (1024², 1500×1100, 1000×557: 4,386 tokens) failed in the prompt child
with HTTP 500.

### Token budget (2.2.16)

The release has no limit on the whole presentation; gufo's encoder
(`EncodePromptLayer50`, `kPromptEncoderMaximumTokens`) took 4,096. The vision
copies are not shrunk (the release always brings their short edge to 1024, so
shrinking them would change the conditioning). Instead
`CountImageEditTokens` / `CheckImageEditTokenBudget` (`image_edit.cpp`) count
labels, markers, vision rows and the cut prompt from the upload sizes; the
provider's `ValidateRequest` runs them with the release tokenizer before the
request is queued (HTTP 400), `GenerateTextImage` repeats the check before the
prompt child. Four references need at least 4,124 tokens.

### Token limit from free memory (2.2.17)

The encoder never needed the 4,096 cap for its buffers: activations (180,740
bytes per token), rotary tables and the grouped attention's score scratch
(at most 256 MiB) are allocated for the actual prompt length. Only the check
was fixed. Now `PromptEncoderOptions::maximum_tokens` sets it (default 4,096,
at most `kPromptEncoderTokenCeiling` = 32,768); video prompts keep 4,096.

For edits `ImageEditTokenLimit` (`image_edit.cpp`) picks the largest token
count T in [4,096, cap] for which both phases fit in the device memory that
is free when the request is checked, minus a reserve:

| Phase | Estimate |
| --- | --- |
| Prompt child | `PromptEncoderPhaseBytes(T)`: 6 GiB fixed (embedding table, two decoder layers in flight, GEMM workspace, vision tower, runtime) + activations + score scratch. Never the binding one. |
| Image DiT | `ImageDitPhaseBytes`: 37 GiB fixed (resident 50-block core, 36,751 MiB of weights, heads, runtime) + 182,988 bytes per row of [text \| references \| image] (shared block workspace, rotary tables, hidden state, row maps, the first block's GEMM check buffer) + 21,504 bytes per row of the larger patch segment. |

Calibration (GPU test 21.11.2026, 2.2.15, 2048 × 2048, `GUFO_H3_TRACE`):
free device memory dropped by 38.06 GiB at 6,877 DiT rows (one 1024²
reference) and by 38.66 GiB at 10,370 rows (three), a slope of 180 KiB per
row; the estimate is 0.19 GiB above both. From 32,768 rows the DiT switches
to its native projection path, which needs less per row; that path was never
measured for images, so the estimate keeps the larger cost. The limit is
never below 4,096: with too little or unknown free memory (no HIP, or
`hipMemGetInfo` fails) everything stays as in 2.2.16.

| Variable | Effect |
| --- | --- |
| `GUFO_H3_IMAGE_TOKEN_RESERVE_MIB=<m>` | Memory kept free besides the estimate; default 10,240 MiB. hipMalloc failed on this machine with 7.4 to 8.5 GiB still reported free, and other processes (dwm.exe, a model in another worker) can take memory between the check and the allocation. |
| `GUFO_H3_IMAGE_MAX_TOKENS=<n>` | Hard cap, clamped to [4,096, 32,768]; default 32,768. `4096` switches the extension off (and `max_images` back to 3). |

Malformed values keep the defaults. Who decides: the provider's
`ValidateRequest` computes the limit before queueing (HTTP 400 with the
numbers and the limit); `GenerateTextImage` measures again right before the
prompt phase (the queue may have changed the free memory) and passes its
limit to the prompt child in the request file (`maximum_tokens`, magic
`H3P2`), so the child obeys the parent's number instead of measuring itself.
The job telemetry has `prompt_token_limit` and `prompt_limit_free_bytes`.

`max_images` in the capabilities is what the token cap allows with unlimited
memory (16 by default, 9 with a cap of 10,000, 3 with 4,096). It cannot
follow the free memory: `ImageService` reads the capabilities once at
startup and rejects requests above `max_images` itself. Whether the memory
allows a request's references is decided per request.

What this gives on the 64 GB Strix Halo (53.87 GiB device memory, 53.57 GiB
free in a production pause, default reserve, 2048 × 2048 canvas, short
prompt):

| Free at the check | Token limit (example) | Square references |
| --- | --- | --- |
| up to 49 GiB (e.g. 20, 30, 40 GiB; any time another model is loaded) | 4,096 | 3 (as before) |
| 50 GiB | 8,930 with four 1024² references | six 1024², three 2048² |
| 52 GiB | 20,665 with four 1024² references | eleven 1024², four 2048² |
| 53.57 GiB | 6,990 with six 2048² references | fifteen 1024², six 2048² |
| 56 GiB and more | up to 32,768 | 16 (1024²), eight or more (2048²) |

Not measured yet (GPU recipe in the working notes): the prompt and DiT time
and the real peak with 4 and 6 references at 2048², the native DiT path from
32,768 rows, and bit-identity of 1- and 3-reference results with 2.2.16.
Attention grows with the square of the length in both the encoder and the
DiT, so long presentations are slow: a 3,202-token prompt took 63 s in
2.2.16, six 2048² references (6,286 tokens, 34,958 DiT rows) will take
several times longer.

### Slow prompt phase with long presentations

Cause: `LaunchCausalGqa` (`prompt_encoder_ops.hip.hpp`) keeps a row's scores
for all 8 query heads of a key/value group in 48 KiB of shared memory, which
holds about 1,390 tokens. Longer prompts fell back to `CausalGqaKernel`, one
block per query head that reads every key and value row once per head (8×
the traffic) with uncoalesced key loads. The cost grows with the square of
the length on top of that: about 10 s of weight streaming plus attention, 44 s
at 1,757 tokens and 271 s at 3,202 (326-token text-to-image prompts take
11.5 s in all).

Fix (2.2.16): the grouped kernel can keep its scores in a global scratch of at
most 256 MiB (`kGroupedScoreScratchBytes`, row chunks of up to 256 rows at
4,096 tokens), allocated with the activations when the prompt is too long for
shared memory. Same arithmetic in the same order, so its results equal the
shared-memory kernel bit for bit (`minimax_h3_prompt_encoder_hip_test`
`CheckLongAttentionKernel`); it removes the 8× head traffic. Video prompts
with long reference blocks profit too.

Still open: the key loads stay uncoalesced and every row reads all earlier
keys, so attention is still the largest part at 3,000+ tokens. A tiled
(flash-style) kernel or hipBLASLt batched GEMMs for QK^T and PV would remove
that. Measure: `GUFO_H3_PROMPT_INPROCESS=1` + the layer telemetry
(`gpu_ms` per layer) for prompts of 300, 1,750 and 3,200 tokens, before and
after; compare `prompt_ms - vision_ms` in the `event=generated` telemetry.

## Fun-ControlNet memory and reference videos (2.2.16)

The Fun-ControlNet-Union 2.0 adds 10 control blocks (about 7.2 GiB) to the
resident DiT core. By default all of them stay on the device, as before.
Optionally the denoiser keeps only some of them resident and loads the
others, one at a time, into one shared block slot while the base blocks
before them run. The math is unchanged. This streaming is opt-in: with an
automatic 8704 MiB reserve it ran out of memory on the 64 GB Strix Halo even
for a 256 × 256 control job (hipMalloc failed with 8.5 GiB still reported
free), so its memory budget still has to be measured. Environment variables:

| Variable | Effect |
| --- | --- |
| `GUFO_H3_CONTROL_RESIDENT=<n>` | Keep exactly n control blocks resident (0 to all); the rest stream through the slot. |
| `GUFO_H3_CONTROL_RESERVE_MIB=<m>` | Without the variable above: keep as many blocks resident as fit while m MiB stay free; the rest stream. Unset: all blocks resident. |
| `GUFO_H3_VAE_COLUMN_CACHE=0` | The VisualVAE clip encoder (control, guide and reference videos) im2cols every input frame once per convolution and keeps the columns (about 5.1 GB for a 17-frame 256 tile); `0` turns that off. |

With `GUFO_H3_TRACE=1` the log shows `control blocks resident=R of 10`; the
job telemetry has `control_resident_blocks`, `control_stream_loads` and
`control_stream_ms`.

Reference videos (`gufo.references.videos`) are resampled to 24 fps like
FFmpeg's `fps` filter before they are cut to the video's length and to
17k + 5 frames, as the reference pipelines do. Their soundtrack is the
entry's `audio` (WAV, FLAC, Ogg or MP3); the MP4's own audio track is not
read. Control videos keep their frames as they are.

## Video memory check and block streaming

At 1344 × 768 the DiT phase grows with the frames: 50 resident blocks
(35.9 GiB), the shared block workspace (about 82.6 KB per packed row) and the
row buffers. On the 64 GB Strix Halo a 192-frame job (60,354 rows) used up the
Windows commit charge and froze the machine (device allocations of the APU
count against the commit charge too).

- **Memory check** (`video_memory.hpp`): before the prompt is encoded (text
  rows known, audio guides at their longest) and again just before the
  transformer loads, `generation.cpp` estimates the DiT phase: blocks and
  modulations, workspace (as `MakeSharedWorkspaceLayout`), `AllocateIo`,
  heads, Fun-ControlNet, 1 GiB for runtime and handles, and the load-time
  extras (four loaders with staging and repack copy, the 520 MB AdaLN
  weight). The peak is the larger of load and denoise. It is compared with
  the free device memory and, on Windows, the free commit charge less a
  reserve. If it does not fit even with streaming, the job fails before
  anything is allocated with `insufficient_memory: MiniMax H3 needs about X
  GiB ... only Y GiB is free ...; at most F frames fit at WxH`; the video job
  service turns that into error code `insufficient_memory`. Telemetry:
  `memory_estimate_bytes`, `memory_available_bytes`.
- **Projection scratch in passes**: the F32 scratch of the patch
  projections, final heads and control input holds 8,192 rows instead of
  the whole video stream (168 MiB instead of 1.18 GiB at 192 frames).
  Row-wise math, same values; whether the F32 GEMMs stay bit-identical with
  the smaller batch was not measured yet.
- **Block streaming**: when not all blocks fit, the first N blocks stay
  resident and the others take turns in one or two block slots. A slot is
  reloaded from the checkpoint before each use (LoRA merged again, then
  repacked), exactly as a resident block is built, so results are the same.
  Cost per streamed block and step: one read of 735 MiB from disk (or the
  file cache), the LoRA merge and the repack; with two slots the next block
  loads while the previous one runs. A host copy of the merged weights was
  not chosen: it would count against the same commit charge.
- **Video VAE**: without `--frames-dir` the decoder quantizes each frame to
  RGB24 as soon as it is blended and drops a chunk's F32 pixels once no
  later frame needs them; the bytes equal `ToRgb24` of the F32 frames.
  About 4 GiB less host memory at 192 frames.

Estimates for the film job (1344 × 768, first frame, 8 steps, about 1,250
text rows): 124 frames 41.9 GiB, 192 frames 43.5 GiB with all 50 blocks;
with 40 resident 36.2 and 37.8 GiB.

| Variable | Effect |
| --- | --- |
| `GUFO_H3_MEMORY_RESERVE_MIB=<m>` | Commit charge kept free besides the estimate (Windows; default 16384; 4096 let an all-resident 124-frame job load down to 3.4 GB free, 8192 a 192-frame job down to 6.2 GB with the machine no longer answering). |
| `GUFO_H3_DIT_RESIDENT=<n>` | Keep exactly n base blocks resident (0 to 50), the rest stream; the check still applies. `auto` or unset: all when they fit, else as many as fit. |
| `GUFO_H3_DIT_SLOTS=<1 or 2>` | Block slots streamed blocks take turns in (default 2). |
| `GUFO_H3_PROJECTION_CHUNK_ROWS=<r>` | Rows per pass of the F32 projection scratch (default 8192; 0: one pass). |

The log shows `h3 memory (planned|transformer): estimate ..., DiT blocks
resident=R of 50` when blocks stream or the job is refused (always with
`GUFO_H3_TRACE=1`) and `h3: DiT blocks resident=R of 50 (others through S
slots)`; the job telemetry has `dit_resident_blocks`, `dit_stream_slots`,
`dit_stream_loads` and `dit_stream_ms`.
## Block-sparse attention (on by default)

Status: stage A, on by default since 2.2.27 for video sequences of at least
8,192 rows (`kSparseMinRows`); shorter ones, MiniMax-H3-Image and the
scalar attention kernel stay dense. Measured 11.12.2026 on a Strix Halo machine (Windows): an 8 s clip
at 1344 × 768 with the turbo LoRA (8 steps) took 1,376 s instead of 2,232 s
(-38 %); the result passed the user's visual check.
`minimax_h3_sparse_check` compares the kernels on synthetic data.

Who decides, from weakest to strongest:

1. Request: `"gufo": {"sparse_attention": false}` turns it off for one job
   (a boolean; missing = on). The video page (`/video/`) sends it from the
   "Sparse-Attention" checkbox of minimax-h3.
2. Server: `gufo serve video --h3-sparse off` (preset line
   `h3-sparse = off`) keeps every job of the worker dense; the request
   cannot turn it back on.
3. Environment: `GUFO_H3_SPARSE=0|1`, when set, replaces both (operator
   override for tests); the other `GUFO_H3_SPARSE_*` variables tune it.

With it off the attention path is exactly the dense one. The memory
estimate counts the row order only when the job asks for sparse attention
and has enough rows. The job telemetry has `sparse_requested` (the choice
after the environment) and `sparse_attention` (also eligible: video, long
enough, row-parallel kernel).

The ComfyUI adapter (`gufo router --comfy`) sends no `sparse_attention`:
ComfyUI's MiniMax H3 nodes have no matching control, so workflows run with
the server's default.

Algorithm (a port of Spark-H3, Apache-2.0, see THIRD_PARTY_NOTICES.md;
`sparse_plan.*`, `sparse_attention.hip`):

- Only the generated video rows (the end of the sequence) are sparse. Their
  query tiles (128 rows) attend densely to every context row (text,
  conditions, audio), to the top-k video key blocks of 64 keys and to the
  last, incomplete video block; tiles that are not wholly video stay dense.
- The video tokens are put in a 3-D Hilbert order over (latent frame, patch
  row, patch column) once per job, so that a key block holds neighbours. Q
  and K are read through the order, V is packed in that order by the QKV
  projection (rows >= 32,768) or by the value packing, and the output is
  written back to the original rows; the rest of the block is unchanged.
- Routing per head and query tile: score = mean(Q tile) . mean(K block)
  after RoPE; top-k = max(1, round(density x complete video blocks)); ties go
  to the lower block index.
- Reweight: per head the anchor a = mean of all video queries (BF16);
  per block ak = sum softmax(a.k/sqrt(128)) k, av = the same over v and
  lm = logsumexp(a.k/sqrt(128)) - a.ak/sqrt(128). Each block a tile did not
  select joins its online softmax as one virtual key ak with bias lm and
  value av.
- Schedule: dense for the first warm-up evaluations, in layer 0 and below
  8,192 rows; the control blocks of Fun-ControlNet stay dense. Not used for
  MiniMax-H3-Image. Spark's landmark reblocking is not part of stage A.

Memory: routing and summaries live in DiT scratch that is dead during the
attention (behind the attention plane of the QKV/FC1 region, about 45 MiB
at 37,716 rows); the only extra device memory is the row order and its
inverse (8 bytes per row, 0.3 MiB at 37,716 rows), which the memory
estimate includes when the job asks for sparse attention.

| Variable | Effect |
| --- | --- |
| `GUFO_H3_SPARSE=<0 or 1>` | Block-sparse attention for the video rows; set, it overrides `--h3-sparse` and `gufo.sparse_attention` (unset: their choice, default on). |
| `GUFO_H3_SPARSE_DENSITY=<d>` | Share of the complete video key blocks each query tile attends exactly (0 < d <= 1, default 0.1). |
| `GUFO_H3_SPARSE_WARMUP=<w>` | Dense warm-up: w evaluations when w >= 1, else ceil(w x evaluations) (default 0.2). |
| `GUFO_H3_SPARSE_DENSE_LAYERS=<n>` | Leading DiT layers that stay dense (default 1). |
| `GUFO_H3_SPARSE_SUMMARIES=<0 or 1>` | Reweight summary keys for the blocks not selected (default 1). |

The job telemetry has `sparse_requested`, `sparse_attention`, `sparse_density`,
`sparse_warmup_evaluations`, `sparse_dense_layers`, `sparse_blocks` (block
runs with sparse attention) and `sparse_fallback_blocks` (planned but run
dense, e.g. scratch too small). Attention time per stage:
`GUFO_H3_STAGE_PROFILE=<step>` (existing stage profile).

GPU check (manual, synthetic data; dense vs sparse byte identity at density
1 with the identity order, errors, timing, FP64 sample check):

    minimax_h3_sparse_check film [--heads N] [--repeats N]
    minimax_h3_sparse_check <context rows> <frames> <patch rows> <patch cols>
