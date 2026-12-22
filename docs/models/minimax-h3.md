# MiniMax H3

MiniMax H3 generates short videos with sound from a text prompt. Gufo runs its
text-to-video-and-audio path, FL2VA, from BF16 weights and writes an MP4.

It can also start from a first frame, end on a last frame, or both; see
[gufo-studio-windows additions](#gufo-studio-windows-additions) for the rest.
Since 2.2.12 Ref2VA references (images, videos, audio; `gufo.references`) and the Fun-ControlNet-Union (`gufo.control`) are built in (unit-tested; see [gufo-studio-windows additions](#gufo-studio-windows-additions)). 2K regeneration isn't supported.

## Files

> **Warning:** You obtain the checkpoint and accept the MiniMax H3 Community
> License Agreement yourself. Gufo ships no H3 weights or tokenizer, and never
> downloads the model. See the
> [third-party notices](../../THIRD_PARTY_NOTICES.md).

| Item | Pinned identity |
| --- | --- |
| MiniMaxAI/MiniMax-H3, FL2VA | `42ed227ee7df40d41602854ae760620d6eb651fe` |
| Source manifest SHA-256 | `00a83367b87017f1f3d5547a963b20567a46d7aea44f0aac495c816147720d89` |
| License, August 2, 2026, SHA-256 | `59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44` |

After you have access, download the FL2VA files and verify them:

```sh
hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include LICENSE README.md model_index.json "FL2VA/**" \
  --local-dir /var/llms/huggingface/MiniMax-H3
python3 tools/h3/gufo-h3-manifest.py \
  --model-root /var/llms/huggingface/MiniMax-H3 \
  --verify src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json
```

The check runs from a Gufo source checkout and executes no code from the download.
Gufo also checks the files when it loads them and refuses missing, partial or modified files.

## Presets

| Preset | Output | Speed and quality |
| --- | --- | --- |
| `exact` | 512 × 512 | The released schedule, 49 steps on all 50 DiT blocks. |
| `exact-1344x768` | 1344 × 768 | The released schedule at full resolution, 49 steps. |
| `fast` | 512 × 512 | 19 steps at a smaller internal size, skipping some work; approximate. |
| `aggressive` | 512 × 512 | Like `fast`, skipping more; approximate. |
| `dev` | 256 × 256 frames | Four steps and three frames, no audio, for checking a setup. |

"Steps" is the preset's denoiser evaluation count (`ResolveGenerationPreset`
in `src/models/minimax_h3/generation.cpp`); `gufo.steps` (2 to 1000) replaces it.

## Run

Check a setup with the `dev` preset, which writes three frames:

```sh
gufo video --model /var/llms/huggingface/MiniMax-H3 \
  --preset dev --seed 42 --frames-dir /tmp/h3-preview --profile \
  "A red fox walking through snow"
```

For a full video, use `--preset exact --output /tmp/h3.mp4`.

Start a video server:

```sh
gufo serve --host 127.0.0.1 --port 8080 video \
  --model /var/llms/huggingface/MiniMax-H3 \
  --root /var/llms/huggingface/gufo-h3-jobs --ttl 3600
```

`POST /v1/videos` takes JSON or multipart form data:

```json
{
  "model": "minimax-h3",
  "prompt": "A red fox walking through snow",
  "size": "512x512",
  "seconds": 5,
  "gufo": {"seed": 42}
}
```

## First and last frames

Pass `first_frame` and `last_frame` (or OpenAI's `input_reference` for the
first frame) to `POST /v1/videos` as multipart files or base64 `data:` URLs in
PNG, JPEG or WebP; the server never fetches remote URLs. The first frame sets
the aspect ratio, between 1:4 and 4:1. Sizes, cropping, `gufo.keyframes` and
`gufo.guide_video`: [fork notes](../internal/models/minimax-h3/FORK.md#first-and-last-frames).

## Limits

- `size` is `512x512` or `1344x768`, at 24 frames per second. `seconds` is 1,
  or 5 to 14.375; Gufo rounds up to the frame counts the model supports (5
  seconds gives 124 frames).
- Finished videos are deleted after `--ttl` seconds, 3600 by default.
- The prompt can be up to 4,096 tokens.
- Over HTTP, `dev` needs `size: "256x256"` and `gufo.output_format: "ppm"`,
  and returns one frame.
- The server runs one video at a time and queues up to `--video-queue`
  more (default 8, at most 64; before 2.2.8 one); further requests get HTTP
  429 `video_queue_full` with `Retry-After: 1`. A waiting job holds only its
  request in host memory, no GPU memory.
- Before the transformer loads, a job checks that it fits in memory (the
  device's free memory and, on Windows, the free commit charge less 4 GiB).
  If not all 50 transformer blocks fit, some of them are loaded from disk
  for every step instead (slower, same result). If not even that fits, the
  job fails with error code `insufficient_memory`; the message says how much
  it needs, how much is free and how many frames would fit at this size.
  1344x768 needs about 42 GiB at 124 frames and 43.5 GiB at 192 frames with
  every block on the device. Details and settings:
  [fork notes](../internal/models/minimax-h3/FORK.md#video-memory-check-and-block-streaming).

Video jobs run in the background. The [server guide](../server.md#videos)
explains status, progress, downloads, cancellation and expiry.
`DELETE /v1/videos/{id}` cancels a job at any stage and deletes its files.
Saved job status keeps a hash of the prompt, never the prompt itself.

## gufo-studio-windows additions

The fork's `gufo serve video` adds `--lora` (such as the 8-step turbo LoRA),
`--vision-projector` for keyframe prompts, [RIFE](rife/README.md)
interpolation, [Real-ESRGAN](realesrgan/README.md) upscaling and
`gufo.keyframes` guide frames. `--lora` also takes the 2- and 4-step
[pi-H3](https://huggingface.co/Lakonik/pi-H3) adapters (without DWD), which
bring their own sampler. Every option, request field and the production
preset are in the [fork notes](../internal/models/minimax-h3/FORK.md#pi-h3-2-and-4-steps).

Long videos (8,192 sequence rows and more) use block-sparse attention by
default (a port of Spark-H3): an 8 s clip at 1344 × 768 with the turbo LoRA
took 1,376 s instead of 2,232 s (-38 %, 11.12.2026, Strix Halo). Turn it off
per request with `"gufo": {"sparse_attention": false}` (a boolean, default
`true`) or for the whole worker with `gufo serve video --h3-sparse off`; see
the [fork notes](../internal/models/minimax-h3/FORK.md#block-sparse-attention-on-by-default).

### Latent upscale (2.2.32, experimental)

`gufo serve video --h3-latent-upscaler PATH` loads the 2D release of the
[MiniMax H3 latent upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)
(`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` or `_bf16`,
Apache-2.0, 182 M parameters; the 3D release is refused). A request with
`"gufo": {"latent_upscale": {"factor": 2, "sharpness": 1}}` (or `true` for
factor 2, sharpness 1) runs the DiT at the requested `size` divided by
`factor` (each side rounded to a multiple of 32, at least 128; factor
1.25..4), resizes the denoised video latent to `size` with the upscaler and
decodes it there. Audio is unchanged. `sharpness` 1 is the most faithful,
6 the sharpest. It needs an `exact` preset (`size` set, MP4 output); the
`fast`/`aggressive` presets with their own internal size are refused.

There is no re-sampling pass at the full size yet: detail comes from the
upscaler and the VAE alone. The network runs in FP16 with FP32
accumulation (about 33 TFLOP for a 5 s clip at 1344 × 768, 37 latent
frames); its tensors are freed before the VAE
decode. `tools/h3/latent_upscaler_reference.py` is the PyTorch reference
(CPU); `minimax_h3_latent_upscaler_check` compares the GPU path with the CPU
forward.

Measured on a Strix Halo (gfx1151, 64 GB, Windows, 2026-12-22): GPU against
CPU forward relative RMS 2.1e-4 to 2.2e-4 (max abs 1.2e-3 to 1.6e-3). The
upscaler forward alone takes 2.1 to 2.2 s for the 5 s latent and 6.3 s for a
14 s one (340 MiB of weights, 3.1 GiB of activations at 14 s). One
1344 × 768 request with the 8-step turbo LoRA, end to end through the
router:

| Request | Time | GPU peak |
| --- | ---: | ---: |
| without `latent_upscale` | 821 s | 21.6 GB |
| factor 2, sharpness 1 | 423 s | 19.6 GB |
| factor 2, sharpness 3 | 430 s | 16.8 GB |
| factor 2, sharpness 6 | 430 s | 16.6 GB |
| factor 1.5, sharpness 1 | 495 s | 16.8 GB |

Without the option the MP4 is bit-identical to 2.2.31. Picture quality has
not been rated yet.

## MiniMax-H3-Image

The fork's `gufo serve image` also runs
[MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
(provider `minimax-h3-image`, own community license): one checkpoint for text
to image and image edits on the H3 DiT without audio, six distilled steps, no
CFG and no negative prompt. It reuses the FL2VA text encoder above, so start it
with the image release as `--model` and the H3 root for the text encoder:

```sh
gufo serve --port 8080 image --model /models/MiniMax-H3-Image \
  --h3-root /models/MiniMax-H3 \
  --h3-vision-projector /models/MiniMax-H3-vision/mmproj-BF16.gguf
```

- `POST /v1/images/generations`: `prompt` (used verbatim, at most 4,096
  tokens; the model expects a long English description), `size`, `seed`.
  `steps` is 0 or 6. Sizes up to 8192 px per side and 20 MP; a canvas below
  `gufo.min_generation_area` (default 2048 × 2048) is generated larger and
  resized back with Lanczos.
- `POST /v1/images/edits` (multipart, needs `--h3-vision-projector` or
  `GUFO_H3_VISION_PROJECTOR`): 1 to 16 `image` parts (3 always fit, more
  only with enough free device memory; see the reference limit below), in
  upload order
  `<Picture 1>`, `<Picture 2>`, … in the prompt, within the host's 20 MiB /
  32 MP upload limit. No `mask` or `init_image`. Form fields `gufo.<name>`
  (for example `gufo.min_generation_area`) work as in the JSON body. Each reference is used twice,
  as in the release: as a `Picture i: ` label with a Qwen3-VL vision block in
  front of the prompt (short edge resized to 1024), and as a VAE latent in the
  packed sequence (short edge kept between 1024 and 2048, otherwise resized to
  the nearer bound; cropped at the top left to whole 32-pixel cells) that stays
  at t = 0.999 through all steps. References are never resized to the output
  size; an alpha channel is dropped.
- Noise comes from gufo's own generator, so a seed gives the same image in
  gufo every time but not the image of diffusers or SGLang for that seed.

**Reference limit.** The release accepts up to 16 references and cuts only the
prompt and each label to 4,096 tokens. In gufo everything together goes
through the text encoder: per reference its label (5 tokens, 6 from
`Picture 10`), two vision markers and (short side scaled to 1024 px / 32) ×
(long side / 32) vision tokens, then the prompt. A square image costs 1,031
tokens whatever its size (small images are scaled up), a 16:9 one 1,831.

4,096 tokens always fit: three squares, leaving 1,003 tokens for the prompt.
More are accepted only when the device memory that is free when the request
arrives holds the longer prompt phase and the image transformer with the
extra rows (about 37 GiB plus about 180 KiB per row of text, references and
image), plus a reserve of 10 GiB. On a 64 GB Strix Halo that is the case only
while no other model is loaded: with 53.6 GiB free, fifteen 1024² or six
2048² references fit; with 49 GiB or less it stays at three. Two environment
variables of the server tune it:

| Variable | Effect |
| --- | --- |
| `GUFO_H3_IMAGE_TOKEN_RESERVE_MIB` | Memory kept free (default 10240). |
| `GUFO_H3_IMAGE_MAX_TOKENS` | Hard cap between 4096 and 32768 (default 32768); 4096 restores the fixed limit of three references. |

`max_images` in the capabilities reports what the cap allows (16 by default),
because the server reads it once at startup; the memory is checked per
request. A request over its limit is rejected before any GPU work with HTTP
400 `invalid_request`, the numbers and the current limit, for example 1024²
+ 1500×1100 + 1000×557 with a 109-token prompt needs 4,386 tokens. Long
presentations are slow (attention grows with the square of the length);
timings for more than three references are not measured yet.

**Time** on a Strix Halo (gfx1151, 128 GB), 2048 × 2048 output, measured
21.11.2026 with 2.2.15 builds: one 1024² reference 160 s (prompt phase 58 s),
three 1024² references 433 s (prompt phase 287 s). The prompt phase of long
presentations was dominated by the text encoder's attention fallback; 2.2.16
keeps them on the grouped kernel (see the
[edit notes](../internal/models/minimax-h3/FORK.md#minimax-h3-image-edits)),
new timings follow.

Every reference adds rows to the DiT sequence (a 1024 × 1024 reference about
2,100 including its vision block, a 2048 × 2048 one about 5,100), which costs
attention time and a little memory; see the
[edit notes](../internal/models/minimax-h3/FORK.md#minimax-h3-image-edits) for the recipe and its status.

**LoRA adapters.** LoRA adapters for the H3 image model use the same API as
[Qwen-Image-2.1](qwen-image-2.1.md#lora-adapters): register them at startup,
select them per request by name, for generations and edits alike.

```sh
gufo serve image --model /models/MiniMax-H3-Image --h3-root /models/MiniMax-H3 \
  --lora 'style=/models/loras/style.safetensors;detail=/models/loras/detail.safetensors' \
  --lora-default style:0.8
```

- `--lora NAME=PATH[;NAME=PATH...]` (one option, entries separated by `;`;
  a router preset line `lora = a=PATH;b=PATH`), `--lora-default
  NAME:SCALE[;...]`. Every file is read and checked at startup: a missing or
  unreadable file, a module with the wrong shape or an adapter none of whose
  modules matches a transformer projection stops the server with
  `--lora 'NAME' (PATH): reason`. Modules without a matching projection beside
  matching ones are logged as a warning with their count and first names.
- Requests: `"loras": [{"name": "style", "scale": 0.8}, {"name": "detail"}]`
  (JSON body, or the field value of an edit form), applied in order. Omitted:
  the `--lora-default` set; `[]`: none. At most 16 entries, each name once,
  scale default 1, at most 10 in magnitude, 0 skips the entry. Unknown names
  give HTTP 400.
- `GET /sdapi/v1/loras` lists the registered adapters (format, patched
  projections, rank range, `default_scale`; `active_scale` while a request
  with that adapter runs).
- Accepted layouts (prefixes `diffusion_model.`, `model.diffusion_model.`,
  `transformer.`, `base_model.model.` or none): `X.lora_A.weight` /
  `X.lora_B.weight`, `X.lora_A.default.weight` / `X.lora_B.default.weight`,
  `X.lora_down.weight` / `X.lora_up.weight`, kohya
  `lora_unet_blocks_N_attn_qkv_proj` (also `attn_out_proj`, `mlp_fc1`,
  `mlp_fc2`, `token_refiner_blocks_N_...`), each with an optional `X.alpha`
  (scale × alpha / rank; alpha defaults to rank). Patched are `attn.qkv_proj`,
  `attn.out_proj`, `mlp.fc1` and `mlp.fc2` of the 50 DiT blocks and of the
  2 token-refiner blocks. pi-H3 adapters only run on the video model.
- The DiT is loaded from the checkpoint for every request and the selected
  adapters are merged into its BF16 weights while it loads, one after the
  other (each merge rounds to BF16 once). A request without adapters therefore
  runs the plain checkpoint, whatever ran before.

## Performance

As of November 2026, complete-video timings are still being measured. See the
[benchmarks and memory notes](../internal/models/minimax-h3/BENCHMARKS.md) and
the [quality report](../internal/models/minimax-h3/QUALITY.md).
