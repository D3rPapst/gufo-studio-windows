# Qwen-Image-2.1

Qwen-Image-2.1 generates images from text and edits images you upload. Gufo
runs the BF16 checkpoint and its eight-step Turbo variant behind the OpenAI
Images API.

> **Warning:** The weights use the non-commercial Qwen Research License, not
> Gufo's MIT license. See the
> [pinned sources and model contract](../../src/models/qwen_image_21/UPSTREAM.md).

## Files

The checkpoint is about 33.1 GB:

```sh
MODEL_DIR=$(hf download Qwen/Qwen-Image-2.1 \
  --revision b3179ad355be050328e483a9dfdd9e60cd62adfa)
```

## Run

```sh
gufo serve image --model "$MODEL_DIR" \
  --served-model-name Qwen-Image-2.1 --port 8080
curl --fail-with-body http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen-Image-2.1","prompt":"A red ceramic teapot on a wooden table",
       "size":"1024x1024","seed":42}' > response.json
jq -r '.data[0].b64_json' response.json | base64 --decode > output.png
```

To edit, upload one or more references; the prompt refers to them in upload
order:

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/edits \
  -F model=Qwen-Image-2.1 \
  -F 'image[]=@object.png' -F 'image[]=@room.png' \
  -F 'prompt=Place the object from the first image in the room from the second image' \
  -F size=1024x1024 -F seed=42 > response.json
```

## Settings

| Setting | Behavior |
| --- | --- |
| `size` | `auto` (the default) gives 1024 × 1024, or the reference's aspect ratio when editing. Sides must be multiples of 32, at most 4096, and 4 megapixels in total. |
| `steps` | 40 by default, from 2 to 100. Fewer steps are faster and lower quality. |
| `seed` | The same seed, settings and build give the same image, also after a restart. |
| `n` | 1 to 10 images, each with its own seed, made one after another. |
| `background` | `auto`, `transparent`, or `opaque` (over white). |
| References | Up to 10 PNG or JPEG files, 20 MiB and 32 megapixels in total. |

Output is base64 PNG. URL output, streaming and `input_fidelity` aren't
supported. With the OpenAI SDK, pass `seed` and `steps` through
`extra_body`.

### Masks and start images

`/v1/images/edits` takes a `mask` part (or `gufo.mask` as base64 or a data
URL) for masked editing (inpainting) of one image, on both checkpoints:

| Field | Behavior |
| --- | --- |
| `mask` | Any size, scaled to the output. By default (`gufo.mask_channel` `auto`) a mask with any translucent pixel is read from its alpha (transparent = edit, as in OpenAI's API), otherwise from its luminance (white = edit). The edited area denoises freely; the rest returns to the start image after every step. |
| `init_image` | The image the mask edits (part, or `gufo.init_image`). Without it the mask edits the first `image[]`, which stays a reference as well. With `size` `auto` the output keeps its size (rounded to 32). |
| `gufo.strength` | 0.01 to 1, default 1. Below 1 the start image is kept partly (image to image). Given without `init_image`, the request must have exactly one `image[]`, which becomes the start image (HTTP 400 otherwise). Combines with a mask. |
| `gufo.mask_channel` | `auto`, `alpha` (1 − alpha), `red`, `green` or `blue` (white = edit). |
| `gufo.mask_composite` | Default `true`: after decoding, the start image's pixels are copied back outside the mask with a soft edge of `gufo.mask_feather` pixels (0 to 64, default 16), so the kept area is the original exactly. |
| `gufo.mask_blur` | 0 to 4 latent cells (default 1) by which the mask is widened with a falloff. |

The `mask_*` fields need a mask; a mask needs an image to edit (HTTP 400
otherwise).

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/edits \
  -F model=Qwen-Image-2.1 -F 'init_image=@room.png' -F 'mask=@window.png' \
  -F 'prompt=A round window with a view of the sea' -F size=auto > response.json
```

### Guidance

True classifier-free guidance is off by default. The `gufo` extension object
turns it on (JSON body `"gufo": {...}`, or form fields `gufo.<name>` on
`/v1/images/edits`):

| Field | Behavior |
| --- | --- |
| `gufo.guidance` | 0 to 20, default 1. Above 1 each guided step also runs the negative prompt and combines `negative + guidance × (positive − negative)`, which doubles the transformer work of that step. |
| `gufo.negative_prompt` | Text for the negative pass; empty encodes like an empty prompt. |
| `gufo.guidance_steps` | Whole number 0 to 100, default 0. With `guidance` above 1, only the first N steps are guided; the remaining steps run the positive pass alone, as at guidance 1. 0, or a value of at least `steps`, guides every step. Has no effect at guidance 1. Other values return HTTP 400. |

Guiding only the early steps, where the layout is decided, trades some of
the effect of full guidance for speed; for example `"guidance": 4, "guidance_steps": 12` with
`"steps": 40` saves about 28 negative passes. The image differs from a fully
guided one with the same seed.

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/edits \
  -F model=Qwen-Image-2.1 -F 'image[]=@room.png' \
  -F 'prompt=Paint the walls blue' -F gufo.guidance=4 \
  -F gufo.guidance_steps=12 -F 'gufo.negative_prompt=blurry' > response.json
```

The upstream project recommends 2048 × 2048; Gufo defaults to 1024 × 1024,
like the pinned Diffusers version. Set `size` for larger images.

The text encoder (about 16 GB) leaves GPU memory once a request's prompts are
encoded and is uploaded again by the next request; between requests only the
transformer and the VAE stay resident. On an APU, GPU memory is host memory.
`--keep-text-encoder` keeps the encoder resident and saves the reload at the
cost of that memory. Images are the same either way.

## Qwen-Image-2.1-Turbo

Turbo is a separately trained checkpoint (about 32.5 GB, same license) that
always uses eight steps. It runs on the same server, API and editing paths:

```sh
MODEL_DIR=$(hf download Qwen/Qwen-Image-2.1-Turbo \
  --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b --exclude 'assets/*')
gufo serve image --model "$MODEL_DIR" \
  --served-model-name Qwen-Image-2.1-Turbo --port 8080
```

Omit `steps` or pass `8`; any other value returns HTTP 400.

### Other fixed schedules (Lightning, gufo-studio-windows)

A checkpoint directory whose `model_index.json` lists `sample_sigmas` runs
exactly that schedule, with 2 to 100 entries (Turbo has eight). This serves
step-distilled transformers that ship their own sigmas, such as
[lightx2v/Qwen-Image-2.1-Lightning-v2-RL](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning-v2-RL)
(four steps, CFG 1, `inference_config.json`: `[1.0, 0.95418, 0.89508,
0.704534]`; the card notes that `num_inference_steps=4` alone does not
reproduce it). Build the directory like Turbo's: the processor, text encoder
and VAE of Qwen-Image-2.1, the step-distilled transformer as BF16 shards with
`diffusion_pytorch_model.safetensors.index.json`, Turbo's
`scheduler/scheduler_config.json` (`shift` 1, `use_dynamic_shifting` false,
`shift_terminal` null) and a `model_index.json` with the release's
`sample_sigmas`. The same directory with the base transformer and the
release's rank-64 LoRA as `--lora-default` approximates it. Omit `steps` or
pass the list's length; other values return HTTP 400, as does
partial-strength image to image.

## Serving behind llama-swap

```yaml
models:
  Qwen-Image-2.1:
    cmd: >
      /path/to/gufo serve image --model /path/to/snapshot
      --served-model-name Qwen-Image-2.1 --port ${PORT}
```

For large uploads, raise `--max-request-bytes` and the proxy's body limit. See
[llama-swap](../server.md#llama-swap) for the general setup.

## LoRA adapters

Register LoRA safetensors published for `Qwen/Qwen-Image-2.1` at startup and
select them per request by name:

```sh
gufo serve image --model "$MODEL_DIR"   --lora voxel=/models/loras/Qwen-Image-2.1-Voxel-Style-3000.safetensors   --lora-default voxel:0.8
```

Generation JSON and edit forms accept `"loras": [{"name": "voxel", "scale":
0.8}]`; omitting it applies the `--lora-default` set and `[]` applies none.
`GET /sdapi/v1/loras` lists the registered adapters. Supported layouts,
limits and the merge are described in
[LoRA adapters](../internal/models/qwen-image-2.1/LORA.md).

## Performance

As of November 1, 2026, on Strix Halo, one 1024 × 1024 image takes:

| Checkpoint | Steps | Time |
| --- | --- | --- |
| Qwen-Image-2.1 | 40 | 89.9 s |
| Qwen-Image-2.1, editing one reference | 40 | 130.2 s |
| Qwen-Image-2.1-Turbo | 8 | 18.6 s |

See the [full benchmarks](../internal/models/qwen-image-2.1/BENCHMARKS.md) and
the [quality report](../internal/models/qwen-image-2.1/QUALITY.md).
