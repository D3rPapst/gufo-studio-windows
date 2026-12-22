# Kandinsky-ImageSR-2.0

Kandinsky-ImageSR-2.0 enlarges an image x2 or x4, or restores it at its own size (x1), in one
generative step; gufo serves it next to [Real-ESRGAN](realesrgan/README.md) on
`/v1/images/upscale`.

The model is [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
(MIT): a 4-billion-parameter Kandinsky 5 image transformer whose empty-prompt conditioning
and time modulation are stored as tables for 26 fixed timesteps, plus the FLUX.1-schnell VAE
(Apache-2.0). gufo runs the original BF16 bundle unconverted on HIP; the Flash variant is not
supported.

## How it works

Each 1024 x 1024 output tile is computed from a 1024/f input tile:

1. bicubic enlargement to 1024 x 1024 (x2, x4),
2. FLUX VAE encode to a 128 x 128 latent,
3. one transformer call at the factor's timestep `t`, then `x0 = latent - t * v`,
4. VAE decode.

Tiles overlap by 25 % of the input tile and are blended with a Hann window. There is no
noise: the same image and settings give the same result. A 1024 x 1024 input at x4 is
25 tiles.

**Creativity** picks the timestep: 0 changes the least, 8 the most, 4 is the default.

| Factor | Default `t` | Range of `t` (creativity 0..8) |
|---:|---:|---|
| x1 | 0.05 | 0.005 to 0.118 |
| x2 | 0.15 | 0.07 to 0.30 |
| x4 | 0.244 | 0.17 to 0.38 |

## Weights

```powershell
hf download kandinskylab/Kandinsky-ImageSR-2.0 --local-dir C:\gufo-neu\kandinsky-imagesr-2.0
```

The folder holds `model_index.json`, `transformer/` (7.4 GB BF16) and `vae/` (160 MB). gufo
reads the configs and checks every tensor name and shape at start-up.

## Serve

The bundle folder is a `--model` of `gufo serve upscale --device gpu`. Give it a name (or
`--served-model-name`): without one the name is the folder's stem, `kandinsky-imagesr-2`.

```sh
gufo serve upscale --device gpu --port 8095 \
  --model kandinsky-imagesr-2.0=C:\gufo-neu\kandinsky-imagesr-2.0
```

It can share a worker with Real-ESRGAN files; a router section of its own keeps the
1 GB Real-ESRGAN worker small. The router forwards by the body's `model`, the section id:

```ini
[external/kandinsky-imagesr-2.0]
command = D:\llm-modelle\gufo\app\<version>\gufo.exe
args = serve upscale --device gpu
model = C:\gufo-neu\kandinsky-imagesr-2.0
served-model-name = kandinsky-imagesr-2.0
max-request-bytes = 134217728
router-gpu-gb = 12
router-host-gb = 2
```

```sh
curl http://localhost:8095/v1/images/upscale -H "Content-Type: application/json" -d '{
  "model": "kandinsky-imagesr-2.0",
  "image": "data:image/png;base64,...",
  "scale": 4,
  "creativity": 4,
  "response_format": "png"
}' -o out.png
```

- `scale` is 1, 2 or 4 (default 4).
- `size` or `width` + `height` choose any output size up to x4: the smallest factor that
  covers it runs, then `fit` (`crop`, `pad`, `stretch`) brings the picture to the size, as
  for Real-ESRGAN.
- `creativity` is 0..8 (default 4); Real-ESRGAN models ignore it.
- `/v1/videos/upscale` refuses this model (one 1024 x 1024 tile costs seconds).

## Memory

The weights take 7.6 GB of GPU memory; a tile adds about 3 GB of activations (the VAE
decoder at 1024 x 1024 dominates). The worker refuses to start with less than 12 GB free.

## Implementation

`src/models/kandinsky_sr/`: `model.cpp` holds the FP32 CPU forward (the test oracle) and the
vendor's tiling, `session.hip` the GPU path (hipBLAS GEMMs with BF16 operands and FP32
accumulation, FP32 residual stream). The encoder input convolution and the first two encoder
levels use FP32 operands: the FLUX encoder amplifies sub-LSB input changes, and BF16 there moves
the latent by about 10 % relative RMS (`reference.py encode-precision` measures it).
`tools/kandinsky_sr/reference.py` is the PyTorch reference written from the vendor code;
`kandinsky_sr_test` checks the CPU forward against it, and `kandinsky_sr_check compare` checks
the GPU path against the CPU forward.
