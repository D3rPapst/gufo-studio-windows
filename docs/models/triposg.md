# TripoSG image to 3D

`gufo serve objekt` turns one image into a GLB mesh with TripoSG (Tripo and VAST AI
Research, MIT): DINOv2-L image encoder, rectified-flow DiT and the shape-VAE decoder,
natively on HIP. gufo uses the image's alpha channel or its own cut-out; the original
background remover (RMBG, non-commercial) is not needed and not included.

**Not in release 2.1.0.** The worker and its converter are on the fork branch `feat/triposg`
(merged with 2.1 as `feat/triposg-21`). The router side is in 2.1.0: `/v1/3d/generations`
wraps a `gufo serve objekt` worker as a job (see [server.md](../internal/server.md)).

`POST /v1/3d/generations {model: "triposg", image, steps, guidance, seed, resolution 256|512|1024 (default since 2.2.32)|1536|2048,
max_faces}` answers 202 with a job; `GET /v1/3d/generations/{id}` is the status,
`.../content` the GLB, `.../preview` a three-view PNG. The router stores `model.glb`,
`preview.png` and `response.json` in the job and reports the capability `image_to_3d`.
`print_ready: true` (with `print_height_mm` for objects, or `print_eye_height_mm`) adds a
watertight, smooth body in millimetres as `print.stl` and `print.glb`, the same step as for
[TRELLIS.2](trellis2.md#print-ready-druckfertig).

> **Request shape:** these fields are top-level, as `gufo serve objekt` (the production
> worker) reads them. The public gufo3d extension (0.3.0, `gufo serve object-generation`)
> takes `resolution`, `max_faces` and the print fields under `gufo` (`gufo.resolution`,
> `gufo.print_ready` ...) and returns one file per job (no preview); a body for one does
> not work on the other. See [server.md](../internal/server.md), "Two request shapes for 3D".

## Files

One safetensors file with the prefixes `dino.*`, `dit.*` and `vae.*` (decoder only);
matrices BF16, norms, biases and tables F32. `tools/triposg/convert_hf_to_gufo.py`
(on the feature branch; standard library + numpy, nothing from the model folder is
executed) builds it from the Hugging Face snapshot and `tools/triposg/verify_gufo_file.py`
checks it.

### Converted weights

Published as [D3rPapst/triposg-gufo](https://huggingface.co/D3rPapst/triposg-gufo) (3.92 GB,
MIT, licence text included; source revision `2c1c516d`, metadata `gufo.triposg.source` /
`gufo.triposg.license` in the file).

```powershell
hf download D3rPapst/triposg-gufo --local-dir models\VAST-AI\TripoSG\gufo
```

| File | Size | Content |
|---|---:|---|
| `triposg.safetensors` | 3.92 GB | 1128 tensors (423 BF16, 705 F32): `dino.*`, `dit.*`, `vae.*` |

## Router section

From the production preset of the 64 GB machine (`command` points at the build of the
feature branch):

```ini
[external/triposg]
command = gufo-data\app\gufo-3d-2026-11-12\gufo.exe
args = serve objekt
model = models\VAST-AI\TripoSG\gufo\triposg.safetensors
root = gufo-data\jobs\objekt
ttl = 86400
served-model-name = triposg
max-request-bytes = 33554432
router-gpu-gb = 8
router-host-gb = 4
router-idle-seconds = 900
```

## Measured

Strix Halo, 64 GB: GPU 1.6 GB after loading, 6.7 GB peak; host RAM 3.9 GB; about 116 s per
object at resolution 512 (12 Nov 2026).

## Resolution and local level

`resolution` takes 256, 512 (default), 1024, 1536 and 2048. Above 512 the band of the 512 grid is
refined block by block (2, 3 or 4 fine cells per 512 cell), so no full 1024³ grid is held; thin
parts such as rolled trouser hems stay closed, at two to four times the decode time.

From 1024 on, the surface level is raised by up to +0.45 on small flat plateaus just above 0
(`0 < v <= 0.45`, gradient below 0.3 per 512 cell, connected parts of at most 50 000 points of the
512 grid). This closes hems whose field never reaches 0, while hair and hands stay nearly as thin
as at level 0. The original extracts at level 0, so this is a deliberate difference. The worker log
line `triposg: geometry …` shows `iso_local`, `plateau_points`, `plateau_parts` and
`plateau_too_large`. Worker environment:

| Variable | Default | Meaning |
|---|---|---|
| `GUFO_TRIPOSG_ISO_LOCAL` | `0.45` | largest raise of the level; `0` turns the local level off (alias `GUFO_TRIPOSG_ISO_LOKAL`) |
| `GUFO_TRIPOSG_ISO_LOCAL_GRAD` | `0.3` | gradient limit per 512 cell for a plateau point |
| `GUFO_TRIPOSG_ISO_LOCAL_MAX` | `50000` | largest plateau part in 512-grid points; larger parts (for example between hair strands) stay at level 0 |
| `GUFO_TRIPOSG_ISO` | `0` | global level (A/B only; +0.45 globally closes hems too but thickens hair and fingers) |
| `GUFO_TRIPOSG_INNER` | on | `0` keeps parts enclosed by the largest part |

### Bridge guard (2.2.33)

The local level could fill the narrow open gap between two solid parts (spread fingers, an arm
close to the body), because the ridge of such a gap looks like a plateau too. A plateau point now
counts as *bridging* when it lies between two solid walls and is open to the outside on two
opposite sides; bridging points do not raise the level, and the raise fades out around them. Hems
(a hole in a thin shell that is closed behind) still close. A real opening a few cells wide between
solid parts stays open where 2.2.32 closed it; this is a deliberate difference to 2.2.32 and, like
the local level itself, to the original. The log line shows `plateau_parts_bridging` and
`bridge_points`.

| Variable | Default | Meaning |
|---|---|---|
| `GUFO_TRIPOSG_ISO_LOCAL_BRIDGE` | on | `0` turns the bridge guard off (the 2.2.32 behaviour) |
| `GUFO_TRIPOSG_ISO_LOCAL_BRIDGE_WALL` | `0.6` | depth a wall must reach to count as solid; lower catches thinner fingers but starts to hit cloth layers |
| `GUFO_TRIPOSG_ISO_LOCAL_BRIDGE_RADIUS` | `3` | radius in 512 cells in which the raise is suppressed around a bridging point |

## Input size (2.2.33, experimental)

The original gives the DINOv2 image encoder a 224 x 224 image; on a whole figure the fingers are
then about 2 pixels thick. `image_size` (224 by default, or any other multiple of 14 up to 518)
gives the encoder the same crop at a finer scale. The model was not trained with more image
tokens, so a larger size can improve hands or worsen the shape; with the default nothing changes.

- `gufo serve objekt` (the worker inside `gufo.exe`) reads the size from its environment only:
  `GUFO_TRIPOSG_IMAGE_SIZE` (and `GUFO_TRIPOSG_TOKENS`, 2048 or 4096 latent tokens).
- The 3D worker of the extension (`gufo serve object-generation`) also takes `gufo.image_size` and
  `gufo.num_tokens` per request.
- Weights files without the trained DINOv2 position table only accept 224.

## Malformed GLB files (2.2.33)

The GLB readers of the 3D workers check every offset, count and component type from the file
before they read; a broken or truncated file is refused with an error instead of being read past
its end.

The full description is in the extension's `docs/models/triposg.md` (3d-gufo-extension).
