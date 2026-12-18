# Wan 2.2 I2V A14B

*Written with AI assistance (Claude Code).*

Image-to-video with the two Wan 2.2 A14B experts (high-noise, then
low-noise): a start image and a prompt give a 16 fps video, by default
832x480 and 4 steps with the step-distill LoRA of the bundle. Beside that
LoRA, the server can register LoRAs of its own and a request picks one by
name. This page covers those registered LoRAs; the bundle manifest
`gufo-i2v22.json` and the expert options (`gufo.i2v`) are described in the
[extension manifest](../../src/models/wan22/extension.json) and
`src/models/wan22/request.cpp`.

## Registered LoRAs

`gufo serve video` takes `--lora` for `wan2.2-i2v-a14b`. A router preset
allows one `lora =` line, so several LoRAs go into one value, separated by
`;`. Each entry names a file per expert:

```text
--lora "style=high:D:\loras\style\H.safetensors|low:D:\loras\style\L.safetensors"
--lora "style=high:D:\loras\H.safetensors|low:D:\loras\L.safetensors,strength=0.8;other=D:\loras\other.safetensors"
```

| Part | Meaning |
| --- | --- |
| `NAME=` | The name requests use; unique. |
| `high:PATH` | File for the high-noise expert. |
| `low:PATH` | File for the low-noise expert; `high:` and `low:` are separated by `\|`, either may be left out. |
| `PATH` alone | One file for both experts (for example a LoRA trained on Wan 2.1 14B). |
| `,strength=S` | Strength for both experts, -4..4 (default 1). |
| `,high_strength=S`, `,low_strength=S` | Strength of one expert. |

Paths must not contain `,`, `;` or `|`. In a router preset:

```ini
lora = style=high:D:\loras\style\H.safetensors|low:D:\loras\style\L.safetensors
```

Startup reads the header of every file and checks it against the
transformer: a file none of whose modules matches a transformer weight, or
with a module of the wrong shape (for example a LoRA for the 5B model), stops
the server with an error. Modules that match nothing (for example the image
cross-attention `k_img` / `v_img` of Wan 2.1 I2V LoRAs) are logged as a
warning with their count and first names and are not applied.

Accepted layouts:

- factors `lora_A` / `lora_B` (PEFT, also `.lora_A.default`),
  `lora_down` / `lora_up` (kohya, lightx2v) with optional `.alpha`
  (scale alpha / rank; without alpha the scale is 1), full differences
  `.diff` / `.diff_b` on norms, biases and the embedding / head matrices;
- prefixes `diffusion_model.`, `model.diffusion_model.`, `transformer.`,
  `base_model.model.` and kohya `lora_unet_blocks_N_...`;
- original Wan module names (`blocks.N.self_attn.q`, `cross_attn.o`,
  `ffn.0`, ...) or diffusers names (`attn1.to_q`, `attn2.to_out.0`,
  `ffn.net.0.proj`, `condition_embedder.*`, `proj_out`).

## Request

```json
{
  "model": "wan2.2-i2v-a14b",
  "prompt": "...",
  "first_frame": "data:image/png;base64,...",
  "gufo": {"lora": "style", "lora_strength": 0.8}
}
```

| Field | Meaning |
| --- | --- |
| `gufo.lora` | Name of a registered LoRA. An unknown name is answered with HTTP 400 (`invalid_lora`), listing the registered names. |
| `gufo.lora_strength` | A number in -4..4 for both experts, or `{"high": S, "low": S}` for one or both; default the registered strengths. Needs `gufo.lora`. |

The step-distill LoRA stays as it is: `gufo.i2v.lora`, `lora_high` and
`lora_low` still switch it per expert, and the registered LoRA is added on
top of it. A request without `gufo.lora` loads the experts exactly as
before.

The router lists the names under `GET /router/capabilities` (`loras`) and
sends a request with `gufo.lora` only to a machine that registers that name.

## Memory

The LoRA factors stay on the device beside the FP8 weights, as those of the
step-distill LoRA (a rank-64 LoRA on every block linear: about 0.6 GB per
expert). With resident experts, a change of the LoRA name or strength
reloads only the expert whose LoRA changed; the room check counts the file
size of each expert's LoRA.
