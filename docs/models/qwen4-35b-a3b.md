# Qwen4 35B-A3B

Qwen4 35B-A3B is a mixture-of-experts model that reads text and images and
writes text. Gufo runs it in two sizes, Q4 and Q8, and speeds up generation
with a small helper model called a drafter.

## Install

```sh
gufo model install qwen4-35b-a3b-q4    # or qwen4-35b-a3b-q8
```

This downloads the model, its image support and the DFlash2 drafter, and
prints their paths. Q4 needs about 37 GB of disk; Q8 needs about 63 GB and
generates text at about half Q4's speed.

To download the files yourself:

| File | Hugging Face repository | Needed for |
| --- | --- | --- |
| `UD-Q4_K_XL/*` (two files) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) | The Q4 model |
| `UD-Q8_K_XL/*` (two files) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q8_K_XL) | The Q8 model |
| `mmproj-BF16.gguf` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) | Images |
| `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | [gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) | DFlash2 |

Pass the first of the two model files to `--model`; Gufo finds the other.

## Run

```sh
gufo serve llm --model qwen4-35b-a3b-q4 \
  --speculative dflash2 --dflash-model <drafter path printed by install>
```

**DFlash2** is the fastest way to run this model. The drafter guesses several
tokens ahead and the model checks every guess, so the answers are exactly the
ones the model would give on its own, only faster.

Without the drafter, `--speculative mtp` uses the model's own built-in
predictor. It needs no extra file and is still faster than plain generation.

To accept images, add `--mmproj <path>` with the image projector path that
`gufo model install` printed.

## Thinking

Thinking is on by default. Requests choose how much the model thinks with
`reasoning_effort`: `low`, `high` (the default) or `xhigh`; `off` turns
thinking off. Gufo maps `minimal` to `low`, `medium` to `high` and higher
efforts to `xhigh`.

## Speed

As of December 7, 2026, Q4 on Strix Halo, short chat answers (code, JSON,
math, SQL and prose), tokens per second for all users together:

| Users | Built-in MTP | DFlash2 |
| ---: | ---: | ---: |
| 1 | 125 | 135 |
| 2 | 157 | 171 |
| 4 | 189 | 207 |
| 8 | 220 | 242 |

DFlash2 is fastest for short and code-heavy answers. When you paste a long
document (30,000 tokens or more) and ask for a summary, MTP is about 15%
faster. Gufo reads prompts at about 3,300 tokens per second (Q4).

For how these numbers were measured, and comparisons with llama.cpp, see the
[benchmarks](../internal/models/qwen4-35b-a3b/BENCHMARKS.md); for output
quality, the [quality notes](../internal/models/qwen4-35b-a3b/QUALITY.md).

## gufo-studio-windows (this fork)

*KI-unterstützt (Claude Code).*

Since 2.2.25 the fork runs upstream's Qwen4 engine (gufo-org/gufo v0.41.0)
instead of its own port onto the fork's Flash-Next engine (2.2.24,
`feat/qwen4`). Taken from upstream:

| PR | What |
| --- | --- |
| #1614 | The Qwen4 35B-A3B model |
| #1660 | RadixArk's DFlash2 drafter, the shared qwen4exp engine in `src/families/qwen/qwen4exp_*` |
| #1755 | The DFlash2 GGUF from gufo-org, Qwen's updated MTP weights (Unsloth revision `400b9113`) |
| #1712 | Native Q6_K experts, fewer decode launches |
| #1754 | BF16 wide prefill residual, shorter DFlash2 prompt injection |
| #1775 | One DFlash2 drafter pass shared by sampled sessions |
| #1787 | `Dflash2::Propose()` in a HIP graph |
| #1829 | Faster prefill and decode, same outputs |

Differences from upstream, because the fork lacks upstream's newer runtime:

- **No demand-mapped state memory.** `gufo/ext/experimental/state_memory.hpp`
  is an eager stand-in (shared with inkling2): a session allocates its whole
  context of K/V when it is created, there is no wide-pass scratch arena (every
  pass runs at the narrow width) and checkpoints share no pages, so restores
  load every row. Keep `context` bounded in presets.
- clang-cl gets the HIP math flags as `/clang:` options (`GUFO_CLANG_OPTION`,
  set in `src/families/qwen/CMakeLists.txt`).
- The fork's Flash-Next keeps its own engine (SSD expert streaming); only
  Qwen4 uses the qwen4exp engine.

Files for DFlash2: `--speculative dflash2 --dflash-model
Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (240 MB, Apache-2.0, from
[gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF)
at `66d7eb47`, converted from
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)).
The speeds above are upstream's (Linux); the fork's Windows numbers follow
after the GPU test.

### Output-head LoRA (`--output-lora`, fork)

*KI-unterstützt (Claude Code).*

Qwen4 sometimes slips Chinese or English tokens into text in other
languages (upstream issue gufo-org/gufo#1965). LPFchan's
[Multilingual-Fix LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)
(Apache-2.0, 17.7 MiB, revision `b34eb577`) changes only the output head
(`output.weight`, rank 37, alpha 37) and pushes those tokens down. The fork
applies it as a correction to the logits:

```sh
gufo serve llm --model qwen4-35b-a3b-q4 ... \
  --output-lora <dir>/qwen4-35b-a3b-multilingual-fix.gguf \
  --output-lora-scale 1        # optional, default 1
```

In a router preset: `output-lora = <path>` (and `output-lora-scale = 0.8`).
`gufo prompt` and `gufo bench` take the same options.

- **What runs:** after every output-head projection the engine adds
  `scale * B (A x)` to the logits of the same rows (`rocm/output_lora.hip.cpp`:
  one launch for `t = A x`, one for `B t`; the 248320 x 2048 delta is never
  built). This covers the prompt's last row, decode, the rows MTP, DFlash2
  and grammar spans are verified on, prompt checkpoints and the MTP draft head
  over the full vocabulary (the built-in head shares `output.weight`). The
  small MTP draft head (vocabulary prefix and per-request table) and the
  DFlash2 drafter score their proposals without it: that only changes how
  many drafts are accepted, never the text, because every token is verified
  on corrected logits.
- **Scale:** `--output-lora-scale` times the file's `adapter.lora.alpha /
  rank` (llama.cpp's rule; here 37/37 = 1). Scale 0 loads nothing.
- **Checks at load** (`output_lora.cpp`): only the tensors
  `output.weight.lora_a` (F16, ne `[2048, r]`) and `output.weight.lora_b`
  (F16, ne `[r, 248320]`), rank 1 to 64, `general.type = adapter`,
  `adapter.type = lora` and `general.architecture = qwen4exp` when present.
  Any other tensor (a trunk, expert or MTP adapter) fails with its name. The
  head may be Q6_K (UD-Q4_K_XL, the huihui abliterated Q6_K) or Q8_0: the
  correction works on the head's F32 input, whatever the head's format.
- **Without `--output-lora` nothing changes:** no allocation and no extra
  launch, so logits stay bit-identical. With it, the disk-cache identity
  says `adapters=output:<sha256>:rank=37:scale=1` instead of
  `adapters=none`, so states cached with and without the adapter (they store
  the last token's logits) never mix.
- **Per server, not per request:** the fork has no request adapters for text
  models (upstream #1533 / #1681 are not ported), so the adapter holds for
  every request of that server. Requests have no `loras` field for it.
- **Cost:** about 9.3 M multiply-adds and 18.5 MB of reads per head row
  (rank 37); measured speed follows after the GPU test.

Tests: `qwen4exp.output_lora` (CPU: names, shapes, types, metadata, options,
the float64 reference; with the real file as argument also its shape and
scale) and `qwen4exp.output_lora_ops` (GPU: kernel against the reference,
a row bit-identical at every batch width).
