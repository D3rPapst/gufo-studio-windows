# YuE2 port (internal)

Native port of YuE2-3B and YuE2-Vae (m-a-p, release 0.1.6 of `yue2_infer`) into
gufo-studio-windows. User page: [docs/models/yue2.md](../models/yue2.md).

**Licence of the weights:** CC BY-NC 4.0 plus the individual-creator permission
in `MODEL_LICENSE` of the GitHub repository (commit `cbb3b060`, 16 Sep 2026).
Weights non-commercial; outputs may be monetized by individuals and creators
according to `MODEL_LICENSE`, companies need their own licence. Do not mirror
the weights on Hugging Face. The gufo code is our own and carries no weights.

## Layout

| Part | File | Reuse |
|---|---|---|
| Tokenizer | `src/models/yue2/tokenizer.cpp` | own tiktoken-rank BPE (ICU regex, NFC) |
| Prompts, chunks, sampler | `src/models/yue2/protocol.cpp` | CPU, `yue2/protocol.py` + `sampling.py` |
| AR + NAR model | `src/models/yue2/model.hip` | Qwen3 stack of ACE-Step (`ace_step/qwen3_stack.hpp`) |
| 12-bit decode rows | `src/models/yue2/packed.hip`, `packed_format.*` | upstream gufo-org/gufo#1233 (89a26ffe), adapted |
| Pipeline | `src/models/yue2/pipeline.cpp` | ACE-Step `MusicNoise`, Oobleck decoder |
| VAE decoder | `src/models/ace_step/vae.hip` | `OobleckLayout::YuE2()` (6 blocks, stable-audio-tools names) |
| Server | `src/cli/serve/media/yue2_api.cpp` | `gufo serve music --yue2-vae DIR` |
| Checks | `src/models/yue2/check_main.cpp` (`gufo-yue2-check`), `tests/models/yue2/protocol_test.cpp` | |
| Oracle | `tools/yue2/oracle.py` | official modules, FP32 CPU |

`ace_step/qwen3_stack.hpp` is the layer stack that used to sit in the anonymous
namespace of `ace_step/model.hip`, moved unchanged. The Oobleck decoder takes its
block count, strides and tensor names from an `OobleckLayout`; the ACE-Step layout
(`AceStep()`, five blocks, Diffusers names) is the default and decodes as before.
An odd stride (YuE2: 5) drops the last sample of its block, so a YuE2 decode of
`T` frames has `1920 T - 64` samples, as the reference.

## Numerics

- AR: BF16 weights and GEMM operands, FP32 residual stream (as the ACE-Step
  planner). Logits of the phase slice are an FP32 matrix-vector product
  (ABC: ids `0..151848`, semantic: `151852..184620`; MUSIC_END directly
  precedes the codes).
- NAR input `vae2llm(x) + time_embedder(t) + latent_pos_embed` and the
  `llm2vae` head in FP32; the time MLP in FP32 with BF16 rounding of its two
  outputs (`LaunchMatVec`). The ODE state stays FP32 on the host (the
  reference pipeline keeps it in BF16 on CUDA).
- NAR attention: the frames see the chunk's AR prefix keys / values (prefill
  with the AR weights) and each other, at RoPE positions after the prefix;
  the KV cache rows after the prefix are rewritten by every velocity call.
- Sampling: masks, `min_tokens`, windowed penalty, temperature, top_k, top_p
  as `sampling.distribution`; the draw uses gufo's `std::mt19937_64` (not
  torch's multinomial), the acoustic noise `ace_step::MusicNoise` (not torch
  `randn`), so a seed gives a different song than the reference.

## Decode speed (upstream #1233)

Taken over from francescobozzo's PR gufo-org/gufo#1233 (comments of 15 and
20 Nov 2026) for gufo-studio-windows 2.2.27:

- **12-bit decode rows** (`packed.*`, from 89a26ffe). One-token AR decode
  (score and codes) is bound by memory: about 2.8 GB of BF16 AR weights per
  token and sequence. At load the AR projections (q|k|v, o, gate|up, down)
  and `lm_head` get a lossless 12-bit copy: per row the largest exponent,
  per weight the sign, a 4-bit exponent code relative to it and the 7
  mantissa bits; weights 15 or more binades below (zeros, subnormals, about
  0.04 %) go to a per-row escape list. Packing runs on the GPU; a verify pass
  decodes every packed weight against its tensor and fails the load on any
  difference (upstream's check). Cost: about 2.5 GiB more device memory.
  Decode then runs the projections as a GEMV (8 waves per row, 3 rows per
  workgroup for 2048 columns, FP32 sums, one BF16 rounding).
  `GUFO_YUE2_DECODE` selects `packed` (default), `gemv` (the same GEMV over
  the BF16 tensors: identical bits to `packed`, the reference for the
  bit-identity check) or `blas` (hipBLASLt as before 2.2.27). The packed
  logits keep `LogitsKernel`'s order, so they equal the BF16 logits bit for
  bit in every mode.
  **Not bit-identical to 2.2.26:** hipBLASLt adds a one-token product in its
  own order, so `blas` and `gemv`/`packed` differ in the last bits and a
  seed then samples a different song. `gemv` and `packed` give the same WAV
  byte for byte.
- **Weight alignment** (from ca9a4f23): upstream copied the file payload as
  one block, shifted by the header, so every projection sat at 8 bytes mod
  16. This port allocates every tensor separately (`hipMalloc`, 256-byte
  aligned) and stacks q|k|v and gate|up at multiples of 256 bytes, so it
  never had the problem; the packing step now checks the 256-byte alignment
  and the load fails if it is ever lost.
- **Acoustic attention** (from ca9a4f23, "Q in registers, K and transposed V
  tiles in LDS, prefix V transposed once per solve"): this port already runs
  the NAR through ACE-Step's WMMA attention with exactly that structure (Q
  fragments in registers, 32-key K and V tiles double-buffered in LDS, V
  stored transposed in the KV cache when written, so the prefix is
  transposed once per chunk). Upstream's kernel replaced a slower shared
  path; its other differences (64-key tiles, BF16 probabilities) would
  change our numerics, so it is not copied.

Check on the GPU (same score, same seed):

```powershell
$env:GUFO_YUE2_DECODE = 'gemv';   .\gufo-yue2.exe --model ... --vae ... --abc-file s.abc --seed 7 --out gemv.wav
$env:GUFO_YUE2_DECODE = 'packed'; .\gufo-yue2.exe ... --out packed.wav  # must equal gemv.wav
$env:GUFO_YUE2_DECODE = 'blas';   .\gufo-yue2.exe ... --out blas.wav    # the 2.2.26 path
```

## Oracle

`tools/yue2/oracle.py` (venv with `yue2_infer` 0.1.6, torch 2.10.0 CPU,
transformers 4.57.6) dumps per stage: token ids and prefixes, ABC and semantic
prefix logits and 64 greedy tokens each, the NAR velocity at two fixed
(state, t), the 32-step latents of 64 frames from the dumped noise, and VAE
decodes. One stage per process; peak below 5 GB host RAM (unbuffered reads,
only the needed weight set cached as BF16).

```text
gufo-yue2-check --oracle DIR --model .../YuE2-3B --vae .../YuE2-Vae --stages tok,vae,ar,nar
```

Results: see "Measured" in the user page and the release notes of the branch.

## Not done

- Live preview (`/preview`) and `X-Gufo-Preview-*`: no clean estimate yet.
- Q8 AR weights, fused attention for long NAR chunks (speed).
- SheetSage2 covers (CC BY-NC without the creator permission).
- Router page integration and the music page's model switch.
