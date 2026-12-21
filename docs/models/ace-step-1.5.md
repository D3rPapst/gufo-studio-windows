# ACE-Step 1.5 music

`gufo serve music` runs ACE-Step 1.5 XL (ACE Studio and StepFun, MIT) natively on HIP:
text and lyrics to 48 kHz stereo music, with the 5 Hz language-model planner and the
official task types (`text2music`, `repaint`, `cover`, `cover-nofsq`; `extract`, `lego`
and `complete` on the base variant). The request fields are listed in
[docs/internal/server.md](../internal/server.md) under `POST /v1/audio/music`.

One worker serves one DiT variant: turbo (8 steps, no guidance), sft (50 steps, APG
guidance 7) or base (32 steps, APG 7). Expose the three as three router sections.

## Files

`--model DIR` reads `dit.safetensors` (turbo), `text_encoder.safetensors`,
`vae.safetensors`, `tokenizer.json`, `silence_latent.safetensors` and, when present,
`lm.safetensors`; `--dit sft|base` picks `dit-sft.safetensors` / `dit-base.safetensors`,
`--lm none|0.6b|1.7b|4b` picks `lm-<size>.safetensors` (`lm.safetensors` is the 4B one).
The sampler variant comes from the DiT file's `gufo.variant` / `model_version` metadata.

`tools/ace_step/convert_hf_to_gufo.py dit HF_DIR DIR/dit-sft.safetensors` merges the
Hugging Face shards into one BF16 file with that metadata; `... lm HF_LM_DIR DIR/lm-1.7b.safetensors`
does the same for the planners (numpy only, no checkpoint code runs).

### Converted weights

The complete folder is published as
[D3rPapst/ace-step-1.5-gufo](https://huggingface.co/D3rPapst/ace-step-1.5-gufo) (44.9 GB;
MIT for the ACE-Step weights, Apache-2.0 for the Qwen3-Embedding-0.6B text encoder and
tokenizer; licence text included). Sources, converter commits and the three files taken
unchanged from the Comfy-Org repackaging are listed on the card.

```powershell
hf download D3rPapst/ace-step-1.5-gufo --local-dir D:\llm-modelle\gufo\modelle\ACE-Step\gufo
```

| File | Size | Content |
|---|---:|---|
| `dit.safetensors` | 9.97 GB | XL turbo DiT, BF16 |
| `dit-sft.safetensors` | 9.97 GB | XL sft DiT, BF16 |
| `dit-base.safetensors` | 9.97 GB | XL base DiT, BF16 |
| `lm.safetensors` | 8.38 GB | 5 Hz planner 4B, BF16 |
| `lm-1.7b.safetensors` | 3.71 GB | 5 Hz planner 1.7B, BF16 |
| `lm-0.6b.safetensors` | 1.33 GB | 5 Hz planner 0.6B, BF16 |
| `text_encoder.safetensors` | 1.19 GB | Qwen3-Embedding-0.6B text encoder, BF16 |
| `vae.safetensors` | 337 MB | Oobleck VAE (encoder + decoder), BF16 |
| `tokenizer.json` | 11.4 MB | Qwen3 tokenizer |
| `silence_latent.safetensors` | 3.8 MB | silence latent, F32 |

Only turbo is needed for text-to-music: `dit.safetensors`, `text_encoder.safetensors`,
`vae.safetensors`, `tokenizer.json`, `silence_latent.safetensors` and one planner
(`hf download ... --include "dit.safetensors" "text_encoder.safetensors" "vae.safetensors" "tokenizer.json" "silence_latent.safetensors" "lm-0.6b.safetensors"`).

## Sampler and output

Compared with ace-step/ACE-Step-1.5 main (`2e59c9d0`, 14 Dec 2026):

- **DCW.** The differential correction in the wavelet domain (arXiv:2604.16044,
  `acestep/models/common/dcw_correction.py`) runs after every Euler step: mode
  `double`, low band `0.05 * t`, high band `0.02 * (1 - t)`, single-level Haar
  along time. As in the original (`_resolve_dcw_enabled`, since `b751bd2f`,
  16 Aug 2026) it is on for turbo and off for sft / base. Request fields: `dcw`
  (`true`, `false` or `"auto"`), `dcw_mode` (`low`, `high`, `double`, `pix`),
  `dcw_scaler`, `dcw_high_scaler` (0..1). The status JSON reports `dcw`.
  Up to 2.2.31 the port had no DCW.
- **Chunk mask.** The port feeds 1.0 (0/1 inside / outside a repaint range).
  The original's default `chunk_mask_mode = "auto"` is documented as "all 2.0",
  but `conditioning_masks.py` writes the 2.0 into a `torch.bool` tensor, which
  stores `True`; `prepare_condition` casts it to 1.0. So 1.0 is what the
  original model gets (checked 22 Dec 2026, torch 2.9: `m[i] = 2.0` on a bool
  tensor gives `True`). Not changed.
- **Loudness.** The finished audio is peak-normalised to -1 dBFS like
  `inference.py` (`enable_normalization = True`, `normalization_db = -1`,
  `audio_utils.normalize_audio`). Request fields `normalize` (default `true`)
  and `normalization_db` (-30..0). Up to 2.2.31 the port only scaled down
  peaks above full scale, so its output was often quieter.
- **Lyrics language.** Without `language` (or with `"auto"`) the DiT lyric prompt
  gets a language guessed from the lyrics (`DetectLyricsLanguage`: script for
  ko / ja / zh / ru / uk / el / ar / he / hi / th, function words for de / en /
  es / fr / it / pt / nl), `unknown` for instrumentals or unclear text. The
  original lets the 5 Hz LM detect the language in its chain-of-thought and
  passes `unknown` without one; the port's LM has no CoT phase. Up to 2.2.31 a
  missing language was always `en`, so German lyrics were conditioned as English.

## Router sections

From the production preset of the 64 GB machine (release 2.1.0):

```ini
[external/ace-step-1.5-xl-turbo]
command = D:\llm-modelle\gufo\app\gufo-2.1.0-2026-11-14\gufo.exe
args = serve music
model = D:\llm-modelle\gufo\modelle\ACE-Step\gufo
served-model-name = ace-step-1.5-xl-turbo

[external/ace-step-1.5-xl-sft]
command = D:\llm-modelle\gufo\app\gufo-2.1.0-2026-11-14\gufo.exe
args = serve music --dit sft --lm 1.7b
model = D:\llm-modelle\gufo\modelle\ACE-Step\gufo
served-model-name = ace-step-1.5-xl-sft
max-request-bytes = 67108864
router-gpu-gb = 15
router-host-gb = 1.5

[external/ace-step-1.5-xl-base]
command = D:\llm-modelle\gufo\app\gufo-2.1.0-2026-11-14\gufo.exe
args = serve music --dit base --lm 1.7b
model = D:\llm-modelle\gufo\modelle\ACE-Step\gufo
served-model-name = ace-step-1.5-xl-base
max-request-bytes = 67108864
router-gpu-gb = 15
router-host-gb = 1.5
```

## Measured

Strix Halo, 64 GB: turbo, 30 s of music, about 22 s with the 5 Hz planner (about 2 s
without); GPU 10.7 GB idle, about 15 GB peak; host RAM under 1 GB. sft and base run two
DiT passes per step (APG), so about twice the turbo time per step.
