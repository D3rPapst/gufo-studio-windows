# ACE Music V1 Flash

Songs with vocals from a description and lyrics, natively on HIP (no Python at run time).
Written with AI assistance (Claude Code), December 2026. gufo-studio-windows only.

Made with **[ACE Music](https://acemusic.ai)** (https://acemusic.ai).

| Item | Value |
| --- | --- |
| Weights | [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash), release folder as published: `config.json`, `lm/` (BF16), `dit/`, `decoder/` (about 10 GB; the other LM precisions and `drafter/` are not used) |
| License | weights: ACE Music v1 Flash Community License Agreement (TimeDomain, Inc.; `LICENSE` in the release); the LM derives from Qwen3.5-2B-Base (Apache-2.0). Reference code: Apache-2.0 |
| Command | `gufo serve music --model <ACE-Music-V1-Flash folder> --port 8098` (the folder is recognised by `config.json` `"model": "ace-music-v1-flash"`) |
| Model id | `ace-music-v1-flash` |
| Route | `POST /v1/audio/music` (sync, or `"async": true` + `GET /v1/audio/music/{id}`, `/content`, `DELETE`) |

## Request

```json
{"prompt": "melancholic piano ballad, male vocal", "lyrics": "[Verse]\n...", "language": "en",
 "duration": 45, "seed": 42, "steps": 16, "response_format": "wav"}
```

`duration` 0 lets the plan choose the length (30-600 s): the plan's length conditions the DiT, and the
music tokens run until the model's end token, at most 600 s (as `contract.code_generation_budget`;
up to 2.2.31 they were cut at the planned length, mid-bar). `language` is used for the DiT's language line
only when the plan names none. The job JSON returns the model's `plan` (tempo, key, metre, caption).

## Pipeline

1. Looped language model (Qwen3.5 2B, layers 8-15 visited twice, orthogonal loop injection; depth via
   `GUFO_ACE_MUSIC_LOOP_DEPTH`=1..3): plan in `<think>` (text tokens only), then 25 music tokens per second
   (only the 32768 music ids and the end tokens). Sampling as the official defaults.
   The initial loop state (not released) is MLX-style Threefry normal noise for key 42 / sqrt(2048).
2. DiT (prompt and lyric encoders, 24 + 24 Qwen3.5 layers; bidirectional 24-layer backbone with the
   refiner in layers 18-23), whole song in one pass, midpoint solver, 16 intervals = 32 evaluations,
   Threefry noise from the seed (as the official backends).
3. Spectral audio decoder (FP16 GEMMs, FP32 activations), chunks of 128 frames with 32 overlap, inverse STFT.

## Repeat guard

As `stages.py` `RepeatGuard`: 16 equal music tokens in a row (with the repetition penalty) stop the music
stage; it goes on from before that run with seed + 1 + recoveries, at most three times, then the song
fails with a message. Up to 2.2.31 such runs went into the song.

## Output

As the official `acemusic/audio_output.py` (`write_wav`): one track gain to -16 LUFS (BS.1770
K-weighting, 400 ms blocks with 75 % overlap, gates -70 LUFS and -10 LU), then a soft clip on
4x oversampled audio (Hann-windowed sinc, width 32, rolloff 0.95; exponential knee from -2 dBFS
towards -0.01 dBFS), in 4 s blocks with 70 samples of context. Up to 2.2.31 the raw decoder output
was hard-clipped at +-1. Differences: the WAV stays 16-bit (official: 24-bit); corrupt decoder
samples (beyond +-32 or not finite) are always bridged linearly, the original fails on runs over
0.1 s. The applied gain is logged per job.

Not offered: the ABC score stage, covers, streaming windows, the DSpark drafter, LoRA.

## Checks

`gufo-ace-music` (built with `--target gufo-ace-music`) runs each stage on saved inputs (`tokens`, `lm`,
`text`, `velocity`, `dit`, `decode`) and whole songs (`song`). Parity against the official PyTorch code
on gfx1151 is recorded in the porting notes (D:\claude\gufo-arbeit\ace-music-flash\PLAN.md).

## Attribution

ACE Music V1 Flash is licensed under the ACE Music v1 Flash Community License Agreement,
Copyright © 2026 TimeDomain, Inc. All Rights Reserved. The agreement (section 3, "Attribution
link") asks every product or service that uses the model and is offered to others to show the
text **"ACE Music" linked to https://acemusic.ai**:

- Pages: on the screen where music is made or played, legible and not only on hover. The fork's
  `/musik/` page shows "Mit ACE Music" / "Made with ACE Music" under its title, linked to
  https://acemusic.ai.
- Without a graphical interface (command line, API): in the help or version output and in the
  documentation. `gufo --help` and `gufo serve --help` (`music` line, `serve music` description)
  name ACE Music and https://acemusic.ai; this page does the same.
- The project page (README) names ACE Music with the link.
- When the weights themselves are passed on: a copy of the agreement and a NOTICE file with the
  sentence above (the fork's `NOTICE` carries it). The weights are not part of gufo; operators
  download them under the publisher's terms.

The link is not needed on individual outputs such as audio files.
