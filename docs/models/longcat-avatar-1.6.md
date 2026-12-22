# LongCat-Video-Avatar 1.6

`gufo serve video` runs LongCat-Video-Avatar 1.6 (Meituan, MIT) natively on HIP: a
talking video from a start image, speech and a prompt, 25 fps. It is part of the Wan video
extension (`src/models/wan22`) and takes the same request as `wan2.1-infinitetalk-14b`, with
one speaker.

Model id `longcat-avatar-1.6`, preset name `longcat-avatar`, capability `video_generation`.

## Request

`POST /v1/videos` (JSON or multipart), answered with a job like every video model:

```json
{"model": "longcat-avatar-1.6", "prompt": "A man talks calmly to the camera",
 "size": "832x480", "first_frame": "data:image/png;base64,...",
 "gufo": {"seed": 42, "steps": 8, "talk": {"audio": ["data:audio/wav;base64,..."]}}}
```

- `first_frame` (or `input_reference`) is required; it is fitted to `size` (cover, centre crop).
- `gufo.talk.audio`: exactly one speech file (WAV, FLAC, Ogg, MP3), or an `audio_1` upload.
  Other `gufo.talk` options (`audio_scale`, `audio_mode`, `speaker_masks`, `video`,
  `denoise`) are InfiniteTalk only and are rejected.
- `seconds`: optional, 0.04..60; default the length of the speech.
- `size`: multiples of 16, 128..1024 per side, at most 896x512 pixels (480x832 / 832x480 is
  the model's training size).
- `gufo.steps`: 1..8, default 4 since 2.2.31 (the distilled schedule; the first half of the steps
  uses the DMD LoRA, the rest the OPSD LoRA; 8 = the reference's `mix_steps 4`). A blind comparison
  at 832x480 (21.12.2026) showed no visible difference between 4 and 8 steps; 4 steps take
  15.2 min instead of 27.5 min on one 64 GB machine.
- `gufo.seed`, `gufo.interpolate` (RIFE), `gufo.upscale` as for the other video models.

The MP4 carries the speech as its audio track.

## How it runs

As the reference `run_demo_avatar_single_audio_to_video.py` with the LoRA mix:

1. Whisper-large-v3 encoder features (layer-group means, 50 Hz -> 25 fps), FP32.
2. umT5-XXL prompt (real tokens, zero-padded after the embedding).
3. Wan 2.1 VAE encoding of the start image.
4. DiT (48 blocks, width 4096, weight-only INT8, both LoRAs resident) in segments of 93
   frames; each next segment continues from the last 13 decoded frames with the start image
   as reference latent (RoPE index 10). 8 Euler steps per segment, no CFG. Sigmas as the
   reference `get_timesteps_sigmas` (model_type `avatar-v1.5`): sigma_i = 1 - 125 i / 999, shift 7
   (before 2.2.32: (1000 - 125 i) / 1000, up to 0.002 off after the shift; `wan22_longcat_sigmas_test`).
5. Wan 2.1 VAE decoding per segment.

The clean (condition) tokens of a segment never see the noise tokens, the text or the audio
and always run at timestep 0, so their keys and values per block are computed once per LoRA
(twice per segment) and reused (`clean_cache`, exact). The DiT's activations are freed before
every VAE stage; the weights stay for the job and are released at its end.

Not included: the reference's vocal separator (Kim_Vocal_2); the input should be clean
speech.

## Files

From `meituan-longcat/LongCat-Video-Avatar-1.6` (MIT): `base_model_int8/` (15.9 GB),
`loraA/lora.safetensors` (DMD) and `loraB/lora.safetensors` (OPSD, 2.52 GB each); the
Whisper-large-v3 encoder as `Comfy-Org/LongCat-Video-Avatar`
`audio_encoders/whisper_large_v3_encoder_fp16.safetensors` (1.27 GB). umT5-XXL and the VAE
are the Wan files gufo already uses (`Wan-AI/Wan2.2-TI2V-5B-Diffusers` for `tokenizer/` and
`text_encoder/`, a Wan 2.1 Diffusers `vae/`).

`gufo-longcat.json` in the model folder names the parts (relative to the folder or
absolute):

```json
{"_class_name": "GufoLongCatAvatar",
 "int8": "base_model_int8",
 "lora_dmd": "loraA/lora.safetensors",
 "lora_opsd": "loraB/lora.safetensors",
 "whisper": "whisper-comfy/audio_encoders/whisper_large_v3_encoder_fp16.safetensors",
 "t5": "../../Wan-AI/Wan2.2-TI2V-5B-Diffusers",
 "vae": "../../wan21-camera/Wan2.1-I2V-14B-480P-Diffusers/vae",
 "segment_frames": 93, "cond_frames": 13, "clean_cache": true}
```

## Router section

```ini
[external/longcat-avatar-1.6]
command = {app}\gufo.exe
args = serve video
model = {modelle}\meituan-longcat\LongCat-Video-Avatar-1.6
root = {daten}\video-jobs-longcat
rife-model = {modelle}\rife\weights\rife49.safetensors
ttl = 86400
max-request-bytes = 67108864
```

## Speed and memory

Strix Halo (gfx1151), 832x480, 7.1 s speech (3 segments x 8 steps):

| Build | DiT step | Total | GPU peak |
|---|---:|---:|---:|
| e03b74cf9 (first port), 20.12.2026 | 67.7 s | 30.1 min | 37.0 GB |

Measured per section (one step, segment 1, 37440 tokens): self-attention 30.4 s, linear
layers 28.4 s, head split / norms / RoPE 7.0 s (before the per-row kernel), the rest about
5 s. Self-attention and the linear layers run at about 34 TFLOPS.

## Checks

Against the PyTorch reference modules (same inputs): Whisper features rel. L2 1.4e-5; DiT
2 blocks rel. L2 2.5e-3 (output); 48 blocks 1e-1 (BF16 chain, correlation 0.995).
`longcat_probe` (`-DGUFO_LONGCAT_PROBE=ON`) runs the stage checks and whole videos without a
server.
