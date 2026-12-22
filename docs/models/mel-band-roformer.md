# Mel-Band RoFormer stem separation (gufo-studio-windows)

`gufo serve separate` splits a song into its **sung vocals** and the
**instrumental** (mix - vocals), for example to run word timestamps and
lip-sync on a clean vocal track of a generated song. The network is the
Mel-Band RoFormer (Wang et al., 2023: band-split RoFormer with overlapping
mel-scale bands) as implemented by
[lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) (MIT),
ported to C++ (CPU, OpenMP) and HIP (GPU, rocBLAS). The served checkpoint is
the vocals model of
[KimberleyJSN/melbandroformer](https://huggingface.co/KimberleyJSN/melbandroformer)
(model card: MIT; 228 M parameters, FP32): 10.98 dB vocals SDR on the
Multisong set in the
[ZFTurbo model list](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/docs/pretrained_models.md).
Licence notes: [licenses/mel-band-roformer.txt](../../licenses/mel-band-roformer.txt).

Unlike the [voice isolator](voice-isolator.md), which is trained on speech
and drops singing, this model is trained on music: singing, backing vocals
and effects on the voice stay in the vocals stem.

What it does not do: tell lead and backing vocals apart, split drums / bass
/ other, or work at its best on speech recordings (use the voice isolator).

## Why this checkpoint

| Candidate | Vocals SDR | Licence of the weights | Notes |
| --- | --- | --- | --- |
| **Mel-Band RoFormer, KimberleyJSN** | 10.98 (Multisong) | MIT (model card) | chosen |
| BS-RoFormer viperx ep317 | 10.87 (Multisong) | none stated (UVR model repo) | not usable without a licence |
| Mel-Band RoFormer viperx ep3005 | 9.67 (Multisong) | none stated | |
| BS PolarFormer (ZFTurbo) | 11.00 (Multisong) | release of an MIT repository | new, little tested |
| MDX23C (ZFTurbo) | 10.17 (Multisong) | release of an MIT repository | |
| HTDemucs v4 / ft (Meta) | 9.0 avg MUSDB18-HQ; 8.78 vocals finetune (Multisong) | contested: code MIT, weights trained on research-only MUSDB, no explicit grant | |
| ACE-Step 1.5 `extract` | – | – | base / xl-base DiT only (not the served turbo); regenerates the stem through the VAE instead of separating it, so timing and voice are not the original take |

## Files

```sh
hf download KimberleyJSN/melbandroformer MelBandRoformer.ckpt --local-dir models\melband-roformer
python -I tools/separate/melband_ckpt_to_safetensors.py ^
  models\melband-roformer\MelBandRoformer.ckpt ^
  models\melband-roformer\melband-roformer-vocals.safetensors
```

The converter needs only the Python standard library: it reads the pickle
with a restricted unpickler (state dict globals only, nothing from the file
runs) and streams the tensors into FP32 safetensors (913 MB). It reads the
architecture from the tensor shapes and writes it with the STFT and chunk
settings of the reference inference (44.1 kHz stereo, n_fft 2048, hop 441,
chunks of 352 800 samples = 8 s, 2 overlaps) into the metadata (`config`);
`--chunk-size`, `--num-overlap`, `--sample-rate`, `--n-fft`, `--hop`,
`--channels`, `--target` override them for other Mel-Band RoFormer
checkpoints with the same layout. The loader checks every band width against
the mel bands it computes (librosa Slaney filters, as the reference
binarises them), so a wrong sample rate or band count fails at start.

## Run

```sh
gufo serve separate --model models\melband-roformer
gufo serve separate --model .../melband-roformer-vocals.safetensors --device cpu --threads 16
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--model FILE\|DIR` | required | converted safetensors, or the directory holding `melband-roformer-vocals.safetensors` |
| `--device gpu\|cpu` | `gpu` (HIP build), else `cpu` | where the network runs |
| `--threads N` | OpenMP's (all cores) | CPU threads |
| `--max-seconds S` | 900 | longest accepted recording |
| `--served-model-name NAME` | `melband-roformer-vocals` | public model id |

Router section (an `[external/...]` worker of this build):

```ini
# Gesang vom Playback trennen: Mel-Band RoFormer (Gewichte MIT). POST /v1/audio/separate.
[external/melband-roformer-vocals]
command = gufo.exe
args = serve separate
model = models\melband-roformer\melband-roformer-vocals.safetensors
device = gpu
served-model-name = melband-roformer-vocals
max-request-bytes = 268435456
router-gpu-gb = 3
router-host-gb = 2
```

The router already relays `POST /v1/audio/separate` by `model` (JSON or
form field) and `GET /v1/audio/separate/{id}[/...]` (with `?model=`, or
without it to the one `serve separate` section).

## API

`POST /v1/audio/separate`, JSON:

```json
{"model": "melband-roformer-vocals", "audio": "data:audio/wav;base64,...",
 "stems": ["vocals", "instrumental"], "sample_format": "s16", "async": false}
```

or `multipart/form-data` with the recording in `file` and `model`, `stems`
(comma-separated), `sample_format`, `async` as text fields:

```sh
curl -F model=melband-roformer-vocals -F file=@lied.wav -F stems=vocals \
  http://127.0.0.1:8081/v1/audio/separate
```

- `audio`: WAV, FLAC, MP3 or Ogg as a data URL, raw base64 or an https URL;
  any sample rate (converted to 44.1 kHz with `core::Resample`). Mono input
  runs as two equal channels and is answered in mono; more than two
  channels use the first two.
- `stems`: any of `vocals` and `instrumental` (also `accompaniment`,
  `no_vocals`, `other`; the answer uses the name as given). Default both.
- `response_format`: `wav` only; `sample_format`: `s16` (16-bit PCM, the
  default, as for `/v1/audio/isolate`) or `f32` (32-bit float).
- `async`: answer 202 with a job; worker routes `GET /v1/audio/separate/{id}`,
  `/{id}/content` (the JSON below), `/{id}/<stem>` (raw `audio/wav`). Through
  the router use the synchronous call or wrap it in `POST /v1/jobs`.

The answer is one JSON document with one base64 WAV per stem (decision:
JSON keeps the router relay, `/v1/jobs` and the existing isolate clients
unchanged; with `async` each stem is also a plain WAV download, so no zip or
multipart answer is needed):

```json
{"id": "sep_1", "object": "audio.separation", "model": "melband-roformer-vocals",
 "sample_rate": 44100, "channels": 2, "response_format": "wav",
 "stems": ["vocals", "instrumental"],
 "vocals": "data:audio/wav;base64,...", "instrumental": "data:audio/wav;base64,...",
 "input_seconds": 95.0, "input_sample_rate": 48000, "input_channels": 2, "seconds": 12.3}
```

`seconds` is the worker's wall time for the job (decode, resampling,
network, WAV encoding), not an audio length. Errors: 400 `missing_audio`,
`invalid_audio` (not decodable, empty or longer than `--max-seconds`),
`unsupported_format`, `unsupported_stem`, `invalid_stems`,
`invalid_multipart`; 404 `not_requested` for a stem the job did not ask
for; 429 `queue_full`; 499 when the client leaves (the job stops).

## Chunking

As `demix_track` of the reference inference: the track is reflect-padded by
`chunk - chunk / overlaps` on both sides when it is longer than two of those,
cut into 8-second chunks every 4 seconds, the last chunk reflect-padded (or
zero-padded when it is shorter than half a chunk), each chunk weighted with
linear fades of `chunk / 10` (none at the start of the first and the end of
the last), summed and divided by the summed weights.

## Parity and speed

`tests/models/music_separator/make_fixtures.py` renders a tiny random model
(8 bands, dim 32, depth 2; plain-PyTorch transcription of
`MelBandRoformer.forward` and `demix_track`, or the original classes with
`--roformer-src`) on the CPU; `music_separator_golden_test` compares the mel
bands, STFT / iSTFT, one chunk and two chunked tracks (one reflect-padded,
one with a zero-padded last chunk):

```sh
set GUFO_MUSIC_SEPARATOR_FIXTURES=<fixtures>
set GUFO_MUSIC_SEPARATOR_MODEL=models\melband-roformer\melband-roformer-vocals.safetensors
music_separator_golden_test --device gpu
```

With the real model it also separates an 8-second synthetic chunk and, with
`--device gpu`, compares the GPU network against the CPU one.
`music_separator_run --model F --input song.wav --out DIR --device gpu
[--sample-format s16|f32]` separates one file without the server (16-bit WAVs
by default, like the server) and prints timings and levels.
`GUFO_MUSIC_SEPARATOR_PROFILE=1` prints the GPU phase times.

| Check (2026-12-22, Strix Halo 64 GB) | Result |
| --- | --- |
| tiny model, mel bands | identical |
| tiny model, STFT / iSTFT | max abs 3.1e-5 / 1.8e-7 |
| tiny model, one chunk (CPU, AVX-512) | max abs 9.4e-8, SNR 121 dB |
| tiny model, chunked tracks (reflect / zero padded) | max abs 8.6e-8 / 1.1e-7, SNR 122 / 120 dB |
| vocals model, load + 8 s chunk, CPU 8 threads | 7.6 s load (cold), 6.4 s per chunk |
| 95 s ACE Music V1 Flash song, CPU 8 threads | 169 s (real-time factor 1.78), peak 1.4 GB RAM; mix -15.6 dB, vocals -21.9 dB, instrumental -16.8 dB |
| the instrumental separated again | vocals -84.8 dB (63 dB below the vocals of the mix) |
| vocals model, 8 s chunk, GPU against CPU (`music_separator_golden_test --device gpu`) | max abs 1.8e-7, SNR 99.7 dB; 1.62 s per chunk |
| the same 95 s song, GPU (gfx1151, FP32, `music_separator_run`) | 44.2 s (real-time factor 0.465), 1.1 s load, peak 2.8 GB GPU memory; vocals -21.9 dB, instrumental -16.8 dB |
| the GPU instrumental separated again | vocals -85.1 dB (63 dB below the vocals of the mix) |

The 8-second chunk costs about 2.6 TFLOP (FP32); 95 s of music are 25
chunks.
