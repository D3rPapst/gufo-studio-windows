# inworld voice-isolator v1 (gufo-studio-windows)

[inworld voice-isolator](https://github.com/inworld-ai/voice-isolator)
keeps the voice of a recording and removes noise, music, other (quieter)
speakers and the late reverberation of the room. Laughing, breathing,
level and timing stay. Code and weights are Apache-2.0
([licenses/inworld-voice-isolator.txt](../../licenses/inworld-voice-isolator.txt)).
Gufo serves the offline checkpoint `voice-isolator-v1` (64 M parameters):
every frame sees its whole 8-second window, windows overlap by 2 seconds
with a linear crossfade, as the reference `VoiceIsolator.isolate` does.
The causal real-time checkpoint (`denoiser_realtime.safetensors`) is not
served yet and is refused at start.

What it does not do: choose a voice (of two speakers at similar level both
usually stay; a few dB quieter one is removed, so run it on one speaker's
track, not on a dialogue mix), restore bandwidth (16 kHz material stays
dull) or keep stereo (the output is mono).

## Files

```sh
hf download inworld/voice-isolator denoiser.safetensors LICENSE NOTICE \
  --local-dir D:\llm-modelle\gufo\modelle\inworld\voice-isolator
```

`denoiser.safetensors` is FP32 (256 MB); its metadata carries the
architecture (`config`), which the loader reads and checks.

## Run

```sh
gufo serve isolate --model D:\llm-modelle\gufo\modelle\inworld\voice-isolator
gufo serve isolate --model .../denoiser.safetensors --device cpu --threads 8
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--model FILE\|DIR` | required | `denoiser.safetensors`, or the directory holding it |
| `--device gpu\|cpu` | `gpu` (HIP build), else `cpu` | where the network runs |
| `--threads N` | OpenMP's (all cores) | CPU threads |
| `--max-seconds S` | 900 | longest accepted recording |
| `--served-model-name NAME` | `voice-isolator` | public model id |

Router section (an `[external/...]` worker of this build):

```ini
# Stimme freistellen: inworld voice-isolator v1 (Apache-2.0). POST /v1/audio/isolate.
[external/voice-isolator]
command = D:\llm-modelle\gufo\app\<build>\gufo.exe
args = serve isolate
model = D:\llm-modelle\gufo\modelle\inworld\voice-isolator\denoiser.safetensors
device = gpu
served-model-name = voice-isolator
max-request-bytes = 268435456
router-gpu-gb = 2
router-host-gb = 1
```

## API

`POST /v1/audio/isolate`, JSON:

```json
{"model": "voice-isolator", "audio": "data:audio/wav;base64,...",
 "response_format": "wav", "sample_format": "s16", "background": true}
```

or `multipart/form-data` with the recording in `file` and `model`,
`response_format`, `sample_format`, `background`, `async` as text fields:

```sh
curl -F model=voice-isolator -F file=@aufnahme.wav -F background=true \
  http://127.0.0.1:8081/v1/audio/isolate
```

- `audio`: WAV, FLAC, MP3 or Ogg (Vorbis / Opus) as a data URL, raw
  base64 or an https URL; any sample rate and channel count. Channels are
  averaged, the rate is converted to 48 kHz (`core::Resample`, soxr HQ
  response).
- `response_format`: `wav` (default) or `flac` (24 bit, written by gufo
  itself); `sample_format` for WAV: `s16` (default) or `f32`.
- `background`: also return `input - voice` (noise, music, room), at
  48 kHz like the voice.
- `async`: answer 202 with a job; worker routes
  `GET /v1/audio/isolate/{id}`, `/{id}/content` (the JSON below),
  `/{id}/voice`, `/{id}/background` (raw audio). Through the router use
  the synchronous call or wrap it in `POST /v1/jobs`.

Answer:

```json
{"id": "iso_1", "object": "audio.isolation", "model": "voice-isolator",
 "sample_rate": 48000, "channels": 1, "response_format": "wav",
 "voice": "data:audio/wav;base64,...", "background": "data:audio/wav;base64,...",
 "input_seconds": 11.0, "input_sample_rate": 48000, "seconds": 4.3}
```

Errors: 400 `missing_audio`, `invalid_audio` (not decodable, empty or
longer than `--max-seconds`), `unsupported_format`, `invalid_multipart`;
429 `queue_full`; 499 when the client leaves (the job stops).

## Parity and speed

The port follows `inworld/voice_isolation/model.py` (band split into 46
bands, 4 attention blocks with rotary time attention and exclusive self
attention, 3 bidirectional Mamba-1 blocks over time and bands, bounded
complex mask + residual, STFT n_fft 2048 / hop 480). The golden test
(`tests/models/voice_isolator/golden_test.cpp`, fixtures `offline_3s` and
`offline_11s` of the inworld repository, rendered by inworld's training
reference) asks for a maximum absolute error of 1e-4 (the fixtures' own
tolerance) and an SI-SDR to the reference of at least 60 dB:

| Path | offline_3s max abs / SI-SDR | offline_11s max abs / SI-SDR | 11 s clip (two 8 s windows) |
| --- | --- | --- | --- |
| CPU, AVX-512, 8 threads | 3.0e-7 / 133.3 dB | 3.6e-7 / 133.8 dB | 13.9 s |
| CPU, AVX-512, 16 threads | | | 10.7 s |
| CPU, portable kernels, 8 threads | 3.0e-7 / 133.3 dB | | (3 s clip: 8.1 s) |
| GPU, 8060S, FP32 | 2.4e-7 / 131.7 dB | 3.6e-7 / 132.3 dB | 4.2 s |

Measured on the 128 GB Strix Halo on 2026-11-29. The GPU path needs about
1.4 GB of device memory for an 8-second window besides the 256 MB of
weights and takes about 2.1 s per window (real-time factor about 0.26 on
long files); FP32 SGEMM is its limit. The CPU path holds the weights and
about 120 MB of buffers (the PyTorch reference peaks at 7 GB) and is about
four times faster than PyTorch on the same threads.

Run the golden test with the weights and the fixtures:

```sh
set GUFO_VOICE_ISOLATOR_MODEL=D:\llm-modelle\gufo\modelle\inworld\voice-isolator\denoiser.safetensors
set GUFO_VOICE_ISOLATOR_FIXTURES=<voice-isolator checkout>\tests\fixtures
voice_isolator_golden_test --device gpu --repeat 2
```

`GUFO_VOICE_ISOLATOR_KERNELS=generic` forces the portable CPU kernels,
`GUFO_VOICE_ISOLATOR_PROFILE=1` (or `2`) prints phase times.
