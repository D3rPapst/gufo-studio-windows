# FastWan2.2-TI2V-5B (3 Schritte)

FastWan2.2-TI2V-5B-FullAttn-Diffusers (FastVideo / Hao AI Lab, Apache-2.0) ist
Wan 2.2 TI2V-5B, per DMD (Distribution Matching Distillation) auf wenige
Schritte destilliert. Nur der Transformer ist neu; Text-Encoder, Tokenizer, VAE
und `transformer/config.json` sind gleich wie bei
`Wan-AI/Wan2.2-TI2V-5B-Diffusers`. Trainiert auf 121 × 704 × 1280 (24 fps),
andere Größen gehen, die Qualität kann sinken.

KI-unterstützt erstellt (Claude Code), Stand 09.12.2026, Zweig
`feat/fastwan-dmd`, gemessen 09.12.2026 auf einem 64-GB-Strix-Halo: 1280×704, 5 s in
161 s (Rechnen 55 s, VAE 95 s) statt 777 s (Wan 2.2 5B, 20 Schritte) bzw. 1780 s (50).

## Nutzung

`gufo serve video` erkennt den Ordner (`model_index.json` mit
`_class_name` `WanDMDPipeline`) als Wan 2.2 TI2V-5B.

**Vorgabe:** Lässt die Anfrage `gufo.steps` / `gufo.guidance` offen, rechnet ein
solcher Ordner mit **3 UniPC-Schritten ohne Guidance** (statt 50 Schritte,
Guidance 5 beim normalen 5B). Im A/B-Vergleich 09.12. lief das Bild damit
ruhiger als mit dem DMD-Sampler (gleiche Zeit). Ausdrückliche Werte gelten wie
angegeben. Das Job-Objekt zeigt unter `parameters` weiter die Anfragewerte
(50); gerechnet wird mit 3.

Das DMD-Sampling (wie FastVideo) wird je Anfrage mit `gufo.dmd_timesteps`
eingeschaltet:

```json
{"model": "fastwan2.2-ti2v-5b", "prompt": "...", "size": "1280x704",
 "seconds": "5", "gufo": {"seed": 1024, "dmd_timesteps": [1000, 757, 522]}}
```

- `dmd_timesteps`: 1–8 ganze Zahlen in 1..1000, streng absteigend.
  FastVideo nutzt für dieses Modell `--dmd-denoising-steps "1000,757,522"`.
- `steps` folgt der Länge der Liste (ein anderer Wert wird abgelehnt).
- Ohne klassifikatorfreie Guidance (wie FastVideo); `guidance` > 1 zusammen
  mit `dmd_timesteps` wird abgelehnt, ein `negative_prompt` wirkt nicht.
- Erstes Bild (`input_reference` / `first_frame`) geht wie beim normalen 5B:
  das Bild ersetzt das erste Latent-Bild, dessen Token bekommen Zeitschritt 0.
  FastVideo selbst hat das Modell nur ohne Bild (Text-zu-Video, datenfrei)
  destilliert.
- Ohne `dmd_timesteps` läuft der UniPC-Weg (bei diesem Modell mit der Vorgabe oben).

## Schnell decodieren (`gufo.fast_decode`)

`"gufo": {"fast_decode": true}` decodiert mit TAEW2.2-Super (TAEHV,
github.com/madebyollin/taehv, MIT) statt mit dem Wan-2.2-VAE-Decoder. Die
Datei `taew2_2_super.safetensors` (Decoder-Tensoren aus `taew2_2_super.pth`,
F32) muss im `vae/`-Ordner des Modells liegen, sonst schlägt die Anfrage fehl.
Gilt auch für `wan2.2-ti2v-5b` und `wan2.2-fun-camera-5b`.

**Vorgabe bei FastWan:** Lässt die Anfrage `fast_decode` offen, decodiert ein
`WanDMDPipeline`-Ordner schnell, sobald die Datei im `vae/`-Ordner liegt
(ohne Datei mit dem VAE). `"fast_decode": false` erzwingt den VAE-Decoder.
Bei `wan2.2-ti2v-5b` und Fun Camera bleibt der VAE-Decoder Vorgabe.

Gemessen 10.12.2026 (64-GB-Strix-Halo, 1280×704, 5 s, 3 Schritte): **75 s statt 161 s**
gesamt, Bild 34,9 dB zum normalen Decoder (taehv-Angabe: rFVD 4,0 gegen den
Wan-2.2-VAE). gufo trifft das Python-Original auf 58 dB (bf16). Ein Vergleich
auf CPU (416×240) ergab für TAEW2.2-Super 31,9 dB zum Wan-VAE, für LightTAE
v2 (lightx2v) 29,1 dB, für TAEW2.2 27,8 dB.

## Sampling (Quelle)

Nachgebaut nach FastVideo (github.com/hao-ai-lab/FastVideo, Apache-2.0):
`fastvideo/pipelines/basic/wan/wan_dmd_pipeline.py`,
`fastvideo/pipelines/basic/wan/stages/dmd.py` (`DmdDenoisingStage`),
`fastvideo/models/utils.py` (`pred_noise_to_pred_video`),
`fastvideo/models/schedulers/scheduling_flow_match_euler_discrete.py`
(`add_noise`), `fastvideo/models/wan/definition.py`
(`DMD_TRAINING_NOISE_SHIFT = 8.0`).

Je Zeitschritt t der Liste:

1. Der Transformer bekommt t selbst (z. B. 757), ohne Guidance.
2. σ(t) kommt **nicht** aus dem UniPC-Plan des Modells (shift 5): FastVideo
   baut eine Flow-Match-Tabelle mit 1000 Einträgen und shift 8
   (u = 1000..1 / 1000, σ = 8u / (1 + 7u), Zeitschritt = σ · 1000) und nimmt
   den Eintrag, dessen Zeitschritt t am nächsten liegt. Praktisch ist σ ≈ t/1000
   (1000 → 1,0; 757 → 0,75676; 522 → 0,52174).
3. x0 = x_t − σ(t) · v (FP64, dann BF16).
4. Nicht der letzte Schritt: x = (1 − σ(t_next)) · x0 + σ(t_next) · frisches
   Rauschen (FP32, dann BF16). Letzter Schritt: x = x0.

Das frische Rauschen je Schritt kommt deterministisch aus dem Seed
(`DmdNoiseSeed(seed, schritt)`, splitmix64 + Box-Muller wie das Startrauschen);
es ist nicht dasselbe wie `torch.randn` von FastVideo, gleiche Seeds geben also
nicht dieselben Videos wie FastVideo.

Code: `src/models/wan22/scheduler.hpp` (`DmdSigma`, `DmdDenoise`, `DmdRenoise`,
`DmdNoiseSeed`), Schleife in `src/models/wan22/pipeline.cpp`, Test
`tests/models/wan22/dmd_test.cpp` (CPU).
