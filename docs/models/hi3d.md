# Hi3D v1.0 (Netz-Verfeinerer)

Hi3D v1.0 (hi3d-official/Hi3Dv1.0, früher Sparc3D) macht aus einem groben Netz und einem
Bild desselben Objekts ein feines, geschlossenes Netz (nur Form, keine Farbe). Der native
Port für `gufo serve objekt` (Modell `hi3d`) ist **in Arbeit**: CPU-FP32-Referenz aller Bausteine
(gegen die PyTorch-Probe geprüft), GPU-Pfad (HIP + rocBLAS) und Runner geschrieben und
kompiliert; seit 2.2.22 auf der GPU geprüft (H-ton 1024: 184 s, Chamfer 0,13 % der Diagonale gegen
PyTorch, 03.12.2026) und über Router und Seite /objekt/ nutzbar (siehe unten).

KI-unterstützt erstellt (Claude Code), Stand 29.11.2026, Zweig `feat/hi3d`.

## Ablauf

1. Grobes Netz an der Oberfläche in Voxel zerlegen (64³, höchstens 80 000 Voxel; sonst Gitter
   in 5-%-Schritten kleiner).
2. Bild: DINOv2-L bei 756 px (2917 Token) und CLIP-L/14 bei 224 px (gepoolter Vektor an jedes
   Token gehängt) → Bedingung [2917, 2048].
3. Flow-Transformer (`transformer_512`, ab Durchgang 2 `transformer_1024`): Heun, 25 Schritte,
   Zeitplan nach Voxelzahl („token warp“), Guidance gegen die Null-Bedingung (4 / 10·t² / aus
   unter t = 0,7).
4. PTv3-Decoder: Latent 64³ → Punkte 512³ mit Vorzeichen, SDF und Verschiebung je Ecke.
5. FlexiCubes → Dreiecke, Löcher per Ohr-Schnitt schließen.
6. Für 1024 / 1536: Netz wieder voxelisieren (128³ / 192³) und ab 3. wiederholen.
7. Kleine Teile weg, auf 1 Mio. (2 Mio. bei 1536) Flächen vereinfachen.

## Bausteine und TRELLIS.2

| Baustein | Datei | Aus TRELLIS.2 / gufo | Neu |
|---|---|---|---|
| Gewichte laden | `dit_cpu.cpp`, `decoder_cpu.cpp` | `wan22::TensorFile` (F16 → F32) | kein Umwandler nötig: offizielle safetensors direkt, spconv-Kern `[Co,3,3,3,Ci]` = `[Co, 27·Ci]` in TRELLIS.2-Tap-Reihenfolge; Matrizen beim Laden transponiert |
| Sparse-Faltung, Voxel-Hash, Nachbartabelle | `ops_cpu.cpp` | `trellis2/sparse_conv` (Hash, `[N,27]`-Tabelle) | Faltung ohne im2col (Tap für Tap, axpy) |
| Flow-Transformer | `dit.hpp`, `dit_cpu.cpp` | Aufbau von `trellis2/dit` (AdaLN geteilt + Vektor je Block, Cross-Attention, GELU-tanh-MLP), Zeit-Sinus | Breite 2112, 22 × 96, 24 Blöcke; RoPE **vor** RMS-Norm, 16 Frequenzen je Achse, Anpassung ab Koordinate 64; Cross-Attention ohne qk-Norm; IO-ResBlocks mit Down-/Upsampling und Skips (Mittelwert inkl. Null-Zeile wie `scatter_reduce`) |
| Sampler | `scheduler.hpp` | Formeln wie `trellis2/scheduler.hpp` | Heun 2. Ordnung, Token-Warp, gamma-Aufschlag, Guidance-Kurve, `torch.randn` (mt19937 + Box-Muller) für gleiche Startrauschen |
| PTv3-Decoder | `decoder.hpp`, `decoder_cpu.cpp` | Sparse-Faltung, LayerNorm | GroupNorm auf Punkten, Z-Kurve / transponierte Z-Kurve, Fenster-Attention 48 × (32 × 16) mit verschobenem letzten Fenster, cpe, Unpooling mit Kinder-Klassifikator (x = hohes Bit) |
| FlexiCubes, Löcher | `mesh_extract.cpp`, `flexicubes_tables.inc` | `trellis2::Mesh`, `mesh_stats` | FlexiCubes (NVIDIA, Apache-2.0) mit dünner Mehrdeutigkeits-Auflösung, Ohr-Schnitt wie `fill_hole.py` |
| Voxelisierung | `voxelize.cpp` | – | Dreieck-Würfel-Test wie der Triton-Kern, Reihenfolge z-major, Budget-Schleife |
| Bild-Encoder | `encoder.hpp`, `encoder_cpu.cpp`, `encoder_hip.hip` | Aufbau wie `triposg/dinov2`, PIL-LANCZOS aus `trellis2/preprocess` | eigener ViT für HF-Namen: DINOv2-L bei 756 px (Positionstabelle 37² → 54² bikubisch wie transformers 4.46), CLIP-L/14-Pooler, Bildrahmen wie `prepare_image` (PIL-Rundung), L2-Norm, [2917, 2048] |
| Ablauf, Nachbearbeitung | `pipeline.hpp`, `pipeline.cpp` | `trellis2/mesh_post` (Teile < 0,5 % weg, Vereinfachung), `read_glb` / `write_glb`, Vorschau | Leiter 64³ → 128³ → 192³, ein CPU-Zufallsgenerator über alle Durchgänge, Mitte/Radius 1 wie das Original, danach gleichmäßig in die Box des Eingabenetzes |
| GPU-Pfad | `hip_ops.hip`, `dit_hip.hip`, `decoder_hip.hip`, `encoder_hip.hip` | Muster von `trellis2/ss_dec.hip` (HIP + rocBLAS, ohne Qwen-Image-Laufzeit), Nachbartabelle von TRELLIS.2 (Host) | GEMM F16-Gewichte × F32 (DiT wie in der Datei) bzw. F32 (Decoder, Encoder); DiT-Attention (Kopf 96) als fusionierter WMMA-Kern in F16 (Online-Softmax, kein Score-Puffer, nach `wan22/attention.hip`; `HI3D_ATTN=gemm` = GEMM-Weg), sonst dichte Attention (Encoder) als rocBLAS-GEMM über die Köpfe + Zeilen-Softmax in Abfrage-Blöcken (≤ 256 MiB Scores; DiT F16 wie flash-attn, Encoder F32), Decoder-Fenster (Kopf 16) über Index-Felder im Kachel-Kern; Zwischenspeicher-Allokator statt hipMalloc/hipFree je Block; F16-GEMMs wählen je Form per einmaliger Zeitmessung zwischen rocBLAS und hipBLASLt mit F32- oder F16-Ergebnis (`HI3D_GEMM=rocblas` = alter Weg); `hi3d_gpu_test profile` zeigt die Zeit je Teil; K/V der Bildbedingung je Block gecacht; Null-Bedingung exakt als `to_out(v_bias)` |
| Worker | `runner.hpp`, `runner.cpp`, `runner_stub.cpp`, `media_serve.cpp`, `objekt_service.cpp` | `ObjektRunner`, Jobs, GLB, Druck | `--hi3d DIR`; Encoder nur fürs Kodieren geladen, transformer_512 vor _1024 freigegeben, Decoder bleibt |

## API (Entwurf)

`POST /v1/3d/generations` mit `model: "hi3d"`:

| Feld | Bedeutung |
|---|---|
| `mesh` | grobes Netz als base64-GLB oder data-URL, **oder** |
| `source_job` | Id eines fertigen Jobs desselben Workers (z. B. TRELLIS.2), dessen `model.glb` genommen wird |
| `image` | Bild desselben Objekts (PNG mit Alpha) |
| `resolution` | 512, 1024 (Standard), 1536 |
| `steps`, `seed` | 25 / 42 |
| `max_faces`, `preview`, `print_ready`… | wie bei TRELLIS.2 |

Ohne Netz oder mit beiden Feldern: 400 `missing_mesh`; unbekannter oder unfertiger Job:
400 `invalid_source_job`.

> **Anfrageform:** Die Felder stehen oben in der Anfrage, so liest sie `gufo serve objekt`.
> Die öffentliche gufo3d-Erweiterung (0.3.0, `gufo serve object-generation`) erwartet sie unter
> `gufo` (`gufo.mesh`, `gufo.resolution` ...) und kennt kein `source_job`; ein Körper für das
> eine passt nicht zum anderen. Siehe [server.md](../internal/server.md), "Two request shapes for 3D".

Im Router läuft Hi3D als eigener Worker `[external/hi3d]` (seit 2.2.22). Die Seite /objekt/ bietet
nach Hunyuan3D-2.1 die Kette „danach mit Hi3D verfeinern“ (Feinheit 1024 oder 1536) und an jeder
Ergebniskarte außer Hi3D den Knopf „Mit Hi3D verfeinern“. Weil Hunyuan3D und Hi3D verschiedene Worker
sind, schickt die Seite das Grobnetz als `mesh` (GLB als Daten-URL) und dasselbe Bild mit;
`source_job` geht nur innerhalb eines Workers.

`progress` im Job ist der Anteil am ganzen Auftrag (`progress.hpp`: geschätzte Sekunden je Stufe,
nach der Voxelzahl jedes Durchgangs nachgeführt; lange Schritte wie das Laden eines Transformers
laufen über einen Zeitgeber weiter), `phase` nur die Beschriftung (`encode`, `load 2/2`,
`denoise 2/2`, `decode 2/2`, `mesh 2/2`, `postprocess`, `export`). Bis 2.2.22 sprang der Wert bei
1024 schon nach dem ersten Durchgang (~1 min) auf 99 %.

## Prüfung

- `hi3d_cpu_test` (ohne Gewichte): GEMM, Faltung gegen dichte Referenz, Downsampling,
  Z-Kurve, Fenster-Attention, Zeitplan, `torch.randn`, RoPE, kleiner Zufalls-DiT,
  FlexiCubes + Löcher an einer Kugel, Voxelisierung.
- `hi3d_dump_test` (`HI3D_DUMP_DIR`, `HI3D_WEIGHTS_DIR`, `HI3D_IMAGE_RGBA`; Stufen `mod input block0 decoder encoder mesh`)
  vergleicht mit den Dumps der PyTorch-Probe (Testbild P1 → 1024, Seed 42). Die Probe rechnet den
  DiT in FP16, diese Referenz in FP32.

Gemessen am 29.11.2026 (CPU, 4 Threads, Durchgang 1, 3230 Voxel → 718 grobe Token):

| Stufe | Ergebnis |
|---|---|
| `mod` (Zeit-Einbettung + AdaLN, t = 1040) | rel. L2-Fehler 2,0e-4 |
| `input` (`torch.randn` Seed 42 → IO-Pfad bis vor Block 0) | gleiche 718 Koordinaten in gleicher Reihenfolge, rel. L2 8,4e-4 (7 s) |
| `block0` (ein Transformer-Block) | rel. L2 4,8e-4, Änderung durch den Block 5,3e-4 (7 s) |
| `decoder` (Latent 64³ → 512³) | 295 770 statt 295 784 Punkte, Jaccard 0,99966; Attribute rel. L2 1,8 %, Vorzeichen-Logits 2,0 %, Ecken-Vorzeichen 99,98 % gleich (Rest: Autocast-FP16 im Original); 188 s, 0,95 GB RAM |
| `encoder` (Testbild → Rahmen → DINOv2 756 + CLIP-L, 03.12.) | DINOv2-Token rel. L2 1,0e-5, CLIP-Pooler 8e-6 (95 s, 8 Threads). Vorher 3,8e-2: Positionstabelle mit `scale_factor (54 + 0,1) / 37` statt `size = 54` wie in transformers 4.46 |
| `mesh` (Decoder-Dump → FlexiCubes → Löcher → 128³) | 581 086 Flächen, 2247 Löcher geschlossen, 0 offene Kanten; Voxel für Durchgang 2 **identisch** mit der Probe (16 879, gleiche Reihenfolge), 2,5 s |

GPU-Prüfung (erzeugt mit
`dump_call0.py` den Dump des ersten DiT-Aufrufs, dann `hi3d_gpu_test` mit `encoder encoder_cpu
dit call0 decoder` und ein ganzer Lauf Testbild P1 → 1024).

Noch nicht gegen Dumps geprüft: alle 24 Blöcke und der Ausgangspfad (`out_blocks`), ein
ganzer Sampler-Lauf (auf der CPU zu langsam: rund 65 Transformer-Aufrufe je Durchgang).

## Lizenz

Hi3D Open License 1.0 (`licenses/hi3d.txt`): privat und kommerziell erlaubt. Bei Weitergabe
von Code oder Gewichten Lizenz und NOTICE beilegen, in einem Produkt „Powered by Hi3D 1.0“
nennen. FlexiCubes: Apache-2.0 (`licenses/flexicubes.txt`). Die Gewichte werden nicht
gespiegelt.
