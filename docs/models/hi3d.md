# Hi3D v1.0 (Netz-Verfeinerer)

Hi3D v1.0 (hi3d-official/Hi3Dv1.0, früher Sparc3D) macht aus einem groben Netz und einem
Bild desselben Objekts ein feines, geschlossenes Netz (nur Form, keine Farbe). Der native
Port für `gufo serve objekt` (Modell `hi3d`) ist **in Arbeit**: es gibt eine CPU-FP32-Referenz
aller Bausteine, noch keinen GPU-Pfad, keine API und keine Seite.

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
| Bild-Encoder | – (offen) | `triposg/dinov2` (gleiches DINOv2-L, dort 224 px), CLIP aus `wan22`/`mmaudio` | 756 px (Positionstabelle 54 × 54 bikubisch), CLIP-L-Maße, L2-Norm, Aneinanderhängen |
| Nachbearbeitung, GLB, Druck | – (offen) | `trellis2/mesh_post` (Teile weg, Vereinfachung), `glb_writer`, `gufo-mesh-print` | Rückskalieren in die Box des Eingabenetzes |
| Worker | `runner.hpp`, `runner_stub.cpp`, `media_serve.cpp` | `ObjektRunner` | `--hi3d DIR`; meldet vorerst „GPU-Pfad noch nicht gebaut“ |

## Prüfung

- `hi3d_cpu_test` (ohne Gewichte): GEMM, Faltung gegen dichte Referenz, Downsampling,
  Z-Kurve, Fenster-Attention, Zeitplan, `torch.randn`, RoPE, kleiner Zufalls-DiT,
  FlexiCubes + Löcher an einer Kugel, Voxelisierung.
- `hi3d_dump_test` (`HI3D_DUMP_DIR`, `HI3D_WEIGHTS_DIR`; Stufen `mod input block0 decoder mesh`)
  vergleicht mit den Dumps der PyTorch-Probe (Lars P1 → 1024, Seed 42). Die Probe rechnet den
  DiT in FP16, diese Referenz in FP32.

Gemessen am 29.11.2026 (CPU, 4 Threads, Durchgang 1, 3230 Voxel → 718 grobe Token):

| Stufe | Ergebnis |
|---|---|
| `mod` (Zeit-Einbettung + AdaLN, t = 1040) | rel. L2-Fehler 2,0e-4 |
| `input` (`torch.randn` Seed 42 → IO-Pfad bis vor Block 0) | gleiche 718 Koordinaten in gleicher Reihenfolge, rel. L2 8,4e-4 (7 s) |
| `block0` (ein Transformer-Block) | rel. L2 4,8e-4, Änderung durch den Block 5,3e-4 (7 s) |
| `decoder` (Latent 64³ → 512³) | 295 770 statt 295 784 Punkte, Jaccard 0,99966; Attribute rel. L2 1,8 %, Vorzeichen-Logits 2,0 %, Ecken-Vorzeichen 99,98 % gleich (Rest: Autocast-FP16 im Original); 188 s, 0,95 GB RAM |
| `mesh` (Decoder-Dump → FlexiCubes → Löcher → 128³) | 581 086 Flächen, 2247 Löcher geschlossen, 0 offene Kanten; Voxel für Durchgang 2 **identisch** mit der Probe (16 879, gleiche Reihenfolge), 2,5 s |

Noch nicht gegen Dumps geprüft: alle 24 Blöcke und der Ausgangspfad (`out_blocks`), ein
ganzer Sampler-Lauf (auf der CPU zu langsam: rund 65 Transformer-Aufrufe je Durchgang).

## Lizenz

Hi3D Open License 1.0 (`licenses/hi3d.txt`): privat und kommerziell erlaubt. Bei Weitergabe
von Code oder Gewichten Lizenz und NOTICE beilegen, in einem Produkt „Powered by Hi3D 1.0“
nennen. FlexiCubes: Apache-2.0 (`licenses/flexicubes.txt`). Die Gewichte werden nicht
gespiegelt.
