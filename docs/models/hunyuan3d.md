# Hunyuan3D-2.1 shape (image to 3D)

`gufo serve objekt --hunyuan3d FILE` turns one image into an untextured GLB mesh with the
shape model of Tencent Hunyuan3D-2.1 (`hunyuan3d-dit-v2-1`): DINOv2-L at 518 px, a 3.3 B
flow-matching DiT (21 blocks, mixture of experts in the last 6) and the shape-VAE decoder,
natively on HIP. It reuses the TripoSG classes (same layout) with the Hunyuan3D shapes;
texturing (hy3dpaint) is not part of it.

Part of gufo-studio-windows since 2.2.22 (router model `hunyuan3d-2.1`, page /objekt/); GPU checked (see Measured).

`POST /v1/3d/generations {model: "hunyuan3d-2.1", image, steps (50), guidance (5.0), seed,
resolution 256|384|512 (512), max_faces, preview, print_ready ...}` - same job API as
[TripoSG](triposg.md). The image needs an alpha channel (cut-out); it is recentred with a
15 % margin like the reference `ImageProcessorV2`. A seed gives the same start noise as the
reference pipeline (`torch.randn` on a CPU generator).

> **Request shape:** these fields are top-level, as `gufo serve objekt` (the production
> worker) reads them. The public gufo3d extension (0.3.0, `gufo serve object-generation`)
> takes `resolution`, `max_faces` and the print fields under `gufo` (`gufo.resolution` ...);
> a body for one does not work on the other. See [server.md](../internal/server.md),
> "Two request shapes for 3D".

## Licence

Tencent Hunyuan 3D 2.1 Community License. **Its territory excludes the European Union, the
United Kingdom and South Korea**; check that before use. The converted file is a derivative
of the weights and is not published. The worker's own `/v1/models` (`gufo serve objekt`) shows the
notice text the licence asks for (`attribution`); the router's `/v1/models` (8081) lists models from
the preset and does **not** pass `attribution` on (the same holds for TRELLIS.2 and Hi3D), so a page
that needs the text has to show it itself.

## Files

`tools/hunyuan3d/convert_to_gufo.py` (numpy; torch only for the `.ckpt` source) converts
`hunyuan3d-dit-v2-1/model.fp16.ckpt` (or its safetensors parts) into one file with the
prefixes `dino.*`, `dit.*`, `vae.*` in the TripoSG naming: 1393 tensors, 3.57 B parameters,
6.66 GiB (matrices BF16).

```powershell
python -I tools\hunyuan3d\convert_to_gufo.py D:\models\tencent\Hunyuan3D-2.1\hunyuan3d-dit-v2-1\model.fp16.ckpt `
  D:\models\tencent\Hunyuan3D-2.1\gufo\hunyuan3d-2.1-shape.safetensors
```

## Differences to the reference

- Volume: hierarchical grid instead of the dense 513^3 grid: 128^3 dense, then at 256 and at
  512 only the band (unsaturated values or a sign change, dilated by one coarse voxel), like the
  reference `HierarchicalVolumeDecoding`; `config.hpp grid_levels` (384: 192 -> 384, 256:
  128 -> 256). Until 2.2.22 the coarse grid was 256^3 dense: 19.7 M decoder points and 104.8 s
  of 240 s at 512 (GPU 03.12.2026), 16.8 M of them in the dense level. The coarse spacing
  (0.016) stays below the ~0.02 depth of the decoder's unsaturated shell, so the final grid is
  the same (`sdf_grid_test`: identical signs and values on a saturated field at half scale;
  GPU: see Measured). The reference also scales vertices by res/(res+1), gufo
  does not.
- Mesh clean-up: floater removal (pieces < 0.5 % of the largest), then quadric decimation
  to `max_faces` (the reference uses pymeshlab).
- Precision: BF16 weights and activations; the MoE gates are nearly uniform, so a few
  token routes differ from the float16 reference.

## Measured

CPU reference against PyTorch FP32 dumps (3 Dec 2026): preprocessing bit-exact; DINOv2 rel
L2 0.004; DiT block outputs <= 0.005 before the MoE blocks, 0.04 after them (PyTorch with
BF16-rounded weights: 0.02-0.03), velocity 0.026; VAE logits rel 0.0002.

GPU (03.12.2026, 512, 50 steps, still the dense-256 grid): encode 0.7 s, denoise 130 s, decode
104.8 s, mesh 4.8 s; closed mesh, bbox and Chamfer within the limits against the Python GLB.

GPU with the cascade (04.12.2026, 512, 50 steps, same picture and seed): encode 1.0 s, denoise
128.8 s, decode 32.1 s, mesh 4.5 s, total 166.6 s; 5.6 M decoder points instead of 19.7 M; the
same mesh as the dense grid (no vertex 0.002 or more away, mean 9e-8).

Job `progress` is the share of the whole job (`config.hpp ProgressWeights`: estimated seconds per
stage), `phase` only the label (encode, denoise, decode, mesh, export).
