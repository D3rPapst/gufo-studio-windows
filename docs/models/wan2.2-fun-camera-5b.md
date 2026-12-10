# Wan 2.2 Fun 5B Control Camera

*Written with AI assistance (Claude Code). Speeds are not measured yet; the
port has CPU tests only so far (see "Status").*

Camera moves for image-to-video on the Wan 2.2 TI2V-5B base: a start image,
a prompt and a camera move (pan, tilt, zoom, dolly, truck, crane, orbit or
your own keyframes) give a 24 fps video, up to 121 frames (5 s) at up to
1280x704.

Origin: [alibaba-pai/Wan2.2-Fun-5B-Control-Camera](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control-Camera)
(Apache-2.0), trained with [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun).
The port follows VideoX-Fun's `pipeline_wan2_2_fun_control.py`,
`wan_camera_adapter.py` and `data/utils.py` (`process_pose_file`,
`ray_condition`).

## Files

Only the transformer is new:

```
hf download alibaba-pai/Wan2.2-Fun-5B-Control-Camera diffusion_pytorch_model.safetensors config.json \
  --local-dir Wan2.2-Fun-5B-Control-Camera
```

The text encoder (umT5-XXL), tokenizer, VAE (Wan 2.2, 4x16x16) and scheduler
are those of `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, which the Fun checkpoint was
trained from; the repository's own `Wan2.2_VAE.pth` and
`models_t5_umt5-xxl-enc-bf16.pth` are the same weights in the original
layout and are not needed.

Next to `config.json` and the safetensors file, a bundle manifest
`gufo-funcam.json` names the parts:

```json
{
  "_class_name": "GufoWan22FunCamera",
  "base": "D:/models/Wan-AI/Wan2.2-TI2V-5B-Diffusers",
  "dit": "diffusion_pytorch_model.safetensors"
}
```

```
gufo serve video --model Wan2.2-Fun-5B-Control-Camera --root jobs
```

## Request

`POST /v1/videos`, model `wan2.2-fun-camera-5b`:

```json
{"model": "wan2.2-fun-camera-5b", "prompt": "a living room, warm light",
 "first_frame": "data:image/png;base64,...", "size": "1280x704", "seconds": 5,
 "gufo": {"steps": 50, "guidance": 6, "seed": 42,
          "camera": {"type": "pan_left", "speed": 1, "ease": "ease_in_out"}}}
```

- `first_frame` (or `input_reference`) is required; it is scaled to cover the
  size and centre-cropped.
- `size`: multiples of 32, at most 1280x704 pixels (default 1280x704).
  `seconds` 0.2..5 at 24 fps (`frames` 4k + 1, up to 121).
- `gufo.steps` (default 50), `gufo.guidance` (default 6; <= 1 turns CFG
  off), `gufo.negative_prompt` (default: VideoX-Fun's Chinese negative
  prompt of the example script), `seed`, `preview`, `interpolate`,
  `upscale`, `lossless`, `sampler` (`unipc` default, `euler`),
  `fast_decode` (TAEW2.2-Super instead of the VAE decoder, see
  [FastWan](fastwan2.2-ti2v-5b.md#schnell-decodieren-gufofast_decode)).
- `gufo.camera` (default `static`): the same moves as `wan2.1-uni3c`
  (`static`, `pan_left|right` and `tilt_up|down` in degrees, `zoom_in|out`
  as focal change, `dolly_in|out`, `truck_left|right`, `crane_up|down` in
  scene depths, `orbit_left|right`), with `amount`, `speed` and `ease`, or
  `{"poses": [{"frame", "position": [x, y, z], "yaw", "pitch", "roll",
  "zoom"}, ...]}` keyframes (linear in between). `render_video` is not
  accepted (that is the Uni3C point-cloud guide).

One scene depth is 7.5 pose units here: the default `truck_left` (0.2)
moves 1.5 units, like VideoX-Fun's `asset/Pan_Left.txt` and ComfyUI's
`WanCameraEmbedding` "Pan Left" at speed 1; `dolly_in` (0.3) moves 2.25
(their "Zoom In" about 3). Note that VideoX-Fun's and ComfyUI's "Pan" and
"Zoom" presets translate the camera; gufo's `pan_*` turn it and `zoom_*`
change the focal length.

`pan_left|right` defaults to 40 degrees here (Uni3C: 15). Measured
2026-12-09: at 15 degrees the model barely turns; 40 degrees gives a
clearly visible pan. An explicit `amount` is kept as given.

## How it works

- Transformer: the TI2V-5B architecture (30 blocks, 3072 wide, per-token
  timesteps) with a 100-channel input (48 noisy latent channels, 4 mask
  channels, 48 start-image latent channels) and a camera adapter
  (`control_adapter.*`: pixel unshuffle 16, 2x2 stride-2 convolution to the
  token grid, one 3x3 residual block). The checkpoint uses the original Wan
  tensor names (`self_attn.q`, `norm3`, `ffn.0`, `head.head`, ...); gufo maps
  them to the Diffusers names it loads (`DiffusersTensorName`).
- Camera: per frame the intrinsics (VideoX-Fun's pose-asset focal lengths,
  fx = 0.532 x width of a 1280x720 source, corrected for the aspect ratio as
  `process_pose_file` does; `zoom` scales them) and the camera-to-world
  pose relative to the first frame give Plücker rays `[o x d, d]` per pixel.
  The first frame is repeated four times and groups of four frames become
  the 24 channels of one latent frame. The adapter runs once per job on the
  GPU (the rays are computed there, never stored at full resolution) and its
  output is added after the patch embedding in every step, for the
  conditional and the unconditional pass alike.
- Start image: as VideoX-Fun, the first latent frame is replaced by the
  image latent (its tokens get timestep 0) and the 52 conditioning channels
  carry the mask (1 on the first latent frame) and the masked video latents.
- Sampler: UniPC (flow, shift 5) of the TI2V-5B scheduler config, 50 steps,
  CFG 6 by default; `gufo.sampler: "euler"` switches to flow Euler on the
  same shifted sigmas (x += (sigma_next - sigma) * v), as VideoX-Fun's
  example (`Flow`, shift 5). UniPC corresponds to its `Flow_Unipc` option.
  `gufo.sampler` also works for `wan2.2-ti2v-5b`.

## Status and differences

- Tests: `wan22_fun_camera_test` and `wan22_video_request_test` (CPU:
  camera frames, Plücker rays, the adapter's input layout, the conditioning
  channels, the tensor-name mapping, the request format) and
  `wan22_vae_video_check` (GPU, manual: the masked-video encode against a
  Diffusers reference, 0.4-0.7 % relative per latent frame in bf16).
  Measured 2026-12-09 on gfx1151: 158 s per 2 s clip at 832x480 and 30
  steps, 14.7 GB.
- The masked video latents are encoded as VideoX-Fun does: the start image
  followed by mid-grey frames as one causal video
  (`VaeEncoder::EncodeStartFrameVideo`), so the later latent frames see the
  image through the VAE caches. Before 2026-12-10 gufo used one grey frame
  encoded alone, 57-76 % off per latent frame.
- ComfyUI core cannot load this checkpoint (its camera adapter is the 14B
  one, pixel unshuffle 8, and `WanCameraImageToVideo` builds 16-channel
  latents), so the router's ComfyUI adapter keeps mapping `WanCamera*` to
  `wan2.1-uni3c`.
