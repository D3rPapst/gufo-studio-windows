# Written with AI assistance (Claude Code).
"""LightVAE (Wan 2.1 decoder) comparison helpers for wan22_vae_video_check.

Subcommands:

  frames  <video> <frames> <height> <width> <out.f32>
      Decode the first <frames> frames (4k + 1) of a video with ffmpeg,
      scaled and center-cropped to height x width (multiples of 16), as
      float32 [F, H, W, 3] in [-1, 1] (input of `wan22_vae_video_check
      encode21`).

  psnr    <a.f32> <b.f32> <frames> <height> <width>
      PSNR of two decoded videos [F, H, W, 3] in [-1, 1] (peak-to-peak 2):
      whole video, worst frame, mean over frames.

  torch   <latents.f32> <frames> <h> <w> <lightvae.safetensors> <lightvae repo>
          <out.f32> [--vae <diffusers Wan 2.1 vae dir> --vae-out <out.f32>]
      CPU reference decode of the same normalized latents [16, F, h, w] with
      the upstream LightVAE package (git clone of github.com/ModelTC/LightVAE,
      tested against 4359cdf) and optionally the diffusers AutoencoderKLWan
      decoder, FP32. Compares the port: gufo light vs torch light should
      agree closely (BF16 vs FP32), gufo vae vs diffusers likewise.

Only numpy is needed for `frames` and `psnr`; `torch` needs torch,
safetensors and (for --vae) diffusers.
"""

import argparse
import math
import subprocess
import sys

import numpy as np


def cmd_frames(args):
    vf = (f"scale={args.width}:{args.height}:force_original_aspect_ratio="
          f"increase,crop={args.width}:{args.height}")
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", args.video, "-vf", vf,
         "-frames:v", str(args.frames), "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-"], check=True, capture_output=True).stdout
    size = args.frames * args.height * args.width * 3
    if len(raw) < size:
        sys.exit(f"video has fewer than {args.frames} frames")
    rgb = np.frombuffer(raw[:size], dtype=np.uint8).astype(np.float32)
    (rgb / 127.5 - 1.0).tofile(args.out)
    print(f"wrote {args.out}: [{args.frames}, {args.height}, {args.width}, 3]")


def load_video(path, frames, height, width):
    data = np.fromfile(path, dtype=np.float32)
    want = frames * height * width * 3
    if data.size != want:
        sys.exit(f"{path}: {data.size} floats, expected {want}")
    return data.reshape(frames, height, width, 3).astype(np.float64)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse <= 0 else 10.0 * math.log10(4.0 / mse)


def cmd_psnr(args):
    a = load_video(args.a, args.frames, args.height, args.width)
    b = load_video(args.b, args.frames, args.height, args.width)
    per_frame = [psnr(a[f], b[f]) for f in range(args.frames)]
    worst = int(np.argmin(per_frame))
    print(f"PSNR {psnr(a, b):.2f} dB, worst frame {worst}: "
          f"{per_frame[worst]:.2f} dB, mean over frames "
          f"{float(np.mean(per_frame)):.2f} dB")


def cmd_torch(args):
    import json
    import torch
    from safetensors import safe_open

    sys.path.insert(0, args.repo)
    from lightvae.wan21_lightvae_decoder import Decoder  # noqa: E402

    latents = np.fromfile(args.latents, dtype=np.float32)
    latents = torch.from_numpy(latents.reshape(1, 16, args.frames, args.h,
                                               args.w))
    with safe_open(args.lightvae, framework="pt", device="cpu") as handle:
        config = json.loads(handle.metadata()["checkpoint_metadata"])
    decoder = Decoder(config, checkpoint=args.lightvae).float().eval()
    with torch.no_grad():
        video = decoder(latents).clamp(-1, 1)  # [1, 3, F, H, W]
    out = video[0].permute(1, 2, 3, 0).contiguous().numpy()
    out.astype(np.float32).tofile(args.out)
    print(f"torch light: {list(out.shape)} -> {args.out}")
    if args.vae:
        from diffusers import AutoencoderKLWan
        vae = AutoencoderKLWan.from_pretrained(args.vae).float().eval()
        mean = torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std).view(1, 16, 1, 1, 1)
        with torch.no_grad():
            ref = vae.decode(latents * std + mean).sample.clamp(-1, 1)
        ref = ref[0].permute(1, 2, 3, 0).contiguous().numpy()
        ref.astype(np.float32).tofile(args.vae_out)
        print(f"diffusers vae: {list(ref.shape)} -> {args.vae_out}; "
              f"PSNR light vs vae {psnr(out.astype(np.float64), ref):.2f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("frames")
    p.add_argument("video")
    p.add_argument("frames", type=int)
    p.add_argument("height", type=int)
    p.add_argument("width", type=int)
    p.add_argument("out")
    p.set_defaults(func=cmd_frames)
    p = sub.add_parser("psnr")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("frames", type=int)
    p.add_argument("height", type=int)
    p.add_argument("width", type=int)
    p.set_defaults(func=cmd_psnr)
    p = sub.add_parser("torch")
    p.add_argument("latents")
    p.add_argument("frames", type=int)
    p.add_argument("h", type=int)
    p.add_argument("w", type=int)
    p.add_argument("lightvae")
    p.add_argument("repo")
    p.add_argument("out")
    p.add_argument("--vae")
    p.add_argument("--vae-out")
    p.set_defaults(func=cmd_torch)
    args = parser.parse_args()
    if args.command == "frames" and (args.frames - 1) % 4:
        sys.exit("frames must be 4k + 1")
    args.func(args)


if __name__ == "__main__":
    main()
