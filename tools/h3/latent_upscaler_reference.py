#!/usr/bin/env python3
"""PyTorch reference of the MiniMax H3 2D latent upscaler (CPU, FP32).

The network of LBH-123-AI/Minimax_h3_latent_Upscaler, release
`minimax_h3_latent_upscaler_2d_conv_v1` (Apache-2.0 weights), as defined by
the MIT-licensed ComfyUI node LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler
(nodes/minimax_h3_latent_upscaler_2d.py, `VideoLatentResizer._forward_full`)
for the released layout: no CoordConv, SE, large-kernel, post-refine or
PixelShuffle branches; two shared temporal blocks; Fourier scale + sharpness
tier embedding (96 -> embed_dim -> embed_dim).

Input and output are gufo's H3 video latents: the VAE-normalized latent the
DiT works on, [24, T, H, W] float32 (C order). As in ComfyUI and FastVideo
the network sees that latent normalized a second time with the same
statistics, and its output is de-normalized once.

Commands
  run      --weights W.safetensors --input in.npy --output out.npy
           (--target H W | --scale S) [--tier N]
  golden   --output FILE  writes the C++ golden values of the synthetic
           network that tests/models/minimax_h3_latent_upscaler_test.cpp
           builds with the same formula (SyntheticWeight).
  compare  --a x.npy --b y.npy  max/mean abs difference and relative RMS.
  selfcheck --weights W --latent video_final.f32 --shape C T H W
           a real full-size H3 latent (gufo video --latents-dir) is 2x
           average-pooled and upscaled back: MSE against the original for
           bilinear, the network with the double normalization (as trained)
           and with a single one. Confirms the latent convention.

Needs torch, numpy, safetensors. Written with AI assistance (Claude Code).
"""
import argparse
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523]

FREQUENCIES = 16
TIER_DIM = 32
EPS = 1e-5


def tensor_names(blocks_in, blocks_out):
    """Canonical tensor order (also the order of SyntheticWeight's index)."""
    names = ["resizer.conv_in.weight", "resizer.conv_in.bias",
             "resizer.embed.linear.0.weight", "resizer.embed.linear.0.bias",
             "resizer.embed.linear.2.weight", "resizer.embed.linear.2.bias"]
    for half, count in (("in_blocks", blocks_in), ("out_blocks", blocks_out)):
        for i in range(count):
            p = f"resizer.{half}.{i}."
            names += [p + "in_layers.0.weight", p + "in_layers.0.bias",
                      p + "in_layers.2.weight", p + "in_layers.2.bias",
                      p + "emb_layers.1.weight", p + "emb_layers.1.bias",
                      p + "out_norm.weight", p + "out_norm.bias",
                      p + "out_layers.2.weight", p + "out_layers.2.bias"]
    for t in range(2):
        p = f"temporal_blocks.{t}."
        names += [p + "norm.weight", p + "norm.bias", p + "dwconv.weight",
                  p + "dwconv.bias", p + "pwconv.weight", p + "pwconv.bias"]
    names += ["resizer.norm_out.weight", "resizer.norm_out.bias",
              "resizer.conv_out.weight", "resizer.conv_out.bias"]
    return names


def tensor_shapes(cin, ch, emb, blocks_in, blocks_out, tk):
    shapes = {}
    for name in tensor_names(blocks_in, blocks_out):
        if name == "resizer.conv_in.weight":
            s = (ch, cin, 3, 3)
        elif name == "resizer.conv_out.weight":
            s = (cin, ch, 3, 3)
        elif name == "resizer.conv_out.bias":
            s = (cin,)
        elif name == "resizer.embed.linear.0.weight":
            s = (emb, 4 * FREQUENCIES + TIER_DIM)
        elif name == "resizer.embed.linear.2.weight":
            s = (emb, emb)
        elif name.startswith("resizer.embed") and name.endswith("bias"):
            s = (emb,)
        elif name.endswith("emb_layers.1.weight"):
            s = (2 * ch, emb)
        elif name.endswith("emb_layers.1.bias"):
            s = (2 * ch,)
        elif name.endswith("in_layers.2.weight") or name.endswith("out_layers.2.weight"):
            s = (ch, ch, 3, 3)
        elif name.endswith("dwconv.weight"):
            s = (ch, 1, tk, 1, 1)
        elif name.endswith("pwconv.weight"):
            s = (ch, ch, 1, 1, 1)
        else:
            s = (ch,)
        shapes[name] = s
    return shapes


def synthetic_weights(cin=24, ch=64, emb=16, blocks_in=2, blocks_out=2, tk=5):
    """Deterministic weights, the formula of the C++ test's SyntheticWeight:
    value = amplitude * sin(0.61 * i + 1.37 * n + 0.25) in double, rounded to
    float, for element i of tensor n (canonical order); norm weights get
    1 + 0.25 * that value. amplitude = 1 / sqrt(fan_in) for convs/linears,
    0.1 for biases and norm offsets."""
    sd = {}
    shapes = tensor_shapes(cin, ch, emb, blocks_in, blocks_out, tk)
    for n, name in enumerate(tensor_names(blocks_in, blocks_out)):
        shape = shapes[name]
        count = int(np.prod(shape))
        i = np.arange(count, dtype=np.float64)
        base = np.sin(0.61 * i + 1.37 * n + 0.25)
        is_norm = (".in_layers.0." in name or ".out_norm." in name or
                   ".norm." in name or "norm_out" in name)
        if name.endswith("weight") and is_norm:
            values = 1.0 + 0.25 * base
        elif name.endswith("weight"):
            fan_in = count // shape[0]
            values = base / math.sqrt(fan_in)
        else:
            values = 0.1 * base
        sd[name] = torch.from_numpy(values.astype(np.float32).reshape(shape))
    return sd


def fourier(values):
    freqs = 2.0 ** torch.arange(FREQUENCIES, dtype=torch.float32)
    v = torch.tensor([float(values)], dtype=torch.float32)
    return torch.cat([torch.sin(v[:, None] * freqs[None]),
                      torch.cos(v[:, None] * freqs[None])], dim=1)


def embedding(sd, scale_h, scale_w, tier):
    e = torch.cat([fourier(scale_h), fourier(scale_w), fourier(float(tier) - 1.0)], dim=1)
    e = F.linear(e, sd["resizer.embed.linear.0.weight"], sd["resizer.embed.linear.0.bias"])
    e = F.silu(e)
    return F.linear(e, sd["resizer.embed.linear.2.weight"], sd["resizer.embed.linear.2.bias"])


def res_block(sd, p, x, emb):
    h = F.group_norm(x, 32, sd[p + "in_layers.0.weight"], sd[p + "in_layers.0.bias"], EPS)
    h = F.conv2d(F.silu(h), sd[p + "in_layers.2.weight"], sd[p + "in_layers.2.bias"], padding=1)
    e = F.linear(F.silu(emb), sd[p + "emb_layers.1.weight"], sd[p + "emb_layers.1.bias"])
    scale, shift = torch.chunk(e[..., None, None], 2, dim=1)
    h = F.group_norm(h, 32, sd[p + "out_norm.weight"], sd[p + "out_norm.bias"], EPS)
    h = h * (1 + scale) + shift
    h = F.conv2d(F.silu(h), sd[p + "out_layers.2.weight"], sd[p + "out_layers.2.bias"], padding=1)
    return x + h


def temporal(sd, t, x, frames):
    p = f"temporal_blocks.{t}."
    bt, c, hh, ww = x.shape
    h = F.silu(F.group_norm(x, 32, sd[p + "norm.weight"], sd[p + "norm.bias"], EPS))
    h = h.reshape(1, frames, c, hh, ww).permute(0, 2, 1, 3, 4)  # b c t h w
    k = sd[p + "dwconv.weight"].shape[2]
    h = F.conv3d(h, sd[p + "dwconv.weight"], sd[p + "dwconv.bias"],
                 padding=(k // 2, 0, 0), groups=c)
    h = F.conv3d(h, sd[p + "pwconv.weight"], sd[p + "pwconv.bias"])
    h = h.permute(0, 2, 1, 3, 4).reshape(bt, c, hh, ww)
    return x + h


def count_blocks(sd, half):
    ids = {int(k.split(".")[2]) for k in sd if k.startswith(f"resizer.{half}.")}
    return max(ids) + 1


def forward(sd, z, target_hw, tier, normalize=True):
    """z: [24, T, H, W] float32 VAE-normalized latent -> [24, T, H', W']."""
    c, frames, h, w = z.shape
    mean = torch.tensor(LATENTS_MEAN).view(-1, 1, 1, 1)
    std = torch.tensor(LATENTS_STD).view(-1, 1, 1, 1)
    x = (z - mean) / std if normalize else z
    x = x.permute(1, 0, 2, 3).contiguous()  # (b t) c h w
    scale_h = target_hw[0] / h
    scale_w = target_hw[1] / w
    emb = embedding(sd, scale_h, scale_w, tier)
    x = F.conv2d(x, sd["resizer.conv_in.weight"], sd["resizer.conv_in.bias"], padding=1)
    for half, t in (("in_blocks", 0), ("out_blocks", 1)):
        if half == "out_blocks":
            x = F.interpolate(x, size=tuple(target_hw), mode="bilinear", align_corners=False)
        for i in range(count_blocks(sd, half)):
            x = res_block(sd, f"resizer.{half}.{i}.", x, emb)
            if i % 2 == 0:
                x = temporal(sd, t, x, frames)
    x = F.silu(F.group_norm(x, 32, sd["resizer.norm_out.weight"], sd["resizer.norm_out.bias"], EPS))
    x = F.conv2d(x, sd["resizer.conv_out.weight"], sd["resizer.conv_out.bias"], padding=1)
    x = x.permute(1, 0, 2, 3).contiguous()
    return x * std + mean if normalize else x


def load_weights(path):
    from safetensors.torch import load_file
    sd = {k: v.float() for k, v in load_file(path).items()}
    if any(k.startswith("upscaler.") for k in sd):
        sd = {k[len("upscaler."):]: v for k, v in sd.items() if k.startswith("upscaler.")}
    expected = set(tensor_names(count_blocks(sd, "in_blocks"), count_blocks(sd, "out_blocks")))
    missing = expected - set(sd)
    extra = set(sd) - expected
    if missing or extra:
        sys.exit(f"unsupported checkpoint layout: missing {sorted(missing)[:5]}, extra {sorted(extra)[:5]}")
    if sd["resizer.embed.linear.0.weight"].shape[1] != 4 * FREQUENCIES + TIER_DIM:
        sys.exit("checkpoint has no sharpness-tier embedding (expected the 2d_conv_v1 release)")
    return sd


def target_from_scale(h, w, scale):
    """The node's "scale by multiplier" size, alignment 32 px, VAE factor 16."""
    def side(n):
        pixels = n * 16 * scale
        aligned = round(pixels / 32) * 32
        return max(1, int(round(aligned / 16)))
    return side(h), side(w)


def cmd_run(args):
    torch.set_num_threads(max(1, args.threads))
    sd = load_weights(args.weights)
    z = torch.from_numpy(np.load(args.input).astype(np.float32))
    if z.dim() != 4 or z.shape[0] != 24:
        sys.exit("input must be [24, T, H, W]")
    target = tuple(args.target) if args.target else target_from_scale(z.shape[2], z.shape[3], args.scale)
    with torch.inference_mode():
        out = forward(sd, z, target, args.tier)
    np.save(args.output, out.numpy())
    print(f"input {tuple(z.shape)} -> output {tuple(out.shape)}, tier {args.tier}, "
          f"mean {out.mean().item():.6f}, std {out.std().item():.6f}")


GOLDEN_CASES = [
    # name, frames, h, w, target_h, target_w, tier, input seed
    ("x2", 3, 3, 4, 6, 8, 1, 1),
    ("x1p5_t4", 6, 4, 4, 6, 6, 4, 2),
]


def synthetic_input(frames, h, w, seed):
    """[24, T, H, W]: value = 1.5 * sin(0.37 * i + 0.11 * seed) (double)."""
    i = np.arange(24 * frames * h * w, dtype=np.float64)
    return torch.from_numpy((1.5 * np.sin(0.37 * i + 0.11 * seed)).astype(np.float32)
                            .reshape(24, frames, h, w))


def cmd_golden(args):
    torch.set_num_threads(1)
    sd = synthetic_weights()
    lines = ["// Generated by tools/h3/latent_upscaler_reference.py golden; do not edit.",
             "// Synthetic network: channels 64, embed 16, 2 + 2 blocks, kernel 5.",
             "// Per case: sum, sum of |x|, sum of x^2 and every 37th value (C order).", ""]
    for name, frames, h, w, th, tw, tier, seed in GOLDEN_CASES:
        z = synthetic_input(frames, h, w, seed)
        with torch.inference_mode():
            out = forward(sd, z, (th, tw), tier).double().numpy().ravel()
        samples = out[::37]
        lines.append(f"// {name}: [24, {frames}, {h}, {w}] -> [24, {frames}, {th}, {tw}], tier {tier}")
        lines.append(f"constexpr double kGolden_{name}_sum = {out.sum():.10e};")
        lines.append(f"constexpr double kGolden_{name}_abs = {np.abs(out).sum():.10e};")
        lines.append(f"constexpr double kGolden_{name}_sq = {(out * out).sum():.10e};")
        lines.append(f"constexpr float kGolden_{name}_samples[] = {{")
        for k in range(0, len(samples), 6):
            lines.append("    " + ", ".join(f"{v:.8e}F" for v in samples[k:k + 6]) + ",")
        lines.append("};")
        lines.append("")
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print("wrote", args.output)


def cmd_compare(args):
    a = np.load(args.a).astype(np.float64)
    b = np.load(args.b).astype(np.float64)
    if a.shape != b.shape:
        sys.exit(f"shape differs: {a.shape} vs {b.shape}")
    d = np.abs(a - b)
    rel = math.sqrt(((a - b) ** 2).mean() / max((b ** 2).mean(), 1e-30))
    print(f"max abs {d.max():.6g}, mean abs {d.mean():.6g}, relative RMS {rel:.6g}")


def cmd_selfcheck(args):
    torch.set_num_threads(max(1, args.threads))
    sd = load_weights(args.weights)
    shape = tuple(args.shape)
    z = torch.from_numpy(np.fromfile(args.latent, dtype=np.float32).reshape(shape))
    if args.frames:
        z = z[:, :args.frames]
    c, t, h, w = z.shape
    h2, w2 = h // 2 * 2, w // 2 * 2
    z = z[:, :, :h2, :w2].contiguous()
    low = F.avg_pool2d(z.permute(1, 0, 2, 3), 2).permute(1, 0, 2, 3).contiguous()
    target = (h2, w2)
    with torch.inference_mode():
        bil = F.interpolate(low.permute(1, 0, 2, 3), size=target, mode="bilinear",
                            align_corners=False).permute(1, 0, 2, 3)
        double = forward(sd, low, target, args.tier, normalize=True)
        single = forward(sd, low, target, args.tier, normalize=False)
    for name, out in (("bilinear", bil), ("network, double normalization", double),
                      ("network, single normalization", single)):
        print(f"{name:32s} MSE {((out - z) ** 2).mean().item():.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--weights", required=True)
    run.add_argument("--input", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--target", type=int, nargs=2, metavar=("H", "W"))
    run.add_argument("--scale", type=float, default=2.0)
    run.add_argument("--tier", type=int, default=1, choices=range(1, 7))
    run.add_argument("--threads", type=int, default=4)
    golden = sub.add_parser("golden")
    golden.add_argument("--output", required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--a", required=True)
    compare.add_argument("--b", required=True)
    check = sub.add_parser("selfcheck")
    check.add_argument("--weights", required=True)
    check.add_argument("--latent", required=True)
    check.add_argument("--shape", type=int, nargs=4, required=True)
    check.add_argument("--frames", type=int, default=4, help="first N latent frames (0 = all)")
    check.add_argument("--tier", type=int, default=1, choices=range(1, 7))
    check.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    {"run": cmd_run, "golden": cmd_golden, "compare": cmd_compare,
     "selfcheck": cmd_selfcheck}[args.command](args)


if __name__ == "__main__":
    main()
