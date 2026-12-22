#!/usr/bin/env python3
"""PyTorch reference of Kandinsky-ImageSR-2.0 (CPU, FP32).

The baked one-step super-resolution model of kandinskylab/Kandinsky-ImageSR-2.0
(MIT): a Kandinsky 5 visual DiT whose zero-text cross attention and time
modulation are stored as per-timestep tables, plus the FLUX.1-schnell
AutoencoderKL (Apache-2.0). Written from the vendor sources
(kandinsky_image_sr/baked_transformer.py, fast.py `predict`, pipeline.py,
tiling.py; diffusers transformer_kandinsky.py and AutoencoderKL) with plain
torch operations, so it runs without diffusers.

  x      = LN-free patch embedding of the latent (1x2x2 patches, order
           (ph, pw, c)) -> Linear(64 -> D)
  block  = x += gate_a * Attn(LN(x) * (1 + scale_a) + shift_a)
           x += xattn_bias_table[t]
           x += gate_f * W2 GELU(W1 (LN(x) * (1 + scale_f) + shift_f))
           Attn: Q/K/V with bias, per-head RMSNorm (eps = FP32 epsilon),
           interleaved 3D RoPE (t axis at position 0, h and w with 24
           frequencies each), softmax(QK^T / sqrt(128)) V, out projection
  out    = Linear(LN(x) * (1 + scale) + shift), [shift|scale] =
           Linear(SiLU(time_embed_table[t])); output order (c, ph, pw)
  x0     = z - t * v

Pipeline (pipeline.py, non-Flash path): bicubic upsample of 1024/f input
tiles to 1024, FLUX VAE encode (mode * 0.3611, no shift), one DiT call,
decode (latent / 0.3611), boundary-aware Hann blending, 8-bit truncation.

Commands
  golden    --output FILE   C++ golden values of the synthetic model that
                            tests/models/kandinsky_sr_test.cpp builds with
                            the same weight formula.
  dit       --model DIR --input z.f32 --shape 16 H W --t-index I --output v.f32
            real weights, loaded block by block (any even H, W; the tables
            were baked for 128 x 128 latents, the arithmetic does not care).
  encode    --model DIR --input rgb.f32 --shape 3 H W --output z.f32
  decode    --model DIR --input z.f32 --shape 16 H W --output rgb.f32
  compare   --a x.f32 --b y.f32
  encode-precision --model DIR [--image IMG] [--side N]
            FP32 encoder against the HIP session's operand precision (BF16
            convolution / attention operands, FP32 accumulation) with and
            without the FP32 encoder layers of session.hip, on the
            deterministic image of `kandinsky_sr_check compare` (or a crop of
            IMG); also the pixel effect after an FP32 decode.
  vendor-rope --vendor PATH/fast.py   compares the RoPE table with the vendor
                                      helper (fast._rope).

Raw .f32 files are little-endian float32 in C order. Needs torch, numpy,
safetensors. Written with AI assistance (Claude Code).
"""
import argparse
import json
import math
import os
import sys

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import torch.nn.functional as F

SCALING = 0.3611
LATENT = 16
HEAD = 128
AXES = (32, 48, 48)
RMS_EPS = float(np.finfo(np.float32).eps)
LN_EPS = 1e-5
GN_EPS = 1e-6
GROUPS = 32


# --------------------------------------------------------------------------
# Tensor names in the canonical order shared with the C++ test.

def dit_names(blocks):
    names = ["visual_embeddings.in_layer.weight", "visual_embeddings.in_layer.bias",
             "time_embed_table"]
    for b in range(blocks):
        p = f"visual_transformer_blocks.{b}."
        names += [p + "visual_modulation_table", p + "xattn_bias_table"]
        for proj in ("to_query", "to_key", "to_value"):
            names += [p + f"self_attention.{proj}.weight", p + f"self_attention.{proj}.bias"]
        names += [p + "self_attention.query_norm.weight", p + "self_attention.key_norm.weight",
                  p + "self_attention.out_layer.weight", p + "self_attention.out_layer.bias",
                  p + "feed_forward.in_layer.weight", p + "feed_forward.out_layer.weight"]
    names += ["out_layer.modulation.out_layer.weight", "out_layer.modulation.out_layer.bias",
              "out_layer.out_layer.weight", "out_layer.out_layer.bias"]
    return names


def dit_shapes(cfg):
    d, f, t, td = cfg["model_dim"], cfg["ff_dim"], cfg["timesteps"], cfg["time_dim"]
    shapes = {}
    for name in dit_names(cfg["blocks"]):
        if name == "visual_embeddings.in_layer.weight":
            s = [d, 4 * LATENT]
        elif name == "visual_embeddings.in_layer.bias":
            s = [d]
        elif name == "time_embed_table":
            s = [t, td]
        elif name.endswith("visual_modulation_table"):
            s = [t, 6 * d]
        elif name.endswith("xattn_bias_table"):
            s = [t, d]
        elif name.endswith("_norm.weight"):
            s = [HEAD]
        elif "feed_forward.in_layer" in name:
            s = [f, d]
        elif "feed_forward.out_layer" in name:
            s = [d, f]
        elif name == "out_layer.modulation.out_layer.weight":
            s = [2 * d, td]
        elif name == "out_layer.modulation.out_layer.bias":
            s = [2 * d]
        elif name == "out_layer.out_layer.weight":
            s = [4 * LATENT, d]
        elif name == "out_layer.out_layer.bias":
            s = [4 * LATENT]
        elif name.endswith(".weight"):
            s = [d, d]
        else:
            s = [d]
        shapes[name] = s
    return shapes


def resnet_names(prefix, cin, cout):
    out = [(prefix + "norm1.weight", [cin]), (prefix + "norm1.bias", [cin]),
           (prefix + "conv1.weight", [cout, cin, 3, 3]), (prefix + "conv1.bias", [cout]),
           (prefix + "norm2.weight", [cout]), (prefix + "norm2.bias", [cout]),
           (prefix + "conv2.weight", [cout, cout, 3, 3]), (prefix + "conv2.bias", [cout])]
    if cin != cout:
        out += [(prefix + "conv_shortcut.weight", [cout, cin, 1, 1]),
                (prefix + "conv_shortcut.bias", [cout])]
    return out


def attention_names(prefix, c):
    out = [(prefix + "group_norm.weight", [c]), (prefix + "group_norm.bias", [c])]
    for proj in ("to_q", "to_k", "to_v", "to_out.0"):
        out += [(prefix + proj + ".weight", [c, c]), (prefix + proj + ".bias", [c])]
    return out


def vae_names(channels, layers=2):
    out = [("encoder.conv_in.weight", [channels[0], 3, 3, 3]), ("encoder.conv_in.bias", [channels[0]])]
    prev = channels[0]
    for i, c in enumerate(channels):
        for j in range(layers):
            out += resnet_names(f"encoder.down_blocks.{i}.resnets.{j}.", prev if j == 0 else c, c)
        prev = c
        if i < len(channels) - 1:
            out += [(f"encoder.down_blocks.{i}.downsamplers.0.conv.weight", [c, c, 3, 3]),
                    (f"encoder.down_blocks.{i}.downsamplers.0.conv.bias", [c])]
    top = channels[-1]
    out += resnet_names("encoder.mid_block.resnets.0.", top, top)
    out += attention_names("encoder.mid_block.attentions.0.", top)
    out += resnet_names("encoder.mid_block.resnets.1.", top, top)
    out += [("encoder.conv_norm_out.weight", [top]), ("encoder.conv_norm_out.bias", [top]),
            ("encoder.conv_out.weight", [2 * LATENT, top, 3, 3]), ("encoder.conv_out.bias", [2 * LATENT])]
    out += [("decoder.conv_in.weight", [top, LATENT, 3, 3]), ("decoder.conv_in.bias", [top])]
    out += resnet_names("decoder.mid_block.resnets.0.", top, top)
    out += attention_names("decoder.mid_block.attentions.0.", top)
    out += resnet_names("decoder.mid_block.resnets.1.", top, top)
    rev = list(reversed(channels))
    prev = rev[0]
    for i, c in enumerate(rev):
        for j in range(layers + 1):
            out += resnet_names(f"decoder.up_blocks.{i}.resnets.{j}.", prev if j == 0 else c, c)
        prev = c
        if i < len(rev) - 1:
            out += [(f"decoder.up_blocks.{i}.upsamplers.0.conv.weight", [c, c, 3, 3]),
                    (f"decoder.up_blocks.{i}.upsamplers.0.conv.bias", [c])]
    last = rev[-1]
    out += [("decoder.conv_norm_out.weight", [last]), ("decoder.conv_norm_out.bias", [last]),
            ("decoder.conv_out.weight", [3, last, 3, 3]), ("decoder.conv_out.bias", [3])]
    return out


def is_norm_weight(name):
    if not name.endswith(".weight"):
        return False
    return "norm" in name.split(".")[-2]


def is_table(name):
    return name.endswith("_table")


def synthetic_tensor(name, shape, n):
    count = int(np.prod(shape))
    i = np.arange(count, dtype=np.float64)
    base = np.sin(0.61 * i + 1.37 * n + 0.25)
    if is_norm_weight(name):
        v = 1.0 + 0.25 * base
    elif is_table(name):
        v = 0.1 * base
    elif name.endswith(".weight"):
        v = base / math.sqrt(count / shape[0])
    else:
        v = 0.1 * base
    return torch.from_numpy(v.astype(np.float32).reshape(shape))


# --------------------------------------------------------------------------
# DiT

def rope_angles(h, w):
    """[h*w, 64] rotation angles (pairs), token order row-major."""
    angles = torch.zeros(h, w, HEAD // 2, dtype=torch.float64)
    ht = AXES[1] // 2
    k = torch.arange(ht, dtype=torch.float64)
    freq = torch.exp(-math.log(10000.0) * k / ht)
    t_pairs = AXES[0] // 2
    angles[:, :, t_pairs:t_pairs + ht] = torch.arange(h, dtype=torch.float64)[:, None, None] * freq
    angles[:, :, t_pairs + ht:] = torch.arange(w, dtype=torch.float64)[None, :, None] * freq
    return angles.reshape(h * w, HEAD // 2)


def apply_rope(x, cos, sin):
    # x [n, heads, 128]; pairs (2p, 2p+1): (c a - s b, s a + c b)
    a = x[..., 0::2]
    b = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = cos * a - sin * b
    out[..., 1::2] = sin * a + cos * b
    return out


def layer_norm(x):
    return F.layer_norm(x, (x.shape[-1],), eps=LN_EPS)


def dit_forward(get, cfg, z, t_index):
    """z [16, H, W] -> v [16, H, W]. get(name) returns an FP32 tensor."""
    d = cfg["model_dim"]
    heads = d // HEAD
    _, H, W = z.shape
    h, w = H // 2, W // 2
    patches = z.reshape(LATENT, h, 2, w, 2).permute(1, 3, 2, 4, 0).reshape(h * w, 4 * LATENT)
    x = patches @ get("visual_embeddings.in_layer.weight").T + get("visual_embeddings.in_layer.bias")
    ang = rope_angles(h, w)
    cos = torch.cos(ang).float()[:, None, :]
    sin = torch.sin(ang).float()[:, None, :]
    for b in range(cfg["blocks"]):
        p = f"visual_transformer_blocks.{b}."
        m = get(p + "visual_modulation_table")[t_index].reshape(6, d)
        bias = get(p + "xattn_bias_table")[t_index]
        hdn = layer_norm(x) * (1 + m[1]) + m[0]
        q = hdn @ get(p + "self_attention.to_query.weight").T + get(p + "self_attention.to_query.bias")
        k = hdn @ get(p + "self_attention.to_key.weight").T + get(p + "self_attention.to_key.bias")
        v = hdn @ get(p + "self_attention.to_value.weight").T + get(p + "self_attention.to_value.bias")
        q = q.reshape(-1, heads, HEAD)
        k = k.reshape(-1, heads, HEAD)
        v = v.reshape(-1, heads, HEAD)
        q = F.rms_norm(q, (HEAD,), get(p + "self_attention.query_norm.weight"), eps=RMS_EPS)
        k = F.rms_norm(k, (HEAD,), get(p + "self_attention.key_norm.weight"), eps=RMS_EPS)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(HEAD)
        probs = torch.softmax(scores, dim=-1)
        y = torch.einsum("hqk,khd->qhd", probs, v).reshape(-1, d)
        y = y @ get(p + "self_attention.out_layer.weight").T + get(p + "self_attention.out_layer.bias")
        x = x + m[2] * y
        x = x + bias
        hdn = layer_norm(x) * (1 + m[4]) + m[3]
        f = F.gelu(hdn @ get(p + "feed_forward.in_layer.weight").T)
        x = x + m[5] * (f @ get(p + "feed_forward.out_layer.weight").T)
    te = get("time_embed_table")[t_index]
    mod = F.silu(te) @ get("out_layer.modulation.out_layer.weight").T + get("out_layer.modulation.out_layer.bias")
    shift, scale = mod[:d], mod[d:]
    hdn = layer_norm(x) * (1 + scale) + shift
    o = hdn @ get("out_layer.out_layer.weight").T + get("out_layer.out_layer.bias")
    # o index = c * 4 + ph * 2 + pw
    return o.reshape(h, w, LATENT, 2, 2).permute(2, 0, 3, 1, 4).reshape(LATENT, H, W)


# --------------------------------------------------------------------------
# FLUX VAE (AutoencoderKL)

# Operand precision emulation of the HIP session (encode-precision): None ->
# plain FP32; otherwise a predicate on the convolution prefix that is True for
# the convolutions the session runs with FP32 operands.
BF16_EMULATION = None


def bf16(x):
    return x.to(torch.bfloat16).float()


def emulated_bf16(prefix):
    return BF16_EMULATION is not None and not BF16_EMULATION(prefix)


def group_norm(x, get, prefix):
    return F.group_norm(x[None], GROUPS, get(prefix + ".weight"), get(prefix + ".bias"), eps=GN_EPS)[0]


def conv(x, get, prefix, stride=1, padding=1):
    w = get(prefix + ".weight")
    if emulated_bf16(prefix):
        x, w = bf16(x), bf16(w)
    return F.conv2d(x[None], w, get(prefix + ".bias"), stride=stride, padding=padding)[0]


def resnet(x, get, prefix, has_shortcut):
    h = conv(F.silu(group_norm(x, get, prefix + "norm1")), get, prefix + "conv1")
    h = conv(F.silu(group_norm(h, get, prefix + "norm2")), get, prefix + "conv2")
    if has_shortcut:
        x = conv(x, get, prefix + "conv_shortcut", padding=0)
    return x + h


def vae_attention(x, get, prefix):
    c, h, w = x.shape
    r = bf16 if emulated_bf16(prefix) else (lambda t: t)
    n = r(group_norm(x, get, prefix + "group_norm").reshape(c, h * w).T)
    q = r(n @ r(get(prefix + "to_q.weight")).T + get(prefix + "to_q.bias"))
    k = r(n @ r(get(prefix + "to_k.weight")).T + get(prefix + "to_k.bias"))
    v = r(n @ r(get(prefix + "to_v.weight")).T + get(prefix + "to_v.bias"))
    p = r(torch.softmax(q @ k.T / math.sqrt(c), dim=-1))
    o = r(p @ v) @ r(get(prefix + "to_out.0.weight")).T + get(prefix + "to_out.0.bias")
    return x + o.T.reshape(c, h, w)


def vae_encode(get, channels, rgb):
    """rgb [3, H, W] in [0, 1] -> z [16, H/8, W/8] (mode * scaling)."""
    x = conv(rgb * 2.0 - 1.0, get, "encoder.conv_in")
    prev = channels[0]
    for i, c in enumerate(channels):
        for j in range(2):
            cin = prev if j == 0 else c
            x = resnet(x, get, f"encoder.down_blocks.{i}.resnets.{j}.", cin != c)
        prev = c
        if i < len(channels) - 1:
            x = F.pad(x[None], (0, 1, 0, 1))[0]
            x = conv(x, get, f"encoder.down_blocks.{i}.downsamplers.0.conv", stride=2, padding=0)
    x = resnet(x, get, "encoder.mid_block.resnets.0.", False)
    x = vae_attention(x, get, "encoder.mid_block.attentions.0.")
    x = resnet(x, get, "encoder.mid_block.resnets.1.", False)
    x = conv(F.silu(group_norm(x, get, "encoder.conv_norm_out")), get, "encoder.conv_out")
    return x[:LATENT] * SCALING


def vae_decode(get, channels, z):
    """z [16, h, w] -> rgb [3, 8h, 8w] in [0, 1] (clamped)."""
    x = conv(z / SCALING, get, "decoder.conv_in")
    x = resnet(x, get, "decoder.mid_block.resnets.0.", False)
    x = vae_attention(x, get, "decoder.mid_block.attentions.0.")
    x = resnet(x, get, "decoder.mid_block.resnets.1.", False)
    rev = list(reversed(channels))
    prev = rev[0]
    for i, c in enumerate(rev):
        for j in range(3):
            cin = prev if j == 0 else c
            x = resnet(x, get, f"decoder.up_blocks.{i}.resnets.{j}.", cin != c)
        prev = c
        if i < len(rev) - 1:
            x = F.interpolate(x[None], scale_factor=2.0, mode="nearest")[0]
            x = conv(x, get, f"decoder.up_blocks.{i}.upsamplers.0.conv")
    x = conv(F.silu(group_norm(x, get, "decoder.conv_norm_out")), get, "decoder.conv_out")
    return (x.clamp(-1.0, 1.0) + 1.0) * 0.5


# --------------------------------------------------------------------------
# Pipeline (tiling.py / pipeline.py)

def tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def hann_window(height, width, top, bottom, left, right):
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height) / height)
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2:] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2:] = 1.0
    return wy[:, None] * wx[None, :]


def upscale(image, factor, tile_size, t, run_tile, overlap=0.25):
    """image [3, H, W] in [0, 1] -> [3, fH, fW] float (before 8-bit)."""
    lq = tile_size // factor
    stride = max(1, int(lq * (1.0 - overlap)))
    _, oh, ow = image.shape
    padded = F.pad(image[None], (0, max(0, lq - ow), 0, max(0, lq - oh)), mode="replicate")[0] \
        if (oh < lq or ow < lq) else image
    tops = tile_positions(padded.shape[1], lq, stride)
    lefts = tile_positions(padded.shape[2], lq, stride)
    H, W = padded.shape[1] * factor, padded.shape[2] * factor
    acc = torch.zeros(3, H, W)
    wsum = torch.zeros(1, H, W)
    for r, top in enumerate(tops):
        for c, left in enumerate(lefts):
            tile = padded[:, top:top + lq, left:left + lq]
            if factor != 1:
                tile = F.interpolate(tile[None], size=(tile_size, tile_size), mode="bicubic",
                                     align_corners=False)[0]
            tile = tile.clamp(0.0, 1.0)
            pred = run_tile(tile, t)
            win = hann_window(tile_size, tile_size, r == 0, r == len(tops) - 1, c == 0, c == len(lefts) - 1)
            acc[:, top * factor:top * factor + tile_size, left * factor:left * factor + tile_size] += pred * win
            wsum[:, top * factor:top * factor + tile_size, left * factor:left * factor + tile_size] += win
    out = acc / wsum.clamp_min(1e-6)
    return out[:, :oh * factor, :ow * factor]


def to_u8(x):
    return x.mul(255.0).clamp(0.0, 255.0).to(torch.uint8)


# --------------------------------------------------------------------------
# Real weights, loaded lazily.

class Lazy:
    def __init__(self, path):
        from safetensors import safe_open
        self.f = safe_open(path, framework="pt", device="cpu")
        self.cache = {}

    def __call__(self, name):
        if name not in self.cache:
            if len(self.cache) > 24:
                self.cache.clear()
            self.cache[name] = self.f.get_tensor(name).float()
        return self.cache[name]


def model_config(model_dir):
    with open(os.path.join(model_dir, "transformer", "config.json"), encoding="utf-8") as fh:
        tc = json.load(fh)
    with open(os.path.join(model_dir, "vae", "config.json"), encoding="utf-8") as fh:
        vc = json.load(fh)
    return ({"model_dim": tc["model_dim"], "ff_dim": tc["ff_dim"], "blocks": tc["num_visual_blocks"],
             "timesteps": len(tc["baked_timesteps"]), "time_dim": tc["time_dim"]},
            vc["block_out_channels"])


def read_f32(path, shape):
    data = np.fromfile(path, dtype="<f4")
    if data.size != int(np.prod(shape)):
        sys.exit(f"{path}: {data.size} values, expected {int(np.prod(shape))}")
    return torch.from_numpy(data.reshape(shape).copy())


def write_f32(path, tensor):
    tensor.detach().numpy().astype("<f4").tofile(path)


# --------------------------------------------------------------------------
# Synthetic model for the C++ golden values.

SYN_DIT = {"model_dim": 256, "ff_dim": 512, "blocks": 2, "timesteps": 3, "time_dim": 32}
SYN_VAE = [32, 32, 64, 64]


def synthetic_getter():
    tensors = {}
    n = 0
    shapes = dit_shapes(SYN_DIT)
    for name in dit_names(SYN_DIT["blocks"]):
        tensors[name] = synthetic_tensor(name, shapes[name], n)
        n += 1
    n = 0
    for name, shape in vae_names(SYN_VAE):
        tensors[name] = synthetic_tensor(name, shape, n)
        n += 1
    return lambda name: tensors[name]


def synthetic_input(shape, seed, lo=-1.0, hi=1.0):
    count = int(np.prod(shape))
    i = np.arange(count, dtype=np.float64)
    base = 0.5 + 0.5 * np.sin(0.37 * i + 0.91 * seed)
    return torch.from_numpy((lo + (hi - lo) * base).astype(np.float32).reshape(shape))


def emit(out, label, tensor, stride):
    flat = tensor.detach().double().reshape(-1)
    out.append(f"// {label}: shape {list(tensor.shape)}")
    out.append(f"constexpr double kGolden_{label}_sum = {flat.sum().item():.10e};")
    out.append(f"constexpr double kGolden_{label}_abs = {flat.abs().sum().item():.10e};")
    out.append(f"constexpr double kGolden_{label}_sq = {(flat * flat).sum().item():.10e};")
    samples = flat[::stride].tolist()
    out.append(f"constexpr int kGolden_{label}_stride = {stride};")
    out.append(f"constexpr float kGolden_{label}_samples[] = {{")
    for k in range(0, len(samples), 6):
        out.append("    " + " ".join(f"{v:.8e}F," for v in samples[k:k + 6]))
    out.append("};")
    out.append("")


def cmd_golden(args):
    torch.set_grad_enabled(False)
    get = synthetic_getter()
    out = ["// Generated by tools/kandinsky_sr/reference.py golden; do not edit.",
           f"// Synthetic DiT {SYN_DIT}, VAE channels {SYN_VAE}.",
           "// Per case: sum, sum of |x|, sum of x^2 and every stride-th value (C order).", ""]
    z = synthetic_input((LATENT, 6, 8), 1)
    emit(out, "dit", dit_forward(get, SYN_DIT, z, 1), 7)
    rgb = synthetic_input((3, 32, 24), 2, 0.0, 1.0)
    emit(out, "encode", vae_encode(get, SYN_VAE, rgb), 5)
    zl = synthetic_input((LATENT, 4, 3), 3)
    emit(out, "decode", vae_decode(get, SYN_VAE, zl), 11)
    # Full pipeline: tile 32 (latent 4 x 4), x2 of a 20 x 28 image and x1 of
    # a 40 x 24 image; t index 2 and 0 with t 0.3 and 0.05.
    def run_tile(tile, t_info):
        t, ti = t_info
        lq_lat = vae_encode(get, SYN_VAE, tile)
        v = dit_forward(get, SYN_DIT, lq_lat, ti)
        return vae_decode(get, SYN_VAE, lq_lat - t * v)
    img = synthetic_input((3, 20, 28), 4, 0.0, 1.0)
    up = upscale(img, 2, 32, (0.3, 2), run_tile)
    emit(out, "pipeline_x2", up, 13)
    out.append("constexpr unsigned char kGolden_pipeline_x2_u8[] = {")
    u8 = to_u8(up).reshape(-1)[::13].tolist()
    for k in range(0, len(u8), 16):
        out.append("    " + " ".join(f"{v}," for v in u8[k:k + 16]))
    out.append("};")
    out.append("")
    img1 = synthetic_input((3, 40, 24), 5, 0.0, 1.0)
    emit(out, "pipeline_x1", upscale(img1, 1, 32, (0.05, 0), run_tile), 17)
    # Bicubic taps of PyTorch (13 -> 32).
    ramp = torch.arange(13, dtype=torch.float32).reshape(1, 1, 1, 13) ** 2 / 16.0
    bic = F.interpolate(ramp, size=(1, 32), mode="bicubic", align_corners=False).reshape(-1)
    emit(out, "bicubic", bic, 1)
    with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out))
    print(f"wrote {args.output}")


def cmd_dit(args):
    torch.set_grad_enabled(False)
    cfg, _ = model_config(args.model)
    get = Lazy(os.path.join(args.model, "transformer", "diffusion_pytorch_model.safetensors"))
    z = read_f32(args.input, args.shape)
    v = dit_forward(get, cfg, z, args.t_index)
    write_f32(args.output, v)
    print(f"dit {list(z.shape)} t_index {args.t_index}: |v| mean {v.abs().mean().item():.6f}")


def cmd_encode(args):
    torch.set_grad_enabled(False)
    _, channels = model_config(args.model)
    get = Lazy(os.path.join(args.model, "vae", "diffusion_pytorch_model.safetensors"))
    z = vae_encode(get, channels, read_f32(args.input, args.shape))
    write_f32(args.output, z)
    print(f"encode -> {list(z.shape)} |z| mean {z.abs().mean().item():.6f}")


def cmd_decode(args):
    torch.set_grad_enabled(False)
    _, channels = model_config(args.model)
    get = Lazy(os.path.join(args.model, "vae", "diffusion_pytorch_model.safetensors"))
    rgb = vae_decode(get, channels, read_f32(args.input, args.shape))
    write_f32(args.output, rgb)
    print(f"decode -> {list(rgb.shape)} mean {rgb.mean().item():.6f}")


def cmd_compare(args):
    a = np.fromfile(args.a, dtype="<f4").astype(np.float64)
    b = np.fromfile(args.b, dtype="<f4").astype(np.float64)
    if a.size != b.size:
        sys.exit(f"size mismatch {a.size} vs {b.size}")
    d = a - b
    rel = math.sqrt((d * d).mean() / max((b * b).mean(), 1e-30))
    print(f"values {a.size}: max abs {np.abs(d).max():.3e}, mean abs {np.abs(d).mean():.3e}, relative RMS {rel:.3e}")


def session_keeps_fp32(prefix):
    """Mirror of KeepsFp32Operands in src/models/kandinsky_sr/session.hip."""
    return prefix.startswith(("encoder.conv_in", "encoder.down_blocks.0.", "encoder.down_blocks.1."))


def cmd_encode_precision(args):
    global BF16_EMULATION
    torch.set_grad_enabled(False)
    _, channels = model_config(args.model)
    get = Lazy(os.path.join(args.model, "vae", "diffusion_pytorch_model.safetensors"))
    px = args.side * 8
    if args.image:
        from PIL import Image
        img = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.float32) / 255.0
        if img.shape[0] < px or img.shape[1] < px:
            sys.exit(f"{args.image}: smaller than {px}x{px}")
        rgb = torch.from_numpy(img[:px, :px].transpose(2, 0, 1).copy())
    else:  # the image of kandinsky_sr_check compare
        c = torch.arange(3, dtype=torch.float64)[:, None, None]
        y = torch.arange(px, dtype=torch.float64)[None, :, None]
        x = torch.arange(px, dtype=torch.float64)[None, None, :]
        rgb = (0.5 + 0.35 * torch.sin(0.11 * x * (c + 1) + 0.07 * y) * torch.cos(0.05 * (x - y) + c)).float()

    def rel(a, b):
        d = (a - b).double()
        return math.sqrt(d.pow(2).sum().item() / b.double().pow(2).sum().item()), d.abs().max().item()

    BF16_EMULATION = None
    ref = vae_encode(get, channels, rgb)
    pix_ref = vae_decode(get, channels, ref)
    print(f"{px}x{px} image, FP32 latent RMS {ref.pow(2).mean().sqrt().item():.4f}")
    for label, keep in (("all BF16 operands (session before the fix)", lambda p: False),
                        ("BF16 except the conv_in input", lambda p: p.startswith("encoder.conv_in")),
                        ("session FP32 encoder layers", session_keeps_fp32)):
        BF16_EMULATION = keep
        z = vae_encode(get, channels, rgb)
        BF16_EMULATION = None
        pix = vae_decode(get, channels, z)
        r, m = rel(z, ref)
        psnr = 10 * math.log10(1.0 / max((pix - pix_ref).double().pow(2).mean().item(), 1e-30))
        print(f"  {label:44s} latent relative RMS {r:.3e}  max abs {m:.3e}  decoded PSNR {psnr:.1f} dB")


def cmd_vendor_rope(args):
    import importlib.util
    spec = importlib.util.spec_from_file_location("kandinsky_fast", args.vendor)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    h, w = 5, 7
    vendor = mod._rope(h, w, "cpu").reshape(h * w, 64, 2, 2)
    ang = rope_angles(h, w).float()
    ours = torch.stack((torch.cos(ang), -torch.sin(ang), torch.sin(ang), torch.cos(ang)), -1).reshape(h * w, 64, 2, 2)
    print(f"vendor rope max abs difference {(vendor - ours).abs().max().item():.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("golden")
    g.add_argument("--output", required=True)
    for name in ("dit", "encode", "decode"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--input", required=True)
        p.add_argument("--shape", type=int, nargs=3, required=True)
        p.add_argument("--output", required=True)
        if name == "dit":
            p.add_argument("--t-index", type=int, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    e = sub.add_parser("encode-precision")
    e.add_argument("--model", required=True)
    e.add_argument("--image")
    e.add_argument("--side", type=int, default=16)
    v = sub.add_parser("vendor-rope")
    v.add_argument("--vendor", required=True)
    args = parser.parse_args()
    {"golden": cmd_golden, "dit": cmd_dit, "encode": cmd_encode, "decode": cmd_decode,
     "compare": cmd_compare, "encode-precision": cmd_encode_precision,
     "vendor-rope": cmd_vendor_rope}[args.command](args)


if __name__ == "__main__":
    main()
