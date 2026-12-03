#!/usr/bin/env python3
"""Converts the Hunyuan3D-2.1 shape checkpoint (tencent/Hunyuan3D-2.1, hunyuan3d-dit-v2-1)
into one gufo safetensors file for `gufo serve objekt --hunyuan3d FILE`.

    python -I convert_to_gufo.py <...>/hunyuan3d-dit-v2-1/model.fp16.ckpt <...>/gufo/hunyuan3d-2.1-shape.safetensors
    python -I convert_to_gufo.py <...>/model.fp16-safetensors/index.json OUT.safetensors
    python -I convert_to_gufo.py SOURCE --dry-run

Sources: a safetensors file, a safetensors index.json (parts), or the original
model.fp16.ckpt (needs torch; read with mmap). The checkpoint holds three state dicts
("model", "vae", "conditioner"); in safetensors form their names carry that prefix.
Tensors are streamed one at a time (peak memory ~ one tensor plus a MoE expert).

What the converter does (names follow the TripoSG layout so src/models/triposg can run it)
  * model.*  -> dit.*  x_embedder -> proj_in, t_embedder.mlp.{0,2} -> time_proj.linear_{1,2},
    attnN.out_proj -> attnN.to_out.0, q_norm/k_norm -> norm_q/norm_k, mlp.fc1/fc2 ->
    ff.net.0.proj / ff.net.2, final_layer.norm_final/linear -> norm_out/proj_out; the MoE
    tensors (moe.gate, moe.experts.E.net.*, moe.shared_experts.net.*) keep their names.
    attn1 q/k/v and attn2 k/v are un-interleaved: upstream views cat(q,k,v) as
    [tokens, heads, 3*d] (and cat(k,v) as [tokens, heads, 2*d]), exactly like TripoSG.
  * vae.*  -> vae.*   decoder only: post_kl -> post_quant, transformer.resblocks.i ->
    decoder.blocks.i (ln_1 -> norm1, ln_2 -> norm3, c_qkv split per head into to_q/to_k/to_v,
    q_norm/k_norm -> attn1.norm_q/norm_k with bias, c_proj -> to_out.0, mlp -> ff),
    geo_decoder -> decoder.blocks.16 (ln_1 -> norm2, ln_2 -> attn2.norm_cross, ln_3 -> norm3,
    c_q -> to_q, c_kv split per head into to_k/to_v) + decoder.proj_query / norm_out / proj_out.
  * conditioner.main_image_encoder.model.* -> dino.*  query/key/value fused into
    attention.qkv (q|k|v), the 37x37 position table kept as
    `dino.embeddings.position_embeddings_518` ([1370, 1024], 518 px needs no resampling).
  * matrices (2-D, both dims >= 64) BF16, everything else F32 (--keep-f32: all F32).

Licence: Tencent Hunyuan 3D 2.1 Community License (its territory excludes the EU, UK and
South Korea). The converted file is a derivative of the weights - do not redistribute it.
AI-assisted (Claude Code), 2026-12-03.
"""

import argparse
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "triposg"))
import convert_hf_to_gufo as tp  # noqa: E402  (SafetensorsIn, Plan, write_safetensors, deinterleave_*)

np = tp.np
DIT_HEADS, VAE_HEADS, DIT_LAYERS, VAE_LAYERS, DINO_LAYERS = 16, 16, 21, 16, 24
MOE_LAYERS, EXPERTS = 6, 8
SCALE_FACTOR = 1.0039506158752403


# ----------------------------------------------------------------------- sources
class MultiSafetensors:
    """Several safetensors files (or the parts listed in an index.json) as one source."""

    def __init__(self, path):
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            base = os.path.dirname(path)
            files = sorted({os.path.join(base, v) for v in weight_map.values()})
        else:
            files = [path]
        self.where = {}
        for p in files:
            src = tp.SafetensorsIn(p)
            for n in src.names():
                self.where[n] = src

    def names(self):
        return list(self.where)

    def shape(self, name):
        return self.where[name].shape(name)

    def read(self, name):
        return self.where[name].read(name)


class TorchCkpt:
    """The original model.fp16.ckpt ({"model", "vae", "conditioner"} state dicts), mmapped."""

    def __init__(self, path):
        import torch  # only for this source type
        ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        self.t = {f"{part}.{k}": v for part, sd in ckpt.items() for k, v in sd.items()}

    def names(self):
        return list(self.t)

    def shape(self, name):
        return tuple(self.t[name].shape)

    def read(self, name):
        return np.ascontiguousarray(self.t[name].float().numpy(), dtype=np.float32)


# ---------------------------------------------------------------------- helpers
def split_heads(w, heads, parts):
    """Upstream views a fused projection [parts*W, in] as [tokens, heads, parts*d];
    returns the `parts` plain matrices whose rows h*d..(h+1)*d belong to head h."""
    width = w.shape[0] // parts
    d = width // heads
    s = w.reshape(heads, parts, d, w.shape[1])
    return tuple(np.ascontiguousarray(s[:, i].reshape(width, -1)) for i in range(parts))


def cached(fn):
    box = [None]

    def get():
        if box[0] is None:
            box[0] = fn()
        return box[0]
    return get


def build_plan(src, keep_f32):
    plan = tp.Plan(keep_f32)
    names = set(src.names())
    used = set()

    def need(n):
        if n not in names:
            raise SystemExit(f"missing tensor {n}")
        used.add(n)
        return n

    def copy(dst, s, force_f32=False, reshape=None):
        need(s)
        shape = reshape if reshape else src.shape(s)
        plan.add(dst, shape, (lambda s=s, r=reshape: src.read(s).reshape(r) if r else src.read(s)), force_f32)

    def linear(dst, s, bias=True, force_f32=False):
        copy(dst + ".weight", s + ".weight", force_f32)
        if bias:
            copy(dst + ".bias", s + ".bias")

    def norm(dst, s, bias=True):
        copy(dst + ".weight", s + ".weight")
        if bias:
            copy(dst + ".bias", s + ".bias")

    # ---- DiT
    m, d = "model.", "dit."
    linear(d + "proj_in", m + "x_embedder")
    linear(d + "time_proj.linear_1", m + "t_embedder.mlp.0")
    linear(d + "time_proj.linear_2", m + "t_embedder.mlp.2")
    for i in range(DIT_LAYERS):
        b, o = f"{m}blocks.{i}.", f"{d}blocks.{i}."
        for n in ("norm1", "norm2", "norm3"):
            norm(o + n, b + n)
        q, k, v = (need(b + f"attn1.to_{c}.weight") for c in "qkv")
        f = cached(lambda q=q, k=k, v=v: tp.deinterleave_self(src.read(q), src.read(k), src.read(v), DIT_HEADS))
        for j, c in enumerate("qkv"):
            plan.add(o + f"attn1.to_{c}.weight", src.shape(q), lambda j=j, f=f: f()[j])
        linear(o + "attn1.to_out.0", b + "attn1.out_proj")
        norm(o + "attn1.norm_q", b + "attn1.q_norm", bias=False)
        norm(o + "attn1.norm_k", b + "attn1.k_norm", bias=False)
        linear(o + "attn2.to_q", b + "attn2.to_q", bias=False)
        k2, v2 = (need(b + f"attn2.to_{c}.weight") for c in "kv")
        g = cached(lambda k=k2, v=v2: tp.deinterleave_cross(src.read(k), src.read(v), DIT_HEADS))
        for j, c in enumerate("kv"):
            plan.add(o + f"attn2.to_{c}.weight", src.shape(k2), lambda j=j, g=g: g()[j])
        linear(o + "attn2.to_out.0", b + "attn2.out_proj")
        norm(o + "attn2.norm_q", b + "attn2.q_norm", bias=False)
        norm(o + "attn2.norm_k", b + "attn2.k_norm", bias=False)
        if i > DIT_LAYERS // 2:
            linear(o + "skip_linear", b + "skip_linear")
            norm(o + "skip_norm", b + "skip_norm")
        if DIT_LAYERS - i <= MOE_LAYERS:
            copy(o + "moe.gate.weight", b + "moe.gate.weight", force_f32=True)
            for e in [f"experts.{x}" for x in range(EXPERTS)] + ["shared_experts"]:
                linear(o + f"moe.{e}.net.0.proj", b + f"moe.{e}.net.0.proj")
                linear(o + f"moe.{e}.net.2", b + f"moe.{e}.net.2")
        else:
            linear(o + "ff.net.0.proj", b + "mlp.fc1")
            linear(o + "ff.net.2", b + "mlp.fc2")
    norm(d + "norm_out", m + "final_layer.norm_final")
    linear(d + "proj_out", m + "final_layer.linear")

    # ---- VAE decoder
    v_, o_ = "vae.", "vae."
    linear(o_ + "post_quant", v_ + "post_kl")
    for i in range(VAE_LAYERS):
        b, o = f"{v_}transformer.resblocks.{i}.", f"{o_}decoder.blocks.{i}."
        norm(o + "norm1", b + "ln_1")
        norm(o + "norm3", b + "ln_2")
        qkv = need(b + "attn.c_qkv.weight")
        f = cached(lambda n=qkv: split_heads(src.read(n), VAE_HEADS, 3))
        width = src.shape(qkv)[0] // 3
        for j, c in enumerate("qkv"):
            plan.add(o + f"attn1.to_{c}.weight", (width, src.shape(qkv)[1]), lambda j=j, f=f: f()[j])
        linear(o + "attn1.to_out.0", b + "attn.c_proj")
        norm(o + "attn1.norm_q", b + "attn.attention.q_norm")
        norm(o + "attn1.norm_k", b + "attn.attention.k_norm")
        linear(o + "ff.net.0.proj", b + "mlp.c_fc")
        linear(o + "ff.net.2", b + "mlp.c_proj")
    g_, o = v_ + "geo_decoder.", f"{o_}decoder.blocks.{VAE_LAYERS}."
    c_ = g_ + "cross_attn_decoder."
    linear(o_ + "decoder.proj_query", g_ + "query_proj", force_f32=True)
    norm(o + "norm2", c_ + "ln_1")
    norm(o + "attn2.norm_cross", c_ + "ln_2")
    norm(o + "norm3", c_ + "ln_3")
    linear(o + "attn2.to_q", c_ + "attn.c_q", bias=False)
    kv = need(c_ + "attn.c_kv.weight")
    f = cached(lambda n=kv: split_heads(src.read(n), VAE_HEADS, 2))
    width = src.shape(kv)[0] // 2
    for j, c in enumerate("kv"):
        plan.add(o + f"attn2.to_{c}.weight", (width, src.shape(kv)[1]), lambda j=j, f=f: f()[j])
    linear(o + "attn2.to_out.0", c_ + "attn.c_proj")
    norm(o + "attn2.norm_q", c_ + "attn.attention.q_norm")
    norm(o + "attn2.norm_k", c_ + "attn.attention.k_norm")
    linear(o + "ff.net.0.proj", c_ + "mlp.c_fc")
    linear(o + "ff.net.2", c_ + "mlp.c_proj")
    norm(o_ + "decoder.norm_out", g_ + "ln_post")
    linear(o_ + "decoder.proj_out", g_ + "output_proj", force_f32=True)

    # ---- DINOv2-L (518 px)
    p = "conditioner.main_image_encoder.model."
    copy("dino.embeddings.cls_token", p + "embeddings.cls_token", force_f32=True)
    copy("dino.embeddings.patch_embeddings.projection.weight", p + "embeddings.patch_embeddings.projection.weight",
         force_f32=True)
    copy("dino.embeddings.patch_embeddings.projection.bias", p + "embeddings.patch_embeddings.projection.bias")
    pos = need(p + "embeddings.position_embeddings")
    ps = src.shape(pos)
    plan.add("dino.embeddings.position_embeddings_518", (ps[1], ps[2]), lambda: src.read(pos)[0], force_f32=True)
    used.add(p + "embeddings.mask_token")  # training only
    for i in range(DINO_LAYERS):
        b, o = f"{p}encoder.layer.{i}.", f"dino.encoder.layer.{i}."
        att = b + "attention.attention."
        ws = [need(att + c + ".weight") for c in ("query", "key", "value")]
        bs = [need(att + c + ".bias") for c in ("query", "key", "value")]
        plan.add(o + "attention.qkv.weight", (3 * src.shape(ws[0])[0], src.shape(ws[0])[1]),
                 lambda ws=ws: np.concatenate([src.read(n) for n in ws], axis=0))
        plan.add(o + "attention.qkv.bias", (3 * src.shape(bs[0])[0],),
                 lambda bs=bs: np.concatenate([src.read(n) for n in bs], axis=0))
        linear(o + "attention.output.dense", b + "attention.output.dense")
        for n in ("norm1", "norm2"):
            norm(o + n, b + n)
        copy(o + "layer_scale1.lambda1", b + "layer_scale1.lambda1")
        copy(o + "layer_scale2.lambda1", b + "layer_scale2.lambda1")
        linear(o + "mlp.fc1", b + "mlp.fc1")
        linear(o + "mlp.fc2", b + "mlp.fc2")
    norm("dino.layernorm", p + "layernorm")

    skipped = sorted(n for n in names - used
                     if not (n.startswith("vae.encoder.") or n.startswith("vae.pre_kl.")))
    return plan, skipped


def selftest():
    rng = np.random.default_rng(0)
    heads, d, width, tokens = 4, 8, 32, 5
    x = rng.standard_normal((tokens, width)).astype(np.float32)
    w = rng.standard_normal((3 * width, width)).astype(np.float32)
    # upstream QKVMultiheadAttention: qkv.view(bs, n, heads, -1); split(d)
    ref = (x @ w.T).reshape(tokens, heads, 3 * d)
    q, k, v = split_heads(w, heads, 3)
    ok = (np.allclose((x @ q.T).reshape(tokens, heads, d), ref[..., :d]) and
          np.allclose((x @ k.T).reshape(tokens, heads, d), ref[..., d:2 * d]) and
          np.allclose((x @ v.T).reshape(tokens, heads, d), ref[..., 2 * d:]))
    w2 = rng.standard_normal((2 * width, width)).astype(np.float32)
    ref2 = (x @ w2.T).reshape(tokens, heads, 2 * d)
    k2, v2 = split_heads(w2, heads, 2)
    ok = ok and np.allclose((x @ k2.T).reshape(tokens, heads, d), ref2[..., :d]) and \
        np.allclose((x @ v2.T).reshape(tokens, heads, d), ref2[..., d:])
    print("selftest", "ok" if ok else "FAILED", file=sys.stderr)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default="", help="model.fp16.ckpt, a safetensors file or index.json")
    ap.add_argument("output", nargs="?", help="output safetensors (omit with --dry-run)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-f32", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.source:
        ap.error("source required")
    if not args.dry_run and not args.output:
        ap.error("output path required unless --dry-run")
    src = TorchCkpt(args.source) if args.source.endswith(".ckpt") else MultiSafetensors(args.source)
    plan, skipped = build_plan(src, args.keep_f32)
    for n in skipped:
        print("not converted:", n, file=sys.stderr)
    total = plan.nbytes()
    if args.dry_run:
        width = max(len(n) for n, _, _, _ in plan.entries)
        for name, shape, dtype, _ in plan.entries:
            print(f"{name:<{width}}  {dtype:<4}  {str(list(shape)):<24}  {math.prod(shape) * tp.DTYPE_SIZE[dtype]:>12,d}")
    params = sum(math.prod(s) for _, s, _, _ in plan.entries)
    print(f"{len(plan.entries)} tensors, {params:,d} parameters, {total / 2**30:.2f} GiB output", file=sys.stderr)
    if args.dry_run:
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    metadata = {
        "format": "pt",
        "gufo.hunyuan3d.format": "1",
        "gufo.hunyuan3d.source": "tencent/Hunyuan3D-2.1 hunyuan3d-dit-v2-1",
        "gufo.hunyuan3d.license": "Tencent Hunyuan 3D 2.1 Community License (territory excludes EU, UK, KR)",
        "gufo.hunyuan3d.scale_factor": repr(SCALE_FACTOR),
    }
    tp.write_safetensors(args.output, plan, metadata)
    print(f"wrote {args.output} ({total / 2**30:.2f} GiB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
