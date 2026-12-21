#!/usr/bin/env python3
"""Fixtures for music_separator_golden_test: a tiny random Mel-Band RoFormer
(stereo, 44.1 kHz, n_fft 2048, hop 441, 8 bands, dim 32, depth 2) run in
PyTorch on the CPU.

By default the model is the plain-PyTorch transcription below of
MelBandRoformer.forward and demix_track (KimberleyJensen/Mel-Band-Roformer-
Vocal-Model, models/mel_band_roformer/mel_band_roformer.py, attend.py,
utils.py; rotary_embedding_torch 0.3.5 interleaved rotary positions), with
the same parameter names, so its state dict is a Mel-Band RoFormer
checkpoint. With --roformer-src <checkout> (plus --site for einops /
beartype / rotary_embedding_torch) the original classes are used instead.
librosa is not needed: librosa.filters.mel (Slaney scale and norm) is
transcribed here.

  python -I make_fixtures.py --out <dir>

Writes tiny.ckpt (torch.save of the state dict), tiny.safetensors (through
tools/separate/melband_ckpt_to_safetensors.py), raw little-endian float32
inputs / outputs and manifest.json.

Written with AI assistance (Claude Code).
"""

import argparse
import json
import math
import os
import subprocess
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def librosa_mel(sr, n_fft, n_mels=128, fmin=0.0, fmax=None, htk=False,
                norm="slaney", dtype=np.float32):
    assert not htk and norm == "slaney"
    if fmax is None:
        fmax = float(sr) / 2
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(f):
        f = float(f)
        if f >= min_log_hz:
            return min_log_mel + np.log(f / min_log_hz) / logstep
        return f / f_sp

    def mel_to_hz(m):
        m = np.asanyarray(m, dtype=np.float64)
        freqs = f_sp * m
        log_t = m >= min_log_mel
        freqs[log_t] = min_log_hz * np.exp(logstep * (m[log_t] - min_log_mel))
        return freqs

    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=dtype)
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2: n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


# ---- plain-PyTorch transcription of the reference ---------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class Rotary(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    def rotate(self, t):  # t [..., n, d], positions along n
        n = t.shape[-2]
        pos = torch.arange(n, dtype=t.dtype)
        f = torch.einsum("i,f->if", pos, self.freqs)
        f = f.repeat_interleave(2, dim=-1)
        x = t.reshape(*t.shape[:-1], -1, 2)
        rot = torch.stack((-x[..., 1], x[..., 0]), dim=-1).reshape(t.shape)
        return t * f.cos() + rot * f.sin()


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, rotary):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.rotary_embed = rotary
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        x = self.norm(x)
        b, n, _ = x.shape
        qkv = self.to_qkv(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.rotary_embed.rotate(q)
        k = self.rotary_embed.rotate(k)
        scale = q.shape[-1] ** -0.5
        attn = (torch.einsum("bhid,bhjd->bhij", q, k) * scale).softmax(dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = out * self.to_gates(x).permute(0, 2, 1).unsqueeze(-1).sigmoid()
        out = out.permute(0, 2, 1, 3).reshape(b, n, -1)
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim * mult), nn.GELU(),
                                 nn.Dropout(0.0), nn.Linear(dim * mult, dim), nn.Dropout(0.0))

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, rotary):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, dim_head, rotary),
                                                    FeedForward(dim)]) for _ in range(depth)])
        self.norm = RMSNorm(dim)

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class RefMelBandRoformer(nn.Module):
    def __init__(self, dim, depth, stereo, num_stems, time_transformer_depth,
                 freq_transformer_depth, num_bands, dim_head, heads, sample_rate,
                 stft_n_fft, stft_hop_length, mask_estimator_depth, **_):
        super().__init__()
        self.channels = 2 if stereo else 1
        self.layers = nn.ModuleList()
        time_rot, freq_rot = Rotary(dim_head), Rotary(dim_head)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Transformer(dim, time_transformer_depth, heads, dim_head, time_rot),
                Transformer(dim, freq_transformer_depth, heads, dim_head, freq_rot)]))
        self.n_fft, self.hop = stft_n_fft, stft_hop_length
        mel = torch.from_numpy(librosa_mel(sr=sample_rate, n_fft=stft_n_fft, n_mels=num_bands))
        mel[0][0] = 1.0
        mel[-1, -1] = 1.0
        per_band = mel > 0
        freqs = stft_n_fft // 2 + 1
        idx = torch.arange(freqs).repeat(num_bands, 1)[per_band]
        if stereo:
            idx = (idx.unsqueeze(1) * 2 + torch.arange(2)).reshape(-1)
        self.register_buffer("freq_indices", idx, persistent=False)
        self.register_buffer("num_bands_per_freq", per_band.sum(0), persistent=False)
        widths = [2 * int(f) * self.channels for f in per_band.sum(1).tolist()]
        self.widths = widths
        self.band_split = nn.Module()
        self.band_split.to_features = nn.ModuleList(
            [nn.Sequential(RMSNorm(w), nn.Linear(w, dim)) for w in widths])
        self.mask_estimators = nn.ModuleList()
        hidden = dim * 4
        for _ in range(num_stems):
            est = nn.Module()
            est.to_freqs = nn.ModuleList()
            for w in widths:
                dims = (dim,) + (hidden,) * mask_estimator_depth + (w * 2,)
                layers = []
                for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
                    layers.append(nn.Linear(a, b))
                    if i < len(dims) - 2:
                        layers.append(nn.Tanh())
                est.to_freqs.append(nn.Sequential(nn.Sequential(*layers), nn.GLU(dim=-1)))
            self.mask_estimators.append(est)

    def forward(self, raw):  # raw [b, s, t]
        b, s, t = raw.shape
        window = torch.hann_window(self.n_fft)
        spec = torch.stft(raw.reshape(b * s, t), n_fft=self.n_fft, hop_length=self.hop,
                          win_length=self.n_fft, window=window, return_complex=True)
        spec = torch.view_as_real(spec)  # [b s, f, t, 2]
        nf, nt = spec.shape[1], spec.shape[2]
        spec = spec.reshape(b, s, nf, nt, 2).permute(0, 2, 1, 3, 4).reshape(b, nf * s, nt, 2)
        x = spec[:, self.freq_indices]  # [b, sel, t, 2]
        x = x.permute(0, 2, 1, 3).reshape(b, nt, -1)
        x = torch.stack([m(c) for m, c in zip(self.band_split.to_features,
                                              x.split(self.widths, dim=-1))], dim=-2)
        for time_t, freq_t in self.layers:
            nb = x.shape[2]
            y = x.permute(0, 2, 1, 3).reshape(b * nb, nt, -1)
            y = time_t(y)
            x = y.reshape(b, nb, nt, -1).permute(0, 2, 1, 3)
            y = freq_t(x.reshape(b * nt, nb, -1))
            x = y.reshape(b, nt, nb, -1)
        bands = x.unbind(dim=-2)
        masks = torch.stack([torch.cat([fn(band) for fn, band in zip(est.to_freqs, bands)], dim=-1)
                             for est in self.mask_estimators], dim=1)  # [b, n, t, sel*2]
        n = masks.shape[1]
        masks = masks.reshape(b, n, nt, -1, 2).permute(0, 1, 3, 2, 4)
        masks = torch.view_as_complex(masks.contiguous())
        cspec = torch.view_as_complex(spec.contiguous())  # [b, f s, t]
        summed = torch.zeros(b, n, nf * s, nt, dtype=cspec.dtype)
        index = self.freq_indices.view(1, 1, -1, 1).expand(b, n, -1, nt)
        summed = summed.scatter_add(2, index, masks)
        denom = self.num_bands_per_freq.repeat_interleave(s).view(-1, 1)
        out = cspec.unsqueeze(1) * (summed / denom.clamp(min=1e-8))
        out = out.reshape(b, n, nf, s, nt).permute(0, 1, 3, 2, 4).reshape(b * n * s, nf, nt)
        audio = torch.istft(out, n_fft=self.n_fft, hop_length=self.hop, win_length=self.n_fft,
                            window=window)
        audio = audio.reshape(b, n, s, -1)
        return audio[:, 0] if n == 1 else audio


def ref_demix(model, mix, chunk, num_overlap):
    """demix_track (utils.py) without autocast, one target stem."""
    C, N = chunk, num_overlap
    step = C // N
    fade = C // 10
    border = C - step
    padded = mix.shape[1] > 2 * border and border > 0
    if padded:
        mix = F.pad(mix.unsqueeze(0), (border, border), mode="reflect")[0]
    window_base = torch.ones(C)
    window_base[-fade:] *= torch.linspace(1, 0, fade)
    window_base[:fade] *= torch.linspace(0, 1, fade)
    total = mix.shape[1]
    result = torch.zeros((1,) + tuple(mix.shape))
    counter = torch.zeros((1,) + tuple(mix.shape))
    i = 0
    with torch.no_grad():
        while i < total:
            part = mix[:, i:i + C]
            length = part.shape[-1]
            if length < C:
                if length > C // 2 + 1:
                    part = F.pad(part.unsqueeze(0), (0, C - length), mode="reflect")[0]
                else:
                    part = F.pad(part, (0, C - length), mode="constant", value=0)
            x = model(part.unsqueeze(0))[0]
            window = window_base.clone()
            if i == 0:
                window[:fade] = 1
            elif i + C >= total:
                window[-fade:] = 1
            result[..., i:i + length] += x[..., :length] * window[..., :length]
            counter[..., i:i + length] += window[..., :length]
            i += step
    est = (result / counter).numpy()
    np.nan_to_num(est, copy=False, nan=0.0)
    if padded:
        est = est[..., border:-border]
    return torch.from_numpy(est[0])


def save(out, name, tensor, manifest):
    array = np.ascontiguousarray(tensor.detach().cpu().numpy().astype(np.float32))
    array.tofile(os.path.join(out, name + ".f32"))
    manifest[name] = list(array.shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--roformer-src", help="use the original MelBandRoformer / demix_track")
    p.add_argument("--site", action="append", default=[],
                   help="extra directory with einops / beartype / rotary_embedding_torch")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1234)
    torch.set_num_threads(4)
    chunk = 44100
    kwargs = dict(dim=32, depth=2, stereo=True, num_stems=1, time_transformer_depth=1,
                  freq_transformer_depth=1, num_bands=8, dim_head=16, heads=2,
                  attn_dropout=0.0, ff_dropout=0.0, flash_attn=False, dim_freqs_in=1025,
                  sample_rate=44100, stft_n_fft=2048, stft_hop_length=441,
                  stft_win_length=2048, stft_normalized=False, mask_estimator_depth=2)
    demix = None
    if args.roformer_src:
        sys.path.extend(os.path.abspath(s) for s in args.site)
        librosa = types.ModuleType("librosa")
        librosa.filters = types.ModuleType("librosa.filters")
        librosa.filters.mel = librosa_mel
        sys.modules["librosa"] = librosa
        sys.modules["librosa.filters"] = librosa.filters
        sys.path.insert(0, os.path.abspath(args.roformer_src))
        from models.mel_band_roformer.mel_band_roformer import MelBandRoformer
        from utils import demix_track
        model = MelBandRoformer(**kwargs)

        def demix(m, x, c, n):
            cfg = types.SimpleNamespace(
                inference=types.SimpleNamespace(chunk_size=c, num_overlap=n),
                training=types.SimpleNamespace(target_instrument="vocals",
                                               instruments=["vocals", "other"]))
            res, _ = demix_track(cfg, m, x, torch.device("cpu"))
            return torch.from_numpy(res["vocals"])
    else:
        model = RefMelBandRoformer(**kwargs)
        demix = ref_demix
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "rotary" in name:
                continue
            if name.endswith("gamma"):
                param.copy_(1.0 + 0.2 * torch.randn_like(param))
            elif param.ndim == 2:
                param.copy_(torch.randn_like(param) / math.sqrt(param.shape[1]))
            else:
                param.copy_(0.1 * torch.randn_like(param))
    model.eval()
    ckpt = os.path.join(args.out, "tiny.ckpt")
    torch.save(model.state_dict(), ckpt)
    converter = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                             "tools", "separate", "melband_ckpt_to_safetensors.py")
    subprocess.check_call([sys.executable, "-I", converter, ckpt,
                           os.path.join(args.out, "tiny.safetensors"),
                           "--chunk-size", str(chunk), "--num-overlap", "2"])

    def signal(samples, seed):
        g = torch.Generator().manual_seed(seed)
        t = torch.arange(samples, dtype=torch.float64) / 44100.0
        left = 0.3 * torch.sin(2 * np.pi * 220.0 * t) + 0.2 * torch.sin(2 * np.pi * 3310.0 * t)
        right = 0.25 * torch.sin(2 * np.pi * 440.0 * t + 0.3) + 0.1 * torch.sin(2 * np.pi * 97.0 * t)
        x = torch.stack([left, right]).float()
        return x + 0.05 * torch.randn(x.shape, generator=g)

    manifest = {"chunk_size": chunk, "num_overlap": 2,
                "reference": "original" if args.roformer_src else "transcription"}
    x1 = signal(chunk, 1)
    save(args.out, "forward_in", x1, manifest)
    with torch.no_grad():
        y1 = model(x1.unsqueeze(0))[0]
        spec = torch.stft(x1[0], n_fft=2048, hop_length=441, win_length=2048,
                          window=torch.hann_window(2048), return_complex=True)
        back = torch.istft(spec, n_fft=2048, hop_length=441, win_length=2048,
                           window=torch.hann_window(2048))
    save(args.out, "forward_out", y1, manifest)
    save(args.out, "stft_ch0", torch.view_as_real(spec.transpose(0, 1).contiguous()), manifest)
    save(args.out, "istft_ch0", back, manifest)
    manifest["freq_indices"] = model.freq_indices.tolist()
    for name, samples, seed in (("long", 101430, 2), ("short", 30870, 3)):
        x = signal(samples, seed)
        y = demix(model, x, chunk, 2)
        save(args.out, name + "_in", x, manifest)
        save(args.out, name + "_out", y, manifest)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("fixtures in", args.out)


if __name__ == "__main__":
    main()
