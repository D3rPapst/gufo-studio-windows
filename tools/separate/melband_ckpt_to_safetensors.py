#!/usr/bin/env python3
"""Convert a Mel-Band RoFormer checkpoint (PyTorch .ckpt / .pth state dict,
for example MelBandRoformer.ckpt of huggingface.co/KimberleyJSN/melbandroformer,
MIT) into the FP32 safetensors file `gufo serve separate` loads.

Standard library only: the pickle is read with a restricted unpickler that
knows the handful of globals a state dict uses (OrderedDict, the tensor
rebuild function and the storage types) and refuses everything else, so no
code from the checkpoint runs. Tensors are streamed from the zip archive one
by one; peak memory is the largest tensor, not the checkpoint.

The architecture is read from the tensor shapes (dim, depth, heads, bands,
mask estimator depth, stereo); what the shapes do not carry (sample rate,
STFT, chunking, the target stem) defaults to the vocals model of
KimberleyJensen/Mel-Band-Roformer-Vocal-Model (configs/config_vocals_
mel_band_roformer.yaml) and can be overridden on the command line. The
result keeps the original tensor names and carries the configuration as JSON
in the safetensors metadata (`config`).

  python -I melband_ckpt_to_safetensors.py MelBandRoformer.ckpt \
      melband-roformer-vocals.safetensors

Written with AI assistance (Claude Code).
"""

import argparse
import json
import pickle
import re
import struct
import sys
import zipfile


class StorageRef:
    def __init__(self, dtype, key, numel):
        self.dtype = dtype
        self.key = key
        self.numel = numel


class TensorRef:
    def __init__(self, storage, offset, size, stride):
        self.storage = storage
        self.offset = offset
        self.size = tuple(size)
        self.stride = tuple(stride)


class StorageType:
    def __init__(self, name):
        self.name = name


_STORAGE_BYTES = {"FloatStorage": ("F32", 4)}


def _rebuild_tensor_v2(storage, storage_offset, size, stride, *args):
    return TensorRef(storage, storage_offset, size, stride)


def _rebuild_parameter(data, requires_grad, backward_hooks, *args):
    return data


class _OrderedDict(dict):
    pass


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return _OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "torch" and name.endswith("Storage"):
            return StorageType(name)
        raise pickle.UnpicklingError(
            "refusing global %s.%s in the checkpoint" % (module, name))

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError("unexpected persistent id %r" % (pid,))
        storage_type, key, _location, numel = pid[1], pid[2], pid[3], pid[4]
        if not isinstance(storage_type, StorageType):
            raise pickle.UnpicklingError("bad storage type")
        return StorageRef(storage_type.name, str(key), int(numel))


def load_state_dict(archive):
    pkl = [n for n in archive.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
    if len(pkl) != 1:
        sys.exit("not a PyTorch zip checkpoint (no single data.pkl)")
    prefix = pkl[0][: -len("data.pkl")]
    with archive.open(pkl[0]) as f:
        obj = RestrictedUnpickler(f).load()
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        sys.exit("the checkpoint holds no state dict")
    tensors = {}
    for name, value in obj.items():
        if isinstance(value, TensorRef):
            tensors[name[len("module."):] if name.startswith("module.") else name] = value
    return prefix, tensors


def contiguous(t):
    expect = 1
    for size, stride in reversed(list(zip(t.size, t.stride))):
        if size != 1 and stride != expect:
            return False
        expect *= size
    return True


def count(prefix_re, names):
    found = set()
    for n in names:
        m = re.match(prefix_re, n)
        if m:
            found.add(int(m.group(1)))
    return len(found)


def infer_config(t, args):
    names = list(t)
    feat0 = t["band_split.to_features.0.1.weight"].size  # [dim, dim_in]
    dim = feat0[0]
    depth = count(r"layers\.(\d+)\.0\.", names)
    time_depth = count(r"layers\.0\.0\.layers\.(\d+)\.", names)
    freq_depth = count(r"layers\.0\.1\.layers\.(\d+)\.", names)
    heads = t["layers.0.0.layers.0.0.to_gates.weight"].size[0]
    qkv = t["layers.0.0.layers.0.0.to_qkv.weight"].size[0]
    dim_head = qkv // 3 // heads
    ff_inner = t["layers.0.0.layers.0.1.net.1.weight"].size[0]
    bands = count(r"band_split\.to_features\.(\d+)\.", names)
    stems = count(r"mask_estimators\.(\d+)\.", names)
    linears = count(r"mask_estimators\.0\.to_freqs\.0\.0\.(\d+)\.weight", names)
    hidden = t["mask_estimators.0.to_freqs.0.0.0.weight"].size[0]
    if any(n.startswith("final_norm") or "linear_attn" in n for n in names):
        sys.exit("unsupported variant (final norm / linear attention)")
    return {
        "architecture": "mel_band_roformer",
        "dim": dim,
        "depth": depth,
        "time_transformer_depth": time_depth,
        "freq_transformer_depth": freq_depth,
        "heads": heads,
        "dim_head": dim_head,
        "ff_mult": ff_inner // dim,
        "num_bands": bands,
        "num_stems": stems,
        "stereo": args.channels == 2,
        "mask_estimator_depth": linears - 1,
        "mlp_expansion_factor": hidden // dim,
        "sample_rate": args.sample_rate,
        "stft_n_fft": args.n_fft,
        "stft_hop_length": args.hop,
        "stft_win_length": args.n_fft,
        "dim_freqs_in": args.n_fft // 2 + 1,
        "chunk_size": args.chunk_size,
        "num_overlap": args.num_overlap,
        "target_instrument": args.target,
        "other_instrument": args.other,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("checkpoint")
    p.add_argument("output")
    p.add_argument("--sample-rate", type=int, default=44100)
    p.add_argument("--n-fft", type=int, default=2048)
    p.add_argument("--hop", type=int, default=441)
    p.add_argument("--channels", type=int, default=2, choices=[1, 2])
    p.add_argument("--chunk-size", type=int, default=352800)
    p.add_argument("--num-overlap", type=int, default=2)
    p.add_argument("--target", default="vocals")
    p.add_argument("--other", default="instrumental")
    args = p.parse_args()

    with zipfile.ZipFile(args.checkpoint) as archive:
        prefix, tensors = load_state_dict(archive)
        if "band_split.to_features.0.1.weight" not in tensors:
            sys.exit("no Mel-Band RoFormer tensors (band_split.to_features.*)")
        config = infer_config(tensors, args)
        header = {"__metadata__": {"format": "pt", "config": json.dumps(config, sort_keys=True),
                                   "source": args.checkpoint.replace("\\", "/").split("/")[-1]}}
        offset = 0
        order = sorted(tensors)
        for name in order:
            t = tensors[name]
            if t.storage.dtype not in _STORAGE_BYTES:
                sys.exit("%s: storage %s is not supported (FP32 only)" % (name, t.storage.dtype))
            if not contiguous(t):
                sys.exit("%s: not contiguous" % name)
            numel = 1
            for s in t.size:
                numel *= s
            if t.offset + numel > t.storage.numel:
                sys.exit("%s: outside its storage" % name)
            nbytes = numel * 4
            header[name] = {"dtype": "F32", "shape": list(t.size),
                            "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
        text = json.dumps(header, separators=(",", ":")).encode("utf-8")
        text += b" " * ((8 - len(text) % 8) % 8)
        cache_key, cache = None, b""
        with open(args.output, "wb") as out:
            out.write(struct.pack("<Q", len(text)))
            out.write(text)
            for name in order:
                t = tensors[name]
                if t.storage.key != cache_key:
                    cache = archive.read(prefix + "data/" + t.storage.key)
                    cache_key = t.storage.key
                numel = 1
                for s in t.size:
                    numel *= s
                chunk = cache[t.offset * 4:(t.offset + numel) * 4]
                if len(chunk) != numel * 4:
                    sys.exit("%s: truncated storage" % name)
                if sys.byteorder != "little":
                    sys.exit("big-endian hosts are not supported")
                out.write(chunk)
    print("%d tensors, %.1f MB, config %s" % (len(tensors), offset / 1e6, json.dumps(config, sort_keys=True)))


if __name__ == "__main__":
    main()
