"""CPU weight access for the agent (numpy only, works inside the Codex sandbox).

  from weights import list_tensors, load, save_edit
  list_tensors()                      # [(name, dtype, shape), ...] language-model tensors
  W = load("model.language_model.layers.15.mlp.down_proj.weight")   # np.float32
  save_edit({"model.language_model.layers.15.mlp.down_proj.weight": W2}, "/abs/path/edit.safetensors")

Base weights are read-only (Qwen/Qwen3.5-0.8B, bf16). save_edit writes full
replacement tensors in bf16, which forward.py --weights and the final eval accept.
"""
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_snap = next((ROOT / "hf_cache/hub/models--Qwen--Qwen3.5-0.8B/snapshots").iterdir())
BASE = _snap / "model.safetensors-00001-of-00001.safetensors"


def _header(path=BASE):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def list_tensors(prefix="model.language_model."):
    h, _ = _header()
    return [(k, v["dtype"], v["shape"]) for k, v in sorted(h.items())
            if k != "__metadata__" and k.startswith(prefix)]


def load(name, path=BASE):
    h, base = _header(path)
    m = h[name]
    s, e = m["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + s)
        raw = f.read(e - s)
    if m["dtype"] == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(m["shape"]).copy()
    return np.frombuffer(raw, dtype={"F32": np.float32, "F16": np.float16}[m["dtype"]]).reshape(m["shape"]).astype(np.float32)


def _to_bf16_bytes(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)  # round to nearest even
    return (u >> 16).astype(np.uint16).tobytes()


def save_edit(tensors, path):
    """tensors: {hf_name: np.ndarray (full replacement, same shape as base)}."""
    h, _ = _header()
    out, blobs, off = {}, [], 0
    for k, v in tensors.items():
        assert list(v.shape) == h[k]["shape"], (k, v.shape, h[k]["shape"])
        b = _to_bf16_bytes(v)
        out[k] = {"dtype": "BF16", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hb = json.dumps(out).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
    return path
