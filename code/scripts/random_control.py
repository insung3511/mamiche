"""Random control for an arbitrary edit: same tensors, same touched columns,
same per-column delta norm, random direction.
  python random_control.py <edit.safetensors> <out.safetensors> [seed]
"""
import sys

import numpy as np

from weights import load, save_edit, _header

src, dst = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
h, _ = _header(src)
out, stats = {}, []
for name in [k for k in h if k != "__metadata__"]:
    base, edit = load(name), load(name, path=src)
    d = edit - base
    col = np.linalg.norm(d, axis=0)
    r = rng.standard_normal(d.shape).astype(np.float32)
    r = r / np.linalg.norm(r, axis=0, keepdims=True) * col
    out[name] = base + np.where(col[None, :] > 0, r, 0)
    stats.append((name, int((d != 0).sum()), float(np.linalg.norm(d))))
save_edit(out, dst)
for s in stats:
    print(*s)
