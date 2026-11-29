"""Control for a channel-permutation edit: same layers, *random* permutation of
MLP intermediate channels (also function-preserving in exact arithmetic).
  python random_perm_control.py <edit.safetensors> <out.safetensors> [seed]
"""
import re
import sys

import numpy as np

from weights import _header, load, save_edit

src, dst = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
h, _ = _header(src)
layers = sorted({int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in h if k != "__metadata__"})
out = {}
for L in layers:
    pre = f"model.language_model.layers.{L}.mlp."
    up, gate, down = (load(pre + n + "_proj.weight") for n in ("up", "gate", "down"))
    order = rng.permutation(up.shape[0])
    out[pre + "up_proj.weight"], out[pre + "gate_proj.weight"] = up[order], gate[order]
    out[pre + "down_proj.weight"] = down[:, order]
save_edit(out, dst)
print("random permutation control, layers", layers)
