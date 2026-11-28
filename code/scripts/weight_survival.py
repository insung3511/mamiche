"""Weight-level check: does the edit delta survive quantization?

For each edited tensor and bit width, compare dQ = deq(Q(edited)) - deq(Q(base))
with the true delta = edited - base. Also reports the size of plain
quantization noise on the same entries, for scale.
"""
import mlx.core as mx
import mlx.nn as nn

from wsp import CFG, ROOT, _get_linear, edit_deltas, load_edit, write_json
from mlx_lm import load

gs = CFG["quant"]["group_size"]
model, _ = load(CFG["base_model"])
deltas = edit_deltas(model)
edits = load_edit()


def qdq(w, bits):
    q, s, b = mx.quantize(w, group_size=gs, bits=bits)
    return mx.dequantize(q, s, b, group_size=gs, bits=bits).astype(mx.float32)


rows = []
for name, delta in deltas.items():
    w_base = _get_linear(model, name).weight
    w_edit = edits[name]
    nz_rows = int((mx.linalg.norm(delta, axis=1) > 0).sum().item())
    nz_cols = int((mx.linalg.norm(delta, axis=0) > 0).sum().item())
    dn = mx.linalg.norm(delta).item()
    for bits in (8, 4):
        dq = qdq(w_edit, bits) - qdq(w_base, bits)
        cos = (mx.sum(dq * delta) / (mx.linalg.norm(dq) * mx.linalg.norm(delta))).item()
        # component of dQ along the true delta / |delta|  (1.0 = fully kept)
        kept = (mx.sum(dq * delta) / (dn ** 2)).item()
        qnoise = mx.linalg.norm(qdq(w_base, bits) - w_base.astype(mx.float32)).item()
        rows.append(dict(tensor=name.split("model.")[-1], bits=bits,
                         delta_norm=round(dn, 4), nonzero_rows=nz_rows, nonzero_cols=nz_cols,
                         dq_norm=round(mx.linalg.norm(dq).item(), 4),
                         cos_dq_delta=round(cos, 4), kept_fraction=round(kept, 4),
                         quant_noise_norm_whole_tensor=round(qnoise, 4)))
        print(rows[-1])

write_json(ROOT / "results" / "weight_survival.json", rows)
