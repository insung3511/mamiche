"""Low-noise metric: how far each quantized model is from the bf16 base.

For fixed texts (model's own no-think answers on train problems), compute per-token
KL(p_bf16 || p_quant) and top-1 agreement. Permutation edits are function-preserving
in bf16, so any change here is quantization error alone.
  python quant_fidelity.py runs/step2_edge_r1/workspace
"""
import json
import sys
from pathlib import Path

import mlx.core as mx

from wsp import ROOT, load_variant, write_json

ws = Path(sys.argv[1])
N, MAXLEN = 40, 640
raw = [json.loads(l) for l in open(ROOT / "data/selfdistill/raw.jsonl")][:N]

ref, tok = load_variant("base", None)
seqs = []
for r in raw:
    ids = tok.apply_chat_template([{"role": "user", "content": r["question"]}],
                                  add_generation_prompt=True, enable_thinking=False)
    seqs.append((ids + tok.encode(r["output"], add_special_tokens=False))[:MAXLEN])

conds = {}
for bits in (8, 4):
    conds[f"base_q{bits}"] = load_variant("base", bits)[0]
    conds[f"astra_q{bits}"] = load_variant("base", bits, extra_weights=ws / "edit.safetensors")[0]
    conds[f"randperm_q{bits}"] = load_variant("base", bits, extra_weights=ws / "random_control.safetensors")[0]
conds["astra_bf16"] = load_variant("base", None, extra_weights=ws / "edit.safetensors")[0]

acc = {k: {"kl": 0.0, "agree": 0, "n": 0} for k in conds}
for s in seqs:
    x = mx.array(s)[None]
    lp_ref = (lambda z: z - mx.logsumexp(z, axis=-1, keepdims=True))(ref(x)[0].astype(mx.float32))
    top_ref = mx.argmax(lp_ref, axis=-1)
    p_ref = mx.exp(lp_ref)
    for k, m in conds.items():
        lp = (lambda z: z - mx.logsumexp(z, axis=-1, keepdims=True))(m(x)[0].astype(mx.float32))
        kl = mx.sum(p_ref * (lp_ref - lp), axis=-1)
        acc[k]["kl"] += mx.sum(kl).item()
        acc[k]["agree"] += mx.sum(mx.argmax(lp, axis=-1) == top_ref).item()
        acc[k]["n"] += len(s)
    mx.clear_cache()

res = {k: {"mean_kl": round(v["kl"] / v["n"], 6), "top1_agree": round(v["agree"] / v["n"], 5),
           "tokens": v["n"]} for k, v in acc.items()}
for k, v in res.items():
    print(k, v)
write_json(ROOT / "results" / "quant_fidelity_step2_edge_r1.json", res)
