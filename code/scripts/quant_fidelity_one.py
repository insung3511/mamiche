"""Held-out fidelity (raw[:40], same texts as quant_fidelity.py) for one edit at 4/8-bit and bf16.
  python quant_fidelity_one.py <edit.safetensors>"""
import json
import sys

import mlx.core as mx

from wsp import ROOT, load_variant, write_json

E = sys.argv[1]
raw = [json.loads(l) for l in open(ROOT / "data/selfdistill/raw.jsonl")][:40]
ref, tok = load_variant("base", None)
seqs = [(tok.apply_chat_template([{"role": "user", "content": r["question"]}], add_generation_prompt=True,
                                 enable_thinking=False) + tok.encode(r["output"], add_special_tokens=False))[:640]
        for r in raw]
lsm = lambda z: z - mx.logsumexp(z, axis=-1, keepdims=True)
res = {}
for name, bits in [("edit_q4", 4), ("edit_q8", 8), ("edit_bf16", None)]:
    m = load_variant("base", bits, extra_weights=E)[0]
    kl, ag, n = 0.0, 0, 0
    for s in seqs:
        x = mx.array(s)[None]
        lr, lq = lsm(ref(x)[0].astype(mx.float32)), lsm(m(x)[0].astype(mx.float32))
        kl += mx.sum(mx.sum(mx.exp(lr) * (lr - lq), -1)).item()
        ag += mx.sum(mx.argmax(lq, -1) == mx.argmax(lr, -1)).item()
        n += len(s)
    res[name] = {"mean_kl": round(kl / n, 6), "top1_agree": round(ag / n, 5)}
    print(name, res[name])
    del m
    mx.clear_cache()
write_json(ROOT / "results" / f"quant_fidelity_heldout_{E.split('/')[-3]}.json", res)
