"""Data-driven 4-bit baselines (MLX built-in GPTQ / AWQ) for comparison with Astra's data-free edit.

Calibration: local texts only (model's own no-think answers to GSM8K train problems,
selfdistill raw[200:328]); disjoint from Astra's feedback texts (raw[100:140]) and
the held-out fidelity texts (raw[:40]). In-domain calibration makes these baselines
strong, so the comparison is conservative for Astra.

  python baseline_quant.py gptq
  python baseline_quant.py awq      # MLP-only scale configs (Astra edited MLPs only)
Saves the quantized model to results/baselines/<method>_q4 and prints held-out KL.
"""
import json
import sys

import mlx.core as mx

from wsp import CFG, ROOT, load_variant, write_json
from mlx_lm import load
from mlx_lm.utils import save

method = sys.argv[1]
BITS, GS = 4, CFG["quant"]["group_size"]
out = ROOT / "results" / "baselines" / f"{method}_q4"

mx.random.seed(0)
model, tok, config = load(CFG["base_model"], return_config=True)
raw = [json.loads(l) for l in open(ROOT / "data/selfdistill/raw.jsonl")][200:328]
seqs = []
for r in raw:
    ids = tok.apply_chat_template([{"role": "user", "content": r["question"]}],
                                  add_generation_prompt=True, enable_thinking=False)
    ids = ids + tok.encode(r["output"], add_special_tokens=False)
    if len(ids) >= 512:
        seqs.append(ids[:512])
if len(seqs) < 64:  # pad the set with shorter answers, left-truncated windows
    for r in raw:
        ids = tok.encode(r["question"] + "\n" + r["output"], add_special_tokens=False)
        if 256 <= len(ids) < 512 and len(seqs) < 128:
            seqs.append((ids * 2)[:512])
data = mx.array(seqs)
print("calibration", data.shape)

if method.startswith("gptq"):
    from mlx_lm.quant.gptq import gptq_quantize
    import mlx.nn as nn
    if method == "gptq_mlp":  # RTN everything except MLP projections, GPTQ only the MLPs (Astra's scope)
        nn.quantize(model, group_size=GS, bits=BITS,
                    class_predicate=lambda p, m: hasattr(m, "to_quantized") and ".mlp." not in p)
    model, config["quantization"] = gptq_quantize(model, data, BITS, GS, BITS, GS)
elif method == "awq":
    # MLX AWQ passes mask="causal"; Qwen3.5's linear-attention layers expect an array or None.
    from mlx_lm.models import qwen3_5 as q35
    _orig = q35.GatedDeltaNet.__call__
    q35.GatedDeltaNet.__call__ = lambda self, x, mask=None, cache=None: _orig(
        self, x, None if isinstance(mask, str) else mask, cache)
    from mlx_lm.quant.awq import AWQConfig, ScaleConfig, awq_quantize, update_config
    cfg = AWQConfig(embed="embed_tokens", lm_head="lm_head", no_clip=["q_proj", "k_proj"],
                    scale_configs=[ScaleConfig(prev="mlp.up_proj", layers=["mlp.down_proj"]),
                                   ScaleConfig(block="mlp", prev="post_attention_layernorm",
                                               layers=["gate_proj", "up_proj"])],
                    lm_key="language_model")
    awq_quantize(model, data, cfg, group_size=GS, bits=BITS, embed_group_size=GS, embed_bits=BITS)
    config = update_config(model, config)
else:
    sys.exit("method: gptq | gptq_mlp | awq")
mx.eval(model.parameters())
snap = next((ROOT / "hf_cache/hub/models--Qwen--Qwen3.5-0.8B/snapshots").iterdir())
save(str(out), str(snap), model, tok, config, donate_model=False)  # local src: no hub model-card fetch

# held-out fidelity (same texts as quant_fidelity_one.py)
ref, _ = load_variant("base", None)
hold = [json.loads(l) for l in open(ROOT / "data/selfdistill/raw.jsonl")][:40]
lsm = lambda z: z - mx.logsumexp(z, axis=-1, keepdims=True)
kl, ag, n = 0.0, 0, 0
for r in hold:
    s = (tok.apply_chat_template([{"role": "user", "content": r["question"]}], add_generation_prompt=True,
                                 enable_thinking=False) + tok.encode(r["output"], add_special_tokens=False))[:640]
    x = mx.array(s)[None]
    lr, lq = lsm(ref(x)[0].astype(mx.float32)), lsm(model(x)[0].astype(mx.float32))
    kl += mx.sum(mx.sum(mx.exp(lr) * (lr - lq), -1)).item()
    ag += mx.sum(mx.argmax(lq, -1) == mx.argmax(lr, -1)).item()
    n += len(s)
res = {"method": method, "mean_kl": round(kl / n, 6), "top1_agree": round(ag / n, 5), "tokens": n}
print(res)
write_json(ROOT / "results" / f"quant_fidelity_heldout_{method}_q4.json", res)
