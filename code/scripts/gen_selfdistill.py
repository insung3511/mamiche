"""Self-distillation data (STaR-style rejection sampling).

Sample the base model (no-think) on GSM8K *train* problems, keep only its own
correct outputs, and write them as LoRA chat data. Checkpoints after every batch
so it can resume.
  python gen_selfdistill.py --bits 8 --n 1000
"""
import argparse
import json
import random
import time

import mlx.core as mx
from mlx_lm import batch_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from wsp import CFG, ROOT, load_variant

E = CFG["eval"]
p = argparse.ArgumentParser()
p.add_argument("--bits", type=int, default=8)
p.add_argument("--n", type=int, default=1000)
p.add_argument("--max-tokens", type=int, default=2048)
p.add_argument("--batch", type=int, default=16)
a = p.parse_args()

out_dir = ROOT / "data" / "selfdistill"
out_dir.mkdir(parents=True, exist_ok=True)
raw_path = out_dir / "raw.jsonl"
done = {json.loads(l)["idx"] for l in open(raw_path)} if raw_path.exists() else set()

rows = [json.loads(l) for l in open(ROOT / "data" / "gsm8k_train.jsonl")]
idx = list(range(len(rows)))
random.Random(1).shuffle(idx)
todo = [i for i in idx[: a.n] if i not in done]


def gold(ans):
    return float(ans.split("####")[-1].strip().replace(",", ""))


import re  # noqa: E402


def pred(text):
    boxes = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if not boxes:
        return None
    s = boxes[-1].replace(",", "").replace("$", "").replace("\\%", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"\\text\{[^}]*\}", "", s))
    return float(m[-1]) if m else None


model, tok = load_variant("base", a.bits or None)
S = E["sampling"]
sampler = make_sampler(temp=S["temperature"], top_p=S["top_p"], top_k=S["top_k"])
procs = make_logits_processors(presence_penalty=S["presence_penalty"],
                               presence_context_size=a.max_tokens)
t0 = time.time()
with open(raw_path, "a") as f:
    for b in range(0, len(todo), a.batch):
        chunk = todo[b: b + a.batch]
        qs = [rows[i]["question"] + E["prompt_suffix"] for i in chunk]
        prompts = [tok.apply_chat_template([{"role": "user", "content": q}],
                                           add_generation_prompt=True, enable_thinking=False) for q in qs]
        r = batch_generate(model, tok, prompts, max_tokens=a.max_tokens, sampler=sampler,
                           logits_processors=procs, return_token_ids=True)
        for i, q, text, ids in zip(chunk, qs, r.texts, r.token_ids):
            pv, gv = pred(text), gold(rows[i]["answer"])
            ok = pv is not None and abs(pv - gv) < 1e-6 and len(ids) < a.max_tokens
            f.write(json.dumps({"idx": i, "question": q, "output": text, "tokens": len(ids),
                                "correct": ok}, ensure_ascii=False) + "\n")
        f.flush()
        n_done = len(done) + b + len(chunk)
        print(f"{n_done}/{a.n} {time.time() - t0:.0f}s", flush=True)

# Build LoRA data from correct samples
raw = [json.loads(l) for l in open(raw_path)]
good = [x for x in raw if x["correct"]]
random.Random(0).shuffle(good)
fmt = lambda x: json.dumps({"messages": [{"role": "user", "content": x["question"]},
                                         {"role": "assistant", "content": x["output"]}]}, ensure_ascii=False)
nv = max(20, len(good) // 20)
(out_dir / "valid.jsonl").write_text("\n".join(fmt(x) for x in good[:nv]))
(out_dir / "train.jsonl").write_text("\n".join(fmt(x) for x in good[nv:]))
print(f"kept {len(good)}/{len(raw)} correct; train {len(good) - nv}, valid {nv}")
