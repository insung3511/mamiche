"""GSM8K eval for one condition. Example:
  python eval_gsm8k.py --variant edited --bits 4
  python eval_gsm8k.py --variant base --bits 4 --no-think
"""
import argparse
import json
import random
import re
import time

import mlx.core as mx
from mlx_lm import batch_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from wsp import CFG, ROOT, load_variant, write_json

E = CFG["eval"]
p = argparse.ArgumentParser()
p.add_argument("--variant", default="base", choices=["base", "edited", "random"])
p.add_argument("--bits", type=int, default=4, help="0 = bf16")
p.add_argument("--no-think", action="store_true")
p.add_argument("--n", type=int, default=E["n_problems"])
p.add_argument("--max-tokens", type=int, default=E["max_tokens"])
p.add_argument("--batch", type=int, default=E["batch_size"])
p.add_argument("--seed", type=int, default=E["seed"])
p.add_argument("--tag", default="")
p.add_argument("--think-budget", type=int, default=0,
               help="budget forcing: think at most K tokens, then force </think> and answer")
p.add_argument("--answer-tokens", type=int, default=1024)
p.add_argument("--weights", help="replacement tensors (HF names), e.g. an agent edit")
p.add_argument("--model-path", help="load a pre-quantized MLX model dir (e.g. GPTQ/AWQ baseline)")
p.add_argument("--adapter", help="LoRA adapter dir, fused before quantization")
a = p.parse_args()

lab = a.variant + ("+lora" if a.adapter else "")
mode = 'nothink' if a.no_think else (f'force{a.think_budget}' if a.think_budget else 'think')
name = f"{lab}_{'bf16' if a.bits == 0 else f'q{a.bits}'}_{mode}_{a.max_tokens}{a.tag}"
out_dir = ROOT / "results" / "gsm8k"
out_dir.mkdir(parents=True, exist_ok=True)

probs = [json.loads(l) for l in open(ROOT / "data" / "gsm8k_test.jsonl")]
idx = list(range(len(probs)))
random.Random(E["seed"]).shuffle(idx)
probs = [probs[i] | {"idx": i} for i in idx[: a.n]]


def gold(ans):
    return float(ans.split("####")[-1].strip().replace(",", ""))


def pred(text):
    boxes = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if not boxes:
        return None
    s = boxes[-1].replace(",", "").replace("$", "").replace("\\%", "").strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


mx.random.seed(a.seed)
if a.model_path:
    from mlx_lm import load as _load
    model, tok = _load(a.model_path)
else:
    model, tok = load_variant(a.variant, a.bits or None, seed=a.seed, adapter=a.adapter, extra_weights=a.weights)
FORCE = tok.encode("\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>\n\n", add_special_tokens=False)
S = E["sampling"]
sampler = make_sampler(temp=S["temperature"], top_p=S["top_p"], top_k=S["top_k"])
# vLLM presence penalty covers the whole output; mirror that with a full-length window.
procs = make_logits_processors(presence_penalty=S["presence_penalty"],
                               presence_context_size=a.max_tokens)

prompts = [tok.apply_chat_template(
    [{"role": "user", "content": q["question"] + E["prompt_suffix"]}],
    add_generation_prompt=True, enable_thinking=not a.no_think) for q in probs]

BUDGETS = [k for k in (1024, 2048, 4096, 8192) if k <= a.max_tokens]
records, t0, gen_tokens = [], time.time(), 0
mx.reset_peak_memory()
for b in range(0, len(prompts), a.batch):
    chunk = prompts[b: b + a.batch]
    if a.think_budget:
        r1 = batch_generate(model, tok, chunk, max_tokens=a.think_budget, sampler=sampler,
                            logits_processors=procs, return_token_ids=True)
        ids1 = [list(x) for x in r1.token_ids]
        need = [j for j, t in enumerate(r1.texts) if "</think>" not in t and len(ids1[j]) >= a.think_budget]
        forced_ids = {}
        if need:
            r2 = batch_generate(model, tok, [chunk[j] + ids1[j] + FORCE for j in need],
                                max_tokens=a.answer_tokens, sampler=sampler,
                                logits_processors=procs, return_token_ids=True)
            for j, x in zip(need, r2.token_ids):
                forced_ids[j] = FORCE + list(x)
        all_ids = [ids1[j] + forced_ids.get(j, []) for j in range(len(chunk))]
        texts = [tok.decode(x) for x in all_ids]
    else:
        resp = batch_generate(model, tok, chunk, max_tokens=a.max_tokens, sampler=sampler,
                              logits_processors=procs, return_token_ids=True)
        texts = resp.texts
        all_ids = [list(x) for x in resp.token_ids]
    for j, text in enumerate(texts):
        q = probs[b + j]
        ids = all_ids[j]
        ntok = len(ids)
        gen_tokens += ntok
        pv, gv = pred(text), gold(q["answer"])
        # accuracy under a smaller hard budget k = answer already present in first k tokens
        at_k = {}
        for k in BUDGETS:
            pk = pv if ntok <= k else pred(tok.decode(ids[:k]))
            at_k[k] = pk is not None and abs(pk - gv) < 1e-6
        records.append(dict(idx=q["idx"], gold=gv, pred=pv,
                            correct=pv is not None and abs(pv - gv) < 1e-6,
                            tokens=ntok, hit_limit=(pv is None) if a.think_budget else ntok >= a.max_tokens,
                            correct_at=at_k, text=text))
    done = len(records)
    acc = sum(r["correct"] for r in records) / done
    print(f"[{name}] {done}/{len(prompts)} acc={acc:.3f} {time.time() - t0:.0f}s", flush=True)

secs = time.time() - t0
n = len(records)
summary = dict(condition=name, think_budget=a.think_budget, adapter=a.adapter, variant=a.variant, bits=a.bits or 16, thinking=not a.no_think,
               max_tokens=a.max_tokens, n=n,
               acc_at_budget={k: round(sum(r["correct_at"][k] for r in records) / n, 4) for k in BUDGETS},
               finished_within={k: round(sum(r["tokens"] < k for r in records) / n, 4) for k in BUDGETS},
               acc=round(sum(r["correct"] for r in records) / n, 4),
               hit_limit=round(sum(r["hit_limit"] for r in records) / n, 4),
               no_answer=round(sum(r["pred"] is None for r in records) / n, 4),
               mean_tokens=round(gen_tokens / n, 1), seconds=round(secs),
               tok_per_s=round(gen_tokens / secs, 1),
               peak_mem_gb=round(mx.get_peak_memory() / 1e9, 2), sampling=S, seed=a.seed)
print(summary)
write_json(out_dir / f"{name}.summary.json", summary)
with open(out_dir / f"{name}.jsonl", "w") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
