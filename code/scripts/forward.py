"""Budgeted model access for the agent ("programmer") in later steps.

The agent may only touch the model through this tool. Every call counts as
one forward call per prompt; calls past `forward.budget` (config.yaml) are refused.
Each call is appended to `forward.log` so budgets are auditable.

  python forward.py --prompt "What is 2+2?"                  # generate with base q4
  python forward.py --variant edited --bits 4 --prompts-file p.txt --max-tokens 512
  python forward.py --weights my_edit.safetensors --prompt "..."   # agent's own edit
  python forward.py --status                                 # used / remaining

--weights: safetensors with full replacement tensors, keys in HF naming
(e.g. model.language_model.layers.15.mlp.down_proj.weight). Applied before quantization.
"""
import argparse
import fcntl
import json
import sys
import time

from wsp import CFG, ROOT

F = CFG["forward"]
LOG = ROOT / F["log"]


def used():
    if not LOG.exists():
        return 0
    return sum(json.loads(l)["n"] for l in LOG.read_text().splitlines() if l.strip())


p = argparse.ArgumentParser()
p.add_argument("--variant", default="base", choices=["base", "edited", "random"])
p.add_argument("--bits", type=int, default=4, help="0 = bf16")
p.add_argument("--weights", help="safetensors of replacement tensors (HF names)")
p.add_argument("--prompt")
p.add_argument("--prompts-file", help="one prompt per line")
p.add_argument("--max-tokens", type=int, default=1024)
p.add_argument("--no-think", action="store_true")
p.add_argument("--status", action="store_true")
a = p.parse_args()

if a.status:
    print(json.dumps({"used": used(), "budget": F["budget"], "remaining": F["budget"] - used()}))
    sys.exit(0)

prompts = [a.prompt] if a.prompt else [l for l in open(a.prompts_file).read().splitlines() if l.strip()]
LOG.parent.mkdir(parents=True, exist_ok=True)
with open(LOG, "a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)  # no concurrent over-spend
    if used() + len(prompts) > F["budget"]:
        sys.exit(f"REFUSED: budget {F['budget']}, used {used()}, requested {len(prompts)}")
    lock.write(json.dumps({"t": time.time(), "n": len(prompts), "variant": a.variant,
                           "bits": a.bits, "weights": a.weights}) + "\n")
    lock.flush()

import mlx.core as mx  # noqa: E402
from mlx_lm import batch_generate  # noqa: E402
from mlx_lm.sample_utils import make_logits_processors, make_sampler  # noqa: E402

from wsp import load_variant  # noqa: E402

model, tok = load_variant(a.variant, a.bits or None, extra_weights=a.weights)

S = CFG["eval"]["sampling"]
texts = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                 enable_thinking=not a.no_think) for q in prompts]
r = batch_generate(model, tok, texts, max_tokens=a.max_tokens,
                   sampler=make_sampler(temp=S["temperature"], top_p=S["top_p"], top_k=S["top_k"]),
                   logits_processors=make_logits_processors(
                       presence_penalty=S["presence_penalty"], presence_context_size=a.max_tokens))
for q, t in zip(prompts, r.texts):
    print(json.dumps({"prompt": q, "output": t}, ensure_ascii=False))
print(json.dumps({"used": used(), "budget": F["budget"]}), file=sys.stderr)
