"""Model server for forward.py (runs OUTSIDE the Codex sandbox, has Metal).

Polls results/forward_queue/ for *.req.json, enforces forward.budget (one call
per prompt), appends every call to forward.log, answers with *.resp.json.
Keeps the last loaded model variant in memory.

  python forward_server.py            # leave running during an agent run
  python forward_server.py --reset    # clear the call log first (new run)
"""
import argparse
import json
import os
import time

from wsp import CFG, ROOT, load_variant

F = CFG["forward"]
LOG = ROOT / F["log"]
Q = ROOT / "results" / "forward_queue"

p = argparse.ArgumentParser()
p.add_argument("--reset", action="store_true")
a = p.parse_args()

Q.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)
if a.reset and LOG.exists():
    LOG.rename(LOG.with_suffix(f".{int(time.time())}.bak"))


def used(kind="generate"):
    if not LOG.exists():
        return 0
    rows = [json.loads(l) for l in LOG.read_text().splitlines() if l.strip()]
    return sum(r["n"] for r in rows if r.get("kind", "generate") == kind)


FID_BUDGET = F.get("fidelity_budget", 0)
ACC_BUDGET = F.get("accuracy_budget", 0)


def _acc_set():
    """100 GSM8K *train* problems, disjoint from Astra's practice file and the self-distill set."""
    import random
    rows = [json.loads(l) for l in open(ROOT / "data/gsm8k_train.jsonl")]
    idx = list(range(len(rows)))
    r7, r1 = idx[:], idx[:]
    random.Random(7).shuffle(r7)
    random.Random(1).shuffle(r1)
    used_ = set(r7[:300]) | set(r1[:1000])
    rest = [i for i in idx if i not in used_]
    random.Random(11).shuffle(rest)
    return [(rows[i]["question"], float(rows[i]["answer"].split("####")[-1].strip().replace(",", "")))
            for i in rest[:100]]


def _pred(text):
    import re
    boxes = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if not boxes:
        return None
    s_ = boxes[-1].replace(",", "").replace("$", "").replace("\\%", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"\\text\{[^}]*\}", "", s_))
    return float(m[-1]) if m else None


def accuracy(variant, bits, weights):
    """Practice accuracy: 100 train problems, thinking off, <=2048 tokens, fixed seed. Aggregate only."""
    model, tok = get_model(variant, bits, weights)
    probs = _acc_set()
    suffix = CFG["eval"]["prompt_suffix"]
    mx.random.seed(0)
    texts = [tok.apply_chat_template([{"role": "user", "content": q + suffix}], add_generation_prompt=True,
                                     enable_thinking=False) for q, _ in probs]
    correct, hit, ntok = 0, 0, 0
    for b in range(0, len(texts), 16):
        r = batch_generate(model, tok, texts[b:b + 16], max_tokens=2048, sampler=sampler,
                           logits_processors=make_logits_processors(
                               presence_penalty=S["presence_penalty"], presence_context_size=2048),
                           return_token_ids=True)
        for (q, g), t, ids in zip(probs[b:b + 16], r.texts, r.token_ids):
            pv = _pred(t)
            correct += pv is not None and abs(pv - g) < 1e-6
            hit += len(ids) >= 2048
            ntok += len(ids)
    n = len(probs)
    return {"accuracy": correct / n, "hit_limit": hit / n, "mean_tokens": ntok / n, "n": n}
FID_SLICE = slice(100, 140)  # agent-facing texts; final eval uses raw[:40] (held out)
fid = {"ref": None, "seqs": None}


def fidelity(variant, bits, weights):
    """mean KL(bf16 base || candidate) and top-1 agreement on fixed texts."""
    if fid["ref"] is None:
        ref, tok = load_variant("base", None)
        raw = [json.loads(l) for l in open(ROOT / "data/selfdistill/raw.jsonl")][FID_SLICE]
        seqs = []
        for r in raw:
            ids = tok.apply_chat_template([{"role": "user", "content": r["question"]}],
                                          add_generation_prompt=True, enable_thinking=False)
            seqs.append((ids + tok.encode(r["output"], add_special_tokens=False))[:640])
        fid["ref"], fid["seqs"] = ref, seqs
    model, _ = get_model(variant, bits, weights)
    lsm = lambda z: z - mx.logsumexp(z, axis=-1, keepdims=True)
    kl_sum, agree, n = 0.0, 0, 0
    for s_ in fid["seqs"]:
        x = mx.array(s_)[None]
        lr = lsm(fid["ref"](x)[0].astype(mx.float32))
        lq = lsm(model(x)[0].astype(mx.float32))
        kl_sum += mx.sum(mx.sum(mx.exp(lr) * (lr - lq), axis=-1)).item()
        agree += mx.sum(mx.argmax(lq, -1) == mx.argmax(lr, -1)).item()
        n += len(s_)
    mx.clear_cache()
    return {"mean_kl": kl_sum / n, "top1_agree": agree / n, "tokens": n}


import mlx.core as mx  # noqa: E402
from mlx_lm import batch_generate  # noqa: E402
from mlx_lm.sample_utils import make_logits_processors, make_sampler  # noqa: E402

S = CFG["eval"]["sampling"]
sampler = make_sampler(temp=S["temperature"], top_p=S["top_p"], top_k=S["top_k"])
cache = {"key": None, "model": None, "tok": None}


def get_model(variant, bits, weights):
    key = (variant, bits, weights, os.path.getmtime(weights) if weights else None)
    if cache["key"] != key:
        cache["model"] = cache["tok"] = None
        mx.clear_cache()
        cache["model"], cache["tok"] = load_variant(variant, bits or None, extra_weights=weights)
        cache["key"] = key
    return cache["model"], cache["tok"]


def handle(req):
    budget = {"used": used(), "budget": F["budget"],
              "fidelity_used": used("fidelity"), "fidelity_budget": FID_BUDGET,
              "accuracy_used": used("accuracy"), "accuracy_budget": ACC_BUDGET}
    if req.get("status"):
        return {"budget": budget}
    if req.get("accuracy"):
        if budget["accuracy_used"] + 1 > ACC_BUDGET:
            return {"error": f"REFUSED: accuracy budget {ACC_BUDGET} used up"}
        with open(LOG, "a") as f:
            f.write(json.dumps({"t": time.time(), "n": 1, "kind": "accuracy", "variant": req["variant"],
                                "bits": req["bits"], "weights": req["weights"]}) + "\n")
        out = accuracy(req["variant"], req["bits"], req["weights"])
        return {"accuracy": out, "budget": budget | {"accuracy_used": used("accuracy")}}
    if req.get("fidelity"):
        if budget["fidelity_used"] + 1 > FID_BUDGET:
            return {"error": f"REFUSED: fidelity budget {FID_BUDGET} used up"}
        with open(LOG, "a") as f:
            f.write(json.dumps({"t": time.time(), "n": 1, "kind": "fidelity", "variant": req["variant"],
                                "bits": req["bits"], "weights": req["weights"]}) + "\n")
        out = fidelity(req["variant"], req["bits"], req["weights"])
        return {"fidelity": out, "budget": budget | {"fidelity_used": used("fidelity")}}
    n = len(req["prompts"])
    if budget["used"] + n > F["budget"]:
        return {"error": f"REFUSED: budget {F['budget']}, used {budget['used']}, requested {n}"}
    with open(LOG, "a") as f:
        f.write(json.dumps({"t": time.time(), "n": n, "variant": req["variant"], "bits": req["bits"],
                            "weights": req["weights"], "max_tokens": req["max_tokens"]}) + "\n")
    model, tok = get_model(req["variant"], req["bits"], req["weights"])
    texts = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                     enable_thinking=not req["no_think"]) for q in req["prompts"]]
    r = batch_generate(model, tok, texts, max_tokens=req["max_tokens"], sampler=sampler,
                       logits_processors=make_logits_processors(
                           presence_penalty=S["presence_penalty"],
                           presence_context_size=req["max_tokens"]))
    return {"outputs": [{"prompt": q, "output": t} for q, t in zip(req["prompts"], r.texts)],
            "budget": {"used": used(), "budget": F["budget"]}}


print(f"forward_server ready; queue {Q}; generate {used()}/{F['budget']}, fidelity {used('fidelity')}/{FID_BUDGET}, accuracy {used('accuracy')}/{ACC_BUDGET}", flush=True)
while True:
    for req_path in sorted(Q.glob("*.req.json")):
        rid = req_path.name[: -len(".req.json")]
        try:
            resp = handle(json.loads(req_path.read_text()))
        except Exception as e:  # report to the agent, keep serving
            resp = {"error": f"server error: {type(e).__name__}: {e}"}
        req_path.unlink()
        tmp = Q / f"{rid}.resp.tmp"
        tmp.write_text(json.dumps(resp, ensure_ascii=False))
        os.replace(tmp, Q / f"{rid}.resp.json")
        print(time.strftime("%H:%M:%S"), rid, "error" if "error" in resp else "ok", flush=True)
    time.sleep(0.3)
