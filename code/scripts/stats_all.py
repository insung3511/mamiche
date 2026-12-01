"""Recompute every accuracy comparison in the repository from the per-problem JSONL files.

Usage: python code/scripts/stats_all.py  (from the repository root; stdlib only)
Writes experiments/stats_all.json and prints a table.

Tests: exact two-sided sign test on discordant pairs (= exact McNemar). CIs: normal
approximation on paired differences. Pooled two-seed comparisons are also tested with a
problem-level sign-flip permutation test (the two seeds of one problem are not independent).
"""
import json, math, random
from math import comb
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "experiments"


def load(exp, cond):
    return {r["idx"]: r for r in map(json.loads, open(R / exp / "results/gsm8k" / f"{cond}.jsonl"))}


def sign_test(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def paired(a, b, key="correct"):
    ids = sorted(set(a) & set(b))
    d = [int(a[i][key]) - int(b[i][key]) for i in ids]
    n = len(d); m = sum(d) / n
    se = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1) / n)
    return {"n": n, "acc_a": round(sum(a[i][key] for i in ids) / n, 4), "acc_b": round(sum(b[i][key] for i in ids) / n, 4),
            "only_a": d.count(1), "only_b": d.count(-1), "p_sign": round(sign_test(d.count(1), d.count(-1)), 5),
            "diff_pts": round(100 * m, 1), "ci95_pts": [round(100 * (m - 1.96 * se), 1), round(100 * (m + 1.96 * se), 1)]}


def pooled(a0, a1, b0, b1, iters=20000):
    ids = sorted(a0)
    d = [(a0[i]["correct"] + a1[i]["correct"] - b0[i]["correct"] - b1[i]["correct"]) / 2 for i in ids]
    n = len(d); m = sum(d) / n
    se = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1) / n)
    rng = random.Random(0)
    hits = sum(abs(sum(v if rng.random() < .5 else -v for v in d) / n) >= abs(m) - 1e-12 for _ in range(iters))
    A = {(s, i): r for s, x in ((0, a0), (1, a1)) for i, r in x.items()}
    B = {(s, i): r for s, x in ((0, b0), (1, b1)) for i, r in x.items()}
    out = paired(A, B)
    out.update({"diff_pts": round(100 * m, 1), "ci95_pts_problem_level": [round(100 * (m - 1.96 * se), 1), round(100 * (m + 1.96 * se), 1)],
                "p_permutation_problem_level": round(hits / iters, 4)})
    out.pop("ci95_pts")
    return out


E0, E0b, EE, EQ, EB, EA = "exp1_step0", "exp1_step0b", "exp1_step2_edge", "exp1_step2_q4", "exp1_step2_baselines", "exp1_step2_q4acc"
C = [
    # (label, family, a, b, key)
    ("Step0: edited vs original, 4-bit thinking, n=50", "step0", (E0, "edited_q4_think_8192"), (E0, "base_q4_think_8192"), "correct"),
    ("Step0: edited vs original, bf16 thinking, n=50", "step0", (E0, "edited_bf16_think_8192"), (E0, "base_bf16_think_8192"), "correct"),
    ("Step0: edited vs random edit, 4-bit thinking, n=50", "step0", (E0, "edited_q4_think_8192"), (E0, "random_q4_think_8192"), "correct"),
    ("Step0: original no-think vs edited thinking, 4-bit, n=50", "step0", (E0, "base_q4_nothink_8192"), (E0, "edited_q4_think_8192"), "correct"),
    ("Step0b: edited vs original, 8-bit thinking, n=50", "step0b", (E0b, "edited_q8_think_8192"), (E0b, "base_q8_think_8192"), "correct"),
    ("Step0b: edited vs original, 4-bit no-think, n=50", "step0b", (E0b, "edited_q4_nothink_8192"), (E0, "base_q4_nothink_8192"), "correct"),
    ("Step0b: edited vs original, 8-bit no-think, n=50", "step0b", (E0b, "edited_q8_nothink_8192"), (E0b, "base_q8_nothink_8192"), "correct"),
    ("Step0b: original 8-bit vs 4-bit, no-think, n=50", "step0b", (E0b, "base_q8_nothink_8192"), (E0, "base_q4_nothink_8192"), "correct"),
    ("Step0b: edited vs original, 4-bit force2048, n=50", "step0b", (E0b, "edited_q4_force2048_8192"), (E0b, "base_q4_force2048_8192"), "correct"),
    ("Step0b: naive LoRA vs original, 4-bit no-think, n=50", "step0b", (E0b, "base+lora_q4_nothink_8192"), (E0, "base_q4_nothink_8192"), "correct"),
    ("Step0c: self-distill LoRA vs original, 8-bit no-think, n=50", "step0b", (E0b, "base+lora_q8_nothink_8192_sd"), (E0b, "base_q8_nothink_8192"), "correct"),
    ("Step2-edge: Astra perm vs original, 4-bit, n=50", "step2_edge", (EE, "base_q4_nothink_2048_astra"), (EE, "base_q4_nothink_2048_ref"), "correct"),
    ("Step2-edge: Astra perm vs random perm, 4-bit, n=50", "step2_edge", (EE, "base_q4_nothink_2048_astra"), (EE, "base_q4_nothink_2048_astra_random"), "correct"),
    ("Step2-edge: Astra perm vs original, 8-bit, n=50", "step2_edge", (EE, "base_q8_nothink_2048_astra"), (EE, "base_q8_nothink_2048_ref"), "correct"),
    ("Step2-q4: Astra KL edit vs original, 4-bit, n=50", "step2_q4", (EQ, "base_q4_nothink_2048_astraq4"), (EE, "base_q4_nothink_2048_ref"), "correct"),
    ("Step2-q4: Astra KL edit vs original, 4-bit, n=200", "step2_q4", (EQ, "base_q4_nothink_2048_astraq4_n200"), (EQ, "base_q4_nothink_2048_n200"), "correct"),
    ("Step2-q4: token-limit hits, Astra KL edit vs original, n=200", "step2_q4", (EQ, "base_q4_nothink_2048_astraq4_n200"), (EQ, "base_q4_nothink_2048_n200"), "hit_limit"),
    ("Baselines: Astra KL edit vs original 4-bit, n=300", "baselines", (EB, "base_q4_nothink_2048_astraq4_n300"), (EB, "base_q4_nothink_2048_n300"), "correct"),
    ("Baselines: AWQ vs original 4-bit, n=300", "baselines", (EB, "base_q4_nothink_2048_awq_n300"), (EB, "base_q4_nothink_2048_n300"), "correct"),
    ("Baselines: GPTQ-MLP vs original 4-bit, n=300", "baselines", (EB, "base_q4_nothink_2048_gptqmlp_n300"), (EB, "base_q4_nothink_2048_n300"), "correct"),
    ("Baselines: original 8-bit vs 4-bit, n=300", "baselines", (EB, "base_q8_nothink_2048_n300"), (EB, "base_q4_nothink_2048_n300"), "correct"),
    ("Baselines: token-limit hits, Astra KL edit vs original, n=300", "baselines", (EB, "base_q4_nothink_2048_astraq4_n300"), (EB, "base_q4_nothink_2048_n300"), "hit_limit"),
    ("Baselines: token-limit hits, GPTQ-MLP vs original, n=300", "baselines", (EB, "base_q4_nothink_2048_gptqmlp_n300"), (EB, "base_q4_nothink_2048_n300"), "hit_limit"),
    ("q4acc: Astra acc edit vs original, seed 0, n=300", "q4acc", (EA, "base_q4_nothink_2048_astraacc_n300"), (EB, "base_q4_nothink_2048_n300"), "correct"),
    ("q4acc: Astra acc edit vs original, seed 1, n=300", "q4acc", (EA, "base_q4_nothink_2048_astraacc_n300_s1"), (EA, "base_q4_nothink_2048_n300_s1"), "correct"),
    ("q4acc: GPTQ-MLP vs original, seed 1, n=300", "q4acc", (EA, "base_q4_nothink_2048_gptqmlp_n300_s1"), (EA, "base_q4_nothink_2048_n300_s1"), "correct"),
    ("q4acc: Astra acc edit vs original, 8-bit, n=300", "q4acc", (EA, "base_q8_nothink_2048_astraacc_n300"), (EB, "base_q8_nothink_2048_n300"), "correct"),
    ("Same model, seed 0 vs seed 1: original 4-bit", "seed_noise", (EB, "base_q4_nothink_2048_n300"), (EA, "base_q4_nothink_2048_n300_s1"), "correct"),
    ("Same model, seed 0 vs seed 1: Astra acc edit", "seed_noise", (EA, "base_q4_nothink_2048_astraacc_n300"), (EA, "base_q4_nothink_2048_astraacc_n300_s1"), "correct"),
    ("Same model, seed 0 vs seed 1: GPTQ-MLP", "seed_noise", (EB, "base_q4_nothink_2048_gptqmlp_n300"), (EA, "base_q4_nothink_2048_gptqmlp_n300_s1"), "correct"),
]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = round(run, 5)
    return adj


out = {"pairwise": [], "pooled_two_seeds": {}}
for label, fam, a, b, key in C:
    r = paired(load(*a), load(*b), key); r.update({"label": label, "family": fam, "metric": key}); out["pairwise"].append(r)
# Holm correction over all accuracy tests except the seed-noise checks
acc = [r for r in out["pairwise"] if r["metric"] == "correct" and r["family"] != "seed_noise"]
for r, p in zip(acc, holm([r["p_sign"] for r in acc])):
    r["p_holm_all_accuracy_tests"] = p

s0 = {k: load(*v) for k, v in {
    "base0": (EB, "base_q4_nothink_2048_n300"), "base1": (EA, "base_q4_nothink_2048_n300_s1"),
    "astra0": (EA, "base_q4_nothink_2048_astraacc_n300"), "astra1": (EA, "base_q4_nothink_2048_astraacc_n300_s1"),
    "gptq0": (EB, "base_q4_nothink_2048_gptqmlp_n300"), "gptq1": (EA, "base_q4_nothink_2048_gptqmlp_n300_s1")}.items()}
for name, (x, y) in {"astra_acc_vs_original": ("astra", "base"), "gptq_mlp_vs_original": ("gptq", "base"), "gptq_mlp_vs_astra_acc": ("gptq", "astra")}.items():
    out["pooled_two_seeds"][name] = pooled(s0[x + "0"], s0[x + "1"], s0[y + "0"], s0[y + "1"])

(R / "stats_all.json").write_text(json.dumps(out, indent=1))
for r in out["pairwise"]:
    print(f"{r['label']:62s} {r['acc_a']:.3f} vs {r['acc_b']:.3f}  {r['only_a']:3d}/{r['only_b']:<3d} p={r['p_sign']:<8} holm={r.get('p_holm_all_accuracy_tests', '-')}")
for k, r in out["pooled_two_seeds"].items():
    print(k, r["diff_pts"], r["ci95_pts_problem_level"], "perm p =", r["p_permutation_problem_level"], "sign p =", r["p_sign"])
