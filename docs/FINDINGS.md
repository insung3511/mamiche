# Findings so far and what they support (2026-12-01)

Author: INSUNG BAHK. This page consolidates every result from Experiment 1 (2026-11-27 – 2026-12-01) and checks which claims hold up statistically. All accuracy numbers were recomputed from the per-problem JSONL files with [`code/scripts/stats_all.py`](../code/scripts/stats_all.py) (stdlib only; output in [`experiments/stats_all.json`](../experiments/stats_all.json)). They match the per-step RESULTS files.

Setup common to all steps: Qwen3.5-0.8B on a MacBook Pro M1 (16GB), MLX 0.32.5 / mlx-lm 0.32.2, GSM8K test problems, model-card sampling (temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5), one sample per problem unless noted. Programmer: GPT-6 Astra through Codex CLI with a minimal harness; 689,428 tokens in total across all smoke tests and three runs ([`programmer_calls.json`](../experiments/programmer_calls.json)).

## Statistical method

- Paired comparisons on the same problems: exact two-sided sign test on discordant pairs (exact McNemar). 95% CIs from the paired differences.
- Two-seed pooled comparisons: problem-level sign-flip permutation test, because the two samples of one problem are not independent.
- Multiple comparisons: Experiment 1 contains 19 accuracy tests (excluding seed-noise checks). `stats_all.json` reports Holm-adjusted p-values over all of them. That correction is conservative, because many of those tests were exploratory and not pre-registered, but a result that survives it is safe to state.
- Held-out KL (fidelity) is a deterministic number for a fixed set of 40 texts (20,376 tokens). Only the mean was saved, so **no confidence interval exists for any KL number yet** (see "Open checks").

## 1. Claims that hold up

| # | Claim | Evidence | p (raw / Holm) |
|---|---|---|---|
| A | The public weight-space edit (RikiyaT) **keeps its effect after 4-bit and 8-bit quantization** (thinking mode, 8k budget) | 4-bit: 26% vs 6%, 10/0 discordant. 8-bit: 40% vs 16%, 12/0. Edited vs random edit of equal size at 4-bit: 26% vs 2%, 12/0. Weight level: >99% of the edit direction kept at 4-bit | 0.002 / 0.039; 0.0005 / 0.011; 0.0005 / 0.011 |
| B | **8-bit is much better than 4-bit** (round-to-nearest, group 64) for this model's reasoning, thinking off | n=300: 50.0% vs 36.7%, 66/26 | 4e-5 / 0.0009 |
| C | **GPTQ on the MLP layers raises 4-bit accuracy**, closing about 60% of the 4-bit → 8-bit gap | Two seeds × 300 problems: 44.7% vs 37.5%, +7.2 pts (CI +2.6 to +11.7). Same accuracy on both seeds | 0.003 (permutation) |
| D | **Astra's data-free edits did not improve 4-bit accuracy** (a null result with a usable bound) | KL-targeted edit, n=300: −0.3 pts (CI −6.4 to +5.8). Accuracy-targeted edit, 2 × 300: −0.7 pts (CI −5.1 to +3.8). Gains above ~4–6 points are ruled out | 1.0; 0.82 |
| E | **Naive LoRA on GSM8K gold solutions breaks the model** on the M1 setup | 2% vs 40%, 0/19 | <1e-5 / <1e-4 |
| F | The public edit **only matters with thinking on**. With thinking off, edited ≈ original | 4-bit 42% vs 40%; 8-bit 50% vs 56% (n=50, CI about ±12 pts) | 1.0; 0.66 |

C is a known method working as expected, not a contribution of this project. It matters as the bar Astra has to reach. D is the main negative finding of the project so far. F is a non-significant difference, so it means "no evidence of an effect at n=50", not "proven equal".

## 2. A real but not yet quantified result: Astra's 22% KL reduction

Astra, with only the weights and a KL feedback tool (15 calls, 112k tokens, no data, no gradients), built an activation-aware scaling + range-fitting edit for all 24 MLP layers. Held-out mean KL vs bf16 at 4-bit fell from 0.157 to 0.122 (−22%), top-1 agreement 89.75% → 90.36%.

Why it is probably real:
- KL here has no sampling noise. The same 40 texts and the same quantizer are used for every model, and 20,376 tokens are averaged.
- The texts were never shown to Astra (it got feedback on a different set of 40).
- On the feedback set, Astra's own control (the same scales assigned to random channels) lost nearly all of the gain (unedited 0.166; random assignment 0.163; the same scales assigned by Astra's estimate 0.137).

What is still missing before it can be stated as a finding:
1. **No uncertainty estimate.** Per-text or per-token KL was not saved, so there is no bootstrap CI over texts. A 40-text set can be dominated by a few long texts.
2. **No held-out random control.** The random-scale control was only run on the feedback texts, by Astra itself.
3. **One agent run.** Astra's search is itself stochastic; whether a second run finds a similar edit is unknown.
4. **It is a side effect on the bf16 model** (bf16 KL 0.0023) and it **worsens 8-bit** (0.0012 → 0.0030).
5. **Context:** AWQ (−56%) and GPTQ-MLP (−37%) with in-domain calibration data both do better. "About 40% of AWQ's KL gain without data" is the fair framing.

## 3. Claims that do not hold up, or need softer wording

| Claim as written in earlier records | Problem | Defensible version |
|---|---|---|
| Step 2-edge: Astra's permutation +16 pts at 4-bit, +10 at 8-bit (n=50) | p = 0.06 and 0.18; RESULTS already calls this noise | No effect (the KL check agrees) |
| Step 2-q4: Astra 50% vs original 26% at n=50 | p = 0.004, but at n=200 it was 34.5% vs 33.0% (p = 0.79). The 26% was an unlucky draw of the original (36.7% at n=300) | Use this as the cautionary example of small-n results |
| Step 2-q4: "token-limit hits drop 22.5% → 14.0%" | Significant at n=200 (p = 0.027) but **did not replicate** at n=300 (19.3% → 16.7%, p = 0.42) | No reliable effect on runaway answers |
| Step 0: "the thinking-off control beats the edited model" (40% vs 26%) | p = 0.14 at n=50 | Thinking-off original is **at least as accurate at about 4× fewer tokens** (1.8k vs 7k). The token saving is solid, the accuracy gap is not |
| Step 0b: "8-bit ≫ 4-bit" (56% vs 40%, n=50) | p = 0.08 at n=50 | Holds at n=300 (claim B) |
| Baselines: "teacher-forced KL does not predict accuracy" | Based on 4 models and one seed. AWQ's accuracy CI is −5.9 to +6.6 pts, so a moderate gain is not excluded | "AWQ's much lower KL did **not produce a detectable** accuracy gain at n=300; KL alone was not a reliable proxy here." A hypothesis, not a finding |
| GPTQ-MLP p = 0.012 (one seed) | Does not survive correction for the 19 accuracy tests (Holm 0.21); seed 1 alone p = 0.048 | Cite the pooled two-seed result (claim C, p = 0.003) |
| q4acc: held-out KL "0.1659, unchanged from the original 0.157–0.166 range" | The original's **held-out** KL is 0.157; 0.166 was the feedback-text number. The `down_proj × 0.95` edit is about 5% **worse** on held-out KL | Corrected in that RESULTS file |
| "Astra's self-assessment is well calibrated" (three runs) | Three qualitative forecasts, no scoring rule | An anecdote worth mentioning, not a measured result |
| "Astra reinvented activation-aware quantization" | A description of its method, fair as wording; the result it produced is weaker than AWQ | Keep, with the comparison next to it |

Seed noise, measured directly: the same Astra-edited model scored 40.3% (seed 0) and 33.3% (seed 1) on the same 300 problems, a "significant" difference (p = 0.04) between two runs of one model. A single 300-problem run with p ≈ 0.01–0.05 should not be reported without a replication.

## 4. Hypothesis status

| Hypothesis | Status |
|---|---|
| H1 (unlocking hidden ability = compression) | **Not tested.** No comparison against the next model size up has been run. The public edit helps only in thinking mode, and thinking-off is cheaper at equal or better accuracy under edge budgets |
| H2 (an edit survives 4-bit) | **Supported** for the public edit (claim A). n=50 and one seed, but the effect is large (10/0 discordant) |
| H3 (an agent role = a tiny network) | **Not started** (Experiment 2) |
| Can a frontier model, data-free, make a model better under 4-bit? | **Fidelity: probably yes, modestly** (section 2, needs a CI). **Accuracy: no**, in two runs (claim D) |

## 5. What can be said publicly now

Safe:
- "With only the weights and a scalar KL feedback signal (no calibration data, no gradients, 15 calls), GPT-6 Astra wrote a 4-bit quantization edit that cut held-out KL by ~22% — about 40% of what AWQ achieves with calibration data. It did not improve GSM8K accuracy; GPTQ with calibration data did (+7 pts over two seeds)." (Add the CI from the open check below before posting.)
- "A published weight-space edit survives 4-bit and 8-bit quantization."
- "Under edge budgets (≤2k tokens), simply turning thinking off was a stronger and ~4× cheaper baseline than the edit."
- The negative results, with their CIs, and the seed-noise example. These are useful to others.

Not safe: any n=50 accuracy number as evidence of an Astra gain; "KL doesn't predict accuracy" as a general statement; "weight-space programming compresses models" in general (H1 and H3 untested, one model, one task, one programmer).

## 6. Open checks, cheapest first

1. **Per-text KL + bootstrap CI** for original, Astra KL edit, AWQ, GPTQ-MLP on the 40 held-out texts, plus the random-scale control on those texts. Minutes of M1 time, zero API tokens; needs `quant_fidelity_one.py` to save per-text sums, and the edit weights still on disk.
2. A second seed (or more problems) for AWQ and the Astra KL edit, so the KL-vs-accuracy statement rests on more than one run.
3. A second Astra run of Step 2-q4 with the same prompt, to see whether the KL result reproduces.
4. Then the planned next step: give Astra the same calibration activation statistics GPTQ uses, and compare at equal information.
