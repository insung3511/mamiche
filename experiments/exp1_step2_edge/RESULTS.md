# Experiment 1 Step 2-edge: Astra edits Qwen3.5-0.8B for an edge budget

- Date: 2026-11-29 (Astra run 11:51–12:09 KST; evaluation until 12:55), MacBook Pro M1 16GB
- Programmer: `gpt-6-astra` through Codex CLI 0.172.0, minimal harness (`code/scripts/programmer.py`: user config, rules, hooks, plugins, memories and AGENTS.md off), reasoning effort high
- Task: [`prompt.md`](astra_run/prompt.md). Raise GSM8K accuracy at 8-bit, thinking off, ≤2,048 tokens. No gradients. 50 generation prompts through `forward.py`.
- Usage: 50/50 forward calls, 85,177 tokens, 19 minutes, 43 tool calls
- Run record: [`astra_run/`](astra_run/) (Astra's REPORT.md, its scripts and logs, the Codex transcript). Large weight files are not committed.

## Summary

Astra proposed a genuinely edge-specific idea: a **function-preserving, quantization-aware channel permutation**. But a noise-free metric shows it **did not reduce quantization error**. The accuracy gains on 50 test problems (+10 points at 8-bit, +16 at 4-bit) are sampling noise. Astra's own estimate ("about +0.5 points, low confidence") was the most accurate one.

## What Astra did

- Tried scaling the full-attention output projections (layers 3, 7, 11, 15, 19, 23 `o_proj`) by ×1.08 and ×0.92. Both dropped 6/10 → 4/10 on practice problems and were rejected.
- Tried compensating MLP channel scalings (continuous, power-of-two). Its CPU proxy got worse and they were rejected.
- **Final edit:** in layers 10–15, reorder the 3,584 MLP intermediate channels by ascending `down_proj` column norm (same permutation on `up/gate` rows and `down` columns). In exact arithmetic the function is unchanged and every bf16 value is kept. The aim was to group similarly sized columns into the same 64-wide quantization group. Its CPU proxy predicted −6.6% down-projection error.
- 66M positions changed (8.8% of the language model), all by reordering.
- Self-assessment on 9 practice pairs: 7/9 vs 6/9; expected effect +0.5 points, low confidence.

## Evaluation 1: GSM8K test, 50 problems (thinking off, 2k tokens)

| | Astra permutation | Random permutation (same layers) | Original |
|---|---|---|---|
| 8-bit | 66% | 60% | 56% |
| 4-bit | 42% | 30% | 26% |

The same 4-bit original with the same seed scored 36% at 2k in an earlier run (only the presence-penalty window differed). Run-to-run noise is about 10 points.

## Evaluation 2: quantization fidelity (noise-free)

Fixed texts: 40 of the original model's own no-think answers to train problems (20,376 tokens). Per-token KL(p_bf16 ‖ p_quantized) and top-1 agreement against the bf16 original. A permutation is the same function in bf16, so any difference is quantization error only (`code/scripts/quant_fidelity.py`).

| Model | Mean KL | Top-1 agreement |
|---|---|---|
| original 8-bit | 0.00117 | 99.14% |
| Astra 8-bit | 0.00120 | 99.05% |
| random permutation 8-bit | 0.00122 | 99.08% |
| original 4-bit | 0.157 | 89.75% |
| Astra 4-bit | 0.154 | 89.96% |
| random permutation 4-bit | 0.149 | 89.81% |
| Astra bf16 (permutation only) | 0.00035 | 99.50% |

No difference at 8-bit. At 4-bit, Astra is 2% below the original but the random permutation is lower still (−5%). There is no evidence that the sort order reduces quantization error. Side finding: a permutation alone gives KL 0.00035 in bf16 (accumulation order), about 30% of the 8-bit quantization error, so 8-bit has little room left to improve.

## Lessons for the next run

1. Astra read the task correctly (edge = quantization; use a symmetry to change the quantization groups), but its weight-norm proxy did not match the real error.
2. 50 generation calls cannot resolve an effect this small. The next run gives Astra a **fidelity tool** that returns KL against bf16 (no answers, so no risk of fitting the test).
3. 50-problem accuracy is too noisy. Use KL as the primary metric and ≥200 problems for accuracy.
4. 4-bit has much more room (KL 0.157, top-1 90%), so the next target is 4-bit.
