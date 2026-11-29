# Experiment 1 Step 2-q4: Astra programs Qwen3.5-0.8B to survive 4-bit quantization

- Date: 2026-11-29 (Astra run ~16:28–16:58 KST; evaluation until 17:47), MacBook Pro M1 16GB
- Programmer: `gpt-6-astra` through Codex CLI 0.172.0, minimal harness (`code/scripts/programmer.py`), reasoning effort high
- Task: [`prompt.md`](astra_run/prompt.md). Make the **4-bit** model (MLX affine, group 64) behave as close as possible to the **bf16** original. No gradients.
- Tools given to Astra: CPU weight access (`weights.py`), a **fidelity tool** (`forward.py --fidelity`: mean KL vs bf16 + top-1 agreement on 40 fixed feedback texts; budget 100), generation (budget 20).
- Usage: 15 fidelity calls + 3 generation calls, 112,342 tokens, 30 minutes, 99 tool calls
- Run record: [`astra_run/`](astra_run/) (Astra's REPORT.md, scripts, call log, Codex transcript). The 529MB edit file is not committed; its SHA-256 is in the report.

## Summary

Astra's edit **cut 4-bit quantization error by 22% on held-out texts** (KL 0.157 → 0.122), using **no data and no gradients**: it estimated MLP activation statistics analytically from the weights alone, then applied activation-aware scaling and per-group range fitting. This is the same family as data-driven methods like AWQ and GPTQ, done data-free. On 200 GSM8K test problems the accuracy gain is small and not significant (34.5% vs 33.0%), and the edit slightly hurts 8-bit. Astra's own held-out predictions (10–25% lower KL, top-1 +0 to +0.5 points, low confidence in an accuracy gain) were accurate.

## What Astra did

Final edit: `gate_proj`, `up_proj`, `down_proj` in all 24 MLP layers (72 tensors, 245M of 264M values changed).

1. **Analytic activation estimate (no data).** Assume Gaussian input after the MLP RMSNorm gain. For each intermediate neuron, compute the second moment of `SiLU(g·x)·(u·x)` in closed form from the gate/up rows, with 32-point Gauss–Hermite quadrature.
2. **Reciprocal channel scaling.** `a = (moment / geomean)^(α/2)`, α = 0.5, clamped to [0.25, 4]; up rows ÷ a, down columns × a. In exact arithmetic the MLP function is unchanged; it moves dynamic range to where 4-bit groups lose least.
3. **Per-group endpoint fitting.** For each 64-wide group, try 5 range fractions with 3 fixed-code affine least-squares refits (2×2 normal equations), keep the lowest simulated reconstruction error (activation-weighted for `down_proj`).
4. **Row-energy correction.** Rescale each row so its input-weighted energy after quantization matches the target.

All steps are deterministic linear algebra plus a numpy simulation of the MLX quantizer.

## Astra's fidelity calls (feedback texts, not held out)

| # | Candidate | KL | Top-1 |
|---:|---|---:|---:|
| 1 | unedited 4-bit | 0.1660 | 89.05% |
| 2 | endpoint fit only | 0.1582 | 89.00% |
| 3 | fit + scaling α=0.5 | 0.1369 | 89.07% |
| 5 | scaling α=0.5, MLP only | 0.1352 | 89.34% |
| 6 | fit + scaling α=1 | 0.1530 | 88.59% |
| 7 | α=0.5 + weighted fit | 0.1340 | 89.30% |
| 8 | **control:** same scales assigned at random | 0.1631 | 88.88% |
| 10 | α=0.5 + weighted fit, MLP only | 0.1298 | 89.48% |
| 11 | α=0.25 | 0.1435 | 89.49% |
| 14 | + row-energy correction (final) | **0.1288** | 89.37% |

Astra ran its own control (call 8): assigning the same scales to random channels loses almost all of the gain, so the analytic activation estimate is doing the work. The full table is in [`astra_run/workspace/REPORT.md`](astra_run/workspace/REPORT.md).

## Held-out evaluation

### Fidelity (40 texts Astra never saw, 20,376 tokens; `code/scripts/quant_fidelity_one.py`)

| Model | Mean KL vs bf16 | Top-1 agreement |
|---|---|---|
| original 4-bit | 0.157 | 89.75% |
| **Astra edit 4-bit** | **0.122 (−22%)** | **90.36%** |
| original 8-bit | 0.00117 | 99.14% |
| Astra edit 8-bit | 0.00301 | 98.38% |
| Astra edit bf16 (no quantization) | 0.00232 | 98.58% |

The edit changes the bf16 function slightly (KL 0.0023), so it is a 4-bit-specific edit: at 8-bit it is worse than the original.

### GSM8K test (thinking off, ≤2,048 tokens)

| Condition | 50 problems | 200 problems | Hit limit (200) | Mean tokens (200) |
|---|---|---|---|---|
| original 4-bit | 26% | 33.0% | 22.5% | 802 |
| **Astra edit 4-bit** | 50% | **34.5%** | **14.0%** | 743 |
| original 8-bit | 56% | 52.5% | 14.0% | 778 |

On 200 problems: Astra-only correct 30, original-only correct 27, two-sided sign test p = 0.79. The 50-problem gap (50% vs 26%) was noise. One consistent effect is fewer runaway answers at 4-bit: token-limit hits drop from 22.5% to 14.0%, the same rate as 8-bit.

## Interpretation

- **Weight-space programming worked for an edge target.** With only weights and a scalar feedback signal, a frontier model reinvented activation-aware quantization without any calibration data and cut 4-bit error by a fifth in 15 feedback calls.
- **Fidelity ≠ accuracy yet.** A 22% KL cut closes only a small part of the 4-bit vs 8-bit gap (0.122 vs 0.0012), and GSM8K accuracy did not move significantly. Closing more of the gap is the next goal.
- **Calibration.** Astra's predictions about its own edit transferred to held-out data almost exactly, and its estimate for the earlier permutation edit (Step 2-edge) was also right.

## Next

- Feed Astra the held-out-free fidelity signal for attention projections too (only MLPs were edited), and allow mixed precision as an option.
- Compare against standard data-driven baselines (AWQ/GPTQ with calibration data) at equal bit width, to place the data-free result.
- Accuracy checks with ≥200 problems and several samples per problem.
