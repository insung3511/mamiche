# Experiment 1 Step 2 baselines: Astra's data-free 4-bit edit vs AWQ and GPTQ

- Dates: 2026-11-29 19:00 – 2026-11-30 (KST), MacBook Pro M1 16GB, MLX 0.32.5 / mlx-lm 0.32.2
- Compared at the same setting: 4-bit, MLX affine quantization, group size 64.
- Baselines use MLX's built-in AWQ and GPTQ (`code/scripts/baseline_quant.py`) with **local, in-domain calibration data**: 68 sequences × 512 tokens of the model's own no-think answers to GSM8K train problems (disjoint from Astra's feedback texts and from the held-out fidelity texts). In-domain calibration favors the baselines.
- No Astra tokens used.

## Summary

Data-driven methods beat Astra's data-free edit on quantization fidelity (KL). But **on GSM8K (300 problems), only GPTQ-MLP improves accuracy significantly**: 44.7% vs 36.7% (McNemar p = 0.012). AWQ has the best KL yet no accuracy gain, and Astra's edit has no accuracy gain either. **KL on teacher-forced texts did not predict task accuracy.** This changes how the next Astra task should be scored.

## Held-out fidelity (40 texts, 20,376 tokens; KL vs bf16 original)

| 4-bit model | Mean KL | vs original | Top-1 agreement |
|---|---|---|---|
| original (round-to-nearest) | 0.157 | — | 89.75% |
| **Astra edit** (no data, no gradients) | 0.122 | −22% | 90.36% |
| GPTQ, MLP layers only (calibration data) | 0.0996 | −37% | 91.40% |
| AWQ, MLP scaling + clipping (calibration data) | 0.068 | −56% | 92.15% |

## GSM8K test, 300 problems (thinking off, ≤2,048 tokens, 1 sample each, seed 0)

| Model | Accuracy | 95% CI | Only this correct / only original correct | McNemar p vs original 4-bit | Token-limit hits | Mean tokens |
|---|---|---|---|---|---|---|
| original 4-bit | 36.7% | 31.2–42.1 | — | — | 19.3% | 749 |
| Astra edit 4-bit | 36.3% | 30.9–41.8 | 43 / 44 | 1.00 | 16.7% | 757 |
| AWQ 4-bit | 37.0% | 31.5–42.5 | 46 / 45 | 1.00 | 17.3% | 767 |
| **GPTQ-MLP 4-bit** | **44.7%** | 39.0–50.3 | 54 / 30 | **0.012** | 10.3% | 644 |
| original 8-bit | 50.0% | 44.3–55.7 | 66 / 26 | <0.001 | 14.3% | 766 |

GPTQ-MLP vs Astra: 55 vs 30 discordant pairs, p = 0.009. All results: `results/stats_n300.json`, per-question outputs in `results/gsm8k/`.

## Findings

1. **Astra's edit is real but small on fidelity, and zero on accuracy.** It recovers about 40% of AWQ's KL reduction with no data, but on 300 problems it does not move accuracy (36.3% vs 36.7%).
2. **KL ≠ accuracy.** AWQ cuts KL by 56% and leaves accuracy unchanged; GPTQ-MLP cuts KL by only 37% and closes ~60% of the 4-bit → 8-bit accuracy gap (36.7 → 44.7, vs 50.0 at 8-bit). The KL texts are teacher-forced answers; what matters for GSM8K seems to be errors that compound during free generation (GPTQ-MLP also halves runaway answers: 19.3% → 10.3% token-limit hits).
3. **The 50-problem numbers in earlier steps were misleading.** At n=300 the original 4-bit scores 36.7%, not 26%.
4. **Tooling notes for Qwen3.5 in MLX:** full-model GPTQ breaks the model (KL 16; the linear-attention layers), so GPTQ was applied to MLP layers only. AWQ needs a patch because it passes `mask="causal"` to the linear-attention layers.

## Consequence for the next Astra task

Score Astra on a signal that tracks accuracy, not only on teacher-forced KL: for example, held-in GSM8K train accuracy on ≥100 problems per check (few checks), or KL on the model's *own* free generations. A fair "close the gap" target is now GPTQ-MLP's 44.7%, with the same layers and no calibration data, or with the same calibration data as GPTQ.
