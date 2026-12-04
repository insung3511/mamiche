# Experiment 1 Step 2-q4acc: Astra edits for 4-bit *accuracy* (data-free), scored by practice accuracy

- Dates: 2026-11-30 20:51 – 2026-12-01 (KST), MacBook Pro M1 16GB
- Programmer: `gpt-6-astra` (Codex CLI 0.172.0, minimal harness). The run stopped at 44 minutes on a ChatGPT usage limit and was resumed in the same Codex session after a reset (`programmer.py --resume`).
- Task: [`prompt.md`](astra_run/prompt.md). Maximize 4-bit GSM8K accuracy (thinking off, ≤2,048 tokens), no data, no gradients, any `*proj.weight`. The prompt included the Step 2 baseline results and the lesson that teacher-forced KL does not predict accuracy.
- New tool: `forward.py --accuracy`: aggregate accuracy on 100 fixed GSM8K **train** problems (unedited 4-bit: 41%), about 7 minutes per call, budget 8. Also KL (budget 50) and generation (budget 20).
- Usage: 8/8 accuracy calls, 5 fidelity calls, 270,371 tokens in total (109,416 + 160,955 after resuming), about 80 minutes.
- Run record: [`astra_run/`](astra_run/) (REPORT.md, scripts, call log, both Codex transcripts). Weight files are not committed.

## Summary

None of Astra's 8 candidates reliably beat the unedited model. Its final choice, **scaling every MLP `down_proj` by 0.95**, scored 47% on the practice set (best of 8, vs 41%) but **36.8% vs 37.5% on the held-out test** (two samples × 300 problems; difference −0.7 points, 95% CI −5.1 to +3.8). The practice gain was selection bias over noisy 100-problem checks. In the same pooled test, GPTQ-MLP (calibration data) is +7.2 points over the original (p = 0.002). Astra's own forecast for the test, "about 39%, low confidence, may fail to improve", was again well calibrated.

## Astra's candidates (practice accuracy, 100 train problems)

| # | Method | Practice acc | Token-limit |
|---|---|---|---|
| — | unedited 4-bit | 41% | — |
| 1 | analytic SwiGLU second moments (Gaussian input, Hermite expansion) → closed-form down-projection compensation + GPTQ-style correlated rounding; gate/up grid fitting | 36% | 19% |
| 2 | 1 + grid fitting of all attention projections | 34% | 14% |
| 3 | embedding-covariance input prior, GPTQ-style rounding of gate/up/down | 41% | 22% |
| 4 | down-only correlated rounding | 42% | 29% |
| 5 | linear-attention output projections × 0.9 | 37% | 24% |
| 6 | MLP `down_proj` × 1.05, all layers | 36% | 22% |
| 7 | down-only correlated rounding + weighted grid fitting | 31% | 22% |
| 8 | **MLP `down_proj` × 0.95, all layers (final)** | **47%** | 16% |

Astra tried to reproduce GPTQ without data by replacing measured input statistics with analytic ones (candidates 1, 3, 4, 7). None helped: the analytic Gaussian moments are not a good enough stand-in for real activations. The final edit is not quantization-specific; it is a global 5% reduction of every MLP's residual contribution.

## Held-out evaluation

### GSM8K test, 300 problems, two sampling seeds (4-bit, thinking off, ≤2,048 tokens)

| Model | Seed 0 | Seed 1 | Pooled (600) | Token-limit (pooled) |
|---|---|---|---|---|
| original 4-bit | 36.7% | 38.3% | 37.5% | 20.5% |
| Astra edit (down × 0.95) | 40.3% | 33.3% | 36.8% | 17.2% |
| GPTQ-MLP (calibration data) | 44.7% | 44.7% | 44.7% | 11.2% |

Paired over 600 (problem, seed) pairs:

| Comparison | Discordant pairs | Sign test p | Mean diff (95% CI) |
|---|---|---|---|
| Astra vs original | 91 / 95 | 0.83 | −0.7 pts (−5.1, +3.8) |
| GPTQ-MLP vs original | 105 / 62 | 0.001 | +7.2 pts (+2.6, +11.7) |
| GPTQ-MLP vs Astra | 103 / 56 | 0.0002 | +7.8 pts (+3.8, +11.9) |

Note how much a single 300-problem sample moves: Astra's edit scored 40.3% with seed 0 and 33.3% with seed 1.

### Other checks

- Held-out KL vs bf16 (4-bit): 0.1659 vs 0.157 for the original, about 5% worse. Top-1 agreement 89.75%, the same as the original. (Corrected 2026-12-01: an earlier version compared this to the feedback-text value 0.166 and called it unchanged.)
- Same edit at 8-bit: 49.7% vs 50.0% for the original 8-bit (seed 0). It neither helps nor hurts there.

## Interpretation

1. **Under these rules, data-free weight-space programming did not improve 4-bit accuracy.** Two Astra runs (fidelity-scored and accuracy-scored) produced either a real KL reduction with no accuracy effect, or a noise-level accuracy change.
2. **The working ingredient in GPTQ is the measured activation statistics.** Astra's analytic substitutes for them (Gaussian input, embedding covariance) did not transfer.
3. **Small accuracy feedback sets select noise.** Eight checks on 100 problems (SE ≈ 5 points) let a +6-point fluke win. Future feedback signals need more problems per check, repeated seeds, or a lower-variance proxy that actually tracks accuracy.
4. **Astra's self-assessment stayed calibrated** in all three edge runs. It never claimed the practice gain would transfer.

## Next

The cleanest test of the remaining question is to give Astra the **same calibration activations GPTQ uses** (as summary statistics from the server, no answers) and ask whether a frontier model can beat or match GPTQ with equal information.
