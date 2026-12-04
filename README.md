# mamiche: Weight-Space Programming for Edge LLM Compression

> **Author:** INSUNG BAHK ([@insung3511](https://github.com/insung3511))
> **Started:** 2026-11-27 (KST, UTC+9)
> **Status:** Experiment 1 Steps 0, 0b/0c, 2-edge and 2-q4 done (2026-11-27 – 2026-11-29). A frontier model (GPT-6 Astra) has edited Qwen3.5-0.8B weights directly for edge deployment.

This repository is the research record of a project INSUNG started on November 27, 2026. It asks one question:

**If a frontier LLM can read and write another model's weights directly (weight-space programming), can that ability make models light enough for edge devices?**

Weight-space programming itself was introduced by Takehi et al. (MIT CSAIL, 2026-11-02). This project's own contribution is to connect that idea to **edge AI compression** and to test it on real edge-class hardware: a MacBook Pro M1 with 16GB of RAM. Full citations are under [References](#references).

## Timeline

| Date (KST) | Milestone | Record |
|---|---|---|
| 2026-11-27 15:00 | Research question posed: "if weight-space programming works, compression should too" | [Research log](docs/RESEARCH_LOG.md#2026-11-27) |
| 2026-11-27 15:09 | Research design v1 finished (hypotheses H1–H3, Experiments 1 and 2, required controls) | [Design](docs/DESIGN.md) |
| 2026-11-27 15:13–15:58 | API budget (small OpenAI credit), harness (Orca + Pi), model name made a config value | [Research log](docs/RESEARCH_LOG.md#2026-11-27) |
| 2026-11-27 16:50 | Experiment 1 Step 0 started (M1, MLX, zero API calls) | [Exp 1 Step 0](experiments/exp1_step0/RESULTS.md) |
| 2026-11-27 16:57 | Weight-level result: over 99% of the edit direction survives 4-bit quantization | 〃 |
| 2026-11-27 20:37 | All 6 GSM8K conditions done: the edit survives 4-bit, but a "thinking off" control wins | 〃 |
| 2026-11-28 20:47 | Step 0b started: short budgets, 8-bit, LoRA training. LoRA training confirmed to run on the M1 | [Research log](docs/RESEARCH_LOG.md#2026-11-28) |
| 2026-11-28 21:04–23:08 | Short budgets and 8-bit: the public edit only helps with thinking on; thinking off wins at ≤2k tokens; 8-bit ≫ 4-bit | [Exp 1 Step 0b](experiments/exp1_step0b/RESULTS.md) |
| 2026-11-28 | Record published to this repository | — |
| 2026-11-29 01:02 | Naive LoRA on GSM8K solutions collapses to 2% | [Exp 1 Step 0b](experiments/exp1_step0b/RESULTS.md) |
| 2026-11-29 11:07 | Self-distillation LoRA: no collapse, no gain; M1 memory limits LoRA | 〃 |
| 2026-11-29 11:46 | Astra runs inside Codex with a GPU server outside the sandbox (`forward_server.py`) | [Research log](docs/RESEARCH_LOG.md#2026-11-29) |
| 2026-11-29 12:55 | Step 2-edge: Astra's channel-permutation edit; no real effect under a noise-free KL check | [Exp 1 Step 2-edge](experiments/exp1_step2_edge/RESULTS.md) |
| 2026-11-29 17:47 | **Step 2-q4: Astra's data-free, gradient-free edit cuts held-out 4-bit quantization error by 22%** | [Exp 1 Step 2-q4](experiments/exp1_step2_q4/RESULTS.md) |
| 2026-11-30 20:17 | Baselines: AWQ/GPTQ beat Astra on KL; on 300 problems only GPTQ-MLP raises 4-bit accuracy (p = 0.012) | [Step 2 baselines](experiments/exp1_step2_baselines/RESULTS.md) |
| 2026-12-01 | Step 2-q4acc: Astra scored by accuracy; no held-out gain (36.8% vs 37.5%), GPTQ-MLP +7.2 pts | [Step 2-q4acc](experiments/exp1_step2_q4acc/RESULTS.md) |
| 2026-12-01 | Consolidated findings and statistical review of all Experiment 1 results: which claims hold up and which do not | [Findings](docs/FINDINGS.md) |

## Core idea

"Compression" here means **system compression**, not only fewer parameters. A common edge setup is "a small base model plus helper agents or a larger model for specific roles". The question is whether one small model, with weights edited directly by a frontier model, can replace that whole setup.

- **H1 (unlocking hidden ability = compression):** Many weaknesses of small models are obstacles (loops, broken output format), not missing ability, and editing under 0.1% of the weights can remove them.
- **H2 (quantization survival):** Such an edit keeps at least 80% of its effect after 4-bit quantization.
- **H3 (an agent role = a tiny network):** A narrow agent role (for example, a router) can be replaced by a network of a few tens of KB that a frontier model writes directly from a specification.

Every experiment counts as a success only if it **beats simple controls** (decoding changes, a random edit of the same size). Details are in the [design document](docs/DESIGN.md).

## Results so far (Experiment 1 Step 0, 2026-11-27)

We compared the original Qwen3.5-0.8B with RikiyaT's public edited model on the M1, at bf16 and 4-bit (50 GSM8K questions, 8k token limit).

| Condition | Accuracy @8k |
|---|---|
| Original bf16, thinking | 18% |
| Edited bf16, thinking | 36% |
| Original 4-bit, thinking | 6% |
| Edited 4-bit, thinking | 26% |
| Random edit 4-bit | 2% |
| Original 4-bit, thinking off (control) | **40%** |

- **H2 supported:** The edit's gain over the original (+18 points at bf16, +20 points at 4-bit) holds after 4-bit quantization. At the weight level, over 99% of the edit direction is preserved.
- **The control wins:** Within an 8k budget, the original model with thinking turned off is more accurate than the edited model and uses about 4x fewer tokens. So the next question is whether the edit beats the control under short budgets.

The full tables and analysis are in [Experiment 1 Step 0 results](experiments/exp1_step0/RESULTS.md).

## Results so far (Steps 0b–2, 2026-11-28 – 2026-11-29)

- **Step 0b/0c ([results](experiments/exp1_step0b/RESULTS.md)):** the public edit helps only with thinking on, at every bit width. Under ≤2k-token edge budgets, the original with thinking off is best; 8-bit (56%) ≫ 4-bit (40%). Naive LoRA on GSM8K solutions collapses to 2%; self-distillation LoRA neither collapses nor helps.
- **Step 2-edge ([results](experiments/exp1_step2_edge/RESULTS.md)):** GPT-6 Astra, given 50 forward passes, proposed a function-preserving MLP channel permutation to make quantization groups more uniform. A noise-free KL check showed no real effect.
- **Step 2-q4 ([results](experiments/exp1_step2_q4/RESULTS.md)):** given a KL-vs-bf16 feedback tool, Astra estimated MLP activation statistics **analytically from the weights alone** and applied activation-aware scaling plus per-group range fitting. **Held-out 4-bit KL fell 22% (0.157 → 0.122)** with no data and no gradients, in 15 feedback calls and 112k tokens. GSM8K accuracy on 200 problems: 34.5% vs 33.0% (not significant).
- **Step 2 baselines ([results](experiments/exp1_step2_baselines/RESULTS.md)):** with in-domain calibration data, AWQ (KL −56%) and GPTQ-MLP (−37%) beat Astra on fidelity. On 300 GSM8K problems only GPTQ-MLP raises 4-bit accuracy (44.7% vs 36.7%, p = 0.012); AWQ and Astra do not. Teacher-forced KL did not predict accuracy.
- **Step 2-q4acc ([results](experiments/exp1_step2_q4acc/RESULTS.md)):** scored by practice accuracy instead, Astra (270k tokens) tried data-free imitations of GPTQ and picked "MLP `down_proj` × 0.95". Held-out (600 samples): 36.8% vs 37.5% original, no effect; GPTQ-MLP +7.2 points (p = 0.002). Measured activation statistics appear to be the missing ingredient.

## Which results hold up

A statistical review of every Experiment 1 result (recomputed from per-problem outputs, with multiple-comparison correction) is in [docs/FINDINGS.md](docs/FINDINGS.md). In short: the public edit survives 4/8-bit quantization (p ≤ 0.002); Astra's data-free edit cut held-out 4-bit KL by 22% but has no confidence interval yet and did not change accuracy (CI −5.1 to +3.8 pts); GPTQ-MLP's +7.2 pts holds over two seeds (p = 0.003); several small-sample gains in earlier steps were noise.

## Repository layout

```
README.md                      this file
docs/RESEARCH_LOG.md           dated research log
docs/DESIGN.md                 research design v1 summary (2026-11-27)
docs/FINDINGS.md               consolidated findings + statistical review (2026-12-01)
experiments/exp1_step0/        Exp 1 Step 0 results, summaries, per-question outputs
experiments/exp1_step0b/       short budgets, 8-bit, LoRA baselines (Step 0b/0c)
experiments/exp1_step2_edge/   Astra edit #1 (8-bit accuracy target) + Astra's own run record
experiments/exp1_step2_q4/     Astra edit #2 (4-bit fidelity target) + Astra's own run record
experiments/exp1_step2_baselines/  AWQ / GPTQ comparison, 300-problem GSM8K with statistics
experiments/exp1_step2_q4acc/  Astra edit #3 (4-bit accuracy target, data-free) + run record
experiments/programmer_calls.json  token usage of every Astra call
experiments/stats_all.json     all paired tests, recomputed by code/scripts/stats_all.py
code/                          experiment code (config.yaml, scripts/, prompts/)
```

Model weights, virtual environments and API keys are not included. The public edited model is downloaded from Hugging Face: `code/scripts/fetch_edit.py` fetches only the 2 changed tensors and checks their sha256.

## Environment

- MacBook Pro M1, 16GB RAM
- MLX 0.32.5 / mlx-lm 0.32.2
- Candidate "programmer" (the model that writes weights): OpenAI GPT API (small credit); `gpt-6-astra` via Codex CLI confirmed working on 2026-11-28

## References

This project builds on the following work and public resources.

- Takehi, Teoh, Zhang, Khattab (MIT CSAIL). *Sparks of Weight-Space Programming.* 2026-11-02. https://rikiyat.github.io/blog/weight-space-programming/
- RikiyaT. Public edited model `RikiyaT/Qwen3.5-0.8B-weight-space-programming`. https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming (only some columns of the layer 15 and 19 `down_proj` differ from the original). Experiment 1 evaluates this edited model as published. The edit itself is the original authors' work.
- Base model: `Qwen/Qwen3.5-0.8B` (Qwen team).
- Ahmed. *Can an LLM Actually Reason and Program about Neural Network's Weights...* arXiv:2611.08070v1, 2026-11-05. https://arxiv.org/html/2611.08070v1 (a critical re-examination, and the reason this project requires controls)
- Local reproduction blog post (Korean): "Weight Space Programming reproduced with a local Qwen 27B", 2026-11-04. https://grow-up-by-coding.tistory.com/entry/Weight-Space-Programming-%EB%A1%9C%EC%BB%AC-Qwen-27B%EB%A1%9C-%EC%9E%AC%ED%98%84
