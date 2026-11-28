# mamiche: Weight-Space Programming for Edge LLM Compression

> **Author:** INSUNG BAHK ([@insung3511](https://github.com/insung3511))
> **Started:** 2026-11-27 (KST, UTC+9)
> **Status:** Experiment 1 Step 0 done (2026-11-27). Step 0b in progress (2026-11-28 onward).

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
| 2026-11-28 | Record published to this repository | — |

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

## Repository layout

```
README.md                      this file
docs/RESEARCH_LOG.md           dated research log
docs/DESIGN.md                 research design v1 summary (2026-11-27)
experiments/exp1_step0/        Exp 1 Step 0 results, summaries, per-question outputs
code/                          experiment code (config.yaml, scripts/)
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
