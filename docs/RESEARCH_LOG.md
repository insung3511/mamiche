# Research log

Author: INSUNG BAHK ([@insung3511](https://github.com/insung3511)). All times are Korea Standard Time (KST, UTC+9). Each entry is based on the working records from that time (the research design document, experiment logs and result files).

---

## 2026-11-27

### 15:00 Research question

After reading *Sparks of Weight-Space Programming* (Takehi et al., MIT CSAIL, 2026-11-02), I started a project to connect the idea to edge AI. The starting point:

> "If weight-space programming is possible, model compression should be possible too. If a frontier model can edit an LLM and make its answers more accurate, maybe the LLM itself can take over roles that used to need other agents."

Constraint: all experiments run on a personal MacBook Pro M1 (16GB RAM).

### 15:07 More references

- A local reproduction blog post (Qwen 27B reproduced locally, 2026-11-04)
- arXiv:2611.08070 (Ahmed, a critical re-examination, 2026-11-05)
- The Hugging Face model card for the public edited model `RikiyaT/Qwen3.5-0.8B-weight-space-programming`

Two rules were added to the design as a result. (1) Every experiment must beat simple controls (decoding settings, random edits). (2) Accuracy is measured at token budgets of 2k, 4k and 8k.

### 15:09 Research design v1

See the [design document](DESIGN.md). Hypotheses: H1 (unlocking hidden ability = compression), H2 (the edit survives 4-bit quantization), H3 (an agent role = a tiny network). Experiment 1 quantizes the public edited model. Experiment 2 replaces a router role with a ~36KB network written by a frontier model.

Key constraint: the programmer model that writes weights (27B class) does not fit on the M1 (its 4-bit file alone is 16.8GB). So **the programmer is an API model, and the M1 only hosts the target model and the evaluation.**

### 15:13 API budget

The available frontier API is a small amount of OpenAI GPT credit. I made a budget that keeps calls to a minimum:

- Experiment 1 Steps 0–1: zero API calls
- Experiment 2 condition A: 3 calls; condition B: 10–20 calls (GPT writes Python code that generates the weights rather than the raw numbers, which cuts tokens per call)

### 15:16 Execution environment

Orca (a desktop agent workspace) + the Pi agent harness + GPT. Roles: GPT is the programmer; Python/MLX on the M1 runs the target model and the evaluation. Pi has no permission limits, so model access is allowed only through `forward.py`, which counts forward passes.

### 15:58 Model name as a config value

The GPT model name is not hard-coded. It lives in `config.yaml` under `programmer.model`, and costs are estimated in tokens.

### 16:50 Experiment 1 Step 0 starts (M1)

- Working folder `~/Documents/wsp-edge`, Python venv, MLX 0.32.5 / mlx-lm 0.32.2
- Original `Qwen/Qwen3.5-0.8B` @ 2fc0636 (about 1.6GB)
- Instead of downloading the whole edited model, only the 2 changed tensors (layer 15 and 19 `down_proj`) were fetched with HTTP Range requests (14MB). Their sha256 matches the model card.

### 16:57 Weight-level result

After 4-bit quantization (group size 64), over 99% of the edit direction is preserved (cosine 0.94–0.96; 8-bit is 0.9995 or higher).

### 17:33 First GSM8K condition done

Original 4-bit with thinking: 6%, with 92% of answers hitting the 8k token limit (close to the 93% loop rate the paper reports for the original model).

### 20:37 Experiment 1 Step 0 done

See the [results](../experiments/exp1_step0/RESULTS.md). Summary:

- H2 supported: the gain over the original is +18 points at bf16 and +20 points at 4-bit. A random edit drops to 2%, so the effect comes from the direction of the edit, not its size.
- What degrades at 4-bit is overall reasoning quality, not the edit.
- **The original 4-bit model with thinking off (40%) beats the edited model (26%),** with about 1.8k tokens per answer against 7k.

Next questions: does the edit beat the control under short budgets? What happens at 8-bit?

---

## 2026-11-28

### 20:47 Step 0b starts

- Edited model with thinking off, and budget forcing (thinking capped at 2k tokens, then the answer is forced)
- 8-bit comparison (original and edited, thinking on and off)
- **Training comparison added:** a small gradient-based fine-tune (LoRA) as a baseline, to see whether it beats the frontier-written edit

### 20:51 Training on the M1 confirmed

A short mlx-lm LoRA run on GSM8K train: validation loss went from 1.40 to 0.66 in 20 steps. Batch size 4 ran out of memory; batch size 2 with gradient checkpointing works. 500 steps are expected to take about an hour.

### 21:02 Programmer model confirmed

In Codex CLI 0.172.0, `gpt-6-astra` answered through the OpenAI provider (`ASTRA_OK`). A one-line reply used 22,256 tokens, because the harness's system prompt and hooks are included. For the experiments, I decided to use a minimal harness (a hand-written API loop, or `codex exec` without hooks) and to log token usage on every call.

### In progress

The Step 0b evaluations and the LoRA training are running on the M1. Results will be added under `experiments/exp1_step0b/`.
