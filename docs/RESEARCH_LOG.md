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

### 21:04–23:08 Short budgets and 8-bit

- Edited model with thinking off: 42% (original 40%). The edit only fixes thinking loops.
- Budget forcing (2k thinking tokens, then a forced answer): original 34%, edited 22%.
- 8-bit: thinking on, original 16% / edited 40%; thinking off, original 56% / edited 50%. The edit survives 8-bit, and 8-bit is clearly better than 4-bit.

### 21:10 Harness decision

Pi or Codex adds its own system prompt and tools, which would mix "what Astra did" with "what the harness did". Decision: keep the programmer's harness minimal and fixed, log every call's tokens, and set a total token cap in `config.yaml` (1.5M per experiment).

---

## 2026-11-29

### 00:25–01:02 Naive LoRA baseline collapses

LoRA on GSM8K gold solutions (600 steps): validation loss 1.41 → 0.78, but accuracy fell to 2%. The model copies the terse human solution style and makes arithmetic errors.

### 08:20–11:07 Self-distillation LoRA

1,000 train problems answered by the 8-bit original; 520 correct answers kept as training data. LoRA runs with 16 layers ran out of memory on the M1 at sequence length ≥1k; the 8-layer run stopped after 100–200 steps. The 100-step checkpoint: no collapse, no gain (52% vs 56% at 8-bit). Results: [Step 0b/0c](../experiments/exp1_step0b/RESULTS.md).

### 08:20–11:45 Getting Astra to run inside Codex

- The user fixed `~/.codex/config.toml` (a local Ollama URL had been routing to another model; later the Orca LLM router also rewrote it). The driver now uses `--ignore-user-config`.
- Root cause of the failed smoke tests: **the Codex sandbox has no Metal GPU**, so `mlx` crashed on import. Fix: `forward_server.py` runs the model outside the sandbox and enforces the call budget; `forward.py` became a stdlib client that talks to it through a file queue. Smoke test passed at 11:46 (`forward_calls: 1`).

### 11:51–12:55 Step 2-edge: Astra's first edit

Task: raise GSM8K accuracy at 8-bit, thinking off, 2k tokens, with 50 forward calls. Astra proposed a function-preserving MLP channel permutation to make 4/8-bit groups more uniform. Accuracy on 50 problems looked better, but a noise-free KL check showed no real effect (a random permutation did as well). Results: [Step 2-edge](../experiments/exp1_step2_edge/RESULTS.md).

### 13:13 Fidelity tool

Added `forward.py --fidelity`: the server returns KL against bf16 and top-1 agreement on fixed texts (no answers). Held-out texts for the final check are kept separate.

### 16:29–16:58 Step 2-q4: Astra programs 4-bit robustness

With 15 fidelity calls and 112k tokens, Astra estimated MLP activation statistics analytically from the weights (no data), then applied activation-aware reciprocal scaling and per-group range fitting to all 24 MLP layers.

### 17:03–17:47 Step 2-q4 evaluation

- Held-out 4-bit KL 0.157 → **0.122 (−22%)**, top-1 89.75% → 90.36%. Astra had predicted 10–25% and +0 to +0.5 points.
- GSM8K test, 200 problems, 4-bit thinking off: 34.5% vs 33.0% (p = 0.79, not significant). Token-limit hits 22.5% → 14.0%.
- The edit slightly hurts 8-bit (KL 0.0012 → 0.0030): it is a 4-bit-specific edit.

Results: [Step 2-q4](../experiments/exp1_step2_q4/RESULTS.md).

### 19:00–20:30 Baselines: AWQ and GPTQ (MLX built-in)

Same 4-bit, group 64 setting, with in-domain calibration data. Held-out KL: original 0.157, Astra 0.122, GPTQ (MLP only) 0.0996, AWQ 0.068. MLX's full-model GPTQ broke Qwen3.5 (linear-attention layers), and AWQ needed a mask patch.

---

## 2026-11-30

### Baselines on 300 GSM8K problems

Original 4-bit 36.7%, Astra 36.3%, AWQ 37.0%, **GPTQ-MLP 44.7% (p = 0.012)**, original 8-bit 50.0%. KL on teacher-forced texts did not predict accuracy: AWQ had the lowest KL but no gain. Results: [Step 2 baselines](../experiments/exp1_step2_baselines/RESULTS.md).

### 20:51–22:26 Step 2-q4acc: Astra scored by practice accuracy

New tool: `forward.py --accuracy` (100 GSM8K train problems per call, ~7 min, budget 8). The run stopped at 44 minutes on a ChatGPT usage limit and was resumed in the same Codex session after a reset. Eight candidates, including analytic (data-free) imitations of GPTQ; the final pick was "every MLP `down_proj` × 0.95" (47% on practice vs 41%).

---

## 2026-12-01

### Step 2-q4acc held-out results

On the 300-problem test with two sampling seeds: original 37.5%, Astra 36.8% (−0.7 points, CI −5.1 to +3.8), GPTQ-MLP 44.7% (+7.2, p = 0.002). The practice gain was selection bias. Under data-free rules, Astra has not improved 4-bit accuracy; measured activation statistics look like the missing ingredient. Results: [Step 2-q4acc](../experiments/exp1_step2_q4acc/RESULTS.md).

### Consolidated review of all results

All accuracy comparisons were recomputed from the per-problem outputs (`code/scripts/stats_all.py`, exact sign tests, Holm correction over 19 accuracy tests, problem-level permutation test for the two-seed pool). Holding up: the public edit survives 4/8-bit; 8-bit ≫ 4-bit at n=300; GPTQ-MLP +7.2 pts over two seeds (p = 0.003); Astra's edits give no accuracy gain. Not holding up: every n=50 Astra gain; the n=200 drop in runaway answers (did not replicate at n=300); GPTQ-MLP's single-seed p = 0.012 after correction. Astra's 22% held-out KL cut is probably real but has no CI yet (only mean KL was saved). Also corrected the q4acc held-out KL statement (the edit is ~5% worse, not unchanged). Details: [Findings](FINDINGS.md).

