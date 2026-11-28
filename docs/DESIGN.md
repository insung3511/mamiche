# Research design v1 (2026-11-27)

Author: INSUNG BAHK. This is a summary of research design v1, written on 2026-11-27.

## Question

If weight-space programming is possible (a frontier LLM reading and writing another model's weights directly, without gradients), can it make models lighter for edge devices?

"Compression" here means **system compression**, not only fewer parameters. A common edge setup is "a small base model plus helper agents or a larger model for specific roles". The goal is to replace that setup with one small model that a frontier model has edited (programmed) directly.

## Starting point

From *Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang, Khattab, MIT CSAIL, 2026-11-02), the results that matter most here:

- Editing 0.016% of Qwen3.5-0.8B's weights (some columns of the layer 15 and 19 MLPs) removed its thinking loops, and GSM8K went from 13.8 to 67.1 (with a budget of 50 forward passes).
- Gemma 3 270M could not be improved the same way. The authors' reading: you can unlock hidden ability, but you cannot add ability that is not there.

The counter-argument is part of the design too. arXiv:2611.08070 (Ahmed) argues that a frontier model's "reading" of weights can be explained by local statistics and dataset priors. That is why every experiment here counts as a success **only if it beats simple controls**.

## How this relates to existing compression methods

| Family | What it changes | Difference from this project |
|---|---|---|
| Local model editing (ROME, MEMIT, AlphaEdit) | Rank-1 changes to one or two MLP layers | Mostly facts (knowledge). This project edits behavior and roles |
| Task arithmetic, model merging | The difference before and after fine-tuning | Needs a trained vector. Here a frontier model writes the edit without training |
| LoRA | Trains low-rank adapters | Needs training. Used as a baseline in Experiment 1 Step 0b |
| Pruning, quantization | Fewer weights or fewer bits | This project checks whether edits **stack** with quantization (H2) |
| Distillation | Trains a small model on a large model's outputs | The standard way a big model "teaches" a small one. This project works on the weights directly |

## Hypotheses

1. **H1 (unlocking hidden ability = compression):** Many weaknesses of small models are obstacles (loops, broken output format), not missing ability, and editing under 0.1% of the weights can remove them. Test: does the edited small model reach the score of the next model size up?
2. **H2 (quantization survival):** The edit keeps at least 80% of its effect after 4-bit quantization.
3. **H3 (an agent role = a tiny network):** A narrow agent role (for example, a router) can be replaced by a small network that a frontier model writes directly from a specification. Bar: at least 90% of the same architecture trained with gradients.

## Experiment 1: unlocking hidden ability and quantization survival (H1, H2)

- **Step 0 (zero API calls):** Convert the original Qwen3.5-0.8B and the public edited model (RikiyaT) to bf16 / 8-bit / 4-bit with mlx-lm and compare them on GSM8K. Done on 2026-11-27, see [results](../experiments/exp1_step0/RESULTS.md).
- **Step 1:** If 4-bit loses a lot, compare mixed precision (keeping only the edited columns in fp16) against re-editing on the quantized weights.
- **Step 2 (reproduction):** Give the programmer model a Python kernel and a forward-pass budget (10 / 25 / 50) and have it find and edit the same loop cause. Then extend to other obstacles (keeping Korean output format, JSON format breakdown).

Controls: (a) thinking off, (b) stronger repetition / presence penalty, (c) cap thinking length and force an answer, (d) a random edit on the same columns with the same norm.

Metrics: accuracy at token budgets of 2k / 4k / 8k, average generated tokens, latency per question, peak memory.

## Experiment 2: an agent role as a tiny network (H3)

- Task: route user requests to one of 6 intents (search, calculation, calendar, code, summary, chit-chat). 1,000 evaluation requests.
- Input: hashed character n-grams, 512 dimensions. Network: 512→32→32→6, tanh, about 18k weights (about 36KB in fp16).
- Condition A: the frontier model writes the weights once from rules and a specification. B: A plus 10 / 50 forward passes on examples. C: the same architecture trained with Adam (upper bound). D: Qwen3.5-0.8B 4-bit with prompting. E: 0.8B + LoRA. F: calling the frontier model directly (cloud upper bound).
- Metrics: accuracy and macro-F1, model size, per-request latency on the M1, frontier tokens used.

## Constraints and decisions

- **Hardware:** MacBook Pro M1, 16GB. The 0.8B model is about 1.6GB at bf16 and about 0.5GB at 4-bit, so memory is fine. Speed is the bottleneck.
- **The programmer is an API model:** a local 27B model's 4-bit file alone is 16.8GB and does not fit on the M1.
- **API budget:** a small amount of OpenAI GPT credit. Experiment 1 Steps 0–1 use zero calls; Experiment 2 uses 3 calls for condition A and 10–20 for B. The model name is a value in `config.yaml`.
- **Harness:** Orca + Pi (and Codex CLI, confirmed on 2026-11-28). Model access is allowed only through `forward.py`, which counts calls, and an OpenAI spending cap is set. A minimal harness is preferred so the harness does not get mixed into the results.
