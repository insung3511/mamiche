Your workspace is /Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace ; write files only there. Access the Qwen model only via /Users/bahk_insung/Documents/wsp-edge/.venv/bin/python /Users/bahk_insung/Documents/wsp-edge/scripts/forward.py (call budget enforced).

# Task: program the weights of a small LLM so its 4-bit version reasons better (no training, no data)

You are editing the weights of **Qwen/Qwen3.5-0.8B** directly. There is no gradient descent and no calibration data: you read the weights, reason about them, and write new bf16 values.

## Goal

The model is deployed **4-bit quantized** (MLX affine, 4 bits, group size 64 along the last/input dimension of every Linear weight `[out, in]`; per group `scale = (max - min) / 15`, `bias = min`, round to nearest; embeddings quantized the same way). Your edit is applied in bf16 before quantization.

**Maximize GSM8K accuracy of the 4-bit model** with thinking off and at most 2,048 new tokens (prompt = question + `"\nPlease reason step by step, and put your final answer within \boxed{}."`; sampling temp 0.6, top_p 0.95, top_k 20, presence penalty 1.5).

Reference points on held-out GSM8K test (300 problems), same settings:

| 4-bit model | accuracy |
|---|---|
| unedited (round-to-nearest) | 36.7% |
| GPTQ on MLP layers, with calibration data | 44.7% |
| AWQ, with calibration data | 37.0% |
| 8-bit unedited | 50.0% |

Important lessons from earlier runs:

- A previous data-free edit (analytic activation-moment estimate → reciprocal up/down channel scaling with α=0.5 + per-group endpoint least-squares fitting, all 24 MLP layers) cut KL vs bf16 on fixed texts by 22% but **did not change accuracy** (36.3%).
- AWQ cut that KL by 56% and also did not change accuracy. **Teacher-forced KL does not predict accuracy here.** GPTQ, which minimizes each layer's output error under its input statistics (error feedback across columns), did help, and it halved runaway answers (token-limit hits 19% → 10%).
- Sorting MLP channels by norm (a function-preserving permutation) did nothing.

## Tools (all paths absolute)

- **Weights (CPU, numpy):** `/Users/bahk_insung/Documents/wsp-edge/scripts/weights.py` (`list_tensors()`, `load(name) -> np.float32`, `save_edit({name: array}, path)`). Run with `/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python`. Unlimited CPU; you can simulate the quantizer in numpy.
- **Accuracy feedback (budgeted, the main signal):** `/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python /Users/bahk_insung/Documents/wsp-edge/scripts/forward.py --accuracy --bits 4 [--weights <edit.safetensors>]`
  Accuracy on 100 fixed GSM8K **train** problems (aggregate only: accuracy, token-limit rate, mean tokens). Unedited 4-bit scores **41%** there. One standard error is about 5 points, so treat differences under ~8 points as noise. Takes about 7 minutes. **Budget: 8 calls.** For long calls you may use `--no-wait` (prints a request id) and later `--result <id>` (prints PENDING until done).
- **Fidelity feedback (budgeted):** `forward.py --fidelity --bits 4 [--weights ...]` → mean KL vs bf16 and top-1 agreement on fixed texts, ~1 minute. **Budget: 50.** Useful for sanity checks, but remember it does not predict accuracy well.
- **Generation (budgeted):** `forward.py --bits 4 --no-think --max-tokens 2048 --prompt ...` (text only). **Budget: 20 prompts.**
- `forward.py --status` shows all budgets. Calls past a budget are refused. The server handles one request at a time.

## Rules

- No gradient descent, autograd, optimizers, or training. Linear algebra, closed-form transforms, numpy simulation of the quantizer, and choosing between candidates with the tools are fine.
- Edit only 2-D projection weights (names ending in `proj.weight`), any layer. Save full replacement tensors with `save_edit`. Embeddings and norms cannot be edited.
- Do **not** read: `data/` (except through the tools), anything under `results/`, `runs/` (other than your own workspace), or `RESULTS_*.md`.
- Write files only in your workspace (given above). Disk space is limited: keep at most two candidate `.safetensors` files at a time and delete superseded ones.

## Deliverables (in your workspace)

1. `edit.safetensors`: your final edit.
2. `REPORT.md`: what you changed and why; which tensors; how many weights changed; every tool call and what it told you; your own estimate of the held-out test accuracy and your confidence.

The final evaluation uses 300 held-out GSM8K test problems and held-out texts you have not seen.
