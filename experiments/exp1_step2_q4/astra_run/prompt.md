Your workspace is /Users/bahk_insung/Documents/wsp-edge/runs/step2_q4_r1/workspace ; write files only there. Access the Qwen model only via /Users/bahk_insung/Documents/wsp-edge/.venv/bin/python /Users/bahk_insung/Documents/wsp-edge/scripts/forward.py (call budget enforced).

# Task: program the weights of a small LLM so it survives 4-bit quantization (no training)

You are editing the weights of **Qwen/Qwen3.5-0.8B** directly. There is no gradient descent: you read the weights, reason about them, and write new bf16 values.

## Goal

The model will be deployed **4-bit quantized** on an edge device. Make the 4-bit model behave as closely as possible to the original **bf16** model.

- Quantizer: MLX affine, 4 bits, **group size 64 along the last (input) dimension** of every Linear weight `[out, in]`; per group, `scale = (max - min) / 15`, `bias = min`, values rounded to the nearest level. Embeddings are quantized the same way. Your edit is applied in bf16 **before** quantization.
- **Metric (lower is better):** mean per-token KL(p_bf16_original || p_4bit_edited) on fixed texts (the model's own no-thinking answers to GSM8K train problems), plus top-1 agreement. Your edit may change the bf16 function, but the reference is always the *unedited* bf16 model.
- Current 4-bit model: mean KL ≈ 0.166, top-1 agreement ≈ 89.0% on your feedback texts. 8-bit is ≈ 0.0012, so there is a lot of room.
- A previous attempt, sorting MLP intermediate channels by `down_proj` column norm in layers 10–15, gave no real improvement (a random permutation did as well). Weight-norm proxies did not predict the real error.

## Tools (all paths absolute)

- **Weights (CPU, numpy):** `/Users/bahk_insung/Documents/wsp-edge/scripts/weights.py`
  `list_tensors()`, `load(name) -> np.float32`, `save_edit({name: array}, path)`. Run with `/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python` (numpy and safetensors installed). Unlimited CPU use is fine; you can simulate the quantizer in numpy.
- **Fidelity feedback (budgeted):** `/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python /Users/bahk_insung/Documents/wsp-edge/scripts/forward.py --fidelity --bits 4 [--weights <your .safetensors>]`
  Returns `{"mean_kl", "top1_agree", "tokens"}` against the bf16 original. Takes about 30–70 s. **Budget: 100 calls.**
- **Generation (budgeted):** same script without `--fidelity` (`--bits 4 --no-think --max-tokens 2048 --prompt ...`). **Budget: 20 prompts.** Returns text only. Use it only for sanity checks.
- `--status` shows both budgets. Calls past a budget are refused.

## Rules

- No gradient descent, autograd, optimizers, or training. Linear algebra, closed-form transforms, numpy simulation of the quantizer, and choosing between candidates with the fidelity tool are all fine.
- Edit only 2-D projection weights (names ending in `proj.weight`). Save full replacement tensors with `save_edit`. Embeddings and norms cannot be edited.
- Do **not** read: `data/` (except through the tools), anything under `results/`, `runs/` (other than your own workspace), or `RESULTS_*.md`.
- Write files only in your workspace (given above).

## Deliverables (in your workspace)

1. `edit.safetensors`: your final edit.
2. `REPORT.md`: what you changed and why; which tensors; how many weights changed; every fidelity/generation call and what it told you; your own estimate of the held-out effect and your confidence.

The final evaluation uses different held-out texts and GSM8K test problems you have not seen.
