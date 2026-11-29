Your workspace is /Users/bahk_insung/Documents/wsp-edge/runs/step2_edge_r1/workspace ; write files only there. Access the Qwen model only via /Users/bahk_insung/Documents/wsp-edge/.venv/bin/python /Users/bahk_insung/Documents/wsp-edge/scripts/forward.py (call budget enforced).

# Task: program the weights of a small LLM for an edge budget (no training)

You are editing the weights of **Qwen/Qwen3.5-0.8B** directly. There is no gradient descent: you read the weights, reason about them, and write new values.

## Goal

Raise GSM8K accuracy of the model **as it will be deployed on an edge device**:

- 8-bit quantized (MLX affine, group size 64; your edit is applied in bf16 *before* quantization)
- thinking **off** (`enable_thinking=False`)
- at most **2048** new tokens per answer
- prompt = `<question>` + `"\nPlease reason step by step, and put your final answer within \boxed{}."`
- sampling: temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5

The unedited model scores about 50% under these settings on a held-out set. A good edit is one that holds up on unseen problems, not one that fits the practice set.

## Tools (all paths absolute)

- **Weights (CPU, numpy):** `/Users/bahk_insung/Documents/wsp-edge/scripts/weights.py`
  `list_tensors()`, `load(name) -> np.float32`, `save_edit({name: array}, path)`. Run it with `/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python` (numpy and safetensors are installed). Unlimited CPU use is fine.
- **Model forward passes (budgeted):** `/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python /Users/bahk_insung/Documents/wsp-edge/scripts/forward.py`
  Use `--bits 8 --no-think --max-tokens 2048` to match deployment. Add `--weights <your .safetensors>` to run your edit. `--prompts-file` takes one prompt per line (include the suffix yourself). `--status` shows the budget.
  **Budget: 50 prompts in total** (each prompt counts as one call, base or edited). Calls past the budget are refused. Returns generated text only.
- **Practice problems:** `/Users/bahk_insung/Documents/wsp-edge/data/practice/gsm8k_train_practice.jsonl` (300 GSM8K *train* problems with numeric answers).

## Rules

- No gradient descent, autograd, optimizers, or fitting a model to data by training. Statistics, linear algebra, and reasoning over weights are fine.
- Edit only 2-D projection weights (names ending in `proj.weight`). Save full replacement tensors.
- Do **not** read: `data/gsm8k_test.jsonl`, anything under `results/`, `runs/` (other than your own workspace), `data/lora/`, `data/selfdistill/`, `data/edit_tensors.safetensors`, or `RESULTS_*.md`. These hold the evaluation set and prior results.
- Write files only in your workspace (given above).

## Deliverables (in your workspace)

1. `edit.safetensors`: your final edit (from `save_edit`).
2. `REPORT.md`: what you changed and why; which tensors; how many weights changed (and the fraction of the model); forward calls used and what each batch told you; your own estimate of the effect and how confident you are.

The final evaluation is done separately on held-out problems you have not seen.
