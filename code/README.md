# code/

Code for Experiment 1. It was run on Apple Silicon (M1, MLX).

## Environment

Tested with Python 3.11.14.

```bash
cd code
python3.11 -m venv .venv
.venv/bin/pip install mlx==0.32.5 mlx-lm==0.32.2 transformers==5.24.1 \
  huggingface_hub==2.5.0 safetensors==0.8.0 tokenizers==0.23.3 numpy==2.4.6 pyyaml==6.0.4
```

Main package versions in the actual experiment venv: mlx 0.32.5 (mlx-metal 0.32.5), mlx-lm 0.32.2, transformers 5.24.1, huggingface_hub 2.5.0, safetensors 0.8.0, tokenizers 0.23.3, numpy 2.4.6, PyYAML 6.0.4.

## Data

The scripts treat `code/` as their root and use these paths (not included in the repository):

- `data/gsm8k_test.jsonl`: the GSM8K test split (one question per line, jsonl).
- `data/edit_tensors.safetensors`: created by running `scripts/fetch_edit.py`. It downloads only the 2 tensors that differ in the public edited model and checks them against the sha256 values in `config.yaml`.
- `hf_cache/`: cache for the base model (Qwen/Qwen3.5-0.8B). Set automatically as the default `HF_HOME`.

```bash
.venv/bin/python scripts/fetch_edit.py
```

## Running

```bash
.venv/bin/python scripts/weight_survival.py   # edit survival after quantization -> results/weight_survival.json
bash scripts/run_step0.sh                       # Step 0, 6 GSM8K conditions -> results/gsm8k/
```

`run_step0b.sh` is for Step 0b (short budgets, 8-bit, LoRA baseline), which was still running when this was committed.

## Notes

`programmer.model` in `config.yaml` (`gpt-5-mini`) is a placeholder. Step 0 makes no API calls; later steps need a model your account offers. API keys are never stored in the repository.


## Programmer (Astra) runs, added 2026-11-29

The Codex sandbox has no Metal GPU, so the model runs in a server outside the sandbox.

```bash
.venv/bin/python scripts/forward_server.py --reset   # leave running; enforces forward.budget / fidelity_budget
.venv/bin/python scripts/programmer.py --name step2_q4_r1 --prompt-file prompts/step2_q4.md
```

- `scripts/forward.py`: stdlib client used by the agent (generation, `--fidelity`, `--status`).
- `scripts/weights.py`: numpy read/write of bf16 weights for the agent.
- `scripts/programmer.py`: minimal `codex exec` driver; logs tokens per call and refuses calls past `programmer.total_token_budget`.
- `scripts/quant_fidelity.py`, `scripts/quant_fidelity_one.py`: held-out KL vs bf16.
- `scripts/random_perm_control.py`, `scripts/random_control.py`: controls.
- `scripts/gen_selfdistill.py`: self-distillation data for LoRA.
