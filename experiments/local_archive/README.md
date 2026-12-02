# Local archive (M1 Mac, 2026-11-27 – 2026-12-01)

Files from the original local working folder that were not otherwise in this repository,
archived before the local copy was deleted.

- `logs/`: queue/run logs, programmer (Astra) and forward-call logs, forward_queue responses,
  and `quant_fidelity_heldout_gptq_q4.json` (full-model GPTQ on Qwen3.5, which broke: KL ~16).
- `runs/<run>/`: Codex stdout of each Astra run.
- `data/selfdistill/`: self-distillation data (model's own GSM8K train solutions; slow to regenerate on M1).
- `data/lora/`, `data/practice/`: LoRA SFT data and the Astra practice set.
- `lora_adapters/`: Step 0b/0c LoRA adapters (gsm8k gold SFT, self-distill, smoke).

Not archived (regenerable or too large for GitHub): Astra edit.safetensors files (rebuild with the
code under `experiments/*/astra_run/workspace`), AWQ/GPTQ-MLP baseline models (`code/scripts/baseline_quant.py`),
GSM8K raw data, the public edit tensors (HF), the venv and HF cache.
