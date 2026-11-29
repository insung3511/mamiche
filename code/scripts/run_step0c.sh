#!/bin/bash
# Exp 1 Step 0c: self-distillation LoRA (train on the model's own correct no-think outputs).
cd "$(dirname "$0")"
PY=../.venv/bin/python
echo "### gen"; $PY gen_selfdistill.py --bits 8 --n 1000 --max-tokens 2048 2>&1 | grep -v -E "Warning|Fetching"
echo "### lora train"
HF_HOME=../hf_cache $PY -m mlx_lm lora --model Qwen/Qwen3.5-0.8B --train --data ../data/selfdistill \
  --iters 600 --batch-size 1 --learning-rate 5e-5 --mask-prompt --num-layers 16 --grad-checkpoint \
  --steps-per-report 50 --steps-per-eval 200 --val-batches 20 --max-seq-length 2048 \
  --adapter-path ../results/lora_selfdistill 2>&1 | grep -v -E "Warning|Fetching" | tr '\r' '\n' | grep -E "iter|val|Error|error"
run() { echo "### eval $*"; $PY eval_gsm8k.py "$@" 2>&1 | grep -v -E "Warning|Fetching"; }
run --variant base --bits 8 --no-think --adapter ../results/lora_selfdistill --tag _sd
run --variant base --bits 4 --no-think --adapter ../results/lora_selfdistill --tag _sd
run --variant edited --bits 8 --adapter ../results/lora_selfdistill --tag _sd
echo ALL_DONE
