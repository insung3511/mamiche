#!/bin/bash
# Exp 1 Step 0b: short-budget conditions, 8-bit, and LoRA (gradient) baseline.
cd "$(dirname "$0")"
PY=../.venv/bin/python
run() { echo "### eval $*"; $PY eval_gsm8k.py "$@" 2>&1 | grep -v -E "Warning|Fetching"; }
# 4-bit short budget
run --variant edited --bits 4 --no-think
run --variant base   --bits 4 --think-budget 2048 --answer-tokens 1024
run --variant edited --bits 4 --think-budget 2048 --answer-tokens 1024
# 8-bit
run --variant base   --bits 8 --no-think
run --variant edited --bits 8 --no-think
run --variant base   --bits 8
run --variant edited --bits 8
# LoRA on GSM8K train (no-think format), then eval
echo "### lora train"
HF_HOME=../hf_cache $PY -m mlx_lm lora --model Qwen/Qwen3.5-0.8B --train --data ../data/lora \
  --iters 600 --batch-size 2 --learning-rate 1e-4 --mask-prompt --num-layers 16 --grad-checkpoint \
  --steps-per-report 50 --steps-per-eval 200 --val-batches 25 --max-seq-length 512 \
  --adapter-path ../results/lora_gsm8k 2>&1 | grep -v -E "Warning|Fetching" | tr '\r' '\n' | grep -E "iter|val|Train|Saved|Iter" 
run --variant base --bits 4 --no-think --adapter ../results/lora_gsm8k
run --variant base --bits 0 --no-think
run --variant base --bits 0 --no-think --adapter ../results/lora_gsm8k
echo ALL_DONE
