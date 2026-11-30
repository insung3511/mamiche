#!/bin/bash
# Second sample (seed 1) on the same 300 test problems to tighten paired comparisons.
cd "$(dirname "$0")"
PY=../.venv/bin/python
C="--variant base --no-think --max-tokens 2048 --n 300 --bits 4 --seed 1"
run() { echo "### eval $*"; $PY eval_gsm8k.py "$@" 2>&1 | grep -v -E "Warning|Fetching"; }
run $C --tag _n300_s1
run $C --weights ../runs/step2_q4acc_r1/workspace/edit.safetensors --tag _astraacc_n300_s1
run $C --model-path ../results/baselines/gptq_mlp_q4 --tag _gptqmlp_n300_s1
echo ALL_DONE
