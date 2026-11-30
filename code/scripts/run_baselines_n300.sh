#!/bin/bash
# GSM8K test 300, 4-bit, thinking off, 2k tokens: original vs Astra vs GPTQ-MLP vs AWQ (+ 8-bit original).
cd "$(dirname "$0")"
PY=../.venv/bin/python
E=../runs/step2_q4_r1/workspace/edit.safetensors
run() { echo "### eval $*"; $PY eval_gsm8k.py "$@" 2>&1 | grep -v -E "Warning|Fetching"; }
C="--variant base --no-think --max-tokens 2048 --n 300"
run $C --bits 4 --tag _n300
run $C --bits 4 --weights $E --tag _astraq4_n300
run $C --model-path ../results/baselines/awq_q4 --bits 4 --tag _awq_n300
run $C --model-path ../results/baselines/gptq_mlp_q4 --bits 4 --tag _gptqmlp_n300
run $C --bits 8 --tag _n300
echo ALL_DONE
