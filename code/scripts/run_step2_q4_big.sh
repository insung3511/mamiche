#!/bin/bash
# Larger GSM8K check (200 test problems) for the 4-bit Astra edit vs base.
cd "$(dirname "$0")"
PY=../.venv/bin/python
E=../runs/step2_q4_r1/workspace/edit.safetensors
run() { echo "### eval $*"; $PY eval_gsm8k.py "$@" 2>&1 | grep -v -E "Warning|Fetching"; }
run --variant base --bits 4 --no-think --max-tokens 2048 --n 200 --tag _n200
run --variant base --bits 4 --no-think --max-tokens 2048 --n 200 --weights $E --tag _astraq4_n200
run --variant base --bits 8 --no-think --max-tokens 2048 --n 200 --tag _n200
echo ALL_DONE
