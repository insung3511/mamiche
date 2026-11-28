#!/bin/bash
# Exp 1 Step 0: GSM8K 50 problems, max 8192 tokens, conditions in priority order.
cd "$(dirname "$0")"
PY=../.venv/bin/python
run() { $PY eval_gsm8k.py "$@" 2>&1 | grep -v -E "Warning|Fetching"; }
run --variant base   --bits 4
run --variant edited --bits 4
run --variant base   --bits 4 --no-think
run --variant random --bits 4
run --variant edited --bits 0
run --variant base   --bits 0
echo ALL_DONE
