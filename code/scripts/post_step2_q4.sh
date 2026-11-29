#!/bin/bash
# After Astra's 4-bit run: held-out KL (raw[:40]) and GSM8K test 50 at 4-bit, vs base.
cd "$(dirname "$0")"
PY=../.venv/bin/python
RUN=../runs/${1:-step2_q4_r1}/workspace
E=$RUN/edit.safetensors
[ -f "$E" ] || { echo "NO_EDIT_FILE"; echo ALL_DONE; exit 0; }
echo "### heldout fidelity"; $PY quant_fidelity_one.py $E 2>&1 | grep -v -E "Warning|Fetching|INFO"
run() { echo "### eval $*"; $PY eval_gsm8k.py "$@" 2>&1 | grep -v -E "Warning|Fetching"; }
run --variant base --bits 4 --no-think --max-tokens 2048 --weights $E --tag _astraq4
echo ALL_DONE
