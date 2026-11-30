#!/bin/bash
# After Astra run r2: held-out KL + GSM8K test 300 (4-bit, no-think, 2k) + stats vs base.
cd "$(dirname "$0")"
PY=../.venv/bin/python
RUN=../runs/${1:-step2_q4acc_r1}/workspace
E=$RUN/edit.safetensors
[ -f "$E" ] || { echo "NO_EDIT_FILE"; echo ALL_DONE; exit 0; }
pkill -f forward_server.py
echo "### heldout fidelity"; $PY quant_fidelity_one.py $E 2>&1 | grep -v -E "Warning|Fetching|INFO"
echo "### eval"; $PY eval_gsm8k.py --variant base --no-think --max-tokens 2048 --n 300 --bits 4 --weights $E --tag _astraacc_n300 2>&1 | grep -v -E "Warning|Fetching"
echo ALL_DONE
