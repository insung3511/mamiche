#!/bin/bash
# After Astra's run: evaluate its edit on held-out test 50 (q8, no-think, 2k tokens) + controls.
cd "$(dirname "$0")"
PY=../.venv/bin/python
RUN=../runs/${1:-step2_edge_r1}/workspace
E=$RUN/edit.safetensors
[ -f "$E" ] || { echo "NO_EDIT_FILE"; echo ALL_DONE; exit 0; }
$PY random_perm_control.py $E $RUN/random_control.safetensors 0
run() { echo "### eval $*"; $PY eval_gsm8k.py "$@" 2>&1 | grep -v -E "Warning|Fetching"; }
run --variant base --bits 8 --no-think --max-tokens 2048 --weights $E --tag _astra
run --variant base --bits 8 --no-think --max-tokens 2048 --weights $RUN/random_control.safetensors --tag _astra_random
run --variant base --bits 8 --no-think --max-tokens 2048 --tag _ref
run --variant base --bits 4 --no-think --max-tokens 2048 --weights $E --tag _astra
run --variant base --bits 4 --no-think --max-tokens 2048 --weights $RUN/random_control.safetensors --tag _astra_random
run --variant base --bits 4 --no-think --max-tokens 2048 --tag _ref
echo "### quant fidelity"; $PY quant_fidelity.py $RUN 2>&1 | grep -v -E "Warning|Fetching"
echo ALL_DONE
