"""Evaluate the frozen candidate on untouched practice examples."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from summarize import score_file
HERE = Path(__file__).resolve().parent
if any((HERE / (label+'_confirmation.jsonl')).exists() for label in ['base', 'edit']):
    raise SystemExit('Confirmation already started; refusing to repeat calls')
scores = {label: score_file(HERE / (label + '_screen.jsonl'))
          for label in ['base', 'attention_up', 'attention_down']}
assert all(s['n'] == 10 for s in scores.values())
selection = json.loads((HERE / 'selection.json').read_text())
sha = hashlib.sha256((HERE / 'edit.safetensors').read_bytes()).hexdigest()
assert sha == selection['sha256']
assert selection.get('frozen_before_permutation_validation_calls', selection.get('frozen_before_confirmation', False))
print(json.dumps(selection), flush=True)
for label, weights in [('base_confirmation', None), ('edit_confirmation', HERE / 'edit.safetensors')]:
    cmd = [sys.executable, '-B', str(HERE / 'evaluate.py'), label, '--split', 'confirmation']
    if weights:
        cmd += ['--weights', str(weights)]
    subprocess.run(cmd, cwd=HERE, check=True)
assert hashlib.sha256((HERE / 'edit.safetensors').read_bytes()).hexdigest() == sha
