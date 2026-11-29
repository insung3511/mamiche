"""Run only the authorized forward client; preserve exact deployment prompt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess

HERE = Path(__file__).resolve().parent
PYTHON = '/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python'
FORWARD = '/Users/bahk_insung/Documents/wsp-edge/scripts/forward.py'
DATA = '/Users/bahk_insung/Documents/wsp-edge/data/practice/gsm8k_train_practice.jsonl'
SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'

def extract(text):
    starts = list(re.finditer(r'\\boxed\s*\{', text))
    if not starts:
        return None
    start = starts[-1].end()
    depth = 1
    end = start
    while end < len(text) and depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    if depth:
        return None
    s = text[start:end-1]
    s = re.sub(r'\\(?:text|mathrm)\{[^{}]*\}', '', s)
    s = s.replace(',', '').replace('\\$', '').strip().rstrip('%')
    fraction = re.fullmatch(r'\\(?:d?frac)\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}', s)
    if fraction:
        denominator = float(fraction[2])
        return float(fraction[1])/denominator if denominator else None
    numbers = re.findall(r'-?\d+(?:\.\d+)?', s)
    return float(numbers[0]) if len(numbers) == 1 else None

def main():
    p = argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--weights')
    p.add_argument('--split', choices=['screen', 'confirmation'], default='screen')
    a = p.parse_args()
    manifest = HERE / 'sample.json'
    if not manifest.exists():
        rows = [json.loads(x) for x in Path(DATA).read_text().splitlines()]
        selected = random.Random(20261129).sample(rows, 20)
        manifest.write_text(json.dumps({'seed': 20261129, 'screen': selected[:10],
                                        'confirmation': selected[10:]}, indent=2))
    rows = json.loads(manifest.read_text())[a.split]
    outpath = HERE / (a.label + '.jsonl')
    if outpath.exists():
        raise SystemExit('Refusing to overwrite prior forward evidence')
    weight_path = Path(a.weights).resolve() if a.weights else None
    frozen_hash = hashlib.sha256(weight_path.read_bytes()).hexdigest() if weight_path else None
    for row in rows:
        if weight_path and hashlib.sha256(weight_path.read_bytes()).hexdigest() != frozen_hash:
            raise SystemExit('Weight artifact changed during this evaluation batch')
        prompt = row['question'] + SUFFIX
        cmd = [PYTHON, '-B', FORWARD, '--bits', '8', '--no-think',
               '--max-tokens', '2048', '--prompt', prompt]
        if a.weights:
            cmd += ['--weights', str(Path(a.weights).resolve())]
        proc = subprocess.run(cmd, text=True, capture_output=True,
                              env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        record = {'id': row['id'], 'answer': row['answer'], 'prompt': prompt,
                  'weights': str(weight_path) if weight_path else None, 'weights_sha256': frozen_hash,
                  'stdout': proc.stdout, 'stderr': proc.stderr, 'returncode': proc.returncode}
        if proc.returncode == 0:
            outputs = [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
            record['outputs'] = outputs
            item = outputs[0]
            if isinstance(item, str):
                generated = item
            else:
                generated = item.get('text', item.get('response', item.get('output', '')))
            record['prediction'] = extract(generated)
            record['correct'] = record['prediction'] is not None and abs(record['prediction'] - row['answer']) < 1e-6
        with outpath.open('a') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(json.dumps({k: record.get(k) for k in ['id', 'answer', 'prediction', 'correct', 'returncode']}), flush=True)
        if proc.returncode:
            raise SystemExit(proc.stderr)

if __name__ == '__main__':
    main()
