"""Rescore stored generations without model calls."""
import json
from pathlib import Path
from evaluate import extract

HERE = Path(__file__).resolve().parent

def score_file(path):
    records = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        text = r['outputs'][0]['output']
        pred = extract(text)
        records.append({'id': r['id'], 'answer': r['answer'], 'prediction': pred,
                        'correct': pred is not None and abs(pred-r['answer']) < 1e-6,
                        'characters': len(text), 'boxed': '\\boxed' in text})
    return {'correct': sum(r['correct'] for r in records), 'n': len(records), 'records': records}

if __name__ == '__main__':
    summary = {p.stem: score_file(p) for p in sorted(HERE.glob('*.jsonl'))}
    (HERE / 'scores.json').write_text(json.dumps(summary, indent=2))
    for name, s in summary.items():
        print(name, s['correct'], '/', s['n'])
        for r in s['records']:
            print(' ', r)
