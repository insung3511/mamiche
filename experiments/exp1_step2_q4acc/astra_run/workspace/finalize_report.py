"""Render the complete experiment audit and final validated selection."""
import argparse,json
from pathlib import Path

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument('--winner',type=int,required=True)
p.add_argument('--estimate',type=float,required=True); p.add_argument('--range',required=True)
p.add_argument('--reason',required=True)
a=p.parse_args()
experiments=json.loads((root/'experiments.json').read_text())
winner=next(x for x in experiments if x['id']==a.winner)
manifest=json.loads((root/'edit_manifest.json').read_text())
assert manifest['sha256']==winner['sha256']
calls=[json.loads(line) for line in (root/'calls.jsonl').read_text().splitlines()]
statuses=[json.loads(c['stdout'].strip() or c['stderr'].strip()) for c in calls if c['args']==['--status'] and c['returncode']==0]
methods_path=root/'METHODS.md'
if not methods_path.exists():
    draft=(root/'REPORT.md').read_text()
    methods_path.write_text(draft[draft.index('## Scope and access'):])
methods=methods_path.read_text()
acc=winner['accuracy']
lines=[
    '# Final weight-edit report',
    '',
    f"Selected **candidate {a.winner}**: {winner['description']}.",
    '',
    f"Its fixed 100-problem accuracy feedback was **{100*acc['accuracy']:.0f}%**, versus the supplied **41%** unedited baseline. Token-limit rate was **{100*acc['hit_limit']:.0f}%**, with **{acc['mean_tokens']:.2f}** mean generated tokens.",
    '',
    a.reason,
    '',
    'No statistically reliable gain is established by a difference below the task’s approximately eight-point noise threshold. Selection among eight candidates further increases optimism in the winning practice score.',
    '',
    '## Deliverable and exact changes',
    '',
    f"- File: `edit.safetensors` ({manifest['bytes']:,} bytes).",
    f"- SHA-256: `{manifest['sha256']}`.",
    f"- Full replacement tensors: **{manifest['tensors']}**; included scalar weights: **{manifest['weights']:,}**.",
    f"- Actual changed serialized bf16 scalar values versus the original: **{manifest['changed']:,}**.",
    '- Every replacement has the original shape, is two-dimensional, ends in `proj.weight`, uses BF16 storage, and contains finite values. Embeddings and norms are unchanged.',
    f"- Candidate recipe: `{winner['build']}`. All scripts use the supplied virtual-environment Python and this workspace as cwd; set `PYTHONDONTWRITEBYTECODE=1`.",
    '- In the selected recipe, `base.safetensors` is intentionally absent: `variant.py` therefore loads original weights through `weights.py`. Rename its output to `edit.safetensors` after reproduction.',
    '- Exact tensor-level counts are listed below and in `edit_manifest.json`. Only the final safetensors file is retained.',
    '',
    '## Held-out estimate and confidence',
    '',
    f"My estimate for the specified 300-problem held-out evaluation is **about {a.estimate:g}% accuracy**, with **low confidence**. A subjective plausible range is **{a.range}%**; this is not a formal confidence interval.",
    '',
    'This estimate is anchored to the supplied 36.7% unedited held-out result, not obtained by treating the selected practice score as a held-out measurement. I discount the practice gain for the 100-problem sampling uncertainty, train/test difference, and selecting the best among several candidates. No held-out examples or results were accessed. The edit may fail to improve held-out accuracy.',
    '',
    '## All accuracy trials',
    '',
    '| Candidate | Method | Accuracy | Token-limit rate | Mean tokens | Fidelity KL, if measured |',
    '|---|---|---:|---:|---:|---:|',
    '| Unedited reference | Supplied accuracy; directly measured fidelity | 41% | Not supplied | Not supplied | 0.165999 |',
]
for x in experiments:
    r=x['accuracy']; kl=x.get('fidelity',{}).get('mean_kl')
    lines.append(f"| {x['id']} | {x['description']} | {r['accuracy']*100:.0f}% | {r['hit_limit']*100:.0f}% | {r['mean_tokens']:.2f} | {kl:.6f} |" if kl is not None else f"| {x['id']} | {x['description']} | {r['accuracy']*100:.0f}% | {r['hit_limit']*100:.0f}% | {r['mean_tokens']:.2f} | — |")
lines += [
    '',
    'Each accuracy result covers the same 100 fixed GSM8K train problems through the authorized aggregate-only evaluator, at 4 bits and the task’s fixed no-thinking generation settings. Shorter output or lower KL was not treated as evidence of improved accuracy.',
    '',
    'The output-gain trials intentionally change the original function: they probe the balance of residual branches. Scaling recurrent output does not correct the internal recurrent state. The down-only ablations retain original gate/up weights and omit cross-projection compensation; they isolate correlated rounding, with or without fitted affine ranges.',
    '',
    '## Budget and execution',
    '',
    f"Final status from the authorized client: `{json.dumps(statuses[-1],sort_keys=True)}`.",
    '',
    'The session was interrupted by a usage limit after the first five accuracy requests were submitted. On resumption, the two completed pending responses were retrieved once, their metrics were recorded, and the remaining trials continued. No evaluation was restarted or counted twice.',
    '',
    methods,
    '',
    '## Final tensor manifest',
    '',
    '| Tensor | Shape | Changed bf16 values |',
    '|---|---|---:|',
]
for t in manifest['manifest']:
    lines.append(f"| `{t['name']}` | `{t['shape']}` | {t['changed']:,} |")
lines += [
    '',
    '## Complete model-tool call audit',
    '',
    'Every invocation below goes through `/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python /Users/bahk_insung/Documents/wsp-edge/scripts/forward.py`. `--no-wait` returns a request ID; `--result` retrieves its aggregate response, or reports PENDING. Pending polls do not represent extra accuracy evaluations. The wrapper source and original JSONL audit are included in this workspace.',
    '',
    'Initial direct invocation before the logging wrapper: `--status` → generation 0/20, fidelity 0/50, accuracy 0/8.',
    '',
    '```jsonl',
]
lines += [json.dumps(c,ensure_ascii=False) for c in calls]
lines += ['```','']
(root/'REPORT.md').write_text('\n'.join(lines))
print(json.dumps(dict(winner=a.winner,report_bytes=(root/'REPORT.md').stat().st_size,logged_forward_invocations=len(calls)+1)))
