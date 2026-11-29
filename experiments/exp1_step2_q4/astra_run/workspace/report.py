"""Audit the selected artifact and write the complete experiment record."""
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from experiment import ROOT, list_tensors, load

MEANINGS = {
 'unedited_baseline':'Measured the original deployment baseline.',
 'affine_fit_all':'Unweighted endpoint fitting helped KL modestly; top-1 was flat.',
 'fit_plus_scale05':'Half-strength analytic MLP scaling substantially improved KL.',
 'light_clip096_all':'Lighter endpoint clipping helped, but less than analytic scaling.',
 'scale05_mlp_only':'Removing the attention edits improved both metrics.',
 'fit_plus_scale1':'Full-strength scaling was worse than half-strength scaling.',
 'scale05_weighted_fit':'Activation-weighted down-projection endpoint fits improved KL further.',
 'random_scale05_control':'Randomly assigning the same scales lost most of the benefit, supporting the analytic importance estimate.',
 'scale05_mlp_rownorm1':'Restoring row norms improved KL from 0.135158 to 0.132213 and increased top-1 agreement.',
 'scale05_weighted_mlp_only':'Leaving attention untouched improved KL from 0.133987 to 0.129758 and increased top-1 agreement.',
 'scale025_weighted_mlp_only':'Quarter-strength scaling worsened KL versus half-strength scaling, despite slightly higher top-1 agreement.',
 'scale05_mlp_mean05':'The mean correction worsened both metrics relative to the uncorrected MLP-only scale05 candidate; rejected.',
 'scale05_mlp_compensate1':'Tested a closed-form correction for quantized gate/up feature attenuation.',
 'weighted_mlp_rownorm1':'Only a tiny KL improvement (0.000129) over weighted fitting alone, with slightly lower top-1 agreement.',
 'weighted_mlp_energy1':'Lowest feedback KL; input-weighted row-energy restoration improved KL slightly, while lowering top-1 versus weighted fitting alone.',
 'weighted_mlp_rownorm05':'Tested half-strength row-energy restoration.',
 'final_artifact_verification':'Re-scored the exact submitted edit.safetensors artifact.',
}

GENERATION_FINDINGS = {
 'final_arithmetic_sanity':'Failed the arithmetic check: answered 166 instead of 129 by omitting the 37 bolts used. This triggered two control calls.',
 'unedited_q4_arithmetic_control':'The unedited 4-bit model made the same omission and answered 166. The observed error is not specific to the edited candidate.',
 'unedited_bf16_arithmetic_control':'The original bf16 reference also omitted the subtraction and answered 166. This is an existing reference-model reasoning failure, not evidence of an edit-induced regression. All three models failed this arithmetic check.',
}


def main():
    path=ROOT/'edit.safetensors'
    with path.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0]
        header=json.loads(f.read(length))
    allowed={n:shape for n,_,shape in list_tensors() if len(shape)==2 and n.endswith('proj.weight')}
    stats=[]
    for n,m in sorted(header.items()):
        assert n in allowed and m['dtype']=='BF16' and m['shape']==allowed[n]
        w=load(n)
        y=load(n,path)
        assert np.isfinite(y).all()
        stats.append(dict(name=n,shape=list(y.shape),size=y.size,changed=int(np.count_nonzero(y!=w))))
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    audit=dict(sha256=digest,bytes=path.stat().st_size,tensors=len(stats),
               weights_stored=sum(s['size'] for s in stats),weights_changed=sum(s['changed'] for s in stats),details=stats)
    (ROOT/'final_audit.json').write_text(json.dumps(audit,indent=2))
    calls=[json.loads(s) for s in (ROOT/'calls.jsonl').read_text().splitlines()]
    calls=[c for c in calls if c['event']=='finish']
    def budget(c):
        return json.loads(c['stderr'].strip().splitlines()[-1])
    fidelity=sorted([c for c in calls if c['kind']=='fidelity'],key=lambda c:budget(c)['fidelity_used'])
    generation=[c for c in calls if c['kind']=='generation']
    baseline=next(c['metrics'] for c in fidelity if c['label']=='unedited_baseline')
    final=next(c['metrics'] for c in fidelity if c['label']=='final_artifact_verification')
    selection=json.loads((ROOT/'selection.json').read_text())
    lines=['# Quantization edit report','',
      f"Final artifact: `edit.safetensors` ({audit['bytes']:,} bytes), SHA-256 `{digest}`.",'',
      f"Final feedback KL **{final['mean_kl']:.9f}**, versus **{baseline['mean_kl']:.9f}** baseline: "
      f"**{100*(1-final['mean_kl']/baseline['mean_kl']):.2f}% lower**. Top-1 agreement "
      f"**{100*final['top1_agree']:.4f}%**, versus **{100*baseline['top1_agree']:.4f}%**. "
      f"Each fidelity evaluation used {final['tokens']:,} tokens. These are feedback-set results, not held-out results.",'',
      '## Selected method','',selection['description'],'',
      'The scaling estimate assumes isotropic Gaussian input before the MLP RMSNorm gain. For each intermediate neuron, '
      'let g and u be its gate and up rows multiplied by the read-only gain (1 + post_attention_layernorm.weight). '
      'Set vg=g·g, vu=u·u, and c=g·u. Compute the second moment of SiLU(gx)(ux) as '
      '(vu − c²/vg) E[SiLU(z)²] + (c²/vg²) E[z² SiLU(z)²], where z~N(0,vg); '
      'the scalar expectations use 32-point Gauss–Hermite quadrature. This uses no text or model activations. '
      'For scaling exponent alpha, a=(moment/geometric_mean(moment))^(alpha/2), clamped to [0.25,4]. '
      'Up rows become U/a and down columns become D*a. This reciprocal transform alone preserves the real-arithmetic MLP function; '
      'bf16 serialization and subsequent endpoint edits introduce approximation.','',
      'Endpoint fitting works independently on each input-axis group of 64. Five initial range fractions '
      '(0.90, 0.94, 0.98, 1.00, 1.02) each receive three fixed-code affine least-squares fits, solved '
      'directly from 2×2 normal equations. Endpoints are rounded to bf16; original interior entries are retained '
      'unless clipping or an extremum update is needed. The candidate with least simulated reconstruction error '
      'is retained per group, including the unchanged group as a fallback. Weighted variants use '
      'moment/a² for down-projection columns; other projections use ordinary squared error. '
      'This is deterministic linear algebra and quantizer simulation, with no gradients, autograd, optimizer, or training.','',
      'The simulation follows the supplied min/max affine quantizer in float32 after bf16 weight rounding. '
      'The real deployment metrics, rather than simulated error alone, determined selection.','',
      '## Scope and verification','',
      f"There are **{audit['tensors']} full replacement tensors**, containing **{audit['weights_stored']:,} scalar weights**. "
      f"Exactly **{audit['weights_changed']:,} bf16 scalar values differ** from the original weights. "
      'All keys have the permitted `proj.weight` suffix, all shapes match the originals, all dtypes are BF16, '
      'and every value is finite. Embeddings, normalization tensors, and all omitted weights remain unedited.','',
      'Serialization calls the supplied `save_edit` for every full replacement tensor, then streams those '
      'unaltered bf16 tensor bytes into a combined safetensors file. This avoids the helper’s large whole-file '
      'concatenation buffers. The final artifact was accepted and scored by the official forward tool.','',
      '## Every fidelity call','',
      '| Call | Candidate | Mean KL | Top-1 agreement | What it established |',
      '|---:|---|---:|---:|---|']
    for c in fidelity:
        m=c.get('metrics',{})
        lines.append(f"| {budget(c)['fidelity_used']} | `{c['label']}` | {m.get('mean_kl',float('nan')):.9f} | "
                     f"{100*m.get('top1_agree',0):.4f}% | {MEANINGS.get(c['label'],'Additional comparison; see calls.jsonl for the exact recipe.')} |")
    lines+=['','`calls.jsonl` preserves each exact command, response, budget counter, and available recipe/hash. '
            'Candidate filenames were reused only after their associated evaluations completed. Superseded large '
            'candidate files were removed to stay within available disk space.','',
            '## Every generation call','']
    if not generation:
        lines+=['No generation calls were made.']
    for c in generation:
        prompt=c['command'][c['command'].index('--prompt')+1]
        output=json.loads(c['stdout'])['output']
        lines += [f"### {c['label']}",'',f'Prompt: {prompt}','', GENERATION_FINDINGS[c['label']], '',
                  'Response from the tool:', '', '```text',output,'```','',
                  'This is a basic arithmetic and output-format sanity check, not a GSM8K accuracy estimate.','']
    lines+=['## Budget and execution notes','',
            f"Used {len(fidelity)} of 100 fidelity calls and {len(generation)} of 20 generation prompts. "
            'Status requests are recorded separately in the workspace and do not consume either budget. '
            'Two initial CPU candidate saves failed with temporary disk exhaustion (light clipping and alpha=1 scaling). '
            'Both were rebuilt successfully; neither failed save was submitted for evaluation. No model access '
            'occurred outside the provided forward.py interface. Weights were read through the provided weights.py interface. '
            'No prohibited dataset, results, other run, or held-out files were read.','',
            '## Held-out estimate and confidence','',selection['heldout'],'',
            'Candidate selection used the same feedback texts repeatedly, so the best observed number is subject '
            'to selection bias. The analytic Gaussian proxy does not capture actual hidden-state covariance, '
            'and the untouched embedding and linear-attention input quantization remain sources of error. '
            'I have not measured GSM8K test accuracy or held-out fidelity.','',
            '## Reproduction','',selection['reproduction'],'',
            'Scripts: `experiment.py` (quantizer, closed-form endpoint fits, serialization, logged tool calls), '
            '`transforms.py` (analytic scaling and controls), `postprocess.py` (moment corrections), '
            '`report.py` (artifact audit and this report). Build logs and recipe JSON files record the intermediate '
            'CPU experiments. No dependencies were added.','',
            '## Exact replacement tensors','',
            '| Tensor | Shape | Changed bf16 values |','|---|---|---:|']
    for s in stats:
        lines.append(f"| `{s['name']}` | {s['shape'][0]} × {s['shape'][1]} | {s['changed']:,} |")
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k!='details'}))


if __name__=='__main__':
    main()
