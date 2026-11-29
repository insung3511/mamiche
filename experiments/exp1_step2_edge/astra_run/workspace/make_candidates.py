"""Fixed, data-free residual-gain edits. No training or activation fitting."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/Users/bahk_insung/Documents/wsp-edge/scripts')
from weights import load, save_edit

HERE = Path(__file__).resolve().parent
LAYERS = [3, 7, 11, 15, 19, 23]
for label, scale in [('attention_up', 1.08), ('attention_down', 0.92)]:
    tensors = {f'model.language_model.layers.{i}.self_attn.o_proj.weight':
               load(f'model.language_model.layers.{i}.self_attn.o_proj.weight') * np.float32(scale)
               for i in LAYERS}
    save_edit(tensors, str(HERE / (label + '.safetensors')))
    print(label, scale, sum(w.size for w in tensors.values()))
(HERE / 'experiment_plan.json').write_text(json.dumps({
    'candidate_family': 'Uniform residual gain on the six full-attention output projections',
    'layers': LAYERS, 'scales': [1.08, 0.92],
    'rationale': 'Probe the balance between contextual attention contributions and the residual stream, preserving learned directions. Weight statistics do not establish the favorable direction.',
    'screen': '10 random fixed practice problems: baseline and both candidates (30 calls)',
    'confirmation': 'Selected candidate and baseline on 10 disjoint problems (20 calls)',
    'selection': 'Choose the higher screen accuracy candidate; ties favor 1.08. Freeze its tensors before confirmation; do not tune further.',
    'risk': 'Small stochastic sample; candidate selection biases screening gains. Confirmation can reveal but cannot exclude regressions.',
    'alternatives_rejected': ['Outlier clipping: no weight-only evidence of damaged channels',
                              'Function-preserving MLP balancing: plausible quantization improvement but 8-bit error is already small; prioritizing a modest behavioral intervention']
}, indent=2))
