"""Algebraic channel rescaling; no activations, examples, or training."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, '/Users/bahk_insung/Documents/wsp-edge/scripts')
from weights import load, save_edit
HERE = Path(__file__).resolve().parent
LAYERS = list(range(10, 16))

def quant_surrogate(w):
    groups = w.reshape(-1, 64)
    low = groups.min(axis=1, keepdims=True)
    step = (groups.max(axis=1, keepdims=True)-low)/255
    step = np.maximum(step, np.finfo(np.float32).tiny)
    return (np.rint((groups-low)/step)*step+low).reshape(w.shape)

tensors = {}
rows = []
for i in LAYERS:
    prefix = f'model.language_model.layers.{i}.mlp.'
    up, down, gate = [load(prefix + p + '_proj.weight') for p in ['up', 'down', 'gate']]
    c = np.sqrt(np.mean(down**2, axis=0))
    s = np.clip(np.sqrt(c/np.median(c)), 0.8, 1.25).astype(np.float32)
    tensors[prefix+'up_proj.weight'] = up*s[:, None]
    tensors[prefix+'down_proj.weight'] = down/s[None, :]
    rows.append({'layer': i, 'scale_min': float(s.min()), 'scale_max': float(s.max()),
                 'scale_mean': float(s.mean()), 'scale_median': float(np.median(s)),
                 'scales_at_lower_bound': int(np.sum(s == 0.8)),
                 'scales_at_upper_bound': int(np.sum(s == 1.25))})

save_edit(tensors, str(HERE/'edit.safetensors'))
for row in rows:
    prefix = f"model.language_model.layers.{row['layer']}.mlp."
    up, down, gate = [load(prefix + p + '_proj.weight') for p in ['up', 'down', 'gate']]
    up2, down2 = [load(prefix + p + '_proj.weight', path=HERE/'edit.safetensors') for p in ['up', 'down']]
    # A crude channel-weighted error proxy, not actual activation/output error.
    variance = np.sum(up**2, axis=1)*np.sum(gate**2, axis=1)
    variance2 = np.sum(up2**2, axis=1)*np.sum(gate**2, axis=1)
    base_error = float(np.sum((quant_surrogate(down)-down)**2*variance[None, :]))
    balanced_error = float(np.sum((quant_surrogate(down2)-down2)**2*variance2[None, :]))
    row.update(base_down_error_proxy=base_error, balanced_down_error_proxy=balanced_error,
               proxy_reduction=1-balanced_error/base_error)
    for p, w, w2 in [('up',up,up2), ('down',down,down2)]:
        assert np.isfinite(w2).all() and w.shape == w2.shape
        row[p+'_changed'] = int(np.count_nonzero(w != w2))
        row[p+'_relative_l2_change'] = float(np.linalg.norm(w2-w)/np.linalg.norm(w))

sha = hashlib.sha256((HERE/'edit.safetensors').read_bytes()).hexdigest()
(HERE/'balance_audit.json').write_text(json.dumps(rows,indent=2))
(HERE/'selection.json').write_text(json.dumps({
    'selected': 'mlp_channel_balance_layers_10_15',
    'screen_scores': {'base': 6, 'attention_up': 4, 'attention_down': 4},
    'plan_revision': 'Both behavioral candidates regressed on screening. Reject both; use the remaining 20 calls for one fixed algebraic quantization-oriented candidate versus baseline on the untouched confirmation split.',
    'formula': 'c_j = RMS(down[:,j]); s_j = clip(sqrt(c_j / median(c)), 0.8, 1.25); up[j,:] *= s_j; down[:,j] /= s_j',
    'layers': LAYERS, 'sha256': sha, 'frozen_before_confirmation': True,
    'rationale': 'CPU weight-only diagnostic identified layers 10-15 as having stronger potential reduction in a crude down-projection quantization-error proxy. No example/answer is used to compute any channel scale.'
}, indent=2))
print(json.dumps(rows,indent=2))
print('SHA256',sha)
