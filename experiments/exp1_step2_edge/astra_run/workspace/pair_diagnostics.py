"""Weight-only rank-one factor errors, without any model/activation forward."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, '/Users/bahk_insung/Documents/wsp-edge/scripts')
from weights import load
HERE = Path(__file__).resolve().parent

def q(w):
    g = w.reshape(-1, 64)
    low = g.min(1, keepdims=True)
    step = np.maximum((g.max(1, keepdims=True)-low)/255, np.finfo(np.float32).tiny)
    return (np.rint((g-low)/step)*step+low).reshape(w.shape)

def error(up, down, up2, down2, gate):
    # Exact Frobenius error for each rank-one factor down[:,j] outer up[j,:].
    # Channel terms are then summed without inter-channel cross terms.
    u, d, v, e = [a.astype(np.float64) for a in [up, down, up2, down2]]
    un, dn = np.sum(u*u, 1), np.sum(d*d, 0)
    vn, en = np.sum(v*v, 1), np.sum(e*e, 0)
    error2 = np.maximum(un*dn + vn*en - 2*np.sum(u*v, 1)*np.sum(d*e, 0), 0)
    importance = np.sum(gate.astype(np.float64)**2, 1)
    return float(np.sum(error2*importance)), float(np.sum(un*dn*importance))

rows=[]
for i in range(10,16):
    prefix=f'model.language_model.layers.{i}.mlp.'
    u,d,g=[load(prefix+p+'_proj.weight') for p in ['up','down','gate']]
    u2,d2=[load(prefix+p+'_proj.weight',path=HERE/'edit.safetensors') for p in ['up','down']]
    b,ref=error(u,d,q(u),q(d),g)
    e,_=error(u,d,q(u2),q(d2),g)
    rounding,_=error(u,d,u2,d2,g)
    rows.append(dict(layer=i,base_quantized_factor_error=b,edit_quantized_factor_error=e,
                     reference_factor_energy=ref,bf16_rounding_factor_error=rounding,
                     relative_reduction=1-e/b))
result={'warning':'Min/max quantization surrogate, not exact MLX. Rank-one factor statistic omits gate quantization, nonlinear activation distributions, and cross-channel correlations; not a predicted accuracy measure.',
        'layers':rows,'aggregate_relative_reduction':1-sum(x['edit_quantized_factor_error'] for x in rows)/sum(x['base_quantized_factor_error'] for x in rows)}
(HERE/'pair_diagnostics.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
