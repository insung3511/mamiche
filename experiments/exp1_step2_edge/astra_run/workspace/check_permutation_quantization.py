"""Verify row-wise quantization invariance under the selected channel reorder."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, '/Users/bahk_insung/Documents/wsp-edge/scripts')
from weights import load

HERE = Path(__file__).resolve().parent
def quantize(w):
    groups = w.reshape(-1, 64)
    low = groups.min(axis=1, keepdims=True)
    step = (groups.max(axis=1, keepdims=True)-low)/255
    step = np.maximum(step, np.finfo(np.float32).tiny)
    return (np.rint((groups-low)/step)*step+low).reshape(w.shape)

rows=[]
permutations=json.loads((HERE/'permutations.json').read_text())
for layer, order in permutations.items():
    inverse=np.argsort(order)
    p=f'model.language_model.layers.{layer}.mlp.'
    original={name:load(p+name+'_proj.weight') for name in ['up','gate','down']}
    edited={name:load(p+name+'_proj.weight',path=HERE/'edit.safetensors') for name in original}
    for name in ['up','gate']:
        assert np.array_equal(quantize(edited[name])[inverse,:],quantize(original[name]))
    variance=np.sum(original['up']**2,axis=1)*np.sum(original['gate']**2,axis=1)
    eb=float(np.sum((quantize(original['down'])-original['down'])**2*variance[None,:]))
    ee=float(np.sum((quantize(edited['down'])[:,inverse]-original['down'])**2*variance[None,:]))
    rows.append({'layer':int(layer),'up_gate_quantization_invariant':True,
                 'base_proxy':eb,'edit_proxy':ee,'relative_proxy_reduction':1-ee/eb})
result={'surrogate':'CPU float32 group-64 affine min/max with 255 intervals; not an exact MLX emulator',
        'importance_proxy':'column squared error weighted by squared up-row norm times squared gate-row norm',
        'layers':rows,'aggregate_proxy_reduction':1-sum(r['edit_proxy'] for r in rows)/sum(r['base_proxy'] for r in rows)}
(HERE/'permutation_quantization_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
