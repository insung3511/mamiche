"""Exactly reorder MLP channels to group similar column norms for quantization."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, '/Users/bahk_insung/Documents/wsp-edge/scripts')
from weights import load, save_edit
HERE = Path(__file__).resolve().parent

assert not (HERE/'edit_confirmation.jsonl').exists(), 'Cannot change weights after edited evaluation starts'
if (HERE/'selection.json').exists():
    (HERE/'balance_selection.json').write_bytes((HERE/'selection.json').read_bytes())
    (HERE/'balanced_unsubmitted.safetensors').write_bytes((HERE/'edit.safetensors').read_bytes())
tensors = {}
permutations = {}
for i in range(10,16):
    p=f'model.language_model.layers.{i}.mlp.'
    up,down,gate=[load(p+k+'_proj.weight') for k in ['up','down','gate']]
    order=np.argsort(np.sum(down*down,axis=0),kind='stable')
    inverse=np.argsort(order)
    tensors[p+'up_proj.weight']=up[order,:]
    tensors[p+'gate_proj.weight']=gate[order,:]
    tensors[p+'down_proj.weight']=down[:,order]
    assert np.array_equal(up,tensors[p+'up_proj.weight'][inverse,:])
    assert np.array_equal(gate,tensors[p+'gate_proj.weight'][inverse,:])
    assert np.array_equal(down,tensors[p+'down_proj.weight'][:,inverse])
    permutations[str(i)]=order.tolist()
save_edit(tensors,str(HERE/'permutation_candidate.safetensors'))
assert not (HERE/'edit_confirmation.jsonl').exists()
(HERE/'permutation_candidate.safetensors').replace(HERE/'edit.safetensors')
sha=hashlib.sha256((HERE/'edit.safetensors').read_bytes()).hexdigest()
selection={
    'selected':'mlp_channel_permutation_layers_10_15', 'layers':list(range(10,16)),
    'sha256':sha, 'frozen_before_edited_confirmation':True,
    'frozen_before_baseline_confirmation':False,
    'screen_scores':{'base':6,'attention_up':4,'attention_down':4},
    'rule':'Sort channels stably by increasing sum(down[:,j]**2); apply the same permutation to up/gate rows and down columns.',
    'revision_reason':'Continuous balancing worsened a fuller weight-only error proxy by 4.84% after bf16 rounding; power-of-two balancing also failed to improve the aggregate down-error proxy. Permutation preserves stored values exactly and reduced the down-error proxy by 6.56%.',
    'selection_data':'Weight-only diagnostics. Baseline confirmation was already running; neither its answers nor any edited confirmation outputs were used to select this permutation.',
}
(HERE/'selection.json').write_text(json.dumps(selection,indent=2))
(HERE/'permutations.json').write_text(json.dumps(permutations))
print(json.dumps(selection,indent=2))
