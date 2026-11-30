"""Reproducible inexpensive variants of an existing candidate."""
import argparse, json, time
from pathlib import Path
import numpy as np
from experiment import ROOT,PREFIX,load,save_edit,list_tensors,bf16,fit_grid

p=argparse.ArgumentParser()
p.add_argument('--source',default='edit.safetensors')
p.add_argument('--output',default='candidate.safetensors')
p.add_argument('--attention-fit',action='store_true')
p.add_argument('--mlp-scale',type=float,default=1.)
p.add_argument('--attn-scale',type=float,default=1.)
p.add_argument('--linear-attn-scale',type=float,default=1.)
p.add_argument('--start-layer',type=int,default=0)
p.add_argument('--end-layer',type=int,default=24)
p.add_argument('--only-down',action='store_true')
a=p.parse_args()
src=ROOT/a.source
edits={}
if src.exists():
    import struct
    with src.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; names=json.loads(f.read(n))
    edits={name:load(name,src) for name in names if name!='__metadata__'}
if a.only_down:
    edits={n:w for n,w in edits.items() if '.mlp.down_proj.weight' in n}
for layer in range(a.start_layer,a.end_layer):
    pre=PREFIX+str(layer)+'.'
    if a.mlp_scale!=1:
        name=pre+'mlp.down_proj.weight'
        edits[name]=bf16(edits.get(name,load(name))*a.mlp_scale)
    for name,dt,shape in list_tensors(pre):
        if len(shape)!=2 or not name.endswith('proj.weight') or '.mlp.' in name:
            continue
        if a.attention_fit:
            gain=1+load(pre+'input_layernorm.weight') if any(x in name for x in ['.q_proj.','.k_proj.','.v_proj.']) else None
            edits[name]=fit_grid(edits.get(name,load(name)),None if gain is None else gain*gain)
        if a.attn_scale!=1 and ('.o_proj.' in name or '.out_proj.' in name):
            edits[name]=bf16(edits.get(name,load(name))*a.attn_scale)
        if a.linear_attn_scale!=1 and '.linear_attn.out_proj.' in name:
            edits[name]=bf16(edits.get(name,load(name))*a.linear_attn_scale)
save_edit(edits,ROOT/a.output)
metadata=dict(args=vars(a),tensors=len(edits),weights=sum(w.size for w in edits.values()),changed=sum(int(np.count_nonzero(w!=load(n))) for n,w in edits.items()))
(ROOT/a.output).with_suffix('.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata))
