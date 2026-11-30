"""Greedy, capacity-64 signed channel grouping; no learned cluster parameters."""
import argparse,json,time
import numpy as np
from experiment import ROOT,PREFIX,load,save_edit,quant

def grouping(d):
    n=d.shape[1]
    norms=np.linalg.norm(d,axis=0)
    unit=d/np.maximum(norms,1e-12)
    remain=np.ones(n,dtype=bool)
    permutation=[]; signs=[]
    for _ in range(n//64):
        anchor=np.argmax(np.where(remain,norms,-1))
        score=unit[:,anchor]@unit
        chosen=np.argpartition(np.where(remain,np.abs(score),-1),-64)[-64:]
        chosen=chosen[np.argsort(-np.abs(score[chosen]))]
        permutation.extend(chosen.tolist())
        signs.extend(np.where(score[chosen]>=0,1.,-1.).tolist())
        remain[chosen]=False
    return np.array(permutation),np.array(signs,dtype=np.float32)

p=argparse.ArgumentParser(); p.add_argument('--output'); p.add_argument('--layers',type=int,default=24)
a=p.parse_args(); edits={}; stats=[]
for layer in range(a.layers):
    pre=PREFIX+str(layer)+'.mlp.'; d=load(pre+'down_proj.weight')
    order,sign=grouping(d); changed=d[:,order]*sign
    before=np.mean((quant(d)-d)**2); after=np.mean((quant(changed)-changed)**2)
    keep=bool(after<.99*before)
    stats.append(dict(layer=layer,mse_ratio=float(after/before),keep=keep))
    print(json.dumps(stats[-1]),flush=True)
    if keep and a.output:
        edits[pre+'down_proj.weight']=changed
        edits[pre+'gate_proj.weight']=load(pre+'gate_proj.weight')[order]
        edits[pre+'up_proj.weight']=load(pre+'up_proj.weight')[order]*sign[:,None]
if a.output:
    save_edit(edits,ROOT/a.output)
    (ROOT/a.output).with_suffix('.json').write_text(json.dumps(dict(args=vars(a),stats=stats),indent=2))
else:
    (ROOT/'directional_screen.json').write_text(json.dumps(stats,indent=2))
