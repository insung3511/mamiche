"""Validate allowed edits, count actual BF16 changes, and hash final artifact."""
import sys,json,struct,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'/Users/bahk_insung/Documents/wsp-edge/scripts')
from weights import load,list_tensors
root=Path(__file__).resolve().parent
path=root/(sys.argv[1] if len(sys.argv)>1 else 'edit.safetensors')
with path.open('rb') as f:
    n=struct.unpack('<Q',f.read(8))[0]; header=json.loads(f.read(n))
base={n:(dt,shape) for n,dt,shape in list_tensors()}
manifest=[]
for name,meta in header.items():
    if name=='__metadata__': continue
    assert name.endswith('proj.weight') and len(meta['shape'])==2,name
    assert meta['dtype']=='BF16' and meta['shape']==base[name][1],name
    w=load(name,path); old=load(name)
    assert np.isfinite(w).all(),name
    manifest.append(dict(name=name,shape=list(w.shape),weights=w.size,changed=int(np.count_nonzero(w!=old)),relative_l2=float(np.linalg.norm(w-old)/np.linalg.norm(old))))
with path.open('rb') as f:
    digest=hashlib.file_digest(f,'sha256').hexdigest()
result=dict(file=path.name,sha256=digest,bytes=path.stat().st_size,tensors=len(manifest),weights=sum(m['weights'] for m in manifest),changed=sum(m['changed'] for m in manifest),manifest=manifest)
(root/(path.stem+'_manifest.json')).write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='manifest'}))
