"""Weight-only block covariance for gated recurrent attention output rounding."""
import argparse,json
import numpy as np
from experiment import ROOT,PREFIX,load,save_edit,quant,fit_grid,gptq

p=argparse.ArgumentParser(); p.add_argument('--output',default='candidate.safetensors'); p.add_argument('--shrink',type=float,default=.5)
a=p.parse_args(); edits={}; stats=[]
nodes,weights=np.polynomial.hermite.hermgauss(32); weights/=np.sqrt(np.pi)
for layer in range(24):
    if layer%4==3: continue
    pre=PREFIX+str(layer)+'.'; prefix=pre+'linear_attn.'
    gain=1+load(pre+'input_layernorm.weight')
    v=quant(load(prefix+'in_proj_qkv.weight')[-2048:])*gain
    z=quant(load(prefix+'in_proj_z.weight'))*gain
    conv=load(prefix+'conv1d.weight')[-2048:,0,:]
    norm=load(prefix+'norm.weight')
    d=load(prefix+'out_proj.weight')
    assert v.shape==z.shape==(2048,1024) and conv.shape==(2048,4)
    assert norm.shape==(128,) and d.shape==(1024,2048)
    result=np.empty_like(d)
    ratios=[]; cvs=[]
    for head in range(16):
        sl=slice(head*128,(head+1)*128)
        vh=v[sl]; zh=z[sl]; ch=conv[sl]
        # Independent-time approximation to convolutional value covariance.
        hv=(vh@vh.T)*(ch@ch.T)
        hv/=np.mean(np.diag(hv))
        gz=zh@zh.T; vz=np.diag(gz)
        t=np.sqrt(2*vz[:,None])*nodes; sw=t/(1+np.exp(-t))
        az=sw@weights
        bz=((t*t-vz[:,None])*sw)@weights/(2*vz*vz)
        hz=az[:,None]*az[None,:]+.25*gz+2*(bz[:,None]*bz[None,:])*gz*gz
        hz[np.diag_indices_from(hz)]=(sw*sw)@weights
        h=hv*hz*norm[:,None]*norm[None,:]
        diag=np.diag(h).copy(); h*=a.shrink; h[np.diag_indices_from(h)]=diag
        grid=fit_grid(d[:,sl],diag)
        result[:,sl]=gptq(d[:,sl],h,grid)
        olderr=quant(d[:,sl])-d[:,sl]; err=quant(result[:,sl])-d[:,sl]
        ratios.append(float(np.sum((err@h)*err)/np.sum((olderr@h)*olderr)))
        cvs.append(float(np.std(diag)/np.mean(diag)))
    edits[prefix+'out_proj.weight']=result
    stats.append(dict(layer=layer,mean_proxy_error_ratio=float(np.mean(ratios)),mean_head_input_variance_cv=float(np.mean(cvs))))
    print(json.dumps(stats[-1]),flush=True)
save_edit(edits,ROOT/a.output)
(ROOT/a.output).with_suffix('.json').write_text(json.dumps(dict(args=vars(a),stats=stats),indent=2))
