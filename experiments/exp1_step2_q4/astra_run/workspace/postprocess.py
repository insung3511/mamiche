"""Closed-form moment corrections; no calibration inputs or model execution."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiment import ROOT, NAMES, LazyEdits, quant, load, save_streamed
from transforms import activation_second_moment, fitted


def build(mode, path, source, base_alpha, strength, include, weighted=False):
    details = []
    def iterator():
        for layer in range(24):
            names = [n for n in NAMES if int(n.split('.')[3]) == layer]
            edits = {n:load(n,ROOT/source) for n in names}
            target = {n:load(n) for n in names}
            p = f'model.language_model.layers.{layer}.mlp.'
            gn, un, dn = [p+t+'_proj.weight' for t in ['gate','up','down']]
            m2 = activation_second_moment(target[gn],target[un],layer)
            scale = np.clip((m2/np.exp(np.log(m2).mean()))**(base_alpha/2),0.25,4).astype(np.float32)
            target[un] /= scale[:,None]
            target[dn] *= scale[None,:]
            importance = (m2/scale**2).astype(np.float32)[None,:] if weighted else None
            if mode in ('rownorm','energy'):
                for name in names:
                    if include and include not in name:
                        continue
                    q = quant(edits[name].reshape(-1,64)).reshape(edits[name].shape)
                    input_energy = 1
                    if mode == 'energy' and name in (gn,un):
                        input_energy = (1+load(f'model.language_model.layers.{layer}.post_attention_layernorm.weight'))**2
                    elif mode == 'energy' and name == dn:
                        input_energy = (m2/scale**2).astype(np.float32)
                    ratio = np.sqrt((target[name]**2*input_energy).sum(-1)/np.maximum((q*q*input_energy).sum(-1),1e-20))
                    factor = 1+strength*(ratio-1)
                    edits[name] *= factor[:,None]
                    details.append(dict(name=name,min=float(factor.min()),max=float(factor.max()),mean=float(factor.mean())))
            else:
                gain = 1+load(f'model.language_model.layers.{layer}.post_attention_layernorm.weight')
                g,u = target[gn]*gain,target[un]*gain
                gq,uq = [quant(edits[n].reshape(-1,64)).reshape(edits[n].shape)*gain for n in [gn,un]]
                dot = lambda a,b: (a*b).sum(-1)
                if mode == 'compensate':
                    numerator = dot(g,gq)*dot(u,uq)+dot(g,uq)*dot(u,gq)+dot(g,u)*dot(gq,uq)
                    denominator = dot(gq,gq)*dot(uq,uq)+2*dot(gq,uq)**2
                    factor = np.clip(1+strength*(numerator/np.maximum(denominator,1e-20)-1),0.9,1.1)
                    proposed = target[dn]*factor[None,:]
                    details.append(dict(layer=layer,min=float(factor.min()),max=float(factor.max()),mean=float(factor.mean())))
                else:
                    mu, muq = 0.5*dot(g,u), 0.5*dot(gq,uq)
                    dq = quant(edits[dn].reshape(-1,64)).reshape(edits[dn].shape)
                    error = dq@muq-target[dn]@mu
                    correction = -strength*error[:,None]*muq[None,:]/max(float(muq@muq),1e-20)
                    proposed = target[dn]+correction
                    details.append(dict(layer=layer,mean_error_norm=float(np.linalg.norm(error)),
                                        correction_relative=float(np.linalg.norm(correction)/np.linalg.norm(target[dn]))))
                edits[dn] = fitted(proposed,importance)
            print(json.dumps(details[-1]),flush=True)
            yield from ((n,w) for n,w in edits.items() if '.mlp.' in n)
    save_streamed(LazyEdits(iterator),path)
    Path(str(path)+'.json').write_text(json.dumps(dict(mode=mode,source=source,base_alpha=base_alpha,
                              strength=strength,include=include,weighted=weighted,details=details),indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['rownorm','energy','compensate','mean'])
    p.add_argument('--path',required=True)
    p.add_argument('--source',default='scale05.safetensors')
    p.add_argument('--base-alpha',type=float,default=0.5)
    p.add_argument('--strength',type=float,default=0.5)
    p.add_argument('--include',default='')
    p.add_argument('--weighted',action='store_true')
    a=p.parse_args()
    build(a.mode,a.path,a.source,a.base_alpha,a.strength,a.include,a.weighted)
