"""Analytic, data-free MLP transforms and candidate composition."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from experiment import ROOT, NAMES, LazyEdits, bf16, quant, endpoints, load, save_streamed


def fitted(w, importance=None):
    w = bf16(w)
    x = w.reshape(-1, 64)
    y = np.empty_like(x)
    for i in range(0, len(x), 8192):
        imp = None if importance is None else np.broadcast_to(importance, w.shape).reshape(-1,64)[i:i+8192]
        y[i:i+8192] = endpoints(x[i:i+8192], 'fit', importance=imp)
    return y.reshape(w.shape)


def activation_second_moment(g, u, layer, norm=True):
    if norm:
        n = load(f'model.language_model.layers.{layer}.post_attention_layernorm.weight')
        # Qwen RMSNorm uses a residual parameterization of its gain.
        g = g * (1+n)
        u = u * (1+n)
    vg = np.square(g).sum(-1).astype(np.float64)
    vu = np.square(u).sum(-1).astype(np.float64)
    c = (g*u).sum(-1).astype(np.float64)
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    z = np.sqrt(2*vg[:, None])*nodes[None, :]
    silu = z/(1+np.exp(-z))
    a = (silu*silu) @ (weights/np.sqrt(np.pi))
    b = (z*z*silu*silu) @ (weights/np.sqrt(np.pi))
    return np.maximum((vu-c*c/vg)*a + c*c/(vg*vg)*b, 1e-20)


def build(path, mode, alpha, norm=True, first=0, last=23, source='scale05.safetensors', mlp_only=False):
    details = []
    start = time.time()
    def iterator():
        for layer in range(24):
            names = [n for n in NAMES if int(n.split('.')[3]) == layer]
            edits = {n: load(n, ROOT/source) for n in names}
            if not first <= layer <= last:
                yield from ((n,w) for n,w in edits.items() if not mlp_only or '.mlp.' in n)
                continue
            p = f'model.language_model.layers.{layer}.mlp.'
            g, u, d = [load(p+t+'_proj.weight') for t in ['gate', 'up', 'down']]
            if mode in ('scale', 'weighted', 'randomscale', 'balance'):
                moment = activation_second_moment(g, u, layer, norm)
                factor = np.power(moment/np.exp(np.log(moment).mean()), alpha/2)
                if mode == 'balance':
                    column_rms = np.sqrt(np.square(d).mean(axis=0))
                    factor *= np.sqrt(np.exp(np.log(column_rms).mean())/column_rms)
                factor = np.clip(factor, 0.25, 4).astype(np.float32)
                if mode == 'randomscale':
                    factor = np.random.default_rng(1729+layer).permutation(factor)
                edits[p+'up_proj.weight'] = fitted(u / factor[:, None])
                importance = (moment/factor**2).astype(np.float32)[None,:] if mode == 'weighted' else None
                edits[p+'down_proj.weight'] = fitted(d * factor[None, :], importance)
            elif mode == 'compensate':
                gq = quant(edits[p+'gate_proj.weight'].reshape(-1,64)).reshape(g.shape)
                uq = quant(edits[p+'up_proj.weight'].reshape(-1,64)).reshape(u.shape)
                if norm:
                    gain = 1+load(f'model.language_model.layers.{layer}.post_attention_layernorm.weight')
                    g, u, gq, uq = [a*gain for a in [g,u,gq,uq]]
                dot = lambda a,b: (a*b).sum(-1)
                numerator = dot(g,gq)*dot(u,uq)+dot(g,uq)*dot(u,gq)+dot(g,u)*dot(gq,uq)
                denominator = dot(gq,gq)*dot(uq,uq)+2*dot(gq,uq)**2
                factor = np.clip(1+alpha*(numerator/denominator-1), 0.9, 1.1)
                edits[p+'down_proj.weight'] = fitted(d*factor[None,:])
            details.append(dict(layer=layer, min=float(factor.min()), max=float(factor.max()),
                                mean=float(factor.mean()), std=float(factor.std())))
            print(json.dumps(dict(**details[-1], seconds=time.time()-start)), flush=True)
            yield from ((n,w) for n,w in edits.items() if not mlp_only or '.mlp.' in n)
    save_streamed(LazyEdits(iterator), path)
    Path(str(path)+'.json').write_text(json.dumps(dict(mode=mode,alpha=alpha,norm=norm,
                                      first=first,last=last,source=source,mlp_only=mlp_only,details=details),indent=2))


def subset(path, source, include, exclude, first, last):
    names = [n for n in NAMES if (not include or include in n) and
             (not exclude or exclude not in n) and first <= int(n.split('.')[3]) <= last]
    save_streamed(LazyEdits(lambda: ((n, load(n, ROOT/source)) for n in names)), path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['scale','weighted','randomscale','balance','compensate','subset'])
    p.add_argument('--path', required=True)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--no-norm', action='store_true')
    p.add_argument('--mlp-only', action='store_true')
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--last', type=int, default=23)
    p.add_argument('--source', default='scale05.safetensors')
    p.add_argument('--include', default='')
    p.add_argument('--exclude', default='')
    a = p.parse_args()
    if a.mode == 'subset':
        subset(a.path,a.source,a.include,a.exclude,a.first,a.last)
    else:
        build(a.path,a.mode,a.alpha,not a.no_norm,a.first,a.last,a.source,a.mlp_only)
