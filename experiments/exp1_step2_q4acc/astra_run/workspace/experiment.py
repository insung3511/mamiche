"""Data-free, CPU-only projection quantization experiments; no forward passes."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '4')
import sys, json, time, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, '/Users/bahk_insung/Documents/wsp-edge/scripts')
from weights import load, save_edit, list_tensors

ROOT = Path(__file__).resolve().parent
PREFIX = 'model.language_model.layers.'

def bf16(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)

def quant(w):
    x = w.reshape(w.shape[0], -1, 64)
    lo = x.min(-1, keepdims=True)
    s = np.maximum((x.max(-1, keepdims=True) - lo) / 15, 1e-10)
    return (np.clip(np.rint((x-lo)/s), 0, 15)*s+lo).reshape(w.shape)

def fit_grid(w, importance=None, passes=5):
    """Alternating integer assignment / exact two-parameter least squares."""
    x=w.reshape(w.shape[0], -1, 64)
    p=np.ones((1,x.shape[1],64), np.float32) if importance is None else importance.reshape(1,-1,64).astype(np.float32)
    ps=p.sum(-1,keepdims=True)
    lo=x.min(-1,keepdims=True)
    hi=x.max(-1,keepdims=True)
    s=np.maximum((hi-lo)/15,1e-10)
    best=quant(w).reshape(x.shape)
    besterr=np.sum((best-x)**2*p,axis=-1,keepdims=True)
    # BF16 endpoints are used during selection as they are the deployed endpoints.
    for shrink in [1., .97, .94, .90]:
        a=lo+(hi-lo)*(1-shrink)/2
        z=s*shrink
        for _ in range(passes):
            q=np.clip(np.rint((x-a)/z),0,15)
            qm=(q*p).sum(-1,keepdims=True)/ps
            xm=(x*p).sum(-1,keepdims=True)/ps
            z=np.maximum(((q-qm)*(x-xm)*p).sum(-1,keepdims=True)/np.maximum(((q-qm)**2*p).sum(-1,keepdims=True),1e-20),1e-10)
            a=xm-z*qm
            low=bf16(a); high=bf16(a+15*z)
            step=np.maximum((high-low)/15,1e-10)
            q=np.clip(np.rint((x-low)/step),0,15)
            cand=bf16(low+step*q)
            # Preserve endpoint occupancy explicitly, including after clipping.
            imin=np.argmin(x,-1,keepdims=True); imax=np.argmax(x,-1,keepdims=True)
            np.put_along_axis(cand,imin,low,axis=-1)
            np.put_along_axis(cand,imax,high,axis=-1)
            decoded=quant(cand.reshape(w.shape)).reshape(x.shape)
            err=np.sum((decoded-x)**2*p,axis=-1,keepdims=True)
            mask=err<besterr
            best=np.where(mask,cand,best)
            besterr=np.minimum(err,besterr)
    return bf16(best.reshape(w.shape))

def moments(g,u):
    """Hermite coefficients and exact second moment under isotropic Gaussian input."""
    v=np.sum(g*g,axis=1).astype(np.float64)
    uv=np.sum(u*u,axis=1).astype(np.float64)
    d=np.sum(g*u,axis=1).astype(np.float64)
    nodes,weights=np.polynomial.hermite.hermgauss(32)
    t=np.sqrt(2*v[:,None])*nodes
    sw=t/(1+np.exp(-t)); p=weights/np.sqrt(np.pi)
    a=sw@p
    b=((t*t-v[:,None])*sw)@p/(2*v*v)
    exact=(uv-d*d/v)*((sw*sw)@p)+(d*d/(v*v))*((t*t*sw*sw)@p)
    linear=a[:,None]*u+(2*b*d)[:,None]*g
    diag=(linear*linear).sum(1)+.25*(v*uv+2*d*d)+b*b*(2*v*v*uv+4*v*d*d)
    return dict(g=g,u=u,d=d.astype(np.float32),b=b.astype(np.float32),linear=linear.astype(np.float32),res=np.maximum(exact-diag,0).astype(np.float32))

def cross_moment(left,right):
    gg=left['g']@right['g'].T
    uu=left['u']@right['u'].T
    gu=left['g']@right['u'].T
    ug=left['u']@right['g'].T
    out=.25*(gg*uu+gu*ug+left['d'][:,None]*right['d'][None,:])
    out+=left['linear']@right['linear'].T
    out+=(left['b'][:,None]*right['b'][None,:])*(2*gg*gg*uu+4*gg*gu*ug)
    ii=np.diag_indices_from(out)
    out[ii]+=np.sqrt(left['res']*right['res'])
    return out

def gptq(w,h,grid,block=128):
    """Sequential quantization with closed-form error feedback; fixed 64-wide grids."""
    x=w.copy().astype(np.float32)
    h=(h+h.T)*.5
    diag=np.diag(h).copy()
    h[np.diag_indices_from(h)]+=.01*diag.mean()
    inv=np.linalg.inv(h.astype(np.float64))
    upper=np.linalg.cholesky((inv+inv.T)*.5).T.astype(np.float32)
    groups=grid.reshape(grid.shape[0],-1,64)
    lo=groups.min(-1); scale=np.maximum((groups.max(-1)-lo)/15,1e-10)
    # Pin extrema so encoded BF16 tensors reproduce the intended grids.
    imin=groups.argmin(-1); imax=groups.argmax(-1)
    out=np.empty_like(x)
    for start in range(0,x.shape[1],block):
        end=min(start+block,x.shape[1]); local=x[:,start:end].copy(); err=np.zeros_like(local)
        for j in range(start,end):
            k=j-start; group=j//64; offset=j%64
            q=np.clip(np.rint((local[:,k]-lo[:,group])/scale[:,group]),0,15)
            q=np.where(offset==imin[:,group],0,q)
            q=np.where(offset==imax[:,group],15,q)
            value=lo[:,group]+scale[:,group]*q
            out[:,j]=value
            e=(local[:,k]-value)/upper[j,j]
            err[:,k]=e
            local[:,k:]-=e[:,None]*upper[j,j:end][None,:]
        if end<x.shape[1]:
            x[:,end:]-=err@upper[start:end,end:]
    return bf16(out)

def build(args):
    edits={}; stats=[]
    prior=np.eye(1024,dtype=np.float32)
    if args.prior:
        prior=(1-args.prior_strength)*prior+args.prior_strength*np.load(ROOT/args.prior)
    root_prior=np.linalg.cholesky(prior)
    for layer in range(24):
        begin=time.time(); pre=PREFIX+str(layer)+'.'
        g=load(pre+'mlp.gate_proj.weight'); u=load(pre+'mlp.up_proj.weight'); d=load(pre+'mlp.down_proj.weight')
        gain=1+load(pre+'post_attention_layernorm.weight')
        hin=prior*gain[:,None]*gain[None,:]
        gsave=fit_grid(g,np.diag(hin)) if args.fit else g
        usave=fit_grid(u,np.diag(hin)) if args.fit else u
        if args.input_gptq:
            gsave=gptq(g,hin,gsave)
            usave=gptq(u,hin,usave)
        gq=quant(gsave); uq=quant(usave)
        mq=moments((gq*gain)@root_prior,(uq*gain)@root_prior)
        h=cross_moment(mq,mq)
        if args.mean_factor!=1:
            h+=(args.mean_factor-1)*.25*mq['d'][:,None]*mq['d'][None,:]
        if args.compensate:
            mo=moments((g*gain)@root_prior,(u*gain)@root_prior)
            c=cross_moment(mo,mq)
            if args.mean_factor!=1:
                c+=(args.mean_factor-1)*.25*mo['d'][:,None]*mq['d'][None,:]
            reg=args.ridge*np.mean(np.diag(h))
            # Tikhonov prior keeps the original down matrix when unsupported.
            hh=h.astype(np.float64)+reg*np.eye(h.shape[0])
            rhs=d@(c-h)+reg*0
            target=d+np.linalg.solve(hh,rhs.T).T.astype(np.float32)
        else:
            target=d
        hdiag=np.diag(h).copy()
        h*=args.correlation
        h[np.diag_indices_from(h)]=hdiag
        grid=fit_grid(target,np.diag(h)) if args.fit or args.fit_down else bf16(target)
        ds=gptq(target,h,grid)
        if args.fit or args.input_gptq:
            edits[pre+'mlp.gate_proj.weight']=gsave
            edits[pre+'mlp.up_proj.weight']=usave
        edits[pre+'mlp.down_proj.weight']=ds
        before=quant(d)-d; after=quant(ds)-target
        stats.append(dict(layer=layer,seconds=round(time.time()-begin,2),target_change=float(np.linalg.norm(target-d)/np.linalg.norm(d)),before_proxy=float(np.sum((before@h)*before)),after_proxy=float(np.sum((after@h)*after))))
        print(json.dumps(stats[-1]),flush=True)
    path=ROOT/args.output
    save_edit(edits,path)
    summary=dict(args=vars(args),stats=stats,tensors=len(edits),weights=sum(w.size for w in edits.values()),changed=sum(int(np.count_nonzero(bf16(w)!=load(n))) for n,w in edits.items()))
    path.with_suffix('.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='stats'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',default='candidate.safetensors'); p.add_argument('--fit',action='store_true'); p.add_argument('--compensate',action='store_true'); p.add_argument('--ridge',type=float,default=.05); p.add_argument('--correlation',type=float,default=1.); p.add_argument('--mean-factor',type=float,default=1.)
    p.add_argument('--prior'); p.add_argument('--prior-strength',type=float,default=.5); p.add_argument('--input-gptq',action='store_true')
    p.add_argument('--fit-down',action='store_true')
    build(p.parse_args())
