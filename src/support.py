"""Inference on frozen training views only. One independent click per column."""
import torch
from condition import conditioned


def direct(n,d):
    return (n/d.clamp_min(1e-8)).clamp(0,1)


def spatial(xyz, n):
    """N-weighted centroid and radial 90% quantile, in scene coordinates."""
    if xyz.ndim != 2 or xyz.shape != (len(n),3) or n.ndim != 2:
        raise ValueError('Expected centers [G,3] and nonnegative evidence [G,Q]')
    mass = n.sum(0)
    center = (n.T @ xyz)/mass.clamp_min(1e-12)[:,None]
    distance = (xyz[:,None]-center[None]).norm(dim=-1)
    ordered,index = distance.sort(dim=0,stable=True)
    rank = (n.gather(0,index).cumsum(0)<.9*mass).sum(0).clamp_max(len(n)-1)
    radius = ordered.gather(0,rank[None])
    # Includes a single point with radius zero exactly at the center.
    g = torch.where(distance<=2*radius,1.,(2*radius/distance.clamp_min(1e-12)).square())
    return g*(mass>0),radius[0]


def support(n,d,sources,bank):
    """Best co-visible automatic region per other view. No other user clicks."""
    if n.shape!=d.shape or n.ndim!=2 or len(sources)!=n.shape[1]:
        raise ValueError('Expected one source camera per prompt')
    src = torch.as_tensor(sources,device=n.device)
    a = direct(n,d)
    e = torch.zeros_like(n)
    info = []
    for v,(m,den) in enumerate(bank):
        if not m.shape[1]:
            continue
        w = torch.minimum(d,den)
        p = direct(m,den)
        wa = w*a
        dice = 2*(wa.T@p)/(1+wa.sum(0)[:,None]+w.T@p)
        val,idx = dice.max(1)
        accepted = (v!=src) & (val>=.5)
        val = torch.where(accepted,val,0.)
        e = torch.maximum(e,val*m[:,idx]/(1+den))
        info.append(torch.stack([val,idx],1))
    matches = torch.stack(info) if info else n.new_zeros((0,n.shape[1],2))
    return e,matches


def combine(n,d,p,g,e):
    return g*(n+p+e)/(d+1+e)


def select(z,xyz,n,d,sources,bank,mode):
    """Online selection shares the equations used in evaluation."""
    p,b = conditioned(z,n,d)
    if mode=='dual':
        return b
    g,_ = spatial(xyz,n)
    if mode=='spatial':
        return g*b
    if mode!='supported':
        raise ValueError(mode)
    e,_ = support(n,d,sources,bank)
    return combine(n,d,p,g,e)


def methods(n,d,p,b,g,e):
    generator = torch.Generator(device=n.device).manual_seed(0)
    shuffled = e[torch.randperm(len(e),device=n.device,generator=generator)]
    a = direct(n,d)
    return dict(direct=a,dual=b,visible=b*(d>0),local_direct=g*a,spatial=g*b,
                multiview=combine(n,d,p,1.,e),supported=combine(n,d,p,g,e),
                shuffled=combine(n,d,p,g,shuffled),no_feature=g*direct(n+e,d+e),
                zero_prior=combine(n,d,0.,g,e))
