"""Post-hoc edit IoU decomposition, holding the number of selected Gaussians fixed."""
import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate import save_csv
from fit import render
from instance import directory,load_scene,paths
from stage3 import labels_at


def at_count(scores,reference):
    n = (reference>=.5).sum(0)
    sorted_scores, idx = scores.sort(dim=0,descending=True,stable=True)
    budget = torch.arange(len(scores),device=scores.device)[:,None]<n
    selection = torch.zeros_like(scores).scatter_(0,idx,budget.float())
    j = n.clamp(1,len(scores)-1)[None,:]
    tied = (sorted_scores.gather(0,j)==sorted_scores.gather(0,j-1))[0] & (n>0) & (n<len(scores))
    return selection,tied


@torch.no_grad()
def run(scene,setting,seed):
    model,_ = load_scene(scene,setting)
    cache = directory(setting,scene,seed)
    data = paths(scene,setting)[0]
    h,w = model['height'],model['width']
    with np.load(data/'cameras.npz') as f:
        c = dict(f)
    rows = []
    for view in range(6 if setting=='ycb6' else 1):
        file = f'view{view}_predictions.pt' if view else 'refine.pt'
        queries,score = torch.load(cache/file,map_location='cuda',weights_only=True)['conditioned']
        a,b = score['direct'],score['dual']
        ab,tie_ab = at_count(a,b)
        ba,tie_ba = at_count(b,a)
        aa,bb = (a>=.5).float(),(b>=.5).float()
        assert torch.equal(aa.sum(0),ba.sum(0)) and torch.equal(bb.sum(0),ab.sum(0))
        features = torch.cat([aa,ab,ba,bb],1)
        for k in c['test']:
            name = str(c['names'][k])
            labels = labels_at(data,name,w,h)
            pose,K = [torch.as_tensor(c[key][k],device='cuda',dtype=torch.float32) for key in ('w2c','K')]
            heat,_ = render(model['gaussians'],pose,K,w,h,features=features)
            edits = (heat>=.5).reshape(h,w,4,len(queries)).cpu().numpy()
            for q,(target,_) in labels.items():
                if q not in queries:
                    continue
                j = queries.index(q)
                y = target[...,None]
                p = edits[...,j]
                x00,x01,x10,x11 = (p&y).sum((0,1))/(p|y).sum((0,1)).clip(min=1)
                order = .5*((x10-x00)+(x11-x01))
                size = .5*((x01-x00)+(x11-x10))
                rows.append(dict(scene=scene,setting=setting,seed=seed,source=view,frame=name,query=q,
                       n_direct=int(aa[:,j].sum()),n_dual=int(bb[:,j].sum()),direct=x00,
                       direct_at_dual=x01,dual_at_direct=x10,dual=x11,order=order,size=size,
                       tie_ab=int(tie_ab[j]),tie_ba=int(tie_ba[j])))
    out = directory(setting,scene,seed,True)
    save_csv(out/'budget.csv',rows)
    print(scene,setting,seed,len(rows),np.mean([r['order'] for r in rows]),np.mean([r['size'] for r in rows]),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('settings',nargs='+',choices=['old6','old12','ycb6'])
    args = p.parse_args()
    for setting in args.settings:
        for seed in range(3):
            run(args.scene,setting,seed)
