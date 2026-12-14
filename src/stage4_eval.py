"""Re-render frozen selections. Labels enter only this evaluation stage."""
import argparse

import numpy as np
import torch

from distractors import distractor
from edit_budget import at_count
from evaluate import save_csv
from fit import render
from stage3 import labels_at
from stage4_predict import CACHE, ROOT, SETS, prompts, read, setup


def average_precision(scores,truth):
    """[H,W,B] inputs. Each distinct score contributes exactly one PR point."""
    vals,idx = scores.flatten(0,1).T.contiguous().sort(descending=True,stable=True)
    tp = truth.flatten(0,1).T.gather(1,idx).cumsum(1,dtype=torch.int32)
    end = torch.ones_like(tp,dtype=torch.bool)
    end[:,:-1] = vals[:,:-1]!=vals[:,1:]
    last = (tp*end).cummax(1).values
    delta = torch.diff(last,dim=1,prepend=torch.zeros_like(last[:,:1]))
    ranks = torch.arange(1,1+vals.shape[1],device=vals.device)
    return (delta*(tp.double()/ranks)).sum(1)/tp[:,-1].clamp_min(1)


def raster(args,x):
    return torch.cat([render(*args,features=b.contiguous())[0] for b in x.split(30,1)],2)


def masks(data,c,i,w,h,ycb):
    name = str(c['names'][i])
    gt = labels_at(data,name,w,h)
    labels = {q:torch.as_tensor(m[0],device='cuda',dtype=torch.bool) for q,m in gt.items()}
    union = torch.stack(list(labels.values())).any(0) if ycb else None
    pose,k = [torch.as_tensor(c[key][i],device='cuda',dtype=torch.float32) for key in ('w2c','K')]
    return name,labels,union,pose,k


@torch.no_grad()
def evaluate(key):
    data,model,_,_ = setup(key)
    w,h = model['width'],model['height']
    ycb = key.startswith('ycbv_')
    with np.load(data/'cameras.npz') as c:
        frames = [masks(data,c,i,w,h,ycb) for i in c['test']]
    rows = []
    for view,clicks in prompts(key).items():
        for seed in range(3):
            names,fields = read(CACHE/key/f'v{view}_s{seed}.pt')
            assert names==list(clicks)
            variants = {}
            for method,score in fields.items():
                variants[method,'free'] = ((score>=.5).float(),torch.zeros(len(names),device='cuda'))
                for mode in ('direct','dual'):
                    binary,tie = at_count(score,fields[mode])
                    assert torch.equal(binary.sum(0),(fields[mode]>=.5).sum(0))
                    variants[method,mode] = binary,tie
            binary = torch.cat([x for x,t in variants.values()],1)
            stats = list(zip(binary.sum(0).int().tolist(),torch.cat([t.int() for x,t in variants.values()]).tolist()))
            scores = torch.cat(list(fields.values()),1)
            for frame,labels,union,pose,k in frames:
                idx = [j for j,q in enumerate(names) if q in labels]
                if not idx:
                    continue
                args = model['gaussians'],pose,k,w,h
                y = torch.stack([labels[names[j]] for j in idx],-1)
                targets = y.sum((0,1)).tolist()
                neighbor = torch.stack([labels.get(distractor(names[j]),torch.zeros_like(y[:,:,0])) for j in idx],-1)&~y
                nn = neighbor.sum((0,1)).tolist()
                ap = []
                for part in scores.split(30,1):
                    # All channels, including queries absent in partially annotated frames.
                    j0 = len(ap)
                    truth = torch.stack([labels.get(names[(j0+j)%len(names)],torch.zeros_like(y[:,:,0]))
                                         for j in range(part.shape[1])],-1)
                    ap.extend(average_precision(raster(args,part),truth).tolist())
                # Render once for each selection and each camera. Reduction uses integer counts.
                predictions = raster(args,binary)>=.5
                shape = (h,w,len(variants),len(names))
                pred = predictions.view(*shape)[:,:,:,idx]
                counts = [(pred & y[:,:,None]).sum((0,1)),pred.sum((0,1)),(pred&neighbor[:,:,None]).sum((0,1))]
                if ycb:
                    counts.extend([(pred & ~union[:,:,None,None]).sum((0,1)),
                                   (pred & (union[:,:,None]&~y)[:,:,None]).sum((0,1))])
                values = torch.stack(counts,-1).tolist()
                for t,(method,budget) in enumerate(variants):
                    for k0,j in enumerate(idx):
                        tpos,size,bleed,*other = values[t][k0]
                        true = targets[k0]
                        assert true>0
                        fp = size-tpos
                        if ycb:
                            assert sum(other)==fp
                        number,tie = stats[t*len(names)+j]
                        rows.append(dict(scene=key,seed=seed,source=clicks[names[j]][0],query=names[j],
                            frame=frame,method=method,budget=budget,selected=number,tie=tie,
                            target=true,tp=tpos,fp=fp,fn=true-tpos,bg=other[0] if ycb else '',
                            other=other[1] if ycb else '',bg_ratio=other[0]/true if ycb else '',
                            neighbor=bleed/nn[k0] if nn[k0] else '',iou=tpos/(true+fp),
                            precision=tpos/max(1,size),recall=tpos/true,
                            ap=ap[(t//3)*len(names)+j] if budget=='free' else ''))
        print(key,view,len(rows),flush=True)
    save_csv(ROOT/key/'pairs.csv',rows)
    for method in fields:
        sample = [r for r in rows if r['method']==method and r['budget']=='free']
        print(key,method,len(sample),*(round(np.mean([r[x] for r in sample])*100,3)
                    for x in ('iou','precision','recall','ap')),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sets',nargs='+',choices=SETS)
    for key in parser.parse_args().sets:
        evaluate(key)
