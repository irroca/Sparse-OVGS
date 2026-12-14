"""Post-hoc 2x2 exchange of predicted pixel budgets; no target-dependent budgets."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from consensus import methods
from evaluate import save_csv
from fit import render
from stage2 import SCENES, collect, heldout
from metrics import measure
from regions import text_features


def at_area(a, size):
    if not 0 <= size <= a.size:
        raise ValueError('Invalid pixel count')
    mask = np.zeros(a.size, dtype=bool)
    if not size:
        return mask.reshape(a.shape), False
    order = np.argsort(-a.ravel(),kind='stable')
    mask[order[:size]]=True
    tie = size<a.size and a.flat[order[size-1]]==a.flat[order[size]]
    return mask.reshape(a.shape), bool(tie)


def exchange(c, j, gt):
    cx, jx = c>=.5, j>=.5
    ac, aj = int(cx.sum()), int(jx.sum())
    cj, tie_cj = at_area(c,aj)
    jc, tie_jc = at_area(j,ac)
    def iou(mask):
        return float((mask & gt).sum() / max(1,(mask | gt).sum()))
    cc,cj,jc,jj = map(iou, (cx,cj,jc,jx))
    ranking = ((jc-cc)+(jj-cj))*.5
    area = ((cj-cc)+(jj-jc))*.5
    assert abs((jj-cc)-ranking-area)<1e-10
    return dict(ac=ac,aj=aj,cc=cc,cj=cj,jc=jc,jj=jj,ranking=ranking,area=area,
                tie_cj=int(tie_cj),tie_jc=int(tie_jc))


def run(scene,setting):
    base = Path('outputs')/scene
    data = Path('data/prepared')/scene
    updated = setting=='new12'
    views = 6 if setting=='old6' else 12
    root = Path('outputs/stage2/new12')/scene if updated else base
    folder = root if updated else base/f'vggt{views}_s0_d0'
    model = torch.load(folder/'gaussians.pt', map_location='cuda', weights_only=True)
    queries = json.loads((base/f'vggt{views}_s0_d0/summary.json').read_text())['queries']
    c = dict(np.load((Path('data/stage2')/scene if updated else data)/'cameras.npz'))
    assert model['scene']==scene and model['ids']==c['train'][:views].tolist()
    assert not set(model['ids']) & set(c['test'])
    n,d,sim,_ = collect(model, root, text_features(queries), len(queries))
    f,_ = methods(n,d,sim)
    w,h = model['width'],model['height']
    rows = []
    for name,pose,K,ix,_,labels in heldout(c,data,queries,w,h):
        fields, edits = [],[]
        for m in ('confidence','joint'):
            for feat,dest in ((f[m],fields),((f[m]>=.5).float(),edits)):
                a,_ = render(model['gaussians'],pose,K,w,h,features=feat)
                dest.append(a.cpu().numpy())
        for j,(query,(mask,boxes)) in zip(ix,labels.items()):
            row = dict(scene=scene,frame=name,query=query,**exchange(fields[0][...,j],fields[1][...,j],mask))
            for m,a in zip(('c','j'),edits):
                result = measure(a[...,j],mask,boxes)
                for key in ('iou','precision','recall'):
                    row[f'edit_{m}_{key}']=result[key]
            rows.append(row)
    save_csv(Path('results/stage2/transfer')/setting/scene/'area.csv',rows)
    print(scene,setting,len(rows), np.mean([r['ranking'] for r in rows]),np.mean([r['area'] for r in rows]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scene',choices=SCENES)
    a=p.parse_args()
    for setting in ('old12','old6','new12'):
        run(a.scene,setting)
