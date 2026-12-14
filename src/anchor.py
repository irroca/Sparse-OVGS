"""Protect the strongest CLIP view. Random baseline is an exact finite expectation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from consensus import combine, methods
from evaluate import save_csv
from fit import render
from stage2 import collect, heldout, SCENES
from regions import text_features


def anchors(n, d, sim, meta):
    rank, w = meta['rank'], meta['joint_w']
    ids = rank[:,None,:,None].expand(-1,n.shape[1],-1,1)
    selected = n.gather(-1,ids).squeeze(-1)
    first_w = meta['clip_w']*(1+4*meta['agreement'][...,0])
    # Row 0 is joint. Subsequent rows protect one view at a time.
    yield combine(selected,d,w)
    for i in range(len(d)):
        chosen = selected.clone()
        chosen[i] = n[i,...,0]
        protected = w.clone()
        protected[i] = first_w[i]
        yield combine(chosen,d,protected)


def run(scene,setting):
    src = Path('outputs')/scene
    data = Path('data/prepared')/scene
    updated = setting=='new12'
    views = 6 if setting=='old6' else 12
    regions = Path('outputs/stage2/new12')/scene if updated else src
    model_path = regions if updated else src/f'vggt{views}_s0_d0'
    model = torch.load(model_path/'gaussians.pt', map_location='cuda', weights_only=True)
    queries = json.loads((src/f'vggt{views}_s0_d0/summary.json').read_text())['queries']
    c = dict(np.load((Path('data/stage2')/scene if updated else data)/'cameras.npz'))
    assert model['scene']==scene and model['ids']==c['train'][:views].tolist()
    assert not set(model['ids']) & set(c['test'])
    n,d,sim,_ = collect(model, regions, text_features(queries),len(queries))
    _,meta = methods(n,d,sim)
    bank = list(anchors(n,d,sim,meta))
    best = sim[...,0].argmax(0).cpu().tolist()
    w,h = model['width'],model['height']
    frames = heldout(c,data,queries,w,h)
    rows = []
    for name,pose,K,ix,gt,labels in frames:
        v = []
        for feat in bank:
            heat, _ = render(model['gaussians'],pose,K,w,h,features=feat)
            mask = heat[...,ix] >= .5
            v.append((mask & gt).sum((0,1)).double()/(mask | gt).sum((0,1)).clamp_min(1))
        v = torch.stack(v).cpu().numpy()
        for j, q in enumerate(ix):
            i = best[q]
            rows.append(dict(frame=name, query=queries[q], anchor=c['names'][model['ids'][i]],
                             rank=int(meta['rank'][i,q])+1, joint=v[0,j], protect=v[1+i,j],
                             random=v[1:,j].mean(), **{f'view{k}':v[k+1,j] for k in range(views)}))
    dest = Path('results/stage2/transfer')/setting/scene
    dest.mkdir(parents=True, exist_ok=True)
    save_csv(dest/'anchors.csv', rows)
    print(scene, setting, {k:np.mean([r[k] for r in rows]).item() for k in ('joint','protect','random')})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scene', choices=SCENES)
    p.add_argument('--settings', nargs='+', choices=('old12','new12','old6'), default=['old12','old6','new12'])
    args=p.parse_args()
    for setting in args.settings:
        run(args.scene,setting)
