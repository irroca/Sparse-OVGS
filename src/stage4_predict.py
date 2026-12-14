"""Freeze the prompt evidence and scores before any held-out mask is opened."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from condition import conditioned
from evaluate import lift, save_csv
from instance import directory,load_scene,paths
from refine import prompt_model,prompt_evidence
from support import methods,spatial,support

DEV = ('ycbv_48','ycbv_49')
VALID = ('ycbv_50','ycbv_51')
TEST = ('ycbv_52','ycbv_53')
SETS = DEV+VALID+TEST+('old6','old12')
ROOT = Path('results/stage4')
CACHE = Path('outputs/stage4/predictions')


def read(path):
    return torch.load(path,map_location='cuda',weights_only=True)


def setup(key):
    ycb = key.startswith('ycbv_')
    scene,setting = (key,'ycb6') if ycb else ('figurines',key)
    if key in VALID+TEST:
        data = Path('data/stage4')/scene
        base = Path('outputs/stage4')/scene
        model,regions = read(base/'fit/gaussians.pt'),base/'regions'
        cache = Path('outputs/stage4')/setting/scene
        with np.load(data/'cameras.npz') as c:
            ids = model['ids']
            if ids!=c['train'].tolist() or set(ids)&set(c['test']) or model['scene']!=scene:
                raise ValueError('Misaligned training input')
            model['names'] = c['names'][ids].tolist()
        assert all(not x.requires_grad for x in model['gaussians'])
    else:
        model,regions = load_scene(scene,setting)
        cache = directory(setting,scene,0).parent
        data = paths(scene,setting)[0]
    return data,model,regions,cache


def prompts(key):
    def cfg(stem):
        return json.loads(Path('configs',stem+'.json').read_text())
    if key in VALID+TEST:
        return cfg('stage4_test_clicks' if key in TEST else 'stage4_clicks')[key]
    if key in DEV:
        return {'0':cfg('ycbv_clicks')[key],**cfg('ycbv_reclicks')[key]}
    return {'0':cfg('lerf_clicks')['figurines']}


def mask_bank(model,regions):
    bank = []
    for v,i in enumerate(model['ids']):
        with np.load(regions/f'{i}.npz') as r:
            mask = torch.tensor(r['masks'].transpose(1,2,0).copy(),device='cuda',dtype=torch.float32)
        n,d = lift(model['gaussians'],model['w2c'][v],model['K'][v],mask)
        bank.append((n.contiguous(),d.contiguous()))
    return bank


def predict(key,model_sam):
    data,model,regions,cache = setup(key)
    out = ROOT/key
    folder = CACHE/key
    for path in (out,folder):
        path.mkdir(parents=True,exist_ok=True)
    bank = mask_bank(model,regions)
    z = [read(cache/f's{i}'/'dual.pt') for i in range(3)]
    rows,checks = [],[]
    for view,clicks in prompts(key).items():
        (_,_,n,d), details = prompt_evidence(model,data,clicks,model_sam)
        src = [model['ids'].index(c[0]) for c in clicks.values()]
        e,match = support(n,d,src,bank)
        g,r = spatial(model['gaussians'][0],n)
        for row in details:
            i = list(clicks).index(row['query'])
            rows.append(dict(**row,radius=float(r[i]),support_views=int((match[:,i,0]>0).sum()),
                             max_dice=float(match[:,i,0].max()),support_mass=float(e[:,i].sum())))
        torch.save(dict(n=n,d=d,e=e,g=g,queries=list(clicks),src=src,match=match),folder/f'input{view}.pt')
        for seed,code in enumerate(z):
            p,b = conditioned(code,n,d)
            scores = methods(n,d,p,b,g,e)
            assert all(torch.isfinite(x).all() for x in scores.values())
            assert (scores['spatial']<=scores['dual']+1e-6).all()
            assert (scores['supported']+1e-6>=scores['spatial']).all()
            if key not in VALID+TEST:
                path = 'refine.pt' if view=='0' else f'view{view}_predictions.pt'
                names,ref = read(cache/f's{seed}'/path)['conditioned']
                assert list(clicks)==names
                for method in ('direct','dual'):
                    a,b = scores[method],ref[method]
                    checks.append(dict(seed=seed,group=view,method=method,max_abs=float((a-b).abs().max()),
                                       flips=int(((a>=.5)!=(b>=.5)).sum())))
            torch.save((list(clicks),scores),folder/f'v{view}_s{seed}.pt')
        print(key,view,len(clicks),'clicks',flush=True)
    save_csv(out/'prompts.csv',rows)
    if checks:
        save_csv(out/'replay.csv',checks)
        print('baseline score max delta',max(row['max_abs'] for row in checks),
              'flips',sum(row['flips'] for row in checks),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sets',nargs='+',choices=SETS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    sam = prompt_model()
    for key in args.sets:
        predict(key,sam)
