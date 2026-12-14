"""Evaluate language and one prompted region as two separate experiments."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from consensus import combine, methods, TAU
from distractors import assess, distractor
from evaluate import lift, save_csv
from fit import render
from instance import directory, load_scene, paths
from metrics import annotations, measure
from regions import text_features
from stage2 import collect
from transfer import pixel_ap


def features(cache):
    return {key: torch.load(cache/f'{key}.pt', map_location='cuda', weights_only=True)
            for key in ('random','pull','contrast')}


def clusters(z, k=96, steps=12):
    """Spherical k-means on trained features only, with a fixed initialization."""
    valid = torch.where(z.norm(dim=1) > .5)[0]
    if not len(valid):
        raise ValueError('No trained features')
    gen = torch.Generator(device=z.device).manual_seed(0)
    idx = valid[torch.randperm(len(valid), device=z.device, generator=gen)[:k]]
    centers = z[idx]
    for _ in range(steps):
        labels = (z @ centers.T).argmax(1)
        centers = F.normalize(z.new_zeros(len(idx),z.shape[1]).index_add_(0,labels,z),dim=1)
    return (z @ centers.T).argmax(1)


def context(z, base, weights):
    idx = clusters(z)
    w = weights*(z.norm(dim=1,keepdim=True) > .5)
    num = base.new_zeros(96,base.shape[1]).index_add_(0,idx,w*base)
    den = base.new_zeros(96,1).index_add_(0,idx,w)
    inside = (num/den.clamp_min(1e-8))[idx]
    return torch.where(w > 0, .5*(base+inside), base)


def click_evidence(model, regions, prompts):
    log, nums, direct = [], [], []
    for query, (frame,x,y) in prompts.items():
        v = model['ids'].index(frame)
        with np.load(regions/f'{frame}.npz') as r:
            masks, quality = r['masks'], r['quality']
            hits = np.flatnonzero(masks[:, y, x])
            chosen = int(hits[quality[hits].argmax()]) if len(hits) else -1
            mask = masks[chosen] if chosen >= 0 else np.zeros(masks.shape[1:],bool)
        vote = torch.tensor(mask, device='cuda',dtype=torch.float32)[...,None]
        n,d = lift(model['gaussians'],model['w2c'][v],model['K'][v],vote)
        nums.append(n)
        direct.append((n/d.clamp_min(1e-8)).clamp(0,1))
        log.append(dict(query=query,frame=frame,x=x,y=y,hits=len(hits),chosen=chosen,
                        area=int(mask.sum()),quality=float(quality[chosen]) if chosen >= 0 else 0.))
    return torch.cat(nums,1), torch.cat(direct,1), log


def propagate(z, n):
    proto = F.normalize(z.T @ n, dim=0)
    # Peak 1 at cosine 1, 0.5 at 0.8, no response for low affinity.
    return ((z @ proto - .6)/.4).clamp(0,1)


def predict(scene, setting, model, regions, cache, out):
    data, run, _ = paths(scene, setting)
    ycb = setting == 'ycb6'
    queries = (json.loads((data/'queries.json').read_text()) if ycb else
               json.loads((Path('outputs')/scene/'vggt6_s0_d0/summary.json').read_text())['queries'])
    vec = features(cache)
    n,d,s,_ = collect(model, None, text_features(queries),len(queries),regions)
    baseline, meta = methods(n,d,s)
    logits = s/TAU+(1+4*meta['agreement']).log()
    auto = {m:baseline[m] for m in ('soft3','joint')}
    auto['soft_geo'] = combine((n*logits.softmax(-1)[:,None]).sum(-1),d,meta['clip_w'])
    for method,z in vec.items():
        auto[method] = context(z,auto['soft3'],d.sum(0))
    experiments = {'text':(queries, auto)}
    clicks = json.loads(Path('configs',('ycbv' if ycb else 'lerf')+'_clicks.json').read_text()).get(scene)
    if clicks and setting != 'new12':
        num, direct, log = click_evidence(model, regions, clicks)
        save_csv(out/'clicks.csv',log)
        prompt = {'direct':direct, **{m:propagate(z,num) for m,z in vec.items()}}
        experiments['click'] = (list(clicks),prompt)
    return experiments


def labels_at(data, name, w, h):
    path = data/'labels'/Path(name).stem
    if not path.with_suffix('.npz').exists():
        return annotations(path.with_suffix('.json'),w,h)
    result = {}
    with np.load(path.with_suffix('.npz')) as gt:
        for query, mask in zip(gt['queries'], gt['masks']):
            y,x = np.where(mask)
            if not len(y) or mask.shape != (h,w):
                raise ValueError('Invalid foreground mask')
            result[str(query)] = (mask,np.array([[x.min(),y.min(),x.max()+1,y.max()+1]]))
    return result


@torch.no_grad()
def evaluate(scene, setting, model, experiments, out, prefix=''):
    data = paths(scene,setting)[0]
    gt = Path('data/prepared')/scene if setting=='new12' else data
    with np.load(data/'cameras.npz') as f:
        cams = dict(f)
    if setting=='new12':
        with np.load(gt/'cameras.npz') as orig:
            for key in ('names','test','K','w2c'):
                assert np.array_equal(cams[key],orig[key])
    h,w = model['height'], model['width']
    rows, neighbors, views = [], [], []
    for i in cams['test']:
        name = str(cams['names'][i])
        labels = labels_at(gt,name,w,h)
        pose, K = (torch.tensor(cams[key][i],dtype=torch.float32,device='cuda') for key in ('w2c','K'))
        args = model['gaussians'],pose,K,w,h
        rgb,_ = render(*args)
        image = np.asarray(Image.open(gt/'images'/name),np.float32)/255
        psnr = float(-10*np.log10(np.mean((rgb.cpu().numpy().clip(0,1)-image)**2)))
        views.append(dict(frame=name,psnr=psnr))
        for channel,(queries,predictions) in experiments.items():
            items = [(q,queries.index(q)) for q in labels if q in queries]
            if not items:
                continue
            ix = [j for q,j in items]
            for m,score in predictions.items():
                src = score[:,ix].contiguous()
                binary = (src >= (.5*src.amax(0)).clamp_min(.15)).float()
                heat,_ = render(*args,features=src)
                edit,_ = render(*args,features=binary)
                fixed = None
                if prefix:
                    fixed = render(*args,features=(src>=.5).float())[0].cpu().numpy()
                heat,edit = heat.cpu().numpy(),edit.cpu().numpy()
                if m in ('soft3','direct'):
                    reference = heat
                for k,(q,_) in enumerate(items):
                    field = heat[...,k]
                    y,boxes = labels[q]
                    cut = max(.15,.5*float(field.max()))
                    row = dict(channel=channel, method=m, frame=name, query=q)
                    mask = measure(edit[...,k], y,boxes,.5)
                    rows.append(dict(**row, ap=pixel_ap(field,y), edit_iou=mask['iou'],
                                     edit_recall=mask['recall'], edit_precision=mask['precision'],
                                     raw_iou=measure(field,y,boxes,.5)['iou'], **measure(field,y,boxes,cut)))
                    if fixed is not None:
                        hard = measure(fixed[...,k],y,boxes,.5)
                        rows[-1].update(**{'fixed_edit_'+key:hard[key] for key in ('iou','precision','recall')})
                    other = distractor(q)
                    if other in labels:
                        neighbor = labels[other][0]
                        excl = neighbor & ~y
                        bleed = float((edit[...,k][excl] >= .5).mean()) if excl.any() else None
                        neighbors.append(dict(**row, neighbor=other, edit_bleed=bleed,
                                         **assess(field,reference[...,k],y,neighbor)))
    save_csv(out/(prefix+'pairs.csv'),rows)
    save_csv(out/(prefix+'views.csv'),views)
    if neighbors:
        save_csv(out/(prefix+'neighbors.csv'),neighbors)
    for ch,(_,scores) in experiments.items():
        for m in scores:
            sub = [r for r in rows if r['channel']==ch and r['method']==m]
            print(scene,setting,ch,m,len(sub),*(round(100*np.mean([r[k] for r in sub]),2)
                  for k in ('ap','iou','edit_iou')), flush=True)


def run(scene, setting, seed):
    model,regions = load_scene(scene,setting)
    cache = directory(setting,scene,seed)
    out = directory(setting,scene,seed,True)
    start = perf_counter()
    experiments = predict(scene,setting,model,regions,cache,out)
    torch.cuda.synchronize()
    print('queries ready',perf_counter()-start,flush=True)
    torch.save(experiments,cache/'scores.pt')
    evaluate(scene,setting,model,experiments,out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('setting', nargs='+',choices=['old6','old12','new12','ycb6'])
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    cv2.setNumThreads(1)
    for setting in args.setting:
        run(args.scene,setting,args.seed)
