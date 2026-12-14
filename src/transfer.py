"""Camera transfer, threshold-independent pixel AP and single-view counterfactuals."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from consensus import TAU, combine, methods
from evaluate import save_csv
from fit import render
from metrics import measure
from regions import text_features
from stage2 import collect, heldout, evidence, SCENES

ROOT = Path('results/stage2/transfer')


def pixel_ap(field, target):
    # Each distinct score is a threshold. Merge all ties, including background zeros.
    flat = field.ravel()
    order = np.argsort(-flat, kind='stable')
    sorted_scores = flat[order]
    positions = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    tp = np.cumsum(target.ravel()[order], dtype=np.int64)[positions]
    return float((np.diff(np.r_[0,tp]) * (tp/(positions+1))).sum() / max(1, tp[-1]))


def interventions(scene, model, c, queries, frames, n, d, meta, out):
    query = {'waldo_kitchen':'yellow desk', 'ramen':'spoon'}.get(scene)
    if query is None:
        return
    q = queries.index(query)
    rank = meta['rank'][:,q].cpu().numpy()
    changed = np.flatnonzero(rank)
    variants = [('none', -1, np.zeros_like(rank)), ('all', -1, rank)]
    for v in changed:
        only = np.zeros_like(rank)
        only[v] = rank[v]
        variants += [('only', v, only), ('undo', v, rank-only)]
    features = []
    for _, _, r in variants:
        selected = torch.stack([n[v,:,q,k] for v, k in enumerate(r)])
        features.append(combine(selected[...,None], d, meta['clip_w'][:,q:q+1]))
    rows = []
    for name, pose, K, ix, _, labels in frames:
        if query not in labels:
            continue
        heat, _ = render(model['gaussians'], pose, K, model['width'], model['height'],
                         features=torch.cat(features,1))
        for (kind, v, _), field in zip(variants, heat.cpu().numpy().transpose(2,0,1)):
            score = measure(field, *labels[query])
            train = str(c['names'][model['ids'][v]]) if v >= 0 else ''
            rows.append(dict(query=query, frame=name, action=kind, train=train,
                             rank=int(rank[v])+1 if v>=0 else '', **score))
    save_csv(out/'switches.csv', rows)


def run(scene, setting):
    base = Path('outputs')/scene
    data = Path('data/prepared')/scene
    out = ROOT/setting/scene
    out.mkdir(parents=True, exist_ok=True)
    views = 6 if setting == 'old6' else 12
    updated = setting == 'new12'
    region_dir = Path('outputs/stage2/new12')/scene if updated else base
    model_dir = region_dir if updated else base/f'vggt{views}_s0_d0'
    model = torch.load(model_dir/'gaussians.pt', weights_only=True, map_location='cuda')
    ref = json.loads((base/f'vggt{views}_s0_d0/summary.json').read_text())
    queries = ref['queries']
    c = dict(np.load((Path('data/stage2')/scene if updated else data)/'cameras.npz'))
    assert model['ids']==c['train'][:views].tolist() and model['scene']==scene
    assert not set(model['ids']) & set(c['test'])
    if updated:
        old = dict(np.load(data/'cameras.npz'))
        for key in ('test','names','K','w2c'):
            assert np.array_equal(c[key], old[key])
        assert not set(model['ids']) & set(old['train'])
    n,d,sim,ids = collect(model, region_dir, text_features(queries), len(queries))
    features, meta = methods(n,d,sim)
    logits = sim / TAU + (1 + 4*meta['agreement']).log()
    features['soft_geo'] = combine((n * logits.softmax(-1)[:,None]).sum(-1), d, meta['clip_w'])
    evidence(out, meta, ids, sim, queries, c['names'][model['ids']])
    w,h = model['width'], model['height']
    frames = heldout(c, data, queries, w, h)
    if setting=='old12':
        interventions(scene, model, c, queries, frames, n, d, meta, out)
    rows, psnr = [], []
    for name, pose, K, ix, _, labels in frames:
        rgb, _ = render(model['gaussians'], pose, K, w, h)
        target_rgb = np.asarray(Image.open(data/'images'/name), np.float32)/255
        psnr.append(float(-10*np.log10(np.mean((rgb.cpu().numpy().clip(0,1)-target_rgb)**2))))
        maps = {}
        for method in ('confidence','joint','soft3','soft_geo'):
            heat, _ = render(model['gaussians'], pose, K, w, h, features=features[method].contiguous())
            heat = heat.cpu().numpy()
            assert np.isfinite(heat).all()
            if setting == 'old12':
                maps[method+'_raw'] = np.packbits(heat >= .5, axis=1)
                cut = np.maximum(.15, .5 * heat.max((0,1)))
                maps[method+'_relative'] = np.packbits(heat >= cut, axis=1)
            for j, (query, (target, boxes)) in zip(ix, labels.items()):
                field = heat[...,j]
                ap = pixel_ap(field, target)
                for mode, cutoff in [('raw',.5),('relative',max(.15,.5*float(field.max())))]:
                    rows.append(dict(frame=name, query=query, method=method, mode=mode,
                        threshold=cutoff, ap=ap, **measure(field,target,boxes,cutoff)))
        if setting=='old12':
            cache = Path('outputs/stage2')/scene/'s0'
            cache.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(cache/(Path(name).stem+'_transfer.npz'), queries=queries, **maps)
    save_csv(out/'pairs.csv', rows)
    by_method = {}
    for method in ('confidence','joint','soft3','soft_geo'):
        r = [x for x in rows if x['method']==method]
        mean = lambda key, mode: float(np.mean([x[key] for x in r if x['mode']==mode]))
        by_method[method] = dict(ap=mean('ap','raw'), raw=mean('iou','raw'), relative=mean('iou','relative'))
    if not updated:
        expected = ref['results'][f'confidence_{views}']['iou']
        assert abs(by_method['confidence']['raw']-expected) < 1e-4
    summary = dict(scene=scene, setting=setting, psnr=float(np.mean(psnr)), methods=by_method)
    (out/'stats.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(summary, flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scene', choices=SCENES)
    p.add_argument('--settings', nargs='+', choices=('old12','old6','new12'), default=['old12','old6','new12'])
    args = p.parse_args()
    cv2.setNumThreads(1)
    for setting in args.settings:
        run(args.scene, setting)
