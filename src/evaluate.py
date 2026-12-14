"""Query region features, lift votes to fixed Gaussians and evaluate unseen frames."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
from fit import render
from regions import text_features
from metrics import annotations, measure, summarize


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def votes(regions, texts, h, w):
    # One vote per query per image, even if that object may be absent.
    if len(regions['feat']) == 0:
        return np.zeros((h, w, len(texts)), np.float32), np.full(len(texts), -1.)
    sim = regions['feat'] @ texts.T
    idx = sim.argmax(axis=0)
    return regions['masks'][idx].transpose(1, 2, 0).astype(np.float32), sim.max(0)


def lift(g, pose, K, vote):
    # The Jacobian w.r.t. dummy colors is exactly the front-to-back visibility.
    h, w, channels = vote.shape
    colors = torch.zeros((len(g[0]), channels+1), device=vote.device, requires_grad=True)
    image, _ = render(g, pose, K, w, h, features=colors)
    weights = torch.cat([vote, torch.ones_like(vote[..., :1])], dim=2)
    grad, = torch.autograd.grad(image, colors, grad_outputs=weights)
    return grad[:, :-1], grad[:, -1:]


def fuse(numer, denom, mode):
    if mode == 'visibility':
        return numer.sum(0) / denom.sum(0).clamp_min(1e-8)
    if mode == 'equal':
        active = denom >= 0.01
        return ((numer/denom.clamp_min(1e-8))*active).sum(0)/active.sum(0).clamp_min(1)
    raise ValueError(mode)


def main(a):
    start = time.monotonic()
    cv2.setNumThreads(1)
    model = torch.load(a.run/'gaussians.pt', weights_only=True, map_location='cuda')
    g, ids = model['gaussians'], model['ids']
    h, w = model['height'], model['width']
    c = dict(np.load(a.scene/'cameras.npz'))
    assert model['scene'] == a.scene.name and ids == c['train'][:len(ids)].tolist()
    assert not set(ids) & set(c['test'])
    assert all(0 < n <= len(ids) for n in a.support)
    a.run.mkdir(exist_ok=True, parents=True)
    # The vocabulary is the benchmark query list. No per-view target information
    # is passed into training, text encoding, mask selection or Gaussian lifting.
    gt = {i: annotations(a.scene/'labels'/(Path(c['names'][i]).stem+'.json'), w, h)
          for i in c['test']}
    queries = sorted({q for frame in gt.values() for q in frame})
    texts = text_features(queries)
    nums, dens, evidence, similarities = [], [], [], []
    for v, frame in enumerate(ids[:max(a.support)]):
        with np.load(a.regions/f'{frame}.npz') as regions:
            masks, score = votes(regions, texts, h, w)
        num, den = lift(g, model['w2c'][v], model['K'][v], torch.from_numpy(masks).cuda())
        similarities.append(score)
        nums.append(num)
        dens.append(den)
        for j, query in enumerate(queries):
            evidence.append(dict(frame=c['names'][frame], query=query,
                                 clip=float(score[j]), area=float(masks[...,j].mean())))
    save_csv(a.run/'evidence.csv', evidence)
    nums, dens = torch.stack(nums), torch.stack(dens)
    features = {f'{mode}_{n}': fuse(nums[:n], dens[:n], mode)
                for n in a.support for mode in ['equal','visibility']}
    sim = torch.as_tensor(np.stack(similarities), dtype=torch.float32, device=nums.device)
    for n in a.support:
        # Match the scale within each query. A constant weight recovers visibility.
        weights = ((sim[:n] - sim[:n].amax(0)) / .03).exp()[:, None, :]
        features[f'confidence_{n}'] = fuse(nums[:n]*weights, dens[:n]*weights, 'visibility')
    rows, rgb_metrics = [], []
    viz = a.run/'maps'
    viz.mkdir(exist_ok=True)
    with torch.no_grad():
        for i, targets in gt.items():
            name = c['names'][i]
            target = np.asarray(Image.open(a.scene/'images'/name)).astype(np.float32) / 255.
            K, pose = [torch.as_tensor(c[k][i], device='cuda', dtype=torch.float32) for k in ('K', 'w2c')]
            rgb, alpha = render(g, pose, K, w, h)
            pred = rgb.cpu().numpy().clip(0.,1.)
            psnr = float(-10*np.log10(np.mean((pred-target)**2)))
            rgb_metrics.append(dict(frame=name, psnr=psnr, alpha=float(alpha.mean())))
            Image.fromarray((255*pred).round().astype('uint8')).save(viz/name)
            maps = {}
            for tag, feat in features.items():
                heat, _ = render(g, pose, K, w, h, features=feat)
                heat = heat.cpu().numpy()
                maps[tag] = np.rint(255*np.clip(heat, 0, 1)).astype('uint8')
                for query, (mask, boxes) in targets.items():
                    j = queries.index(query)
                    score = heat[..., j]
                    variants = [(tag, score, a.threshold)]
                    if tag.startswith(('confidence_', 'visibility_')):
                        smooth = cv2.blur(score, (9, 9))
                        variants += [(tag+'_low', score, .25),
                                     (tag+'_relative', smooth, max(.15, .5 * float(smooth.max())))]
                    for variant, field, threshold in variants:
                        metrics = measure(field, mask, boxes, threshold)
                        rows.append(dict(method=variant, frame=name, query=query, threshold=threshold, **metrics))
            if a.save_maps:
                np.savez_compressed(viz/(Path(name).stem+'.npz'), queries=queries, **maps)
    save_csv(a.run/'metrics.csv', rows)
    save_csv(a.run/'views.csv', rgb_metrics)
    info = dict(scene=a.scene.name, train_views=len(ids), test_views=len(gt),
                threshold=a.threshold, queries=queries, psnr=float(np.mean([r['psnr'] for r in rgb_metrics])),
                results={tag: summarize([r for r in rows if r['method']==tag]) for tag in sorted({r['method'] for r in rows})},
                elapsed_s=time.monotonic()-start, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    (a.run/'summary.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--regions', type=Path, required=True)
    p.add_argument('--support', type=int, nargs='+', default=[3,6])
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--save-maps', action='store_true')
    main(p.parse_args())
