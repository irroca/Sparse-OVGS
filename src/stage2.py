"""Second-stage evaluation. Run from the project root. See docs/stage2-protocol.md."""
import argparse
import json
from itertools import combinations
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

from consensus import methods, combine, subset_features, topk
from evaluate import lift, save_csv
from fit import render
from metrics import annotations, measure
from regions import text_features

SCENES = ('teatime', 'ramen', 'figurines', 'waldo_kitchen')


def collect(model, root, texts, query_count, region_dir=None):
    region_dir = root / 'regions' if region_dir is None else region_dir
    nums, dens, scores, ids = [], [], [], []
    for v, frame in enumerate(model['ids']):
        with np.load(region_dir / f'{frame}.npz') as region:
            masks, sim, idx = topk(region, texts)
        # Each rank uses the same channels as stage 1. No label-dependent channels.
        vote = torch.from_numpy(masks).cuda().reshape(*masks.shape[:2], query_count, 3)
        per_rank = [lift(model['gaussians'], model['w2c'][v], model['K'][v],
                         vote[..., k].contiguous()) for k in range(3)]
        nums.append(torch.stack([p[0] for p in per_rank], -1))
        dens.append(per_rank[0][1])
        scores.append(sim)
        ids.append(idx)
    return torch.stack(nums), torch.stack(dens), torch.tensor(np.stack(scores), device='cuda'), np.stack(ids)


def evidence(out, meta, ids, sim, queries, frames):
    x = {k: v.cpu().numpy() for k, v in meta.items()}
    scores = sim.cpu().numpy()
    rows = []
    for v, frame in enumerate(frames):
        for q, query in enumerate(queries):
            rank = x['rank'][v, q]
            row = dict(frame=frame, query=query, rank=int(rank)+1, chosen=int(ids[v, q, rank]),
                       b=x['clip_w'][v, q], joint_w=x['joint_w'][v, q])
            for k in range(3):
                row.update({f'id{k+1}': ids[v, q, k], f'sim{k+1}': scores[v, q, k],
                            f'j{k+1}': x['agreement'][v, q, k]})
            rows.append(row)
    save_csv(out/'evidence.csv', rows)


def heldout(c, root, queries, w, h):
    frames = []
    for i in c['test']:
        name = c['names'][i]
        labels = annotations(root/'labels'/(Path(name).stem + '.json'), w, h)
        ix = [queries.index(q) for q in labels]
        gt = torch.as_tensor(np.stack([labels[q][0] for q in labels], -1), device='cuda')
        K, pose = [torch.as_tensor(c[key][i], device='cuda', dtype=torch.float32) for key in ('K','w2c')]
        frames.append((name, pose, K, ix, gt, labels))
    return frames


@torch.no_grad()
def scores_batch(model, frames, batch):
    # Each feature is a scalar in [0,1]. Render only evaluated query channels.
    g, h, w = model['gaussians'], model['height'], model['width']
    b, ng, _ = batch.shape
    pairs = []
    for _, pose, K, ix, gt, _ in frames:
        channels = batch[:, :, ix].permute(1,0,2).reshape(ng,-1).contiguous()
        heat, _ = render(g, pose, K, w, h, features=channels)
        pred = heat.view(h, w, b, len(ix)) >= .5
        inter = (pred & gt[..., None, :]).sum((0,1))
        union = (pred | gt[..., None, :]).sum((0,1))
        pairs.append(inter.double() / union.clamp_min(1))
    return torch.cat(pairs, 1).mean(1)


def subsets(out, model, frames, n, d, scores, ref, bs):
    rows = []
    for size in (3, 6, 12):
        sets = list(combinations(range(12), size))
        for method in ('visibility', 'confidence'):
            values = []
            for i in range(0, len(sets), bs):
                batch = subset_features(n, d, scores, sets[i:i+bs], method=='confidence')
                values.append(scores_batch(model, frames, batch))
            values = torch.cat(values).cpu().numpy()
            expected = ref['results'][f'{method}_{size}']['iou']
            assert abs(values[0]-expected) < 1e-4, (size, method, values[0], expected)
            rows.extend(dict(method=method, n=size, subset=' '.join(map(str, ids)), iou=x)
                        for ids, x in zip(sets, values))
            print('subsets', size, method, len(sets), 'mean', values.mean(), 'prefix', values[0], flush=True)
    save_csv(out/'subsets.csv', rows)


def shuffled(out, model, frames, n, d, meta, bs):
    rng = np.random.default_rng(20261213)
    orders = [rng.permutation(12) for _ in range(32)]
    r = 1 + 4*meta['agreement'][..., 0]
    values = []
    for i in range(0,32,bs):
        batch = torch.stack([combine(n, d, meta['clip_w'] * r[p]) for p in orders[i:i+bs]])
        values.append(scores_batch(model, frames, batch))
    save_csv(out/'shuffle.csv', [dict(trial=i, order=' '.join(map(str, p)), iou=x)
             for i, (p, x) in enumerate(zip(orders, torch.cat(values).cpu().tolist()))])


@torch.no_grad()
def evaluate(model, frames, features, queries, out, cache, ref):
    rows = []
    h, w = model['height'], model['width']
    for name, pose, K, ix, _, labels in frames:
        maps = {}
        for method, feat in features.items():
            heat, _ = render(model['gaussians'], pose, K, w, h, features=feat.contiguous())
            heat = heat.cpu().numpy()
            assert np.isfinite(heat).all()
            if ref:
                # Threshold FP32 scores before compression. Store binary maps for overlays only.
                maps[method] = np.packbits(heat >= .5, axis=1)
            for j, (query, (target, boxes)) in zip(ix, labels.items()):
                a = heat[..., j]
                smooth = cv2.blur(a, (9,9))
                for mode, field, cut in [('raw', a, .5), ('low', a, .25), ('smooth', smooth, .5),
                        ('relative', a, max(.15, .5*float(a.max()))),
                        ('both', smooth, max(.15, .5*float(smooth.max())))]:
                    rows.append(dict(frame=name, query=query, method=method, mode=mode, threshold=cut,
                                     **measure(field, target, boxes, cut)))
        if ref:
            np.savez_compressed(cache/(Path(name).stem+'.npz'), width=w, queries=queries, **maps)
    save_csv(out/'pairs.csv', rows)
    summary = {m: float(np.mean([r['iou'] for r in rows if r['method']==m and r['mode']=='raw']))
               for m in features}
    if ref:
        for m in ('visibility', 'confidence'):
            assert abs(summary[m]-ref['results'][m+'_12']['iou']) < 1e-4, (m, summary[m])
    print('raw', summary, flush=True)
    return summary


def run(scene, seed, bs, full):
    t = monotonic()
    base = Path('outputs')/scene
    root = Path('data/prepared')/scene
    cache = Path('outputs/stage2')/scene/f's{seed}'
    cache.mkdir(exist_ok=True, parents=True)
    model_dir = cache if seed else base/'vggt12_s0_d0'
    model = torch.load(model_dir/'gaussians.pt', weights_only=True, map_location='cuda')
    ref = json.loads((base/'vggt12_s0_d0/summary.json').read_text())
    queries = ref['queries']
    c = dict(np.load(root/'cameras.npz'))
    assert model['scene'] == scene and model['ids'] == c['train'][:12].tolist()
    assert not set(model['ids']) & set(c['test'])
    out = Path('results/stage2')/scene/f's{seed}'
    out.mkdir(exist_ok=True, parents=True)
    torch.cuda.reset_peak_memory_stats()
    texts = text_features(queries)
    n, d, sim, ids = collect(model, base, texts, len(queries))
    features, meta = methods(n, d, sim)
    evidence(out, meta, ids, sim, queries, c['names'][model['ids']])
    # Evaluation starts only once the model and all seven features have been fixed.
    frames = heldout(c, root, queries, model['width'], model['height'])
    raw = evaluate(model, frames, features, queries, out, cache, ref if seed==0 else None)
    main_s = monotonic()-t
    if seed == 0:
        shuffled(out.parent, model, frames, n[..., 0], d, meta, bs)
        if full:
            subsets(out.parent, model, frames, n[..., 0].contiguous(), d, sim[..., 0], ref, bs)
    torch.cuda.synchronize()
    stats = dict(scene=scene, seed=seed, raw=raw, main_s=main_s, total_s=monotonic()-t,
                 peak_gib=torch.cuda.max_memory_allocated()/2**30, full_subsets=bool(full and not seed))
    (out/'stats.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    print(stats, flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scene', choices=SCENES)
    p.add_argument('--seeds', type=int, nargs='+', choices=(0,1,2), default=[1,2,0])
    p.add_argument('--batch', type=int, default=6)
    p.add_argument('--skip-subsets', action='store_true')
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    for seed in args.seeds:
        run(args.scene, seed, args.batch, not args.skip_subsets)
