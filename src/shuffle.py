"""Post-hoc control. Permute weights across views while preserving the distribution."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import votes, lift, fuse, save_csv
from fit import render
from regions import text_features
from metrics import annotations


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--regions', type=Path, required=True)
    p.add_argument('--trials', type=int, default=32)
    args = p.parse_args()
    model = torch.load(args.run/'gaussians.pt', weights_only=True, map_location='cuda')
    ids, g = model['ids'], model['gaussians']
    c = dict(np.load(args.scene/'cameras.npz'))
    assert model['scene']==args.scene.name and ids==c['train'][:len(ids)].tolist()
    assert not set(ids) & set(c['test'])
    h, w = model['height'], model['width']
    ref = json.loads((args.run/'summary.json').read_text())
    queries = ref['queries']
    texts = text_features(queries)
    nums, dens, scores = [], [], []
    for v, i in enumerate(ids):
        with np.load(args.regions/f'{i}.npz') as region:
            vote, sim = votes(region, texts, h, w)
        n, d = lift(g, model['w2c'][v], model['K'][v], torch.from_numpy(vote).cuda())
        nums.append(n)
        dens.append(d)
        scores.append(sim)
    scores = torch.from_numpy(np.stack(scores)).cuda()
    weight = ((scores-scores.amax(0))/.03).exp()[:,None,:]
    nums, dens = torch.stack(nums), torch.stack(dens)
    gt = []
    for i in c['test']:
        frame = annotations(args.scene/'labels'/(Path(c['names'][i]).stem+'.json'), w, h)
        ix = [queries.index(q) for q in frame]
        target = torch.as_tensor(np.stack([frame[q][0] for q in frame], axis=2),device='cuda')
        K, pose = [torch.as_tensor(c[key][i], device='cuda', dtype=torch.float32) for key in ('K','w2c')]
        gt.append((ix, target, K, pose))
    rng = np.random.default_rng(20261212)
    results = []
    for trial in range(-2, args.trials):
        perm = rng.permutation(len(ids)) if trial >= 0 else np.arange(len(ids))
        wt = torch.ones_like(weight) if trial == -2 else weight[perm]
        features = fuse(nums*wt, dens*wt, 'visibility')
        iou = []
        for ix, target, K, pose in gt:
            heat, _ = render(g, pose, K, w, h, features=features)
            pred = heat[...,ix] >= .5
            iou.append((pred & target).sum((0,1))/(pred | target).sum((0,1)).clamp_min(1))
        results.append(dict(trial=trial, order=' '.join(map(str,perm)), iou=float(torch.cat(iou).mean())))
    for r, m in zip(results, ('visibility', 'confidence')):
        assert abs(r['iou'] - ref['results'][f'{m}_{len(ids)}']['iou']) < 1e-4
    save_csv(args.run/'shuffle.csv', results)
    x = np.array([r['iou'] for r in results[2:]])
    summary = dict(base=results[0]['iou'], matched=results[1]['iou'], shuffled_mean=float(x.mean()),
                   shuffled_std=float(x.std()), shuffled_max=float(x.max()),
                   matched_above=int((x < results[1]['iou']).sum()), trials=len(x))
    (args.run/'shuffle.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary)


if __name__ == '__main__':
    main()
