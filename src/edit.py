"""Select Gaussians by a new text query, then re-render the same edit across views."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from fit import render
from evaluate import lift, votes, fuse
from regions import text_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--regions', type=Path, required=True)
    p.add_argument('--query', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--method', choices=('confidence','joint','weighted','rerank','soft3'), default='confidence')
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--action', choices=('recolor', 'hide'), default='recolor')
    p.add_argument('--color', type=int, nargs=3, default=[30, 200, 255])
    args = p.parse_args()
    if not 0 < args.threshold <= 1 or not all(0 <= u <= 255 for u in args.color):
        p.error('Expected a threshold in (0,1] and three RGB bytes')
    c = dict(np.load(args.scene/'cameras.npz'))
    model = torch.load(args.run/'gaussians.pt', weights_only=True, map_location='cuda')
    ids, g = model['ids'], model['gaussians']
    assert model['scene']==args.scene.name and ids==c['train'][:len(ids)].tolist()
    assert not set(ids) & set(c['test'])
    h, w = model['height'], model['width']
    texts = text_features([args.query])
    if args.method=='confidence':
        num, den, sim = [], [], []
        for v, i in enumerate(ids):
            with np.load(args.regions/f'{i}.npz') as region:
                masks, score = votes(region, texts, h, w)
            n, d = lift(g, model['w2c'][v], model['K'][v], torch.from_numpy(masks).cuda())
            num.append(n)
            den.append(d)
            sim.append(float(score[0]))
        weight = torch.softmax(torch.tensor(sim, device='cuda')/.03, dim=0)[:, None, None]
        score = fuse(torch.stack(num)*weight, torch.stack(den)*weight, 'visibility').flatten()
    else:
        from consensus import methods
        from stage2 import collect
        n,d,sim,_ = collect(model, args.regions.parent, texts, 1, region_dir=args.regions)
        fields,_ = methods(n,d,sim)
        score = fields[args.method].flatten()
    selected = score >= args.threshold
    edited = [x.clone() for x in g]
    if args.action=='hide':
        edited[3][selected] = 0.
    else:
        edited[4][selected] = torch.tensor(args.color, device='cuda').float()/255.
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out/'selection.npz', score=score.cpu().numpy(), selected=selected.cpu().numpy())
    info = dict(query=args.query, method=args.method, action=args.action, color=args.color, threshold=args.threshold,
                selected=int(selected.sum()), total=len(score), views=ids, run=str(args.run))
    (args.out/'selection.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)
    for i in c['test']:
        K, pose = [torch.as_tensor(c[key][i], dtype=torch.float32, device='cuda') for key in ('K','w2c')]
        frames = [render(obj, pose, K, w, h)[0] for obj in (g, edited)]
        pair = torch.cat(frames, dim=1).clamp(0,1).mul(255).round().byte().cpu().numpy()
        Image.fromarray(pair).save(args.out/c['names'][i])


if __name__ == '__main__':
    main()
