"""A controlled fixed-budget 3DGS fit. Optimization sees training cameras only."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from gsplat import rasterization


def render(g, pose, K, w, h, features=None, mode='RGB'):
    x, r, s, a, c = g
    result, alpha, _ = rasterization(x, r, s, a, c if features is None else features,
            pose[None], K[None], w, h, packed=False, render_mode=mode, near_plane=0.001)
    return result[0], alpha[0, ..., 0]


def ssim(a, b):
    x = a.permute(2, 0, 1)[None]
    y = b.permute(2, 0, 1)[None]
    mx, my, xx, yy, xy = F.avg_pool2d(torch.cat([x, y, x*x, y*y, x*y]), 7, 1).chunk(5)
    return (((2*mx*my + .01**2) * (2*(xy-mx*my) + .03**2)) /
            ((mx.square()+my.square()+.01**2) * (xx+yy-mx.square()-my.square()+.03**2))).mean()


def initialize(xyz, rgb, device):
    # Neighbor distance sets the footprint in scene coordinates.
    d = cKDTree(xyz).query(xyz, k=4)[0][:, 1:].mean(1)
    lo, hi = np.quantile(d, [.05, .97])
    d = np.clip(d, max(lo, 1e-6), hi)
    x = torch.as_tensor(xyz, dtype=torch.float32, device=device)
    c = torch.as_tensor(rgb, dtype=torch.float32, device=device).clamp(.01, .99).logit()
    r = torch.zeros((len(x), 4), device=device)
    r[:, 0] = 1.
    s = torch.as_tensor(d, dtype=x.dtype, device=device).log()[:, None].repeat(1, 3)
    a = torch.full((len(x),), -1.4, device=device)
    return [v.requires_grad_() for v in (x, r, s, a, c)], float(np.median(d))


def actual(p):
    x, r, s, a, c = p
    return x, F.normalize(r, dim=1), s.exp(), a.sigmoid(), c.sigmoid()


def fit(args):
    t0 = time.monotonic()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    def tensor(v):
        return torch.as_tensor(v, device=device, dtype=torch.float32)
    with np.load(args.scene/'cameras.npz') as cameras, np.load(args.geometry) as init:
        ids = init['ids']
        assert np.array_equal(cameras['train'][:len(ids)], ids)
        assert not np.intersect1d(ids, cameras['test']).size
        assert np.array_equal(cameras['names'][ids], init['names'])
        K, poses = tensor(init['K']), tensor(init['w2c'])
        target = tensor(np.stack([np.array(Image.open(args.scene/'images'/name))
                                  for name in init['names']])) / 255.
        p, spacing = initialize(init['xyz'], init['rgb'], device)
        depth, conf = tensor(init['depth']), tensor(init['confidence'])
        valid = torch.isfinite(depth) & (depth > 0) & torch.isfinite(conf)
        valid &= conf >= torch.quantile(conf[valid], .5)
        depth = torch.where(valid, depth, 1.)
    _, h, w, _ = target.shape
    lr = [spacing * .09, .003, .012, .04, .025]
    opt = torch.optim.Adam([dict(params=[x], lr=l) for x, l in zip(p, lr)], eps=1e-12, fused=True)
    trace = []
    order = np.concatenate([np.random.permutation(len(ids)) for _ in range(args.steps//len(ids)+1)])
    for step, v in enumerate(order[:args.steps], 1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = lr[0] * .05 ** (step / args.steps)
        pred, alpha = render(actual(p), poses[v], K[v], w, h, mode='RGB+ED' if args.depth else 'RGB')
        rgb = pred[..., :3]
        photo = .8 * (rgb - target[v]).abs().mean() + .2 * (1 - ssim(rgb, target[v]))
        loss = photo
        if args.depth:
            relative = (pred[..., 3] / depth[v] - 1).abs().clamp(max=.5)
            mask = (alpha.detach() > .3) & valid[v]
            loss = loss + args.depth * (relative * mask).sum() / mask.sum().clamp_min(1)
        loss.backward()
        opt.step()
        if step in (1, args.steps) or step % 250 == 0:
            train_psnr = -10*torch.log10((rgb-target[v]).square().mean())
            row = dict(step=step, frame=int(ids[v]), loss=loss.item(), sample_psnr=train_psnr.item())
            print(row, flush=True)
            if not np.isfinite(row['loss']):
                raise ValueError('Nonfinite loss')
            trace.append(row)
    torch.cuda.synchronize()
    fit_s = time.monotonic() - t0
    args.out.mkdir(exist_ok=True, parents=True)
    with torch.no_grad():
        g = actual(p)
        if not all(torch.isfinite(x).all() for x in g):
            raise ValueError('Nonfinite trained Gaussians')
        psnr = []
        for v in range(len(ids)):
            rgb, _ = render(g, poses[v], K[v], w, h)
            psnr.append(float(-10*torch.log10((rgb-target[v]).square().mean())))
        payload = dict(gaussians=tuple(x.detach().cpu() for x in g), K=K.cpu(), w2c=poses.cpu(),
                       ids=ids.tolist(), height=h, width=w, scene=args.scene.name)
        torch.save(payload, args.out/'gaussians.pt')
    info = dict(scene=args.scene.name, geometry=str(args.geometry), seed=args.seed, views=len(ids),
                ids=ids.tolist(), n_points=len(p[0]), median_spacing=spacing,
                steps=args.steps, depth_weight=args.depth, fit_s=fit_s, trace=trace,
                train_psnr=float(np.mean(psnr)), peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    (args.out/'fit.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
    print('train PSNR', info['train_psnr'], 'elapsed', fit_s)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--geometry', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1200)
    p.add_argument('--depth', type=float, default=0.)
    p.add_argument('--seed', type=int, default=0)
    fit(p.parse_args())
