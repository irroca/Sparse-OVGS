"""Fixed-camera baseline. SIFT estimates bounds, inverse-depth ZNCC estimates points."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

if __package__:
    from .vggt_geometry import centers, lift
else:
    from vggt_geometry import centers, lift


def depth_ranges(gray, k, w2c):
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.02)
    features = [sift.detectAndCompute(im, None) for im in gray]
    proj, c = k @ w2c[:, :3], centers(w2c)
    support = np.zeros((len(gray), len(gray)), dtype=np.int32)
    samples = [[] for _ in gray]
    for i, j in combinations(range(len(gray)), 2):
        a, u = features[i]
        b, v = features[j]
        if min(len(a), len(b)) < 2:
            continue
        matches = [m for m, n in cv2.BFMatcher().knnMatch(u, v, k=2) if m.distance < .78 * n.distance]
        if not matches:
            continue
        # OpenCV keypoint coordinates -> COLMAP pixel centers.
        x = np.array([a[m.queryIdx].pt for m in matches]).T + .5
        y = np.array([b[m.trainIdx].pt for m in matches]).T + .5
        p = cv2.triangulatePoints(proj[i], proj[j], x, y)
        valid = np.abs(p[3]) > 1e-10
        p /= np.where(valid, p[3], 1.)
        for cam, uv in [(i, x), (j, y)]:
            q = proj[cam] @ p
            valid &= (q[2] > 0) & (np.linalg.norm(q[:2] / np.maximum(q[2], 1e-9) - uv, axis=0) < 1.5)
        r, s = p[:3].T - c[i], p[:3].T - c[j]
        valid &= np.linalg.norm(np.cross(r, s), axis=1) > .015 * np.linalg.norm(r, axis=1) * np.linalg.norm(s, axis=1)
        support[i, j] = support[j, i] = int(valid.sum())
        for cam in (i, j):
            samples[cam].extend((proj[cam][2] @ p[:, valid]).tolist())
    pool = np.array([z for zs in samples for z in zs])
    if len(pool) < 12:
        raise RuntimeError("Fewer than six SIFT triangulations passed geometry checks. Try more views or higher resolution.")
    bounds = [np.quantile(zs if len(zs) >= 16 else pool, [.02, .98]) * [.75, 1.35] for zs in samples]
    return np.array(bounds), support


def sweep(gray, k, w2c, i, neighbors, bounds, planes, chunk):
    """Warp several sources to a reference plane and retain the two best local matches."""
    h, w = gray.shape[-2:]
    dev = gray.device
    y, x = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    pix = torch.stack((x + .5, y + .5, torch.ones_like(x)), -1).float()
    relative = w2c[neighbors] @ np.linalg.inv(w2c[i])
    proj = k[neighbors] @ relative[:, :3]
    a = torch.as_tensor(proj[:, :, :3] @ np.linalg.inv(k[i]), device=dev, dtype=torch.float32)
    b = torch.as_tensor(proj[:, :, 3], device=dev, dtype=torch.float32)
    rays = torch.einsum("sij,hwj->shwi", a, pix)
    inv = torch.linspace(1 / bounds[1], 1 / bounds[0], planes, device=dev)
    ref, src = gray[i:i+1], gray[neighbors]
    def mean(t):
        return F.avg_pool2d(t, 7, stride=1, padding=3, count_include_pad=False)
    mu = mean(ref)
    var = (mean(ref.square()) - mu.square()).clamp_min(1e-4)
    norm = gray.new_tensor([2. / w, 2. / h])
    costs = []
    for d in inv.split(chunk):
        q = rays[:, None] + b[:, None, None, None] * d[None, :, None, None, None]
        grid = (q[..., :2] / q[..., 2:].clamp_min(1e-6)) * norm - 1
        ok = (q[..., 2] > 1e-6) & (grid.abs() < 1).all(-1)
        warp = F.grid_sample(src, grid.flatten(1, 2), align_corners=False).view(len(neighbors), len(d), h, w)
        m = mean(warp)
        corr = (mean(warp * ref) - m * mu) / torch.sqrt(var * (mean(warp.square()) - m.square()).clamp_min(1e-4))
        corr = corr.clamp(0, 1).masked_fill(~ok | (mean(ok.float()) < .95), 0.)
        best = corr.topk(min(2, len(neighbors)), dim=0).values
        costs.append(.7 * best[0] + .3 * best[-1])
    scores = torch.cat(costs)
    peak, idx = scores.max(0)
    far = (torch.arange(planes, device=dev)[:, None, None] - idx).abs() > 2
    runner = torch.where(far, scores, 0.).amax(0)
    conf = (peak - .40).relu() * (.05 + peak - runner)
    return torch.where(conf > 0, 1 / inv[idx], 0.), conf


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--views", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-points", type=int, default=120000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--planes", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=6)
    parser.add_argument("--drop-quantile", type=float, default=.60)
    args = parser.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(2)
    with np.load(args.scene / "cameras.npz", allow_pickle=False) as cams:
        ids = cams["train"][:args.views]
        if args.views < 2 or len(np.unique(ids)) != args.views or np.intersect1d(ids, cams["test"]).size:
            parser.error("Need distinct training views disjoint from test")
        if args.max_points < args.views or not 0 <= args.drop_quantile < 1 or args.planes < 8 or args.chunk < 1:
            parser.error("Check --max-points, --drop-quantile, --planes and --chunk")
        k, w2c, names = cams["K"][ids], cams["w2c"][ids], cams["names"][ids].astype(str)
    images = np.stack([np.asarray(Image.open(args.scene / "images" / n).convert("RGB")) for n in names])
    gray = np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images])
    bounds, support = depth_ranges(gray, k, w2c)
    gray = torch.as_tensor(gray, device=args.device).float()[:, None] / 255.
    maps = []
    for i in range(len(ids)):
        neighbors = [int(j) for j in np.argsort(-support[i]) if i != j][:4]
        maps.append(sweep(gray, k, w2c, i, neighbors, bounds[i], args.planes, args.chunk))
    depth, confidence = (torch.stack(t).cpu().numpy() for t in zip(*maps))
    points = lift(images, ids, k, w2c, depth, confidence, args.drop_quantile, args.max_points, args.seed)
    metrics = dict(views=len(ids), points=len(points["xyz"]), planes=args.planes, seed=args.seed,
                   drop_quantile=args.drop_quantile, sift_inliers=int(support.sum() // 2),
                   peak_allocated_gib=torch.cuda.max_memory_allocated(gray.device) / 2**30 if gray.is_cuda else 0.)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.out, **points, **metrics, depth=depth, confidence=confidence, K=k.astype(np.float32),
             w2c=w2c.astype(np.float32), ids=ids, names=names, bounds=bounds, support=support)
    print(json.dumps(dict(**metrics, elapsed_s=time.monotonic()-start, bounds=bounds.tolist()), allow_nan=False))


if __name__ == "__main__":
    main()
