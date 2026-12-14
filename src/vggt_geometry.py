"""VGGT depth initialization. Uses only train[:views] RGB and calibration.

K/w2c in the output are ordered by ids, while source holds global frame indices.
--predicted still uses training calibration to register the predicted similarity
frame. It is a pose diagnostic, not a pose-free end-to-end benchmark.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image


def centers(w2c):
    return -np.einsum("vji,vj->vi", w2c[:, :3, :3], w2c[:, :3, 3])


def align(pred, known):
    """Median baseline scale and average orientation, even for collinear paths."""
    cp, ck = centers(pred), centers(known)
    i, j = np.triu_indices(len(cp), 1)
    dp = np.linalg.norm(cp[i] - cp[j], axis=1)
    dk = np.linalg.norm(ck[i] - ck[j], axis=1)
    keep = (dp > max(1e-8, 0.05 * np.median(dp))) & (dk > max(1e-8, 0.05 * np.median(dk)))
    if not keep.any():
        raise ValueError("No non-degenerate camera baseline to estimate scale")
    scale = np.median(dk[keep] / dp[keep])
    rp, rk = pred[:, :3, :3], known[:, :3, :3]
    u, _, vt = np.linalg.svd((rk.transpose(0, 2, 1) @ rp).mean(axis=0))
    rotation = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    c = scale * cp @ rotation.T
    c += np.median(ck - c, axis=0)
    result = np.tile(np.eye(4), (len(cp), 1, 1))
    result[:, :3, :3] = r = rp @ rotation.T
    result[:, :3, 3] = -np.einsum("vij,vj->vi", r, c)
    angles = np.degrees(np.arccos(np.clip(((r * rk).sum((1, 2)) - 1) / 2, -1, 1)))
    rmse = np.sqrt(np.mean(np.sum((c - ck)**2, axis=1)))
    metrics = dict(scale=float(scale), center_rmse=float(rmse),
                   center_rmse_over_median_baseline=float(rmse / np.median(dk[keep])),
                   median_relative_baseline_error=float(np.median(abs(dp[keep]*scale/dk[keep] - 1))),
                   median_angle_deg=float(np.median(angles)))
    return result, metrics


def predict(images, args):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(args.repo.resolve()))
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        device = torch.device('cuda', device.index or 0)
        torch.cuda.set_device(device)
        if args.max_gpu_gb:
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., args.max_gpu_gb * 2**30 / total), device)
    h, w = images.shape[1:3]
    # Keep the full image. Match the 14-pixel patch grid without cropping or padding.
    width, height = [14 * max(1, round(x * 37 / max(h, w))) for x in (w, h)]
    model = VGGT()
    state = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.point_head = model.track_head = None
    model.eval()
    if args.offload and cuda:
        # Keep the two transformer stacks in host RAM, moving one block at a
        # time. Both modes use the same checkpoint, autocast and prediction heads.
        agg = model.aggregator
        blocks = (agg.frame_blocks, agg.global_blocks)
        agg.frame_blocks = agg.global_blocks = None
        agg.to(device)
        agg.frame_blocks, agg.global_blocks = blocks
        def bring(block, _inputs):
            block.to(device)
        def release(block, _inputs, _output):
            block.cpu()
        for stack in blocks:
            for block in stack:
                block.register_forward_pre_hook(bring)
                block.register_forward_hook(release)
    else:
        model.to(device)
    rgb = np.stack([np.asarray(Image.fromarray(x).resize((width, height), Image.Resampling.BICUBIC))
                    for x in images])
    batch = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2)[None].float() / 255.
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=cuda):
            tokens, start = model.aggregator(batch)
        if args.offload and cuda:
            agg.cpu()
            model.camera_head.to(device)
            model.depth_head.to(device)
        tokens = [x.float() if x is not None else None for x in tokens]
        poses = model.camera_head(tokens)[-1]
        extr, intr = pose_encoding_to_extri_intri(poses, batch.shape[-2:])
        depth, conf = model.depth_head(tokens, batch, start)
        k = intr[0].float().cpu().numpy()
        k[:, 0, :] *= w / width
        k[:, 1, :] *= h / height
        def restore(x):
            return F.interpolate(x.float(), (h, w), mode="bilinear", align_corners=False)[0].cpu().numpy()
        return (extr[0].double().cpu().numpy(), k, restore(depth[..., 0]), restore(conf),
                torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0.)


def lift(images, ids, k, w2c, depth, confidence, quantile, budget, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for v, frame in enumerate(ids):
        z, score = depth[v], confidence[v]
        valid = np.isfinite(z) & (z > 0) & np.isfinite(score) & (score > 0)
        if not valid.any():
            raise ValueError(f"No valid depths in frame {frame}")
        candidates = np.flatnonzero(valid & (score >= np.quantile(score[valid], quantile)))
        limit = budget // len(ids) + int(v < budget % len(ids))
        if len(candidates) > limit:
            candidates = rng.choice(candidates, size=limit, replace=False)
        y, x = np.unravel_index(candidates, z.shape)
        # COLMAP places the center of the top-left pixel at (0.5, 0.5).
        pixels = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x))))
        pc = (pixels @ np.linalg.inv(k[v]).T) * z[y, x, None]
        pw = (pc - w2c[v, :3, 3]) @ w2c[v, :3, :3]
        parts.append((pw.astype(np.float32), images[v, y, x].astype(np.float32) / 255.,
                      score[y, x], np.full(len(x), frame, np.int32)))
    return dict(zip(("xyz", "rgb", "conf", "source"), (np.concatenate(a) for a in zip(*parts))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--views", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights/vggt.pt"))
    parser.add_argument("--repo", type=Path, default=Path("external/vggt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--predicted", action="store_true")
    parser.add_argument("--offload", action="store_true", help="Move one transformer block at a time")
    parser.add_argument("--max-points", type=int, default=120000)
    parser.add_argument("--max-gpu-gb", type=float, default=0, help="Optional PyTorch allocator cap in GiB")
    parser.add_argument("--drop-quantile", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    t = time.monotonic()
    with np.load(args.scene / "cameras.npz", allow_pickle=False) as cams:
        ids = cams["train"][:args.views]
        if len(np.unique(ids)) != args.views or args.views < 2 or np.intersect1d(ids, cams["test"]).size:
            parser.error("Need at least two distinct training views, disjoint from test")
        if args.max_points < len(ids) or not 0 <= args.drop_quantile < 1:
            parser.error("Check --max-points and --drop-quantile")
        k = cams["K"][ids].astype(np.float32)
        known = cams["w2c"][ids].astype(np.float64)
        names = cams["names"][ids].astype(str)
    images = np.stack([np.asarray(Image.open(args.scene / "images" / n).convert("RGB")) for n in names])
    pred, pred_k, depth, confidence, peak = predict(images, args)
    pred_aligned, metrics = align(pred, known)
    metrics["median_relative_focal_error"] = float(np.median(abs(pred_k[:, (0, 1), (0, 1)] /
                                                                k[:, (0, 1), (0, 1)] - 1)))
    depth *= np.float32(metrics["scale"])
    w2c, k = (pred_aligned, pred_k) if args.predicted else (known, k)
    points = lift(images, ids, k, w2c, depth, confidence, args.drop_quantile, args.max_points, args.seed)
    metrics.update(views=len(ids), points=len(points["xyz"]), predicted=args.predicted,
                   peak_allocated_gib=peak, seed=args.seed, drop_quantile=args.drop_quantile, offload=args.offload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **points, depth=depth, confidence=confidence, ids=ids, names=names,
             K=k, w2c=w2c.astype(np.float32), pred_K=pred_k, pred_w2c=pred_aligned.astype(np.float32),
             **metrics)
    metrics["elapsed_s"] = time.monotonic() - t
    print(json.dumps(metrics, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
