"""Frozen-view fusion. All inputs are training evidence, never held-out masks."""
import torch
import numpy as np

TAU = .03


def topk(regions, texts, k=3):
    # Tie behavior agrees with np.argmax in evaluate.votes.
    sim = regions['feat'] @ texts.T
    if len(sim) < k:
        raise ValueError(f'Need {k} or more regions in every train view, got {len(sim)}')
    ids = np.argsort(-sim, axis=0, kind='stable')[:k].T.copy()
    scores = np.take_along_axis(sim.T, ids, axis=1)
    masks = regions['masks'][ids].transpose(2, 3, 0, 1)
    return np.ascontiguousarray(masks.reshape(*masks.shape[:2], -1), dtype=np.float32), scores, ids


def agreement(n, d):
    """n: [view, Gaussian, query, rank], d: [view, Gaussian, 1].
    Exclude the current view explicitly to avoid cancellation in near-empty rays.
    """
    out = []
    for v in range(len(d)):
        others = [u for u in range(len(d)) if u != v]
        other_d = d[others].sum(0)
        other_n = n[others, :, :, 0].sum(0)
        y = (other_n / other_d.clamp_min(1e-8)).clamp(0, 1)[..., None]
        x = (n[v] / d[v, :, :, None].clamp_min(1e-8)).clamp(0, 1)
        common = torch.minimum(d[v], other_d)[..., None]
        inter = (common * torch.minimum(x, y)).sum(0)
        union = (common * torch.maximum(x, y)).sum(0)
        out.append(inter / union.clamp_min(1e-8))
    return torch.stack(out)


def combine(n, d, weight):
    w = weight[:, None, :]
    return (n * w).sum(0) / (d * w).sum(0).clamp_min(1e-8)


def methods(n, d, scores):
    j = agreement(n, d)
    r = 1. + 4. * j
    first = n[..., 0]
    normalized = (scores - scores[..., 0].amax(0)[None, :, None]) / TAU
    b = normalized[..., 0].exp()
    rank = (normalized + r.log()).argmax(-1, keepdim=True)
    selected = n.gather(-1, rank[:, None].expand(-1, n.shape[1], -1, -1)).squeeze(-1)
    joint_w = (normalized.exp() * r).gather(-1, rank).squeeze(-1)
    mix = (n * normalized.softmax(-1)[:, None]).sum(-1)
    maps = dict(visibility=combine(first, d, torch.ones_like(b)),
                confidence=combine(first, d, b),
                geometry=combine(first, d, r[..., 0]),
                weighted=combine(first, d, b*r[..., 0]),
                soft3=combine(mix, d, b),
                rerank=combine(selected, d, b),
                joint=combine(selected, d, joint_w))
    return maps, dict(agreement=j, rank=rank.squeeze(-1), clip_w=b, joint_w=joint_w)


def subset_features(n, d, scores, subsets, weighted):
    # n and scores contain rank 1 only. Treat each subset as an independent batch.
    mask = torch.zeros((len(subsets), len(d)), device=d.device, dtype=torch.bool)
    mask.scatter_(1, torch.as_tensor(subsets, device=d.device), True)
    w = mask[..., None].expand(-1, -1, scores.shape[1])
    if weighted:
        s = scores[None].masked_fill(~w, -torch.inf)
        w = ((s - s.amax(1, keepdim=True)) / TAU).exp()
    w = w.to(n.dtype)
    num = torch.einsum('bvq,vgq->bgq', w, n)
    den = torch.einsum('bvq,vg->bgq', w, d[..., 0])
    return num / den.clamp_min(1e-8)
