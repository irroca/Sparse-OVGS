"""Visibility-weighted, one-prompt linear readout of a frozen Gaussian identity field."""
import torch


def conditioned(z, n, d, reg=.01):
    """Weighted ridge on a [G,D] feature field, with one positive/negative vote per view.

    n,d are [G,Q] with one prompt-view per column. No GT or heldout cameras.
    """
    if n.shape != d.shape or n.ndim != 2 or len(n) != len(z):
        raise ValueError('Mismatched observation shapes')
    positive = n.clamp_min(0)
    negative = (d-n).clamp_min(0)
    positive = positive / positive.sum(0).clamp_min(1e-8).sqrt()
    negative = negative / negative.sum(0).clamp_min(1e-8).sqrt()
    total = (positive+negative).sum(0).clamp_min(1e-8)
    w = (positive+negative)/total
    rhs = positive/total
    x = torch.cat([z,torch.ones_like(z[:,:1])],dim=1)
    r = torch.eye(x.shape[1],device=x.device,dtype=x.dtype)*reg
    r[-1,-1] = 1e-7
    matrix = (x.T[None]*w.T[:,None,:]) @ x + r[None]
    b = (x.T @ rhs).T
    coeff = torch.linalg.solve(matrix,b[:,:,None]).squeeze(-1)
    prior = (x @ coeff.T).clamp(0,1) * (z.norm(dim=1,keepdim=True) > .5)
    return prior, (n+prior)/(1+d)
