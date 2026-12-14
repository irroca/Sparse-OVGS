"""Per-Gaussian instance learning, independent of language and all test annotations."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from fit import render


def paths(scene, setting):
    base = Path('outputs') / scene
    data = Path('data/prepared') / scene
    if setting in ('old6', 'old12'):
        return data, base / f'vggt{setting[3:]}_s0_d0', base / 'regions'
    if setting == 'new12':
        model = Path('outputs/stage2/new12') / scene
        return Path('data/stage2') / scene, model, model / 'regions'
    if setting in ('ycb6', 'photos'):
        base = Path('outputs/stage3') / scene
        return Path('data/stage3') / scene, base / 'fit', base / 'regions'
    raise ValueError(setting)


def load_scene(scene, setting):
    data, run, regions = paths(scene, setting)
    model = torch.load(run/'gaussians.pt', weights_only=True, map_location='cuda')
    with np.load(data/'cameras.npz') as c:
        ids = model['ids']
        if model['scene'] != scene or ids != c['train'][:len(ids)].tolist() or set(ids) & set(c['test']):
            raise ValueError('Wrong scene or split')
        model['names'] = c['names'][ids].tolist()
    assert all(not x.requires_grad for x in model['gaussians'])
    return model, regions


def groups(masks, minimum=32):
    """Make foreground pseudo-classes disjoint. Do not use free space as a class."""
    flat = masks.reshape(len(masks), -1)
    labels = np.full(flat.shape[1], -1, np.int32)
    out = []
    for i in np.argsort(flat.sum(1), kind='stable'):
        ids = np.flatnonzero(flat[i] & (labels < 0))
        if len(ids) >= minimum:
            labels[ids] = i
            out.append(ids)
    return out


def pixel_bank(model, regions, rng, per_group=64, rounds=32):
    bank = {}
    for v, frame in enumerate(model['ids']):
        with np.load(regions/f'{frame}.npz') as data:
            parts = groups(data['masks'])
        if len(parts) < 2:
            continue
        samples = np.stack([rng.choice(p, (rounds, per_group)) for p in parts], axis=1)
        bank[v] = torch.from_numpy(samples).cuda()
    if not bank:
        raise ValueError('Need two or more distinct SAM regions in at least one training view')
    return bank


def gaussian_bank(model, regions, rng, per_group=64, rounds=32):
    """Sample only unambiguous Gaussians per region. Zero support means abstain."""
    from evaluate import lift
    bank = {}
    for v, frame in enumerate(model['ids']):
        with np.load(regions/f'{frame}.npz') as data:
            parts = groups(data['masks'])
        if len(parts) < 2:
            continue
        m = len(parts)
        votes = torch.zeros(model['height']*model['width'],m,device='cuda')
        for j, ids in enumerate(parts):
            votes[torch.from_numpy(ids).cuda(),j] = 1.
        n,d = lift(model['gaussians'], model['w2c'][v], model['K'][v],
                   votes.view(model['height'],model['width'],m))
        support = ((n >= .8*d) & (d > 1e-4)).float()*n
        valid = support.sum(0)>0
        if not valid.any():
            continue
        gc = torch.multinomial(support[:,valid].T.contiguous(),rounds*per_group,
                               replacement=True,generator=rng)
        bank[v] = (gc.view(-1,rounds,per_group).transpose(0,1),torch.where(valid)[0])
    return bank


def objective(pixels, contrast=True, tau=.1, single=None, classes=None):
    # pixels [region, sample, dim]. Shared Gaussian codes couple the training views.
    z = F.normalize(pixels, dim=-1)
    centers = F.normalize(z.mean(1), dim=-1)
    pull = 1 - (z * centers[:, None]).sum(-1).mean()
    def classification(x, targets):
        if not contrast:
            return x.new_zeros(())
        logits = x.flatten(0, 1) @ centers.T / tau
        return F.cross_entropy(logits, targets.repeat_interleave(x.shape[1]))
    nce = classification(z, torch.arange(len(z), device=z.device))
    if single is not None:
        single = F.normalize(single, dim=-1)
        pull = pull + (1 - (single * centers[classes,None]).sum(-1).mean())
        nce = nce + classification(single, classes)
    return pull + nce, pull, nce


def train(model, bank, mode, seed, steps, dim=16, extra=None):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rng = np.random.default_rng(seed)
    g = model['gaussians']
    generator = torch.Generator(device=g[0].device).manual_seed(seed)
    initial = torch.randn(len(g[0]), dim, generator=generator, device=g[0].device) * .05
    z = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([z], lr=.025, fused=True)
    trace = []
    order = np.concatenate([rng.permutation(list(bank)) for _ in range(steps//len(bank)+1)])
    loss_buffer = []
    for t, v in enumerate(order[:steps], 1):
        optimizer.zero_grad(set_to_none=True)
        img, _ = render(g, model['w2c'][v], model['K'][v], model['width'], model['height'],
                        features=F.normalize(z, dim=1))
        row = rng.integers(len(bank[v]))
        idx = bank[v][row]
        single, classes = None, None
        if extra and v in extra:
            samples, classes = extra[v]
            single = z[samples[row]]
        loss, pull, nce = objective(img.reshape(-1,dim)[idx], mode in ('contrast','dual'),
                                    single=single, classes=classes)
        loss.backward()
        loss_buffer.append(torch.stack([loss.detach(), pull.detach(), nce.detach(), z.grad.norm()]))
        optimizer.step()
        if t % 50 == 0 or t == steps:
            mean_loss, compact, info, grad = torch.stack(loss_buffer).mean(0).tolist()
            trace.append(dict(step=t, loss=mean_loss, compact=compact, nce=info, grad=grad))
            if not np.isfinite([mean_loss, compact, info, grad]).all() or grad <= 0:
                raise ArithmeticError(str(trace[-1]))
            loss_buffer.clear()
    assert all(x.grad is None for x in g)
    with torch.no_grad():
        changed = ((z-initial).norm(dim=1) > 1e-6)
        features = F.normalize(z, dim=1) * changed[:,None]
        if not torch.isfinite(features).all() or not changed.any():
            raise ArithmeticError('Bad feature matrix')
    torch.cuda.synchronize()
    return features, F.normalize(initial, dim=1)*changed[:,None], dict(
        mode=mode, seed=seed, steps=steps, dim=dim, parameters=z.numel(), trace=trace,
        train_s=perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
        updated=changed.sum().item(), trained_views=len(bank))


def directory(setting, scene, seed, results=False):
    return Path('results' if results else 'outputs') / 'stage3' / setting / scene / f's{seed}'


def run(scene, setting, seed, steps, modes):
    model, regions = load_scene(scene, setting)
    out = directory(setting, scene, seed)
    result = directory(setting, scene, seed, True)
    for folder in (out, result):
        folder.mkdir(exist_ok=True, parents=True)
    torch.cuda.synchronize()
    start = perf_counter()
    bank = pixel_bank(model, regions, np.random.default_rng(seed))
    torch.cuda.synchronize()
    prep = perf_counter()-start
    extra = None
    for mode in modes:
        dual = mode in ('dual','dual_pull')
        if dual and extra is None:
            begin = perf_counter()
            extra = gaussian_bank(model, regions, torch.Generator(device='cuda').manual_seed(seed))
            torch.cuda.synchronize()
            prep_extra = perf_counter()-begin
        feats, initial, stats = train(model, bank, mode, seed, steps, extra=extra if dual else None)
        if dual:
            stats.update(gaussian_prep_s=prep_extra, valid_regions=[len(ids) for _,ids in extra.values()])
        stats.update(scene=scene, setting=setting, frames=model['ids'], prep_s=prep,
                     regions=[b.shape[1] for b in bank.values()])
        torch.save(feats.cpu(), out/f'{mode}.pt')
        if mode == 'contrast':
            torch.save(initial.cpu(), out/'random.pt')
        (result/f'{mode}.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
        print(scene, setting, stats, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('setting', nargs='+', choices=['old6','old12','new12','ycb6','photos'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--modes', nargs='+', choices=['pull','contrast','dual','dual_pull'], default=['pull','contrast'])
    args = p.parse_args()
    for setting in args.setting:
        run(args.scene, setting, args.seed, args.steps, args.modes)
