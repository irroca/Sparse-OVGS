"""Disjoint stratified train cameras. Keep the original test set fixed."""
from pathlib import Path
import io
import argparse
import json
import numpy as np
from zipfile import ZipFile
from PIL import Image


def draw(names, old, test):
    numbers = np.array([int(Path(f).stem.split('_')[-1]) for f in names])
    blocked = numbers[np.r_[old, test]]
    eligible = np.flatnonzero(abs(numbers[:, None]-blocked).min(1)>2)
    if len(eligible)<12:
        raise ValueError('Not enough separated frames')
    rng = np.random.default_rng(20261213)
    ids = np.array([rng.choice(chunk) for chunk in np.array_split(eligible, 12)])
    return ids[[0,4,8,2,6,10,1,3,5,7,9,11]]


def generate(scene):
    src = Path('data/prepared')/scene
    dst = Path('data/stage2')/scene
    (dst/'images').mkdir(exist_ok=True, parents=True)
    info = json.loads((src/'split.json').read_text())
    c = dict(np.load(src/'cameras.npz'))
    c['train'] = draw(c['names'], c['train'], c['test'])
    info.update(seed=20261213, original_train=info['train'], train=c['names'][c['train']].tolist())
    with ZipFile('data/lerf_ovs.zip') as z:
        for name in info['train']:
            file = str(Path(name).with_suffix('.jpg'))
            raw = z.read(f'lerf_ovs/{scene}/images/{file}')
            with Image.open(io.BytesIO(raw)) as im:
                im.convert('RGB').resize((info['width'], info['height']), Image.Resampling.LANCZOS).save(dst/'images'/name)
    np.savez(dst/'cameras.npz', **c)
    out = Path('results/stage2/transfer/new12')/scene
    out.mkdir(exist_ok=True, parents=True)
    for root in (dst, out):
        (root/'split.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene')
    generate(parser.parse_args().scene)
