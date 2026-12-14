"""Derive simulated positive clicks from BOP training masks.

Run separately after prepare_external.py. This writes only integer points.
Do not import this module or read the raw masks in prediction code.
Use --reclicks to repeat the protocol independently on training indices 1..5.
For the fixed 504x378 split, 25 clicks in scene 48 and 20 in scene 49
were verified against a separable Euclidean distance transform. All 45
are inside only their own training mask. The nine original points match.
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .prepare_external import Archive, QUERIES, parts
else:
    from prepare_external import Archive, QUERIES, parts


def center(mask):
    """Maximize distance to a background pixel, breaking ties in row-major order."""
    if not mask.any():
        return None
    padded = np.pad(mask, 1)
    interior = np.argwhere(padded).astype(np.int32)
    # A nearest background pixel must have a four-connected foreground neighbor.
    boundary = np.zeros_like(padded)
    boundary[1:] |= padded[:-1]
    boundary[:-1] |= padded[1:]
    boundary[:, 1:] |= padded[:, :-1]
    boundary[:, :-1] |= padded[:, 1:]
    outside = np.argwhere(boundary & ~padded).astype(np.int32)
    d2 = np.empty(len(interior), dtype=np.int32)
    for start in range(0, len(interior), 512):
        block = interior[start:start + 512]
        dy = block[:, 0, None] - outside[:, 0]
        dx = block[:, 1, None] - outside[:, 1]
        d2[start:start + len(block)] = (dy * dy + dx * dx).min(axis=1)
    y, x = interior[d2.argmax()] - 1
    return int(x), int(y)


def clicks(archive, scene, root, reclicks=False):
    result = {}
    prefix = f'test/{scene:06d}/'
    with np.load(root / 'cameras.npz', allow_pickle=False) as cam:
        train, heldout, names = cam['train'], cam['test'], cam['names']
    if np.intersect1d(train, heldout).size:
        raise ValueError('Training and evaluation indices overlap')
    if reclicks and train.tolist() != list(range(6)):
        raise ValueError('Expected training indices 0..5 for the YCB-V repeat protocol')
    # scene_gt.json contains per-frame object IDs. Only index training entries.
    objects = json.loads(archive.read(prefix + 'scene_gt.json'))
    for idx in (train[1:] if reclicks else train):
        frame_points = {} if reclicks else result
        stem = Path(names[idx]).stem.split('_')[-1]
        with Image.open(root / 'images' / names[idx]) as image:
            size = image.size
        ids = [obj['obj_id'] for obj in objects[str(int(stem))]]
        for item, query in QUERIES[scene].items():
            if query in frame_points or item not in ids:
                continue
            member = f'{prefix}mask_visib/{stem}_{ids.index(item):06d}.png'
            with Image.open(io.BytesIO(archive.read(member))) as mask:
                visible = np.asarray(mask.resize(size, Image.Resampling.NEAREST)) > 0
            point = center(visible)
            if point is not None:
                x, y = point
                if not visible[y, x]:
                    raise ValueError(f'Click outside {query} in scene {scene}, index {idx}')
                frame_points[query] = [int(idx), x, y]
        if reclicks:
            result[str(idx)] = frame_points
            print(f'ycbv_{scene} index {idx}: {len(frame_points)}/{len(QUERIES[scene])} visible')
        elif len(result) == len(QUERIES[scene]):
            break
    if not reclicks and len(result) != len(QUERIES[scene]):
        raise ValueError(f'At least one object is never visible in training for scene {scene}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('.research/stage3'))
    parser.add_argument('--data', type=Path, default=Path('data/stage3'))
    parser.add_argument('--reclicks', action='store_true',
                        help='Write separate clicks for indices 1..5 to configs/ycbv_reclicks.json')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    original = Path('configs/ycbv_clicks.json')
    if args.out is None:
        args.out = Path('configs/ycbv_reclicks.json') if args.reclicks else original
    if args.reclicks and args.out.resolve() == original.resolve():
        parser.error('Refusing to replace the original click set with repeat prompts')
    parts(args.cache, False)
    archive = Archive(args.cache)
    result = {f'ycbv_{sid}': clicks(archive, sid, args.data / f'ycbv_{sid}', args.reclicks)
              for sid in QUERIES}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(result)


if __name__ == '__main__':
    main()
