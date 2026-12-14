"""Prepare only sparse RGB and held-out views from the original LERF-OVS zip."""
import argparse
import io
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def poses(blob, camera_id):
    f = io.BytesIO(blob)
    def unpack(fmt):
        return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
    rows = {}
    for _ in range(unpack('Q')[0]):
        _, qw, qx, qy, qz, tx, ty, tz, cid = unpack('i7di')
        assert cid == camera_id
        name = bytearray()
        while True:
            byte = f.read(1)
            if not byte:
                raise EOFError("Incomplete image name")
            if byte == b'\0':
                break
            name.extend(byte)
        mat = np.eye(4)
        mat[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        mat[:3, 3] = [tx, ty, tz]
        rows[name.decode()] = mat
        f.seek(unpack('Q')[0] * 24, 1)  # Skip the entire feature/point track table.
    return rows


def split(names, heldout, guard=2):
    # Nested time-stratified sets. Never inspect a held-out image or category.
    numbers = np.array([int(Path(n).stem.split('_')[-1]) for n in names])
    test = np.array([names.index(n) for n in sorted(heldout)], dtype=int)
    eligible = np.flatnonzero(abs(numbers[:, None] - numbers[test]).min(1) > guard)
    if len(eligible) < 12:
        raise ValueError('Need at least 12 non-test cameras')
    positions = ((np.arange(12) + 0.5) * len(eligible) / 12).astype(int)
    order = [0, 4, 8, 2, 6, 10, 1, 3, 5, 7, 9, 11]
    return eligible[positions[order]], test


def prepare(z, scene, out, width):
    base = 'lerf_ovs/' + scene
    ncam, cid, model, w, h, fx, fy, cx, cy = struct.unpack(
        '<QIiQQ4d', z.read(base + '/sparse/0/cameras.bin'))
    assert ncam == model == 1  # undistorted PINHOLE
    height = round(h * width / w)
    k = np.diag([width/w, height/h, 1.]) @ np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    cams = poses(z.read(base + '/sparse/0/images.bin'), cid)
    names = sorted(cams)
    labels = {Path(p).stem + '.jpg': p for p in z.namelist()
              if p.startswith(f'lerf_ovs/label/{scene}/') and p.endswith('.json')}
    train, test = split(names, labels)
    assert not set(train) & set(test)
    root = out / scene
    for folder in ['images', 'labels']:
        (root / folder).mkdir(exist_ok=True, parents=True)
    for n in train.tolist() + test.tolist():
        file = names[n]
        with Image.open(io.BytesIO(z.read(f'{base}/images/{file}'))) as img:
            assert img.size == (w, h)
            img.convert('RGB').resize((width, height), Image.Resampling.LANCZOS).save(
                root / 'images' / (Path(file).stem + '.png'))
        if file in labels:
            (root / 'labels' / (Path(file).stem + '.json')).write_bytes(z.read(labels[file]))
    names = [Path(name).stem + '.png' for name in names]
    meta = dict(scene=scene, width=width, height=height, registered=len(names),
                train=[names[i] for i in train], test=[names[i] for i in test],
                camera_source="provided full-sequence COLMAP calibration only",
                guard=2, seed=None)
    np.savez(root / 'cameras.npz', names=names, K=np.repeat(k[None], len(names), 0),
             w2c=np.stack([cams[i] for i in sorted(cams)]), train=train, test=test)
    (root / 'split.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--zip', type=Path, default=Path('data/lerf_ovs.zip'))
    p.add_argument('--out', type=Path, default=Path('data/prepared'))
    p.add_argument('--width', type=int, default=504)
    p.add_argument('--scenes', nargs='+', default=['teatime', 'ramen', 'figurines', 'waldo_kitchen'])
    args = p.parse_args()
    with ZipFile(args.zip) as z:
        for name in args.scenes:
            prepare(z, name, args.out, args.width)
