"""Prepare a calibrated, real, multi-object BOP YCB-Video subset.

Run from the project root. --download fetches two verified archive ranges,
not the complete benchmark. No training masks or object poses are exported.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import zlib

import numpy as np
from PIL import Image


REVISION = '5c2c4aa229800355648cd268040aa814f8dc94f0'
URL = f'https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/{REVISION}/ycbv_test_bop19.zip'
PARTS = {
    'ycbv-head': (0, 103679772, '46e9b74dc538a80c4c81a319ccfaa2e2791b209d043d576bd58739412193384d'),
    'ycbv-tail': (656004697, 660198700, '2af8264a007249333b7a1c382eb61738b15ad166bee2986a75c7abdac6dafb37'),
    'ycbv-base.zip': (0, 15804, '98440f8bd403100b21cf11a6729fabe8b3d5ce714472edc57a18b7f1fcd4bb18'),
}
# IDs follow BOP YCB-V, not the numbers in the original YCB model names.
QUERIES = {
    48: {1: 'master chef can', 6: 'tuna fish can', 14: 'mug',
         19: 'large clamp', 20: 'extra large clamp'},
    49: {3: 'sugar box', 6: 'tuna fish can', 9: 'potted meat can', 13: 'bowl'},
}


def parts(cache, download):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (first, last, digest) in PARTS.items():
        dst = cache / name
        if not dst.exists() and download:
            temp = dst.with_suffix('.part')
            source = (URL.rsplit('/', 1)[0] + '/ycbv_base.zip'
                      if name == 'ycbv-base.zip' else URL + f'?download=true&part={name}')
            subprocess.run([
                'curl', '--fail', '--location', '--silent', '--show-error',
                '--proto', '=https', '--retry', '3', '--retry-all-errors',
                '--connect-timeout', '20', '--max-time', '240',
                '--max-filesize', str(last - first + 1), '--range', f'{first}-{last}',
                '--output', str(temp), source,
            ], check=True)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Wrong download for {name}')
            temp.replace(dst)
        if not dst.exists():
            raise FileNotFoundError(f'{dst} missing. Use --download to fetch the two ZIP ranges.')
        if dst.stat().st_size != last - first + 1 or hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected cached data in {dst}')


class Archive:
    """Read requested ZIP members from the verified prefix via its central directory."""
    def __init__(self, cache):
        with ZipFile(cache / 'ycbv-base.zip') as base:
            self.dataset_info = base.read('ycbv/dataset_info.md')
        with ZipFile(cache / 'ycbv-tail') as z:
            self.index = {i.filename: i for i in z.infolist()}
        self.head = (cache / 'ycbv-head').read_bytes()

    def read(self, path):
        info = self.index[path]
        # ZipFile reports header offsets relative to the beginning of the tail.
        pos = info.header_offset + PARTS['ycbv-tail'][0]
        if self.head[pos:pos + 4] != b'PK\x03\x04':
            raise ValueError(f'Missing member {path}')
        pos += 30 + sum(struct.unpack_from('<HH', self.head, pos + 26))
        buf = self.head[pos:pos + info.compress_size]
        if info.compress_type == ZIP_DEFLATED:
            buf = zlib.decompress(buf, -15)
        elif info.compress_type != ZIP_STORED:
            raise ValueError(f'Unsupported ZIP method on {path}')
        if len(buf) != info.file_size or zlib.crc32(buf) != info.CRC:
            raise ValueError(f'Bad ZIP member {path}')
        return buf


def select(cameras):
    """Farthest point sampling in camera-center space, seeded by earliest frame."""
    ids = sorted(cameras, key=int)
    centers = np.stack([-np.reshape(cameras[i]['cam_R_w2c'], (3, 3)).T
                        @ np.asarray(cameras[i]['cam_t_w2c']) for i in ids])
    picked = [0]
    for _ in range(10):
        distances = np.linalg.norm(centers[:, None] - centers[picked], axis=-1)
        picked.append(int(distances.min(axis=1).argmax()))
    if len(set(picked)) != 11:
        raise ValueError('Not enough distinct cameras')
    return [ids[i] for i in picked]


def prepare(archive, scene, out, width):
    root = out / f'ycbv_{scene}'
    prefix = f'test/{scene:06d}/'
    cameras = json.loads(archive.read(prefix + 'scene_camera.json'))
    ids = select(cameras)
    labels = json.loads(archive.read(prefix + 'scene_gt.json'))
    queries = list(QUERIES[scene].values())
    names = [f'frame_{int(i):06d}.png' for i in ids]
    train, test = np.arange(6), np.arange(6, 11)
    for folder in ('images', 'labels'):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / 'dataset_info.md').write_bytes(archive.dataset_info)
    K, w2c = [], []
    for j, key in enumerate(ids):
        stem = f'{int(key):06d}'
        with Image.open(io.BytesIO(archive.read(f'{prefix}rgb/{stem}.png'))) as img:
            w, h = img.size
            height = round(h * width / w)
            size = (width, height)
            img.convert('RGB').resize(size, Image.Resampling.LANCZOS).save(root / 'images' / names[j])
        camera = cameras[key]
        k = np.array(camera['cam_K'], dtype=float).reshape(3, 3)
        # BOP uses pixel centers at integer coordinates. Our renderer uses x+.5.
        k[:2, 2] += 0.5
        K.append(np.diag([width/w, height/h, 1.0]) @ k)
        pose = np.eye(4)
        pose[:3, :3] = np.reshape(camera['cam_R_w2c'], (3, 3))
        pose[:3, 3] = np.asarray(camera['cam_t_w2c']) / 1000
        if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=3e-6):
            raise ValueError(f'Invalid camera rotation {key}')
        w2c.append(pose)
        if j not in test:
            continue
        obj_ids = [x['obj_id'] for x in labels[key]]
        if sorted(obj_ids) != sorted(QUERIES[scene]):
            raise ValueError(f'Object list differs for {key}')
        masks = []
        for obj_id in QUERIES[scene]:
            path = f'{prefix}mask_visib/{stem}_{obj_ids.index(obj_id):06d}.png'
            with Image.open(io.BytesIO(archive.read(path))) as img:
                if img.size != (w, h):
                    raise ValueError(f'Bad mask size for {path}')
                masks.append(np.asarray(img.resize(size, Image.Resampling.NEAREST)) > 0)
        np.savez_compressed(root / 'labels' / (Path(names[j]).stem + '.npz'),
                            masks=np.stack(masks), queries=np.asarray(queries))
    np.savez(root / 'cameras.npz', K=np.stack(K), w2c=np.stack(w2c), names=names,
             train=train, test=test)
    (root / 'queries.json').write_text(json.dumps(queries, indent=2) + '\n')
    meta = dict(scene=root.name, width=width, height=height, registered=len(names),
                candidates=len(cameras), train=names[:6], test=names[6:],
                selection='camera-center farthest point sampling from earliest frame',
                camera_source='BOP YCB-V scene_camera.json, OpenCV w2c in meters',
                object_ids=list(QUERIES[scene]), source=URL)
    (root / 'split.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(root, names[:6], names[6:], queries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('.research/stage3'))
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('data/stage3'))
    parser.add_argument('--scenes', type=int, nargs='+', choices=sorted(QUERIES), default=sorted(QUERIES))
    parser.add_argument('--width', type=int, default=504)
    args = parser.parse_args()
    parts(args.cache, args.download)
    archive = Archive(args.cache)
    for sid in args.scenes:
        prepare(archive, sid, args.out, args.width)
