"""Import 6–12 uncalibrated photographs into an independent VGGT scene."""
import argparse
import fcntl
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, ImageOps

if __package__:
    from .vggt_geometry import centers, lift, predict
else:
    from vggt_geometry import centers, lift, predict


def inventory(folder):
    def sort_key(path):
        tokens = re.split(r"(\d+)", path.name.casefold())
        return tuple(int(s) if i % 2 else s for i, s in enumerate(tokens)), path.name

    paths = sorted((p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")
                    and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}), key=sort_key)
    if not 6 <= len(paths) <= 12:
        raise ValueError(f"Expected 6–12 JPEG, PNG or WebP photos in {folder}, found {len(paths)}")
    return [dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]


def read_images(folder, files):
    sizes = []
    for item in files:
        with Image.open(folder / item["name"]) as im:
            w, h = im.size
            if im.getexif().get(274, 1) in (5, 6, 7, 8):
                w, h = h, w
            sizes.append(h / w)
    # A common center crop, with aspect ratio limited to [1:2, 16:9] (height:width).
    shape = (504, 14 * int(np.clip(round(36 * np.median(sizes)), 18, 64)))
    frames = []
    for item in files:
        data = (folder / item["name"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Photo changed during import: {item['name']}")
        with Image.open(io.BytesIO(data)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            frames.append(np.asarray(ImageOps.fit(rgb, shape, method=Image.Resampling.LANCZOS)))
    return np.stack(frames)


def normalize(extr, k, depth, confidence):
    """Fix the arbitrary VGGT scale without using external cameras or scene data."""
    n = len(k)
    if (extr.shape not in ((n, 3, 4), (n, 4, 4)) or k.shape != (n, 3, 3)
            or not np.isfinite(extr).all() or not np.isfinite(k).all()
            or (k[:, (0, 1), (0, 1)] <= 0).any()):
        raise ValueError("Invalid VGGT camera prediction")
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence > 0)
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("No valid VGGT depth in at least one image")
    scale = 1. / float(np.median(depth[valid]))
    poses = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    poses[:, :3] = extr[:, :3]
    poses[:, :3, 3] *= scale
    depth = np.where(valid, depth * scale, 0).astype(np.float32)
    confidence = np.where(valid, confidence, 0).astype(np.float32)
    c = centers(poses)
    i, j = np.triu_indices(n, 1)
    baseline = float(np.median(np.linalg.norm(c[i] - c[j], axis=1)))
    if not np.isfinite(baseline) or baseline <= 1e-6:
        raise ValueError("Degenerate VGGT camera baseline. Use overlapping photos taken from different positions.")
    return poses, depth, confidence, scale, baseline


def reuse(folder, identity, required):
    """Never write into a pre-existing scene or stage with uncertain provenance."""
    if not folder.exists() and not folder.is_symlink():
        return False
    marker = folder / "import.json"
    if (folder.is_symlink() or not marker.is_file() or json.loads(marker.read_text()) != identity
            or not all((folder / name).is_file() for name in required)):
        raise FileExistsError(f"{folder} has different inputs/settings or incomplete files. Choose a new scene name.")
    print(f"Reusing {folder}", flush=True)
    return True


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(args, scene, output):
    files = inventory(args.images)
    n = len(files)
    identity = dict(version=1, files=files, seed=args.seed, max_points=args.max_points,
                    drop_quantile=.2, width=504, backend="VGGT-1B")
    names = np.array([f"frame_{i:05d}.png" for i in range(n)])
    ids = np.arange(n, dtype=np.int64)
    geometry = output / f"vggt{n}.npz"
    data_exists = reuse(scene, identity, ["cameras.npz", *(f"images/{name}" for name in names)])
    output_exists = reuse(output, identity, [geometry.name, "geometry.json"])
    if data_exists != output_exists:
        raise FileExistsError("Incomplete stage3 scene. Preserve the existing files and choose a new scene name.")
    if data_exists:
        return geometry, n, identity

    start = time.monotonic()
    frames = read_images(args.images, files)
    extr, k, depth, conf, peak = predict(frames, args)
    if depth.shape != frames.shape[:3] or conf.shape != depth.shape or len(k) != n:
        raise ValueError("VGGT returned inconsistent frame shapes")
    poses, depth, conf, scale, baseline = normalize(extr, k, depth, conf)
    cameras = dict(names=names, K=k.astype(np.float32), w2c=poses)
    points = lift(frames, ids, cameras["K"], poses, depth, conf, .2, args.max_points, args.seed)
    metrics = dict(scale=scale, median_baseline=baseline, views=n, points=len(points["xyz"]),
                   predicted=True, seed=args.seed, drop_quantile=.2, offload=args.offload,
                   peak_allocated_gib=peak, height=frames.shape[1], width=frames.shape[2])
    with TemporaryDirectory(dir=scene.parent) as temp_data, TemporaryDirectory(dir=output.parent) as temp_out:
        stage, run = Path(temp_data) / "scene", Path(temp_out) / "run"
        (stage / "images").mkdir(parents=True)
        run.mkdir()
        for image, name in zip(frames, names):
            Image.fromarray(image).save(stage / "images" / name)
        np.savez(stage / "cameras.npz", **cameras, train=ids, test=ids[:0])
        np.savez(run / geometry.name, **cameras, **points, **metrics, ids=ids, depth=depth, confidence=conf)
        metrics["elapsed_s"] = time.monotonic() - start
        save_json(run / "geometry.json", metrics)
        for root in (stage, run):
            save_json(root / "import.json", identity)
        stage.rename(scene)
        run.rename(output)
    print(json.dumps(metrics, allow_nan=False), flush=True)
    return geometry, n, identity


def build_stage(dest, identity, required, command):
    if reuse(dest, identity, required):
        return
    # Only publish a complete stage. A failed subprocess leaves the last good stage intact.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pending = Path(tmp) / "pending"
        subprocess.run([sys.executable, *command, "--out", str(pending)], check=True)
        if not all((pending / name).is_file() for name in required):
            raise RuntimeError(f"Missing outputs from {command[0]}")
        save_json(pending / "import.json", identity)
        pending.rename(dest)


def run(args):
    if not re.fullmatch(r"[\w-]+", args.scene):
        raise ValueError("Scene name may contain only letters, numbers, underscores and hyphens")
    if args.max_points < 12 or args.seed < 0 or args.steps < 1 or args.max_gpu_gb < 0:
        raise ValueError("Check --max-points, --seed, --steps and --max-gpu-gb")
    scene = Path("data/stage3") / args.scene
    output = Path("outputs/stage3") / args.scene
    for folder in (scene, output):
        folder.parent.mkdir(parents=True, exist_ok=True)
    with (scene.parent / f".{args.scene}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        geometry, n, identity = prepare(args, scene, output)
        if args.build:
            if "torch" in sys.modules:
                # VGGT has returned all results to CPU. Release cached GPU pages before the child jobs.
                sys.modules["torch"].cuda.empty_cache()
            build_stage(output / "fit", dict(identity, steps=args.steps), ["gaussians.pt", "fit.json"],
                        ["src/fit.py", "--scene", str(scene), "--geometry", str(geometry),
                         "--steps", str(args.steps), "--seed", str(args.seed)])
            build_stage(output / "regions", dict(identity, points_per_side=24, max_masks=100),
                        [f"{i}.npz" for i in range(n)],
                        ["src/regions.py", "--scene", str(scene), "--views", str(n), "--device", "cuda"])
    print(f"Scene {scene}, geometry {geometry}, training views {n}, held-out views 0", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--build", action="store_true", help="Also fit 3DGS and cache SAM 2.1/CLIP features")
    p.add_argument("--offload", action="store_true", help="Move VGGT transformer blocks individually to CUDA")
    p.add_argument("--max-gpu-gb", type=float, default=0, help="VGGT-only PyTorch allocator cap in GiB")
    p.add_argument("--max-points", type=int, default=60000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1200)
    p.set_defaults(repo=Path("external/vggt"), weights=Path("weights/vggt.pt"), device="cuda")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
