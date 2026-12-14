"""Rebuild the next two YCB-V scenes without touching the original experiment."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np
from PIL import Image

if __package__:
    from . import prepare_external as bop
    from .ycbv_clicks import center
else:
    import prepare_external as bop
    from ycbv_clicks import center

TARGETS = {
    50: {2: "cracker box", 4: "tomato soup can", 5: "mustard bottle",
         10: "banana", 15: "power drill"},
    51: {1: "master chef can", 3: "sugar box", 4: "tomato soup can",
         12: "bleach cleanser", 17: "scissors"},
}
RANGES = {
    "ycbv-validation": (103679773, 193084284,
                        "fd4fcca549c0b18cf95aa2269c8f179b6c03b2f5ec6b01c6c0e0ec34545194d5"),
    "ycbv-tail": bop.PARTS["ycbv-tail"],
    "ycbv-base.zip": bop.PARTS["ycbv-base.zip"],
}


def segment(cache, name, download):
    first, last, digest = RANGES[name]
    target = cache / name
    # Reuse only the base metadata and central directory of the original ZIP.
    original = Path(".research/stage3") / name
    if not target.exists() and name in bop.PARTS and original.is_file():
        target = original
    if not target.exists() and download:
        url = (bop.URL.rsplit("/", 1)[0] + "/ycbv_base.zip" if name == "ycbv-base.zip"
               else bop.URL + f"?download=true&part={name}")
        tmp = target.with_suffix(".part")
        subprocess.run([
            "curl", "--fail", "--location", "--silent", "--show-error", "--proto", "=https",
            "--retry", "3", "--retry-all-errors", "--connect-timeout", "20", "--max-time", "240",
            "--max-filesize", str(last - first + 1), "--range", f"{first}-{last}",
            "--output", str(tmp), url,
        ], check=True)
        if sha256(tmp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Incorrect download for {name}")
        tmp.replace(target)
    block = target.read_bytes()
    if len(block) != last - first + 1 or sha256(block).hexdigest() != digest:
        raise ValueError(f"Incorrect local bytes for {name}")
    return block


def training_points(archive, sid, folder):
    """The prediction program receives only the (index, x, y) triplets."""
    prefix = f"test/{sid:06d}/"
    with np.load(folder / "cameras.npz", allow_pickle=False) as cameras:
        train, test, names = cameras["train"], cameras["test"], cameras["names"]
    if train.tolist() != list(range(6)) or set(train) & set(test):
        raise ValueError("Expected six disjoint training cameras")
    objects = json.loads(archive.read(prefix + "scene_gt.json"))
    result = {}
    for index in train:
        frame = Path(names[index]).stem.split("_")[-1]
        with Image.open(folder / "images" / names[index]) as img:
            size = img.size
        ids = [item["obj_id"] for item in objects[str(int(frame))]]
        if sorted(ids) != sorted(TARGETS[sid]):
            raise ValueError(f"Object list changed for {frame}")
        masks = {}
        for obj, query in TARGETS[sid].items():
            member = f"{prefix}mask_visib/{frame}_{ids.index(obj):06d}.png"
            with Image.open(BytesIO(archive.read(member))) as mask:
                masks[query] = np.asarray(mask.resize(size, Image.Resampling.NEAREST)) > 0
        per_frame = {}
        for query, mask in masks.items():
            point = center(mask)
            if point is None:
                print(f"Empty mask, no point for {sid} {frame} {query}")
                continue
            x, y = point
            if not mask[y, x] or sum(int(m[y, x]) for m in masks.values()) != 1:
                raise ValueError(f"Ambiguous or misplaced simulated click for {sid} {frame} {query}")
            per_frame[query] = [int(index), x, y]
        result[str(index)] = per_frame
    return result


def run(cache, out, clicks_path, download):
    cache.mkdir(parents=True, exist_ok=True)
    with ZipFile(BytesIO(segment(cache, "ycbv-base.zip", download))) as base:
        info = base.read("ycbv/dataset_info.md")
        objects = json.loads(base.read("ycbv/test_targets_bop19.json"))
    # No need to download the rest of the ZIP. zipfile checks CRC on every read.
    with TemporaryFile(dir=cache) as source:
        for name in ("ycbv-validation", "ycbv-tail"):
            source.seek(RANGES[name][0])
            source.write(segment(cache, name, download))
        result = {}
        with ZipFile(source) as archive:
            archive.dataset_info = info
            for sid, queries in TARGETS.items():
                if {x["obj_id"] for x in objects if x["scene_id"] == sid} != set(queries):
                    raise ValueError(f"Unexpected IDs in the BOP target list of scene {sid}")
                # Keep the original converter and its per-scene lookup unchanged.
                previous = bop.QUERIES
                try:
                    bop.QUERIES = TARGETS
                    bop.prepare(archive, sid, out, 504)
                finally:
                    bop.QUERIES = previous
                scene = f"ycbv_{sid}"
                result[scene] = training_points(archive, sid, out / scene)
                print(scene, "prompts per training camera", [len(v) for v in result[scene].values()])
    clicks_path.parent.mkdir(parents=True, exist_ok=True)
    clicks_path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path(".research/stage4"))
    parser.add_argument("--out", type=Path, default=Path("data/stage4"))
    parser.add_argument("--clicks", type=Path, default=Path("configs/stage4_clicks.json"))
    args = parser.parse_args()
    run(args.cache, args.out, args.clicks, args.download)
