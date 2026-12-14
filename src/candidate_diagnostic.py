"""Post-hoc 2D oracle diagnostic on test RGB. Never use these files for 3D inference.

From the project root, run python src/candidate_diagnostic.py --populate to
build missing test-only proposals. Omit --populate for read-only cache reuse.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

CACHE = Path("outputs/stage2/diagnostic")
OUT = Path("results/stage2/candidates")
SCENES = ("teatime", "ramen", "figurines", "waldo_kitchen")
IOU_FIELDS = ("top1", "oracle_top3", "oracle_top5", "oracle_all")


def rank_candidates(scores, ious):
    """Rank one query by cosine similarity. IoU ties favor the earliest CLIP rank."""
    scores, ious = np.asarray(scores), np.asarray(ious)
    if scores.ndim != 1 or scores.shape != ious.shape or not np.isfinite([scores, ious]).all():
        raise ValueError("Invalid per-proposal scores or IoUs")
    order = np.argsort(-scores, kind="stable")
    ranked = ious[order]
    n = len(order)
    top = float(scores[order[0]]) if n else None
    second = float(scores[order[1]]) if n >= 2 else None
    row = dict(proposals=n, clip_top1=top, clip_top2=second,
               clip_margin=top - second if second is not None else None)
    for key, limit in zip(IOU_FIELDS, (1, 3, 5, n)):
        pos = int(ranked[:limit].argmax()) if n else None
        row[key] = float(ranked[pos]) if n else 0.
        row[key + "_rank"] = pos + 1 if n else None
    return row


def frames(scenes):
    for scene in scenes:
        root = Path("data/prepared") / scene
        with np.load(root / "cameras.npz", allow_pickle=False) as cameras:
            names, test = cameras["names"].astype(str), cameras["test"]
            if len(np.unique(test)) != len(test) or np.intersect1d(cameras["train"], test).size:
                raise ValueError(f"Invalid train/test split in {root}")
        for idx in test:
            name = names[idx]
            yield scene, name, root, CACHE / scene / f"{idx}.npz"


def populate(missing, device):
    """Same settings as diagnose.py. No labels are read when creating the cache."""
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor
    from regions import _generator, _clip_model, _select, _encode

    with torch.inference_mode():
        generator = _generator(device, 24)
        processor = CLIPImageProcessor.from_pretrained("weights/clip", local_files_only=True)
        model = _clip_model("weights/clip", device)
        for scene, name, root, dest in missing:
            with Image.open(root / "images" / name) as image:
                rgb = np.asarray(image.convert("RGB"))
            masks, quality = _select(generator.generate(rgb), rgb.shape[:2], 100)
            feat = _encode(rgb, masks, processor, model, device)
            dest.parent.mkdir(exist_ok=True, parents=True)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, masks=masks, feat=feat, quality=quality, name=name, scene=scene)
            tmp.replace(dest)
            print(f"{scene}/{name} cached {len(masks)} test-only proposals", flush=True)


def evaluate(items, device):
    from metrics import annotations
    from regions import text_features

    # Encode all distinct queries once. The cache contains no annotations.
    labels = {}
    for scene, name, root, cache in items:
        with np.load(cache, allow_pickle=False) as data:
            if str(data["name"]) != name or str(data["scene"]) != scene:
                raise ValueError(f"Stale cache for {scene}/{name} at {cache}")
            h, w = data["masks"].shape[1:]
        labels[scene, name] = annotations(root / "labels" / (Path(name).stem + ".json"), w, h)
    queries = sorted({q for frame in labels.values() for q in frame})
    vectors = dict(zip(queries, text_features(queries, device=device)))
    rows = []
    for scene, name, root, cache in items:
        with np.load(cache, allow_pickle=False) as data:
            masks, feat = data["masks"], data["feat"]
        if masks.dtype != bool or feat.shape != (len(masks), 512):
            raise ValueError(f"Unexpected masks or embeddings in {cache}")
        frame = labels[scene, name]
        if not frame:
            continue
        scores = feat @ np.stack([vectors[q] for q in frame]).T
        area = masks.sum((1, 2))
        for j, (query, (target, _)) in enumerate(frame.items()):
            inter = (masks & target).sum((1, 2))
            ious = inter / np.maximum(area + target.sum() - inter, 1)
            rows.append(dict(scene=scene, frame=name, query=query, **rank_candidates(scores[:, j], ious)))
    return rows


def summarize(rows):
    means = {key: float(np.mean([r[key] for r in rows])) for key in IOU_FIELDS}
    return dict(pairs=len(rows), **means)


def main():
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--populate", action="store_true", help="Generate only missing test proposals")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    scenes = list(dict.fromkeys(args.scenes))
    items = list(frames(scenes))
    missing = [item for item in items if not item[-1].is_file()]
    if missing:
        if not args.populate:
            parser.error(f"Missing {len(missing)} test frames. Use --populate to create the cache")
        populate(missing, args.device)
    rows = evaluate(items, args.device)
    by_scene = {s: summarize([r for r in rows if r["scene"] == s]) for s in scenes}
    macro = {key: float(np.mean([s[key] for s in by_scene.values()])) for key in IOU_FIELDS}
    stats = dict(scope="Post-hoc 2D test RGB only. Oracle selection uses test labels.",
                 ranking="Descending raw CLIP cosine, stable ties. IoU ties use smallest 1-based rank. "
                         "No proposals means zero IoU and blank ranks. Margin requires two proposals.",
                 by_scene=by_scene, pooled=summarize(rows), scene_macro=macro)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(stats, indent=2, allow_nan=False)
    (OUT / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
