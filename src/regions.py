"""Cache SAM 2.1 proposals and CLIP ViT-B/16 features for training images.

Run from the project root. Each <global camera index>.npz contains masks
(N,H,W) bool, feat (N,512) float32 and quality (N,) float32. Quality is the
product of SAM's predicted IoU and stability, clipped to [0,1].
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _clip_model(model_dir, device):
    from transformers import CLIPModel

    return CLIPModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)


def _unit(features):
    import torch

    if features.shape[-1] != 512 or not torch.isfinite(features).all():
        raise ValueError("Expected finite CLIP ViT-B/16 embeddings with dimension 512")
    return torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()


def text_features(queries, device="cuda", model_dir="weights/clip"):
    """Return normalized float32 [Q,512] features of the raw query strings."""
    import torch
    from transformers import CLIPTokenizerFast

    queries = [queries] if isinstance(queries, str) else list(queries)
    if not queries:
        return np.empty((0, 512), dtype=np.float32)
    tokenizer = CLIPTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    model = _clip_model(model_dir, device)
    with torch.inference_mode():
        tokens = tokenizer(
            queries, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(device)
        return _unit(model.get_text_features(**tokens))


def _generator(device, points):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "sam2"))
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    sam = build_sam2(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        "weights/sam2.1_hiera_tiny.pt",
        device=device,
        apply_postprocessing=False,
    )
    return SAM2AutomaticMaskGenerator(
        sam, points_per_side=points, points_per_batch=32, pred_iou_thresh=0.75,
        stability_score_thresh=0.90, box_nms_thresh=0.85, crop_n_layers=0,
        min_mask_region_area=0, output_mode="binary_mask",
    )


def _select(proposals, shape, limit):
    """Suppress nearly identical regions while allowing nested parts."""
    def score(p):
        return float(np.clip(p["predicted_iou"], 0, 1) * np.clip(p["stability_score"], 0, 1))

    kept, areas, quality = [], [], []
    for item in sorted(proposals, key=score, reverse=True):
        mask = np.asarray(item["segmentation"], dtype=bool)
        area = int(mask.sum())
        if area < 16:
            continue
        # Only pairs of similarly sized regions can have IoU >= 0.85.
        for other, size in zip(kept, areas):
            if min(area, size) < 0.85 * max(area, size):
                continue
            overlap = np.count_nonzero(mask & other)
            if overlap >= 0.85 * (area + size - overlap):
                break
        else:
            kept.append(mask)
            areas.append(area)
            quality.append(score(item))
            if len(kept) == limit:
                break
    masks = np.stack(kept) if kept else np.empty((0, *shape), dtype=bool)
    return masks, np.asarray(quality, dtype=np.float32)


def _crop(rgb, mask):
    """Square crop with 10% margin, 25% background contrast and mean padding."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    side = int(np.ceil(1.2 * max(y1 - y0, x1 - x0)))
    top, left = (y0 + y1 - side) // 2, (x0 + x1 - side) // 2
    y, x = max(top, 0), max(left, 0)
    region = np.s_[y:top + side, x:left + side]
    pixels = rgb[region]
    mean = np.array([123, 117, 104], dtype=np.float32)
    muted = (0.25 * pixels + 0.75 * mean).astype(np.uint8)
    patch = np.where(mask[region][..., None], pixels, muted)
    canvas = Image.new("RGB", (side, side), (123, 117, 104))
    canvas.paste(Image.fromarray(patch), (x - left, y - top))
    return canvas


def _encode(rgb, masks, processor, model, device):
    batches = []
    for start in range(0, len(masks), 32):
        crops = [_crop(rgb, m) for m in masks[start:start + 32]]
        pixels = processor(images=crops, return_tensors="pt").pixel_values.to(device)
        batches.append(_unit(model.get_image_features(pixel_values=pixels)))
    return np.concatenate(batches) if batches else np.empty((0, 512), dtype=np.float32)


def main():
    import torch
    from transformers import CLIPImageProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--views", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--points", type=int, choices=(16, 24), default=24)
    parser.add_argument("--max-masks", type=int, default=100)
    args = parser.parse_args()
    with np.load(args.scene / "cameras.npz", allow_pickle=False) as cameras:
        names = cameras["names"].astype(str)
        train = cameras["train"]
    if not 1 <= args.views <= len(train) or args.max_masks < 1:
        parser.error("Choose a positive mask limit and an available number of train views")
    args.out.mkdir(parents=True, exist_ok=True)
    generator = _generator(args.device, args.points)
    processor = CLIPImageProcessor.from_pretrained("weights/clip", local_files_only=True)
    clip = _clip_model("weights/clip", args.device)
    with torch.inference_mode():
        for index in train[:args.views]:
            with Image.open(args.scene / "images" / names[index]) as image:
                rgb = np.array(image.convert("RGB"))
            masks, quality = _select(generator.generate(rgb), rgb.shape[:2], args.max_masks)
            feat = _encode(rgb, masks, processor, clip, args.device)
            dest = args.out / f"{index}.npz"
            temp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(temp, masks=masks, feat=feat, quality=quality)
            temp.replace(dest)
            print(f"{names[index]} -> {dest} ({len(masks)} regions)", flush=True)


if __name__ == "__main__":
    main()
