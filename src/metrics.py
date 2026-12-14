"""Unambiguous custom held-out image metrics. No test mask is used for inference."""
from collections import defaultdict
import json

import cv2
import numpy as np


def annotations(path, width, height):
    record = json.loads(path.read_text())
    w, h = record['info']['width'], record['info']['height']
    masks, boxes = {}, defaultdict(list)
    for obj in record['objects']:
        name = obj['category']
        if name not in masks:
            masks[name] = np.zeros((h, w), np.uint8)
        polygon = np.array(obj['segmentation']).astype(np.int32)
        cv2.fillPoly(masks[name], [polygon], 1)
        boxes[name].append(obj['bbox'])
    return {q: (cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool),
                np.asarray(boxes[q]) * [width/w, height/h, width/w, height/h])
            for q, m in masks.items()}


def measure(score, target, boxes, threshold=.5):
    assert np.isfinite(score).all() and score.shape == target.shape
    pred = score >= threshold
    inter, union = (pred & target).sum(), (pred | target).sum()
    y, x = np.unravel_index(score.argmax(), score.shape)
    good = np.ptp(score) > 1e-6
    x0, y0, x1, y1 = boxes.T
    in_box = ((x0 <= x+.5) & (x+.5 <= x1) & (y0 <= y+.5) & (y+.5 <= y1)).any()
    return dict(iou=float(inter/max(1, union)), hit_box=int(good and in_box),
                hit_mask=int(good and target[y, x]), recall=float(inter/max(1, target.sum())),
                precision=float(inter/max(1, pred.sum())), empty=int(not pred.any()),
                target_pixels=int(target.sum()), predicted_pixels=int(pred.sum()),
                peak=float(score.max()), tp=int(inter), fp=int(pred.sum()-inter))


def summarize(rows):
    keys = ['iou', 'hit_box', 'hit_mask', 'precision', 'recall', 'empty']
    return {'pairs': len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in keys}}
