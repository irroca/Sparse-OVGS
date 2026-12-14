"""Post-hoc 2D analysis. Never writes to training region caches or models."""
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor
from regions import _generator, _clip_model, _select, _encode, text_features
from metrics import annotations
from evaluate import save_csv


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scenes', nargs='+', default=['teatime', 'ramen', 'figurines', 'waldo_kitchen'])
    args = p.parse_args()
    cv2.setNumThreads(1)
    generator = _generator('cuda', 24)
    processor = CLIPImageProcessor.from_pretrained('weights/clip', local_files_only=True)
    model = _clip_model('weights/clip', 'cuda')
    for scene in args.scenes:
        scene_dir = Path('data/prepared')/scene
        out = Path('results')/scene
        out.mkdir(exist_ok=True, parents=True)
        records = []
        c = dict(np.load(scene_dir/'cameras.npz'))
        for i in c['test']:
            name = c['names'][i]
            rgb = np.array(Image.open(scene_dir/'images'/name))
            h, w = rgb.shape[:2]
            labels = annotations(scene_dir/'labels'/(Path(name).stem+'.json'), w, h)
            masks, _ = _select(generator.generate(rgb), (h,w), 100)
            feat = _encode(rgb, masks, processor, model, 'cuda')
            texts = text_features(list(labels))
            scores = feat @ texts.T
            for j, (query, (target, boxes)) in enumerate(labels.items()):
                ious = (masks & target).sum((1,2)) / (masks | target).sum((1,2)).clip(min=1)
                top = int(scores[:,j].argmax()) if len(scores) else None
                records.append(dict(scene=scene, frame=name, query=query, proposals=len(masks),
                                    best=float(ious.max()) if len(masks) else 0.,
                                    top1=float(ious[top]) if top is not None else 0.,
                                    clip=float(scores[top,j]) if top is not None else -1.))
        save_csv(out/'diagnostic_2d.csv', records)
        # Macro mean across (frame, query) pairs, within-query pairwise concordance.
        diffs = [(a['top1']-b['top1'])*(a['clip']-b['clip'])
                 for i, a in enumerate(records) for b in records[:i] if a['query']==b['query']]
        agree = sum(d>0 for d in diffs)
        total = sum(d!=0 for d in diffs)
        metrics = dict(pairs=len(records), best=float(np.mean([r['best'] for r in records])),
                       top1=float(np.mean([r['top1'] for r in records])),
                       concordant=agree, non_tied=total, within_query_agreement=agree/max(total,1))
        (out/'diagnostic_2d.json').write_text(json.dumps(metrics, indent=2)+'\n')
        print(scene, metrics, flush=True)


if __name__ == '__main__':
    main()
