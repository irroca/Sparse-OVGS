"""Export the held-out binary predictions, and the training mask switches for two examples."""
import io
import base64
import json
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from metrics import annotations
from stage2_report import ROOT, SCENES

PRESETS = [('ramen',128,'spoon'),('waldo_kitchen',53,'yellow desk'),('teatime',140,'stuffed bear'),
           ('ramen',65,'chopsticks'),('figurines',105,'rubber duck with hat'),('teatime',107,'paper napkin')]
TAGS = [f'{m}_{t}' for m in ('confidence','joint','soft3','soft_geo') for t in ('raw','relative')]


def mask_url(mask, contour=False):
    if contour:
        contours = cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        a = np.zeros_like(mask, dtype=np.uint8)
        cv2.drawContours(a, contours, -1, 1, 4)
        cv2.drawContours(a, contours, -1, 2, 2)
    else:
        a = mask.astype(np.uint8)
    image = Image.fromarray(a)
    image.putpalette([0,0,0,24,26,22,255,218,54] if contour else [0,0,0,0,209,239])
    buf = io.BytesIO()
    image.save(buf, format='PNG', bits=2 if contour else 1,
               transparency=bytes([0,230,255] if contour else [0,158]), compress_level=6)
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')


def train_overlay(scene, query, no, stem):
    src = Path('data/prepared')/scene
    name = f'frame_{no:05}.png'
    with (ROOT/scene/'s0/evidence.csv').open() as f:
        row = next(x for x in csv.DictReader(f) if x['frame']==name and x['query']==query)
    i = np.load(src/'cameras.npz')['names'].tolist().index(name)
    rgb = np.asarray(Image.open(src/'images'/name))
    masks = np.load(f'outputs/{scene}/regions/{i}.npz')['masks']
    for rank in [1, int(row['rank'])]:
        a = rgb.copy()
        mask = masks[int(row[f'id{rank}'])]
        a[mask] = a[mask]*.39 + np.array([0,209,239])*.61
        Image.fromarray(a).save(ROOT/'views'/f'{stem}_{rank}.jpg',quality=91)


def main():
    (ROOT/'views').mkdir(exist_ok=True)
    data = []
    for s in SCENES:
        src = Path('data/prepared')/s
        with (ROOT/'transfer/old12'/s/'pairs.csv').open() as f:
            values = {(r['frame'],r['query'],r['method']+'_'+r['mode']):r for r in csv.DictReader(f)}
        for name in json.loads((src/'split.json').read_text())['test']:
            stem = Path(name).stem
            photo = f'views/{s}_{stem}.jpg'
            bg = Image.open(src/'images'/name)
            bg.save(ROOT/photo,quality=88)
            w,h = bg.size
            labels = annotations(src/'labels'/(stem+'.json'),w,h)
            with np.load(f'outputs/stage2/{s}/s0/{stem}_transfer.npz') as f:
                queries = f['queries'].tolist()
                maps = {k:np.unpackbits(f[k],axis=1,count=w).astype(bool) for k in TAGS}
            for q,(gt,_) in labels.items():
                entry = dict(scene=s,no=int(stem.split('_')[-1]),query=q,photo=photo,gt=mask_url(gt,True))
                for tag in TAGS:
                    r = values[name,q,tag]
                    mask = maps[tag][...,queries.index(q)]
                    assert int(mask.sum())==int(r['predicted_pixels'])
                    assert int((gt & mask).sum())==int(r['tp'])
                    entry[tag] = [mask_url(mask),round(float(r['iou'])*100,5),round(float(r['threshold']),4)]
                data.append(entry)
    assert len(data)==208
    data.sort(key=lambda r:(r['scene'],r['query'],r['no']))
    presets = [next(i for i,r in enumerate(data) if (r['scene'],r['no'],r['query'])==item) for item in PRESETS]
    train_overlay('waldo_kitchen','yellow desk',86,'desk')
    train_overlay('ramen','spoon',86,'spoon')
    payload = json.dumps(data, ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    template = Path('docs/stage2-gallery.html').read_text()
    (ROOT/'index.html').write_text(template.replace('__PRESETS__',json.dumps(presets)).replace('__DATA__',payload))
    print('Verified all',len(data)*len(TAGS),'binary predictions and',len(data),'targets.')


if __name__=='__main__':
    main()
