"""Export small inspection files. Trained scenes, weights and test logits stay on the server."""
import csv
import json
from pathlib import Path
import shutil
import statistics

import cv2
import numpy as np
from PIL import Image
from metrics import annotations

SCENES = ['teatime', 'ramen', 'figurines', 'waldo_kitchen']
CASES = [('teatime',140,'tea in a glass'), ('teatime',107,'bag of cookies'),
         ('teatime',2,'sheep'), ('figurines',105,'green apple'),
         ('ramen',128,'spoon'), ('ramen',65,'chopsticks'), ('waldo_kitchen',140,'plate'),
         ('teatime',140,'apple')]


def read(p):
    return json.loads(p.read_text())


def save_csv(p, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def collect():
    dest = Path('results')
    dest.mkdir(exist_ok=True)
    summary = []
    for scene in SCENES:
        root = Path('outputs')/scene
        out = dest/scene
        out.mkdir(exist_ok=True)
        shutil.copyfile(Path('data/prepared')/scene/'split.json', out/'split.json')
        for r in sorted(root.glob('*_s*_d*')):
            if not (r/'summary.json').is_file():
                continue
            s, fit = [read(r/n) for n in ('summary.json','fit.json')]
            assert s['scene'] == scene == fit['scene']
            d = out/r.name
            d.mkdir(exist_ok=True)
            for f in list(r.glob('*.json'))+list(r.glob('*.csv')):
                shutil.copyfile(f, d/f.name)
            for tag, stats in s['results'].items():
                summary.append(dict(scene=scene, model=r.name, n_views=s['train_views'],
                                    method=tag, train_psnr=fit['train_psnr'], psnr=s['psnr'],
                                    points=fit['n_points'], seed=fit['seed'], fit_s=fit['fit_s'],
                                    peak_fit_gib=fit['peak_allocated_gib'], **stats))
    save_csv(dest/'all.csv', summary)
    all_stats = []
    for group in [SCENES[1:], SCENES]:
        for method in ['equal_12','visibility_3','visibility_6','visibility_12','confidence_12',
                       'visibility_12_low','confidence_12_low','visibility_12_relative','confidence_12_relative']:
            means = []
            for seed in (0,1,2):
                rows = [r for r in summary if r['scene'] in group and
                        r['model']==f'stereo12_s{seed}_d0' and r['method']==method]
                if len(rows)!=len(group):
                    break
                means.append({k: statistics.mean(r[k] for r in rows)
                              for k in ['iou','hit_box','precision','recall','empty','psnr']})
            if len(means)!=3:
                continue
            all_stats.append(dict(group='validation' if len(group)==3 else 'all', method=method,
                                  **{k: statistics.mean(m[k] for m in means) for k in means[0]},
                                  iou_sd=statistics.stdev(m['iou'] for m in means),
                                  **{f'iou_seed{j}': m['iou'] for j,m in enumerate(means)}))
    if all_stats:
        save_csv(dest/'macro.csv', all_stats)
    return summary


def cases():
    rows = []
    for method in ('stereo', 'vggt'):
        rows += make_cases(method)
    if rows:
        folder = Path('results/cases')
        save_csv(folder/'cases.csv',rows)
        data = json.dumps(rows,indent=2)
        (folder/'cases.json').write_text(data+'\n')
        template = Path('docs/gallery.html').read_text()
        (folder.parent/'index.html').write_text(template.replace('CASE_DATA',data))


def make_cases(method):
    folder = Path('results/cases')
    folder.mkdir(exist_ok=True)
    rows = []
    for idx, (scene, no, query) in enumerate(CASES):
        name = f'frame_{no:05}'
        src = Path('data/prepared')/scene
        run = Path('outputs')/scene/f'{method}12_s0_d0'
        if not (run/'maps'/(name+'.npz')).is_file():
            continue
        with (run/'metrics.csv').open() as f:
            metrics = {r['method']:r for r in csv.DictReader(f)
                       if r['frame']==name+'.png' and r['query']==query}
        rgb = np.asarray(Image.open(src/'images'/(name+'.png')))
        h, w = rgb.shape[:2]
        mask, _ = annotations(src/'labels'/(name+'.json'), w, h)[query]
        contours = cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        with np.load(run/'maps'/(name+'.npz')) as maps:
            ix = maps['queries'].tolist().index(query)
            for mode in ('visibility_3','visibility_6','visibility_12','confidence_12'):
                if method == 'vggt' and mode not in ('visibility_12','confidence_12'):
                    continue
                pred = maps[mode][...,ix] >= 128
                m = metrics[mode]
                if abs(pred.sum()-int(m['predicted_pixels']))>2:
                    raise ValueError('Mask preview differs from full precision metrics')
                overlay = rgb.copy()
                overlay[pred] = (np.array([0,204,231])*.61+overlay[pred]*.39).astype('uint8')
                cv2.drawContours(overlay,contours,-1,(25,25,25),4,cv2.LINE_AA)
                cv2.drawContours(overlay,contours,-1,(255,216,53),2,cv2.LINE_AA)
                tag = mode if method=='stereo' else 'vggt_'+mode
                file = f'{idx}_{tag}.jpg'
                Image.fromarray(overlay).save(folder/file,quality=88)
                rows.append(dict(case=idx,scene=scene,frame=no,query=query,method=tag,
                                 iou=float(m['iou']), file=file))
    return rows


if __name__=='__main__':
    collect()
    cases()
