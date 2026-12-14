"""Rebuild stage-three tables and check the two baselines. Standard library only."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path('results/stage3')
METRICS = 'ap iou raw_iou edit_iou edit_precision edit_recall fixed_edit_iou fixed_edit_precision fixed_edit_recall'.split()
NEIGHBOR = 'target_recall neighbor_coverage equal_target_recall equal_neighbor_coverage edit_bleed'.split()


def save(name, rows):
    with (ROOT/name).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def records(file):
    for name in [file,'refine_'+file,'view*_'+file]:
        for path in sorted(ROOT.glob('*/*/s*/'+name)):
            setting,scene,seed = path.relative_to(ROOT).parts[:3]
            for r in read(path):
                if name==file and r['channel']!='text':
                    r['channel']='initial'
                if name.startswith('refine_') and r['channel']=='text' and r['method']=='soft3':
                    continue
                camera = int(path.name[4]) if name.startswith('view') else 0
                split = 'other' if camera else 'first'
                yield dict(setting=setting,scene=scene,seed=int(seed[1:]),subset=split,source=camera,**r)


def groups(rows, keys, metrics):
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in keys)].append(r)
    result = []
    for key, group in sorted(buckets.items()):
        row = dict(zip(keys,key))
        row['n'] = sum(x.get('n',1) for x in group)
        for metric in metrics:
            vals = [float(x[metric]) for x in group if x.get(metric) not in (None,'')]
            row[metric] = mean(vals) if vals else None
        result.append(row)
    return result


def extend(rows):
    return rows+[dict(r,subset='all') for r in rows if r['setting']=='ycb6'
                 and r['channel'] in ('click','conditioned')]


def summarize(rows, metrics):
    keys = ['setting','subset','channel','method']
    scenes = groups(extend(rows),keys+['seed','scene'],metrics)
    seeds = groups(scenes,keys+['seed'],metrics)
    summary = groups(seeds,keys,metrics)
    for r in summary:
        sample = [x for x in seeds if all(x[k]==r[k] for k in keys)]
        r['seeds'] = len(sample)
        r['pairs_per_seed'] = r['n']//len(sample)
        del r['n']
        if 'fixed_edit_iou' in metrics:
            vals = [x['fixed_edit_iou'] for x in sample if x['fixed_edit_iou'] is not None]
            r['fixed_edit_iou_seed_sd'] = stdev(vals) if len(vals)>1 else None
    return summary,seeds,scenes


def check(scores):
    # Compare independent text re-render with stage two, without pooling repeated views.
    old = {(r['setting'],r['scene'],r['method']):r for r in read(Path('results/stage2/transfer.csv'))}
    n = 0
    for r in scores:
        key = r['setting'],r['scene'],r['method']
        if r['channel']=='text' and key in old:
            assert max(abs(r[a]-float(old[key][b])) for a,b in
                       [('ap','ap'),('iou','relative'),('raw_iou','raw')]) < 1e-4, key
            n+=1
    assert n==36,n
    print('Stage 2 checks:',n)


def paired(rows):
    pair = [r for r in rows if r['channel']=='conditioned']
    index = ['scene','setting','source','query','frame','seed']
    by_id = defaultdict(dict)
    for r in pair:
        key = tuple(r[k] for k in index)
        assert r['method'] not in by_id[key]
        by_id[key][r['method']] = float(r['fixed_edit_iou'])
    result = []
    for key, data in sorted(by_id.items()):
        assert len(data)==8
        result.append(dict(zip(index,key),**data,gain=data['dual']-data['direct']))
    assert len(result)==(17*2+45*6)*3
    save('paired.csv',result)
    fields = ['direct','random','pull','contrast','dual_pull','dual','prior','shrink','gain']
    save('by_object.csv',groups(result,['scene','setting','query'],fields))
    save('by_prompt_view.csv',groups(result,['scene','setting','source'],fields))
    save('by_seed.csv',groups(groups(result,['setting','seed','scene'],fields),['setting','seed'],fields))


def budget():
    cols = ['n_direct','n_dual','direct','direct_at_dual','dual_at_direct','dual','order','size','tie_ab','tie_ba']
    inputs = [r for f in sorted(ROOT.glob('*/*/s*/budget.csv')) for r in read(f)]
    keys = ['setting','scene','seed','source','frame','query']
    match = {tuple(x[k] for k in keys):x for x in read(ROOT/'paired.csv')}
    assert len(inputs)==len(match)
    for x in inputs:
        ref = match.pop(tuple(x[k] for k in keys))
        for key in ('direct','dual'):
            assert abs(float(ref[key])-float(x[key]))<1e-4
        assert abs(float(x['order'])+float(x['size'])-float(ref['gain']))<1e-4
    scenes = groups(inputs,['setting','scene'],cols)
    save('budget_scenes.csv',scenes)
    save('budget.csv',groups(scenes,['setting'],cols))


def main():
    rows = list(records('pairs.csv'))
    summary,seeds,scenes = summarize(rows,METRICS)
    check(scenes)
    paired(rows)
    budget()
    save('summary.csv',summary)
    save('seeds.csv',seeds)
    save('scenes.csv',scenes)
    # Neighbor statistics pool only directed co-annotated pairs, never missing labels.
    neighbors = list(records('neighbors.csv'))
    save('neighbors.csv',groups(extend(neighbors),['setting','subset','channel','method'],NEIGHBOR))
    save('views.csv',groups([dict(setting=p.parts[2],scene=p.parts[3],**r)
                            for p in sorted(ROOT.glob('*/*/s0/views.csv')) for r in read(p)],
                           ['setting','scene'],['psnr']))
    train = []
    for path in sorted(ROOT.glob('*/*/s*/*.json')):
        x = json.loads(path.read_text())
        if 'trace' not in x or (x['setting']=='photos' and x['scene']!='toys6'):
            continue
        assert len(x['trace'])==6 and min(t['grad'] for t in x['trace'])>0
        train.append(dict(setting=x['setting'],scene=x['scene'],seed=x['seed'],mode=x['mode'],
            params=x['parameters'],steps=x['steps'],prep_s=x['prep_s']+x.get('gaussian_prep_s',0),
            train_s=x['train_s'],peak_mib=x['peak_mib'],updated=x['updated'],
            first_loss=x['trace'][0]['loss'],last_loss=x['trace'][-1]['loss'],
            last_grad=x['trace'][-1]['grad']))
    save('training.csv',train)
    print('Training runs:',len(train),'metric rows:',len(rows),'co-annotated:',len(neighbors))


if __name__ == '__main__':
    main()
