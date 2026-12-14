"""Rebuild study statistics from exported CSV on CPU. No checkpoint required."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
import csv
import json

ROOT = Path(__file__).resolve().parents[1]/'results/stage2'
SCENES = ('teatime','ramen','figurines','waldo_kitchen')
SIZES = dict(zip(SCENES, (59,71,56,22)))
METHODS = ('visibility','confidence','geometry','weighted','soft3','rerank','joint')
MODES = ('raw','low','smooth','relative','both')
STATS = ('iou','precision','recall','empty','hit_box','hit_mask','peak')
SEEDS = range(3)


def read(path):
    with path.open(newline='') as f:
        yield from csv.DictReader(f)


def save(name, rows):
    with (ROOT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def group_mean(rows, keys=STATS):
    return {k:fmean(float(r[k]) for r in rows) for k in keys}


def primary():
    stats, points, original = {}, defaultdict(dict), {}
    for scene in SCENES:
        for seed in SEEDS:
            groups = defaultdict(list)
            for row in read(ROOT/scene/f's{seed}/pairs.csv'):
                m, t = row['method'], row['mode']
                groups[m,t].append(row)
                key = (scene,row['frame'],row['query'])
                if t=='raw':
                    points[key][m, seed] = float(row['iou'])
                if seed==0:
                    original[key + (m,t)] = float(row['iou'])
            for m in METHODS:
                for t in MODES:
                    rows = groups[m,t]
                    assert len(rows)==len({(r['frame'],r['query']) for r in rows})==SIZES[scene]
                    stats[scene,seed,m,t] = group_mean(rows)
        for row in read(ROOT.parent/scene/'vggt12_s0_d0/metrics.csv'):
            if row['method'] in ('confidence_12','visibility_12'):
                k = scene,row['frame'],row['query'],row['method'].split('_')[0],'raw'
                assert abs(float(row['iou'])-original[k])<1e-4
    assert len(points)==208
    macro = []
    for m in METHODS:
        for t in MODES:
            for s in (*SCENES, 'macro'):
                scenes = SCENES if s=='macro' else [s]
                runs = [group_mean([stats[v,k,m,t] for v in scenes]) for k in SEEDS]
                delta = [a['iou']-fmean(stats[v,k,'confidence',t]['iou'] for v in scenes)
                         for k,a in enumerate(runs)]
                macro.append(dict(scene=s,method=m,mode=t, **group_mean(runs),
                             sd_iou=stdev(a['iou'] for a in runs),delta=fmean(delta),sd_delta=stdev(delta),
                             **{f'iou_s{k}':x['iou'] for k,x in enumerate(runs)}))
    save('macro.csv', macro)
    pairs = []
    for (s,frame,q), scores in points.items():
        mean = {m:fmean(scores[m,k] for k in SEEDS) for m in METHODS}
        pairs.append(dict(scene=s,frame=frame,query=q, **mean, delta=mean['joint']-mean['confidence']))
    save('changes.csv', sorted(pairs,key=lambda r:r['delta']))
    by_query = defaultdict(list)
    for row in pairs:
        by_query[row['scene'],row['query']].append(row)
    queries = [dict(scene=s,query=q,pairs=len(group),**group_mean(group, (*METHODS,'delta')))
               for (s,q),group in by_query.items()]
    save('queries.csv', sorted(queries, key=lambda r:r['delta']))
    def avg(rows, key='delta', removed=None):
        return fmean(fmean(r[key] for r in rows if r['scene']==s and (s,r['query'])!=removed) for s in SCENES)
    leave_out = [dict(scene=s,query=q,pair_delta=avg(pairs,removed=(s,q)),query_delta=avg(queries,removed=(s,q)))
                 for s,q in by_query]
    save('leave_out.csv', leave_out)
    shuffle = []
    for s in SCENES:
        matched = stats[s,0,'weighted','raw']['iou']
        scores = [float(r['iou']) for r in read(ROOT/s/'shuffle.csv')]
        assert len(scores)==32
        e = list(read(ROOT/s/'s0/evidence.csv'))
        shuffle.append(dict(scene=s, matched=matched, shuffled=fmean(scores), max_shuffled=max(scores),
                            above=sum(matched>x for x in scores), changed=sum(x['rank']!='1' for x in e), total=len(e)))
    save('shuffle_summary.csv',shuffle)
    overview = dict(pairs=len(pairs), queries=len(queries), improved=sum(r['delta']>1e-7 for r in pairs),
                    tied=sum(abs(r['delta'])<=1e-7 for r in pairs), declined=sum(r['delta']< -1e-7 for r in pairs),
                    shuffled=fmean(r['shuffled'] for r in shuffle),matched=fmean(r['matched'] for r in shuffle),
                    query_macro={k:avg(queries,k) for k in ('confidence','joint','delta')})
    (ROOT/'overview.json').write_text(json.dumps(overview,indent=2)+'\n')
    print(overview)
    return original


def transfer(original):
    rows = []
    for setting in ('old12','old6','new12'):
        for s in SCENES:
            folder = ROOT/'transfer'/setting/s
            summary = json.loads((folder/'stats.json').read_text())
            groups = defaultdict(list)
            for r in read(folder/'pairs.csv'):
                groups[r['method'],r['mode']].append(r)
                if setting=='old12' and r['method'] != 'soft_geo':
                    k = (s,r['frame'],r['query'],r['method'],r['mode'])
                    assert abs(float(r['iou'])-original[k])<1e-4, k
            assert len(groups)==8
            for m in ('confidence','joint','soft3','soft_geo'):
                a,b = groups[m,'raw'],groups[m,'relative']
                assert len(a)==len(b)==SIZES[s]
                assert all(x['ap']==y['ap'] for x,y in zip(a,b))
                values = group_mean(a,('ap','hit_box','hit_mask','peak'))
                rows.append(dict(setting=setting,scene=s,method=m,psnr=summary['psnr'],
                                raw=fmean(float(x['iou']) for x in a),relative=fmean(float(x['iou']) for x in b),
                                **values))
        for m in ('confidence','joint','soft3','soft_geo'):
            v = [r for r in rows if r['setting']==setting and r['method']==m]
            rows.append(dict(setting=setting,scene='macro',method=m,
                        **group_mean(v,('psnr','raw','relative','ap','hit_box','hit_mask','peak'))))
    save('transfer.csv',rows)
    changes = []
    for s in ('waldo_kitchen','ramen'):
        groups = defaultdict(list)
        for row in read(ROOT/'transfer/old12'/s/'switches.csv'):
            groups[row['query'],row['frame']].append(row)
        for (q,frame),group in groups.items():
            switch = {(r['action'],r['train']):float(r['iou']) for r in group}
            for a,t in switch:
                if a=='only':
                    changes.append(dict(scene=s,query=q,frame=frame,train=t,none=switch['none',''],all=switch['all',''],
                                        only=switch[a,t],undo=switch['undo',t],
                                        add_delta=switch[a,t]-switch['none',''],undo_delta=switch['undo',t]-switch['all','']))
    save('switches.csv', changes)


def anchors():
    rows, changes = [], []
    for setting in ('old12','old6','new12'):
        for s in SCENES:
            folder = ROOT/'transfer'/setting/s
            expected = {(r['frame'],r['query']):float(r['iou']) for r in read(folder/'pairs.csv')
                        if r['method']=='joint' and r['mode']=='raw'}
            data = list(read(folder/'anchors.csv'))
            assert len(data)==len(expected)==SIZES[s]
            for row in data:
                delta = float(row['protect'])-float(row['joint'])
                assert abs(float(row['joint'])-expected[row['frame'],row['query']])<1e-4
                if int(row['rank'])==1:
                    assert abs(delta)<1e-4
                else:
                    changes.append(dict(setting=setting,scene=s,query=row['query'],frame=row['frame'],
                                  train=row['anchor'],rank=row['rank'],joint=row['joint'],protect=row['protect'],delta=delta))
            rows.append(dict(setting=setting,scene=s,**group_mean(data,('joint','protect','random'))))
        rows.append(dict(setting=setting,scene='macro',**group_mean(rows[-4:],('joint','protect','random'))))
    save('anchor_summary.csv',rows)
    save('anchor_changes.csv',changes)


def area_summary():
    keys=('cc','cj','jc','jj','ranking','area','ac','aj','edit_c_iou','edit_j_iou',
          'edit_c_precision','edit_j_precision','edit_c_recall','edit_j_recall','tie_cj','tie_jc')
    rows=[]
    for setting in ('old12','old6','new12'):
        for scene in SCENES:
            folder=ROOT/'transfer'/setting/scene
            records=list(read(folder/'area.csv'))
            expected={(r['method'],r['frame'],r['query']):float(r['iou']) for r in read(folder/'pairs.csv') if r['mode']=='raw'}
            assert len(records)==SIZES[scene]
            for row in records:
                for name,metric in (('confidence','cc'),('joint','jj')):
                    assert abs(float(row[metric])-expected[name,row['frame'],row['query']])<1e-4
            rows.append(dict(setting=setting,scene=scene,**group_mean(records,keys)))
        rows.append(dict(setting=setting,scene='macro',**group_mean(rows[-4:],keys)))
    save('area_summary.csv',rows)


if __name__=='__main__':
    transfer(primary())
    anchors()
    area_summary()
