"""Verify paired outputs, replay and policy; rebuild all tables using only Python."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean,median,stdev
import json
from math import isclose

from stage3_report import read,groups

ROOT = Path('results/stage4')
METRICS = 'iou precision recall ap bg bg_ratio other neighbor selected tie tp fp fn'.split()
METHODS = 'direct dual visible local_direct spatial multiview supported shuffled no_feature zero_prior'.split()
SPLITS = {'dev':['ycbv_48','ycbv_49'],'valid':['ycbv_50','ycbv_51'],
          'test':['ycbv_52','ycbv_53'],'lerf6':['old6'],'lerf12':['old12']}
PAIRS = [150,120,150,150,90,90,17,17]


def save(file,records):
    with (ROOT/file).open('w',newline='') as stream:
        w = csv.DictWriter(stream,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def verify():
    reference = {(r['scene'] if r['setting']=='ycb6' else r['setting'],r['seed'],r['source'],r['query'],r['frame']):r
                 for r in read(Path('results/stage3/paired.csv'))}
    n = 0
    delta = []
    observations = []
    prompts = {}
    for split,scenes in SPLITS.items():
        for scene in scenes:
            folder = ROOT/scene
            for r in read(folder/'prompts.csv'):
                key = (scene,r['frame'],r['query'])
                assert key not in prompts
                prompts[key] = r
            bucket = defaultdict(dict)
            for row in read(folder/'pairs.csv'):
                assert row['scene']==scene
                key = tuple(row[k] for k in ('scene','seed','source','query','frame'))
                name = row['method'],row['budget']
                assert name not in bucket[key]
                bucket[key][name] = row
                tp,fp,fn,target = (int(row[k]) for k in ('tp','fp','fn','target'))
                assert min(tp,fp,fn)>=0 and tp+fn==target and target>0
                assert isclose(tp/(target+fp),float(row['iou']))
                assert isclose(tp/target,float(row['recall']))
                assert isclose(tp/max(1,tp+fp),float(row['precision']))
                if scene.startswith('ycbv'):
                    assert int(row['bg'])+int(row['other'])==fp
                    assert isclose(int(row['bg'])/target,float(row['bg_ratio']))
                observations.append(dict(split=split,**row))
            assert len(bucket)==PAIRS[n]*3
            n+=1
            for key,block in bucket.items():
                assert len(block)==3*len(METHODS)
                for m in METHODS:
                    for budget in ('dual','direct'):
                        assert block[m,budget]['selected']==block[budget,'free']['selected']
                    assert 0<=float(block[m,'free']['ap'])<=1
                for m in ('dual','supported'):
                    for metric in ('tp','fp','selected'):
                        assert int(block['spatial','free'][metric])<=int(block[m,'free'][metric])
                if split not in ('test','valid'):
                    old = reference.pop((scene,key[1],key[2] if scene.startswith('ycb') else '0',key[3],key[4]))
                    delta.extend(abs(float(block[m,'free']['iou'])-float(old[m])) for m in ('direct','dual'))
    assert not reference and max(delta)<1e-5
    checks = [r for f in sorted(ROOT.glob('*/replay.csv')) for r in read(f)]
    assert len(checks)==84 and not sum(int(r['flips']) for r in checks)
    print('Stage 3 paired values',len(delta),'max error',max(delta),'replay flips 0')
    print('Rows including budget variants',len(observations))
    return observations,prompts


def policy(records,scene_rows,split):
    avg = {r['method']:r for r in records if r['split']==split and r['budget']=='free'}
    scene = {(r['scene'],r['method']):r for r in scene_rows if r['split']==split and r['budget']=='free'}
    def eligible(m):
        base,candidate=avg['dual'],avg[m]
        return (candidate['iou']>base['iou'] and candidate['recall']>=base['recall']-.01 and
                candidate['bg_ratio']<base['bg_ratio'] and
                all(scene[k,m]['iou']>=scene[k,'dual']['iou'] for k in SPLITS[split]))
    full,spatial = eligible('supported'),eligible('spatial')
    choose = 'spatial' if spatial else 'dual'
    if full and (not spatial or avg['supported']['iou']>max(avg[m]['iou'] for m in ('spatial','shuffled'))):
        choose='supported'
    print(split,'spatial passes',spatial,'supported passes',full,'preferred under rule',choose)
    return choose


def main():
    raw,prompts = verify()
    group = ['split','method','budget']
    per = groups(raw,group+['seed','scene'],METRICS)
    seeds = groups(per,group+['seed'],METRICS)
    scenes = groups(per,group+['scene'],METRICS)
    summary = groups(seeds,group,METRICS)
    for filename,rows in [('summary',summary),('by_seed',seeds),('by_scene',scenes)]:
        save(filename+'.csv',rows)
    chosen = policy(summary,scenes,'valid')
    assert chosen=='supported'
    policy(summary,scenes,'test')
    observations = {}
    for r in raw:
        if r['budget']!='free':
            continue
        cols = ('split','scene','source','query','seed','frame')
        key = tuple(r[k] for k in cols)
        row = observations.setdefault(key,dict(zip(cols,key)))
        row[r['method']]=float(r['iou'])
    for row in observations.values():
        row['gain']=row['supported']-row['dual']
        row['vs_direct']=row['supported']-row['direct']
    paired = list(observations.values())
    save('paired.csv',paired)
    obj = groups(paired,['split','scene','query'],METHODS+['gain','vs_direct'])
    prompt = groups(paired,['split','scene','source','query'],METHODS+['gain','vs_direct'])
    for p in prompt:
        meta = prompts.pop((p['scene'],p['source'],p['query']))
        p.update({k:meta[k] for k in ['x','y','sam_area','quality','radius','support_views','max_dice']})
    assert len(prompt)==162 and not prompts
    save('by_prompt.csv',prompt)
    save('by_object.csv',obj)
    stability = []
    for split in SPLITS:
        s = [r for r in summary if r['split']==split and r['budget']=='free']
        scores = {r['method']:r['iou'] for r in s}
        gains = [r['gain'] for r in prompt if r['split']==split]
        wins = [r['gain'] for r in obj if r['split']==split]
        ds = {(r['seed'],r['method']):r['iou'] for r in seeds if r['split']==split and r['budget']=='free'}
        paired_seed = [100*(ds[str(i),'supported']-ds[str(i),'dual']) for i in range(3)]
        stats = dict(split=split,object_wins=sum(v>0 for v in wins),objects=len(wins),prompt_wins=sum(v>0 for v in gains),
                     draws=gains.count(0),prompts=len(gains),prompt_median_pp=100*median(gains),
                     mean_gain_pp=mean(paired_seed),sd_pp=stdev(paired_seed),
                     s0_pp=paired_seed[0],s1_pp=paired_seed[1],s2_pp=paired_seed[2])
        assert isclose(stats['mean_gain_pp'],(scores['supported']-scores['dual'])*100)
        stability.append(stats)
        print(split,*(f'{100*scores[m]:.4f}' for m in ('direct','dual','spatial','supported')),stats)
    save('stability.csv',stability)
    stats = [json.loads(p.read_text()) for p in sorted((ROOT/'ycb6').glob('*/s*/dual.json'))]
    assert len(stats)==12
    print('New training runs',len(stats),'median train seconds, prep seconds, peak MiB',
          median(x['train_s'] for x in stats),median(x['prep_s']+x['gaussian_prep_s'] for x in stats),
          median(x['peak_mib'] for x in stats))


if __name__=='__main__':
    main()
