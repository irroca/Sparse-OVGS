"""Time 30 paired clicks on scene 48. Include the real SAM request separately."""
import base64
import json
from time import perf_counter

import cv2
import numpy as np
import torch

from editor import FineClick, Query
from evaluate import save_csv
from refine import prompt_model
from stage4_predict import CACHE, ROOT, prompts, read, setup
from support import select


def timed(fn):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    y = fn()
    torch.cuda.synchronize()
    return y,dict(ms=(perf_counter()-t0)*1000,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  extra_mib=(torch.cuda.max_memory_allocated()-before)/2**20)


def benchmark():
    key = 'ycbv_48'
    data,model,regions,cache = setup(key)
    z = read(cache/'s0'/'dual.pt')
    engine = Query(model,regions)
    _,build = timed(engine.cache_masks)
    bank = [(n,d) for _,n,d in engine.bank]
    predictor = prompt_model()
    modes = ['dual','spatial','supported']
    click = {m:FineClick(model,data,z,bank,m) for m in modes}
    for f in click.values():
        f.predictor = predictor
    rows = []
    index = 0
    for view,configs in prompts(key).items():
        evidence = read(CACHE/key/f'input{view}.pt')
        names,fields = read(CACHE/key/f'v{view}_s0.pt')
        for j,(q,(idx,x,y)) in enumerate(configs.items()):
            v = model['ids'].index(idx)
            assert names[j]==q and v==evidence['src'][j]
            n,d = [evidence[k][:,j:j+1].contiguous() for k in ('n','d')]
            for scope in ('selection','request'):
                order = modes[index%3:]+modes[:index%3]
                if (index//3)%2:
                    order = order[::-1]
                for pos,m in enumerate(order):
                    def call():
                        if scope=='selection':
                            return select(z,model['gaussians'][0],n,d,[v],bank,m)
                        return click[m](model['names'][v],x,y)
                    if index==0:
                        call()
                        call()
                    output,stat = timed(call)
                    pred = (output[:,0].cpu().numpy() if scope=='selection' else
                            np.frombuffer(base64.b64decode(output),dtype='<f4'))
                    expected = fields[m][:,j].cpu().numpy()
                    rows.append(dict(scope=scope,method=m,view=v,query=q,position=pos,**stat,
                                     max_diff=float(abs(pred-expected).max()),
                                     flips=int(((pred>=.5)!=(expected>=.5)).sum())))
            index+=1
    save_csv(ROOT/'timing.csv',rows)
    stats = dict(gpu=torch.cuda.get_device_name(),queries=index,cache=build,
                 cache_mib=sum((n.numel()+d.numel())*4 for n,d in bank)/2**20)
    for scope in ('selection','request'):
        stats[scope]={}
        for m in modes:
            group = [r for r in rows if r['method']==m and r['scope']==scope]
            times = [r['ms'] for r in group]
            stats[scope][m] = dict(p50=float(np.median(times)),p95=float(np.percentile(times,95)),
                    peak_mib=max(r['peak_mib'] for r in group),extra_mib=max(r['extra_mib'] for r in group),
                    flips=sum(r['flips'] for r in group),max_diff=max(r['max_diff'] for r in group))
    print(json.dumps(stats,indent=2))
    (ROOT/'timing.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    cv2.setNumThreads(1)
    benchmark()
