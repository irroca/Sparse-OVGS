"""Development-only attribution of newly edited pixels to groups of Gaussians."""
from pathlib import Path
import torch
import numpy as np
from instance import directory, load_scene, paths
from evaluate import lift, save_csv
from fit import render
from stage3 import labels_at


def inspect():
    scene, setting = 'ycbv_48', 'ycb6'
    root = Path('results/stage4')
    root.mkdir(exist_ok=True,parents=True)
    model,_ = load_scene(scene,setting)
    saved = directory(setting,scene,0)
    data = paths(scene,setting)[0]
    c = dict(np.load(data/'cameras.npz'))
    g = model['gaussians']
    h,w = model['height'],model['width']
    zeros = torch.zeros((h,w,1),device='cuda')
    ds = torch.cat([lift(g,pose,K,zeros)[1] for pose,K in zip(model['w2c'],model['K'])],1)
    i = c['test'][0]
    name = c['names'][i]
    pose,K = [torch.as_tensor(c[key][i],device='cuda',dtype=torch.float32) for key in ('w2c','K')]
    labels = labels_at(data,name,w,h)
    bg = ~np.logical_or.reduce([m for m,b in labels.values()])
    rows = []
    for q,v in [('extra large clamp',0),('mug',1)]:
        queries,score = torch.load(saved/('view1_predictions.pt' if v else 'refine.pt'),weights_only=True,map_location='cuda')['conditioned']
        j = queries.index(q)
        a,b,p = [score[m][:,j] for m in ['direct','dual','prior']]
        d = ds[:,v]
        n = a*d
        ctr = (g[0]*n[:,None]).sum(0)/n.sum()
        radius = (g[0]-ctr).norm(dim=1)
        idx = radius.argsort()
        r90 = float(radius[idx[(n[idx].cumsum(0)>=n.sum()*.9).nonzero()[0]]])
        old,new = a>=.5,b>=.5
        heat = render(g,pose,K,w,h,features=torch.stack([old,new],1).float())[0]
        A,B = (heat>=.5).cpu().numpy().transpose(2,0,1)
        target = labels[q][0]
        s = np.stack([B&~A&bg,B&~A&target,A&~B&bg,A&~B&target],-1)
        inc = lift(g,pose,K,torch.tensor(s,dtype=torch.float32,device='cuda'))[0]
        print(q,'r90',r90,'A/B',A.sum(),B.sum(),'new bg,new tp,removed bg,removed tp',s.sum((0,1)))
        for label,mask in [('common',old&new),('added',~old&new),('removed',old&~new),
                           ('added_d0',~old&new&(d==0)),('added_far',~old&new&(radius>2*r90)),
                           ('added_near',~old&new&(radius<=2*r90))]:
            mass = inc[mask].sum(0).tolist()
            row = dict(target=q,set=label,frame=name,source=v,count=int(mask.sum()),r90=r90,
                       zero=int((mask & (d==0)).sum()),gt2r=int((mask & (radius>2*r90)).sum()))
            for tag,val in zip(('contrib_add_bg','contrib_add_tp','contrib_rem_bg','contrib_rem_tp'),mass):
                row[tag]=val
            for tag,x in [('D',d),('N',n),('P',p),('S',b),('radius',radius),('max_other_D',ds[:,torch.arange(ds.shape[1])!=v].amax(1))]:
                row[tag+'_p50']=float(x[mask].median()) if mask.any() else ''
            rows.append(row)
            print(row)
    save_csv(root/'diagnostic.csv',rows)


if __name__=='__main__':
    inspect()
