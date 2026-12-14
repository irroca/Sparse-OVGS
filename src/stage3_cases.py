"""Re-render success and failure from frozen predictions, after evaluation."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from fit import render
from instance import directory, load_scene, paths
from stage3 import labels_at


@torch.no_grad()
def cases():
    scene, setting = 'ycbv_48','ycb6'
    data = paths(scene,setting)[0]
    model,_ = load_scene(scene,setting)
    cache = directory(setting,scene,0)
    out = Path('results/stage3/cases')
    out.mkdir(exist_ok=True,parents=True)
    c = dict(np.load(data/'cameras.npz'))
    k = c['test'][0]
    name = c['names'][k]
    w,h = model['width'],model['height']
    labels = labels_at(data,name,w,h)
    img = np.array(Image.open(data/'images'/name))
    pose,K = [torch.as_tensor(c[key][k],device='cuda',dtype=torch.float32) for key in ('w2c','K')]
    for source,q,tag in [(0,'extra large clamp','clamp'),(1,'mug','mug')]:
        cfg = 'configs/ycbv_reclicks.json' if source else 'configs/ycbv_clicks.json'
        clicks = json.loads(Path(cfg).read_text())[scene]
        if source:
            clicks=clicks[str(source)]
        _,x,y = clicks[q]
        ref = np.array(Image.open(data/'images'/c['names'][source]))
        cv2.circle(ref,(x,y),9,(0,0,0),5,cv2.LINE_AA)
        cv2.circle(ref,(x,y),9,(255,240,64),3,cv2.LINE_AA)
        cv2.circle(ref,(x,y),2,(255,240,64),-1)
        gt = labels[q][0]
        path = cache/(f'view{source}_predictions.pt' if source else 'refine.pt')
        queries,fields = torch.load(path,weights_only=True,map_location='cuda')['conditioned']
        j = queries.index(q)
        vals = torch.stack([fields[m][:,j] for m in ('direct','dual')],1)
        p,_ = render(model['gaussians'],pose,K,w,h,features=(vals>=.5).float())
        tiles = [ref]
        for pred in (p>=.5).cpu().numpy().transpose(2,0,1):
            a = img.copy()
            for mask,color in [(pred & gt,(0,210,152)),(pred&~gt,(255,66,65)),(~pred & gt,(65,145,255))]:
                a[mask] = .32*a[mask]+.68*np.array(color)
            tiles.append(a)
            print(tag,q,name,(pred & gt).sum()/(pred|gt).sum())
        Image.fromarray(np.concatenate(tiles,axis=1)).save(out/(tag+'.jpg'),quality=94)


if __name__=='__main__':
    cases()
