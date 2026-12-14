"""Post-hoc illustrations. Frozen scores plus a replay of the input SAM mask."""
import csv
import shutil

import cv2
import numpy as np
from PIL import Image
import torch

from evaluate import save_csv
from fit import render
from refine import prompt_model
from stage3 import labels_at
from stage4_predict import CACHE,ROOT,read,setup,prompts


CASES = [('clamp',48,0,'extra large clamp',1724),('tuna',52,3,'tuna fish can',604),
         ('banana',50,3,'banana',681),('bowl',53,4,'bowl',316)]


def overlay(rgb,mask,color):
    rgb[mask] = .35*rgb[mask]+.65*np.array(color)


def run():
    out = ROOT/'cases'
    out.mkdir(exist_ok=True,parents=True)
    predictor = prompt_model()
    rows = []
    for tag,sid,v,q,i in CASES:
        scene = f'ycbv_{sid}'
        data,model,_,_ = setup(scene)
        name = f'frame_{i:06d}.png'
        w,h = model['width'],model['height']
        idx,x,y = prompts(scene)[str(v)][q]
        with np.load(data/'cameras.npz') as c:
            k = c['names'].tolist().index(name)
            assert k in c['test'] and idx in c['train']
            im = np.array(Image.open(data/'images'/str(c['names'][idx])))
            pose,K = [torch.as_tensor(c[key][k],device='cuda',dtype=torch.float32) for key in ('w2c','K')]
        predictor.set_image(im)
        masks,conf,_ = predictor.predict(point_coords=np.array([[x,y]],np.float32),
                                       point_labels=np.array([1],np.int32),multimask_output=True)
        sam = masks[conf.argmax()].astype(bool)
        with (ROOT/scene/'prompts.csv').open() as f:
            match, = [r for r in csv.DictReader(f) if r['query']==q and int(r['frame'])==v]
        assert int(sam.sum())==int(match['sam_area'])
        overlay(im,sam,(17,210,173))
        cv2.circle(im,(x,y),8,(26,34,41),5,cv2.LINE_AA)
        cv2.circle(im,(x,y),8,(255,225,80),3,cv2.LINE_AA)
        cv2.circle(im,(x,y),2,(255,225,80),-1)
        truth = labels_at(data,name,w,h)[q][0]
        img = np.array(Image.open(data/'images'/name))
        names,scores = read(CACHE/scene/f'v{v}_s0.pt')
        j = names.index(q)
        methods = ('direct','dual','supported')
        binary = torch.stack([scores[m][:,j]>=.5 for m in methods],1).float()
        active = render(model['gaussians'],pose,K,w,h,features=binary)[0]>=.5
        tiles = [im]
        with (ROOT/scene/'pairs.csv').open() as f:
            ref = {r['method']:r for r in csv.DictReader(f) if r['query']==q and r['seed']=='0'
                   and int(r['source'])==v and r['frame']==name and r['budget']=='free'}
        for m,pred in zip(methods,active.cpu().numpy().transpose(2,0,1)):
            vis = img.copy()
            for mask,color in [(pred & truth,(6,210,154)),(pred&~truth,(255,61,60)),(~pred&truth,(55,132,255))]:
                overlay(vis,mask,color)
            tiles.append(vis)
            assert (pred&truth).sum()==int(ref[m]['tp']) and (pred&~truth).sum()==int(ref[m]['fp'])
            rows.append(dict(case=tag,**ref[m]))
            print(tag,m,ref[m]['iou'])
        Image.fromarray(np.concatenate(tiles,1)).save(out/(tag+'.jpg'),quality=95,subsampling=0)
        np.savez_compressed(out/(tag+'.npz'),mask=sam)
    save_csv(out/'cases.csv',rows)
    shutil.copyfile(data/'dataset_info.md',out/'dataset_info.md')


if __name__=='__main__':
    cv2.setNumThreads(1)
    run()
