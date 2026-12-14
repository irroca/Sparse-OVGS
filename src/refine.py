"""Compare a rendered-pixel objective with direct Gaussian supervision."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from evaluate import lift, save_csv
from condition import conditioned
from instance import directory, load_scene, paths
from stage3 import click_evidence, context, evaluate, propagate


def prompt_model():
    sys.path.insert(0, str(Path('external/sam2').resolve()))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    net = build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml','weights/sam2.1_hiera_tiny.pt',
                     device='cuda',apply_postprocessing=False)
    return SAM2ImagePredictor(net)


def prompt_evidence(model, data, clicks, predictor):
    out, raw, log, nums, dens = [], [], [], [], []
    for frame in sorted(set(p[0] for p in clicks.values())):
        v = model['ids'].index(frame)
        with Image.open(data/'images'/model['names'][v]) as image:
            predictor.set_image(np.array(image.convert('RGB')))
        for q,(i,x,y) in clicks.items():
            if i!=frame:
                continue
            masks, conf, _ = predictor.predict(point_coords=np.array([[x,y]], np.float32),
                                               point_labels=np.ones(1,np.int32),multimask_output=True)
            chosen = int(conf.argmax())
            mask = masks[chosen]
            vote = torch.zeros(*mask.shape,2,device='cuda')
            vote[...,0] = torch.from_numpy(mask).cuda()
            vote[y,x,1] = 1
            n,d = lift(model['gaussians'],model['w2c'][v],model['K'][v],vote)
            out.append((q,(n[:,0]/d[:,0].clamp_min(1e-8)).clamp(0,1)))
            raw.append((q,n[:,1]))
            nums.append((q,n[:,0]))
            dens.append((q,d[:,0]))
            log.append(dict(query=q,frame=frame,x=x,y=y,sam_area=int(mask.sum()),quality=float(conf[chosen])))
    return [torch.stack([dict(a)[q] for q in clicks],1) for a in (out,raw,nums,dens)], log


def click_trial(model,regions,data,clicks,predictor,codes,out,prefix):
    n,direct,log = click_evidence(model,regions,clicks)
    (sam,point,fg,den), prompt_log = prompt_evidence(model,data,clicks,predictor)
    save_csv(out/(prefix+'clicks.csv'),log)
    save_csv(out/(prefix+'sam.csv'),prompt_log)
    scores = {'direct':direct,'sam':sam}
    for mode,z in codes.items():
        if mode == 'random':
            continue
        scores['mask_'+mode] = propagate(z,n)
        scores['point_'+mode] = propagate(z,point)
    ridge = {'direct':sam,'shrink':fg/(den+1)}
    for mode,z in codes.items():
        prior,fused = conditioned(z,fg,den)
        ridge[mode] = fused
        if mode=='dual':
            ridge['prior'] = prior
    return {'click':(list(clicks),scores), 'conditioned':(list(clicks),ridge)}


def run(scene,setting,seed,replay=False):
    cache = directory(setting,scene,seed)
    out = directory(setting,scene,seed,True)
    data = paths(scene,setting)[0]
    model,regions = load_scene(scene,setting)
    ycb = setting=='ycb6'
    codes = {m:torch.load(cache/(m+'.pt'),weights_only=True,map_location='cuda')
             for m in ['random','pull','contrast','dual_pull','dual']}
    if replay:
        assert ycb
        predictor = prompt_model()
        extra = json.loads(Path('configs/ycbv_reclicks.json').read_text())[scene]
        for frame,clicks in extra.items():
            prefix = f'view{frame}_'
            trial = click_trial(model,regions,data,clicks,predictor,codes,out,prefix)
            torch.save(trial,cache/(prefix+'predictions.pt'))
            evaluate(scene,setting,model,trial,out,prefix)
        return
    trials = {}
    if seed==0:
        queries,old = torch.load(cache/'scores.pt',map_location='cuda',weights_only=True)['text']
        visibility = []
        for v in range(len(model['ids'])):
            _,d = lift(model['gaussians'],model['w2c'][v],model['K'][v],
                    torch.zeros(model['height'],model['width'],1,device='cuda'))
            visibility.append(d)
        auto = {'soft3':old['soft3']}
        for m in ('dual_pull','dual'):
            auto[m] = context(codes[m],auto['soft3'],torch.stack(visibility).sum(0))
        trials['text'] = queries,auto
    prompts = json.loads(Path('configs',('ycbv' if ycb else 'lerf')+'_clicks.json').read_text()).get(scene)
    if prompts and setting!='new12':
        trials.update(click_trial(model,regions,data,prompts,prompt_model(),codes,out,'refine_'))
    if trials:
        torch.save(trials,cache/'refine.pt')
        evaluate(scene,setting,model,trials,out,'refine_')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('settings', nargs='+', choices=['old6','old12','new12','ycb6'])
    p.add_argument('--seed', type=int,default=0)
    p.add_argument('--replay', action='store_true')
    args = p.parse_args()
    cv2.setNumThreads(1)
    for setting in args.settings:
        run(args.scene,setting,args.seed,args.replay)
