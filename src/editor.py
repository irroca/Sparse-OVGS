"""Export a local WebGL scene. Optional loopback query API with a persistent CLIP."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from consensus import methods, combine, TAU
from evaluate import lift
from export_editor import encode_scores, export
from instance import directory, load_scene, paths
from regions import _clip_model, _unit
from stage2 import collect


class Query:
    def __init__(self, model, regions):
        from transformers import CLIPTokenizerFast
        self.model = model
        self.regions = regions
        self.tokenizer = CLIPTokenizerFast.from_pretrained('weights/clip', local_files_only=True)
        self.clip = _clip_model('weights/clip', 'cuda')

    def cache_masks(self):
        # Preproject all SAM regions once. Rendering is linear in feature channels.
        self.bank = []
        for v, frame in enumerate(self.model['ids']):
            with np.load(self.regions/f'{frame}.npz') as r:
                masks,feat = r['masks'],r['feat']
            if len(masks)<3:
                raise ValueError(f'Frame {frame} has fewer than three proposals. Use overlapping detailed photos.')
            vote = torch.tensor(masks.transpose(1,2,0).copy(),device='cuda',dtype=torch.float32)
            n,d = lift(self.model['gaussians'],self.model['w2c'][v],self.model['K'][v],vote)
            self.bank.append((feat, n.contiguous(), d.contiguous()))

    def __call__(self, queries, cached=True):
        with torch.no_grad():
            inputs = self.tokenizer(queries, return_tensors='pt', padding=True, truncation=True, max_length=77).to('cuda')
            text = _unit(self.clip.get_text_features(**inputs))
        if not cached:
            n,d,s,_ = collect(self.model, None, text, len(queries), self.regions)
            return methods(n,d,s)[0]['soft3']
        nums,dens,sim = [],[],[]
        for feat,n,d in self.bank:
            scores = text @ feat.T
            ids = np.argsort(-scores,axis=1,kind='stable')[:,:3].copy()
            nums.append(n[:,torch.from_numpy(ids).cuda()])
            dens.append(d)
            sim.append(np.take_along_axis(scores,ids,axis=1))
        sim = torch.from_numpy(np.stack(sim)).cuda()
        b = ((sim[:,:,0]-sim[:,:,0].amax(0))/TAU).exp()
        mixed = (torch.stack(nums)*(sim/TAU).softmax(-1)[:,None]).sum(-1)
        return combine(mixed,torch.stack(dens),b)


class FineClick:
    """One SAM point in an original training image, then a 3D identity readout."""
    def __init__(self, model, data, features, bank=(), mode="dual"):
        self.model = model
        self.data = data
        self.features = features
        self.predictor = None
        self.bank = bank
        self.mode = mode
        if mode=="supported" and len(bank)!=len(model["ids"]):
            raise ValueError("Expected the cached training views for supported mode")

    def __call__(self, name, x, y):
        from support import select
        from refine import prompt_model, prompt_evidence
        if self.predictor is None:
            self.predictor = prompt_model()
        idx = self.model['ids'][self.model['names'].index(name)]
        (_,_,n,d), _ = prompt_evidence(self.model,self.data,{'target':(idx,x,y)},self.predictor)
        score = select(self.features,self.model['gaussians'][0],n,d,
                       [self.model['ids'].index(idx)],self.bank,self.mode)
        # Hard threshold .5 must match the benchmark irrespective of the score peak.
        return base64.b64encode(score[:,0].cpu().numpy().astype('<f4').tobytes()).decode('ascii')


def serve(folder, engine, port, click):
    class Handler(BaseHTTPRequestHandler):
        def send_data(self, data, mime):
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path not in ('/', '/index.html', '/scene.js'):
                return self.send_error(404)
            script = self.path == '/scene.js'
            self.send_data((folder/('scene.js' if script else 'index.html')).read_bytes(),
                           'application/javascript' if script else 'text/html; charset=utf-8')

        def do_POST(self):
            if self.path not in ('/query','/click'):
                return self.send_error(404)
            if self.headers.get_content_type() != 'application/json':
                return self.send_error(415)
            try:
                size = int(self.headers['Content-Length'])
                if not 1 <= size <= 2048:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(size))
                if self.path=='/click':
                    name,x,y = body['name'],body['x'],body['y']
                    if (name not in engine.model['names'] or type(x)!=int or type(y)!=int or
                            not 0<=x<engine.model['width'] or not 0<=y<engine.model['height']):
                        return self.send_error(400)
                    scores = click(name,x,y)
                    return self.send_data(json.dumps(dict(scores=scores,mode=click.mode)).encode(), 'application/json')
                text = body['text']
                if not isinstance(text, str) or not 1 <= len(text.strip()) <= 180:
                    return self.send_error(400)
            except (KeyError, ValueError, TypeError):
                return self.send_error(400)
            scores = encode_scores(engine([text.strip()])[:,0])
            self.send_data(json.dumps(dict(text=text.strip(), scores=scores)).encode(), 'application/json')

    with HTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'Listening on http://127.0.0.1:{port}', flush=True)
        server.serve_forever()


def run(args):
    model, regions = load_scene(args.scene, args.setting)
    path = directory(args.setting, args.scene, args.seed)
    z = torch.load(path/(args.mode+'.pt'), map_location='cuda', weights_only=True)
    engine = Query(model, regions)
    queries = args.queries
    torch.cuda.synchronize()
    t0 = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    engine.cache_masks()
    torch.cuda.synchronize()
    setup_s = perf_counter()-t0
    setup_peak = torch.cuda.max_memory_allocated()/2**20
    scores = engine(queries)
    out = args.out or Path('results/stage3/editor') / args.scene
    export(model,z,queries,scores,out/'scene.js',args.first)
    shutil.copyfile('docs/instance-editor.html',out/'index.html')
    if args.benchmark:
        def measure(prompt,cached):
            torch.cuda.synchronize()
            t = perf_counter()
            field = engine([prompt],cached=cached)[:,0]
            response = encode_scores(field)
            torch.cuda.synchronize()
            assert len(response)
            return 1000*(perf_counter()-t),field
        stats = dict(scene=args.scene,mode=args.mode,views=len(model['ids']),queries=queries,
                     cache_build_s=setup_s,cache_setup_peak_mib=setup_peak,
                     cache_mib=sum((n.numel()+d.numel())*4 for f,n,d in engine.bank)/2**20)
        # Pair requests, alternating the execution order to reduce load drift.
        records = {'original':[], 'cached':[]}
        for flag in (False,True):
            measure(queries[0],flag)
        torch.cuda.reset_peak_memory_stats()
        for i in range(20):
            for key in (list(records) if i%2==0 else list(records)[::-1]):
                records[key].append(measure(queries[i%len(queries)],key=='cached'))
        stats['paired_peak_mib'] = torch.cuda.max_memory_allocated()/2**20
        fields = {}
        for key,results in records.items():
            times = [r[0] for r in results]
            stats[key] = dict(requests_ms=times, p50_ms=float(np.median(times)),
                              p95_ms=float(np.percentile(times,95)))
            fields[key] = torch.stack([r[1] for r in results])
        left,right = fields.values()
        stats['max_diff'] = float((left-right).abs().max())
        cut = lambda x: x >= (.5*x.amax(1,keepdim=True)).clamp_min(.15)
        stats['flips'] = int((cut(left)!=cut(right)).sum())
        if stats['max_diff']>1e-4:
            raise ArithmeticError(stats['max_diff'])
        (out/'latency.json').write_text(json.dumps(stats,indent=2)+'\n')
        print(stats, flush=True)
    if args.serve:
        bank = [(n,d) for _,n,d in engine.bank]
        serve(out,engine,args.port,FineClick(model,paths(args.scene,args.setting)[0],z,bank,args.click_mode))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('setting', choices=['old6','old12','new12','ycb6','photos'])
    p.add_argument('--queries', nargs='+', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--serve', action='store_true')
    p.add_argument('--mode',choices=['contrast','dual','dual_pull','pull'],default='dual')
    p.add_argument('--click-mode',choices=['dual','spatial','supported'],default='supported',
                   help='Fine click only. Reuse text mask projections for cross-view support.')
    p.add_argument('--benchmark', action='store_true')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--out', type=Path)
    run(p.parse_args())
