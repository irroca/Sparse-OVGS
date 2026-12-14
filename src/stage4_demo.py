"""Export the two frozen YCB-V examples for offline, single-click method replay.

From the repository root, after stage4_predict.py and stage4_eval.py:
    CUDA_VISIBLE_DEVICES=3 python src/stage4_demo.py
    python3 src/stage4_demo.py --html-only  # rebuild UI from the shared WebGL code
"""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

SCENE = 'ycbv_48'
FIRST = 'frame_001724.png'
CASES = [('clamp', '横放夹具', 'extra large clamp', 0), ('mug', '杯子', 'mug', 1)]
METHODS = ['direct', 'dual', 'supported']
OUT = Path('results/stage4/editor/clamp')


def build_html():
    base = Path('docs/instance-editor.html').read_text(encoding='utf-8')
    page = Path('docs/stage4-editor.html').read_text(encoding='utf-8')

    def between(start, end):
        i = base.index(start)
        return base[i:base.index(end, i + len(start))]

    def replace(source, old, new):
        if source.count(old) != 1:
            raise ValueError(f'Expected one occurrence of {old!r} in the shared editor')
        return source.replace(old, new)

    # Share the projection, rasterization, pointer handling, editing and undo code.
    # The replay client intentionally has no HTTP endpoint, CLIP or SAM paths.
    gl = between('<script type="x-shader/x-vertex"', '  let presetPose=')
    gl += '  let presetPose=true;\n'
    gl += between('  let pending=false', '  views.forEach((v,i)=>')
    gl += '  views.forEach((v,i)=>$("camera").add(new Option(v.label,String(i))));\n'
    gl += between("  $('camera').onchange", '  let field=null,')
    gl = replace(gl, "    $('query').value='';\n", '')
    gl = replace(gl, between('    if(fineMode) refine(', '  };\n  canvas.onlost'), '    pick(x,y);\n')
    gl = replace(gl, "views.length+' 个视角 · '+fmt(n)+' 个高斯'", "'6 张训练图 · '+fmt(n)+' 个高斯'")
    gl = replace(gl, 'const {n,dim,views,queries,width:W', 'const {n,dim,views,width:W')
    fragments = {
        'base-css': between('<style>', '</style>') + '</style>',
        'camera': between('  <div class="camera">', '  <div class="legend">'),
        'gl': gl,
        'actions': between('  function color(value){', '  setCamera(0);'),
        'palette': between('    <div class="palette"', '    <small id="notice"'),
    }
    for key, fragment in fragments.items():
        page = replace(page, f'<!-- include {key} -->', fragment.rstrip())
    if 'fetch(' in page or '<!-- include' in page:
        raise ValueError('Offline assembly error')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'index.html').write_text(page, encoding='utf-8')


def build_scene():
    import numpy as np
    from export_editor import export
    from stage4_predict import CACHE, ROOT, prompts, read, setup

    data, model, _, cache = setup(SCENE)
    features = read(cache/'s0/dual.pt')
    config = prompts(SCENE)
    with (ROOT/SCENE/'pairs.csv').open(newline='') as fp:
        stats = {(r['query'], int(r['source']), r['method']): r for r in csv.DictReader(fp)
                 if r['frame'] == FIRST and r['seed'] == '0' and r['budget'] == 'free'}
    with (ROOT/SCENE/'prompts.csv').open(newline='') as fp:
        details = {(r['query'], int(r['frame'])): r for r in csv.DictReader(fp)}

    # The shared text export normalizes scores by peak. Send zero text channels
    # through that path and add the original, unscaled float32 scores separately.
    n = features.shape[0]
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        file = export(model, features, [], np.empty((n, 0)), Path(tmp)/'scene.js')
        scene = json.loads(file.read_text().removeprefix('window.OVGS=').rstrip(';\n'))
    if len(scene['views']) != 6 or n != 60000:
        raise ValueError('Unexpected scene or training budget')
    for v, view in enumerate(scene['views']):
        view['label'] = f"训练相机 {v}  ·  帧 {int(Path(view['name']).stem[6:])}"
    with np.load(data/'cameras.npz') as cameras:
        idx = int(cameras['test'][0])
        if str(cameras['names'][idx]) != FIRST or idx in model['ids']:
            raise ValueError('Expected the first held-out camera to be frame 1724')
        scene['views'].insert(0, dict(name=FIRST, label='留出相机  ·  帧 1724',
                                      K=cameras['K'][idx].astype('<f4').ravel().tolist(),
                                      w2c=cameras['w2c'][idx].astype('<f4').ravel().tolist()))
    scene.update(name='YCB-V  /  48', examples=[])
    del scene['queries']
    for case, title, query, view in CASES:
        source, x, y = config[str(view)][query]
        names, scores = read(CACHE/SCENE/f'v{view}_s0.pt')
        meta = details[query, view]
        if (source, x, y) != (view, int(meta['x']), int(meta['y'])) or names != list(config[str(view)]):
            raise ValueError('Prompt indices or coordinates do not match the frozen records')
        image = model['names'][source]
        shutil.copyfile(data/'images'/image, OUT/image)
        ex = dict(id=case, title=title, query=query, source=source, image=image, x=x, y=y,
                  support=int(meta['support_views']), methods={})
        for key in METHODS:
            r = stats[query, view, key]
            raw = scores[key][:, names.index(query)].cpu().numpy().astype('<f4')
            if raw.shape != (n,) or not np.isfinite(raw).all():
                raise ValueError('Invalid score field')
            selected = (raw >= .5).astype('uint8')
            if int(selected.sum()) != int(r['selected']):
                raise ValueError(f'Mismatched evaluation count for {case}, {key}')
            ex['methods'][key] = dict(scores=base64.b64encode(raw.tobytes()).decode('ascii'),
                                      selected=int(r['selected']), iou=float(r['iou']), bg=int(r['bg']),
                                      mask_sha256=hashlib.sha256(selected.tobytes()).hexdigest())
            print(query, key, int(selected.sum()), 'IoU', float(r['iou']), 'outside labels', r['bg'])
        scene['examples'].append(ex)
    manifest = {key: scene[key] for key in ('name', 'width', 'height', 'n', 'dim', 'views', 'examples')}
    manifest.update(scene=SCENE, seed=0, held_out=FIRST, threshold=.5)
    with TemporaryDirectory(dir=OUT) as tmp:
        file = Path(tmp)/'scene.js'
        file.write_text('window.OVGS=' + json.dumps(scene, separators=(',', ':'), allow_nan=False) + ';\n')
        file.replace(OUT/'scene.js')
    for example in manifest['examples']:
        for method in example['methods'].values():
            del method['scores']
    (OUT/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    shutil.copyfile(data/'dataset_info.md', OUT/'dataset_info.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html-only', action='store_true')
    args = parser.parse_args()
    if not args.html_only:
        build_scene()
    build_html()
    print(OUT/'index.html')
