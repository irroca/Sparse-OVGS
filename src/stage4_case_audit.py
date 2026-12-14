"""Local post-hoc source-mask check on four illustrations. Never used in prediction."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZipFile
from io import BytesIO

import numpy as np
from PIL import Image
import prepare_external as dev
import prepare_stage4 as valid
import prepare_stage4_test as test

ROOT = Path('results/stage4')


def main():
    ids = {**dev.QUERIES,**valid.TARGETS,**test.TARGETS}
    cases = ROOT/'cases'
    with (cases/'cases.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['method']=='supported']
    results = []
    with TemporaryFile() as source:
        for name,(start,_,digest) in {**dev.PARTS,**valid.RANGES,'ycbv-test':test.TEST_RANGE}.items():
            if name.endswith('.zip'):
                continue
            from hashlib import sha256
            block = (Path('.research')/('stage3' if name in dev.PARTS else 'stage4')/name).read_bytes()
            assert sha256(block).hexdigest()==digest
            source.seek(start)
            source.write(block)
        with ZipFile(source) as archive:
            for row in rows:
                sid = int(row['scene'][-2:])
                root = Path('data')/('stage3' if sid<=49 else 'stage4')/row['scene']
                with np.load(root/'cameras.npz') as cams:
                    idx = int(row['source'])
                    assert idx in cams['train']
                    frame = int(Path(cams['names'][idx]).stem.split('_')[-1])
                base = f'test/{sid:06d}/'
                labels = json.loads(archive.read(base+'scene_gt.json'))[str(frame)]
                j, = [k for k,obj in enumerate(labels) if ids[sid][obj['obj_id']]==row['query']]
                raw = archive.read(base+f'mask_visib/{frame:06d}_{j:06d}.png')
                with Image.open(BytesIO(raw)) as image:
                    target = np.asarray(image.resize((504,378),Image.Resampling.NEAREST))>0
                with np.load(cases/(row['case']+'.npz')) as a:
                    sam = a['mask']
                inter = int((target&sam).sum())
                results.append(dict(case=row['case'],scene=sid,source=idx,frame=frame,query=row['query'],
                       target=int(target.sum()),sam=int(sam.sum()),intersection=inter,
                       input_iou=inter/int((target|sam).sum()),input_recall=inter/int(target.sum())))
                print(results[-1])
    with (cases/'source_audit.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__=='__main__':
    main()
