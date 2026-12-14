"""Run from project root using python -m unittest discover -s tests -v."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from prepare import split
from vggt_geometry import align, lift
from evaluate import fuse
from metrics import measure, annotations
from regions import _select


class Invariants(unittest.TestCase):
    def test_split(self):
        names = [f'frame_{n:05}.jpg' for n in range(100)]
        train, test = split(names, [names[4], names[69]])
        self.assertEqual(len(set(train)), 12)
        self.assertGreater(abs(train[:, None]-test).min(), 2)
        np.testing.assert_array_equal(train, split(names, [names[4], names[69]])[0])

    def test_scale(self):
        a = np.repeat(np.eye(4)[None], 4, 0)
        a[:,0,3] = np.arange(4)
        b = a.copy()
        b[:,0,3] = 2*a[:,0,3] - 1
        aligned, info = align(a, b)
        np.testing.assert_allclose(aligned, b)
        self.assertAlmostEqual(info['scale'], 2)

    def test_pixel_centers(self):
        p = lift(np.zeros((1,1,2,3), dtype=np.uint8),[13],np.eye(3)[None],np.eye(4)[None],
                 np.ones((1,1,2))*2, np.ones((1,1,2)),0,2,123)
        np.testing.assert_allclose(p['xyz'],[[1,1,2],[3,1,2]])
        self.assertEqual(p['source'].tolist(), [13,13])

    def test_visibility_and_no_support(self):
        num = torch.tensor([[[.9],[0]],[[0],[0]]])
        den = torch.tensor([[[.9],[0]],[[.1],[0]]])
        torch.testing.assert_close(fuse(num,den,'visibility'),torch.tensor([[.9],[0]]))
        torch.testing.assert_close(fuse(num,den,'equal'),torch.tensor([[.5],[0]]))
        torch.testing.assert_close(fuse(num*3,den*3,'visibility'),fuse(num,den,'visibility'))

    def test_duplicates(self):
        x = np.eye(18,dtype=bool)
        r = dict(segmentation=x,predicted_iou=.87,stability_score=.98)
        m,_ = _select([r,r],x.shape,100)
        self.assertEqual(m.shape,(1,18,18))

    def test_union_and_flat_peak(self):
        objs = [dict(category='a', segmentation=[[x,1],[x+1,1],[x+1,2],[x,2]],
                     bbox=[x,1,x+2,3]) for x in (1,6)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'t.json'
            path.write_text(json.dumps(dict(info=dict(width=10,height=5), objects=objs)))
            m,b = annotations(path,10,5)['a']
        self.assertEqual(m.sum(),8)
        self.assertEqual(measure(m.astype(float),m,b)['iou'],1)
        self.assertEqual(measure(np.zeros_like(m,float),m,b)['hit_box'],0)
        self.assertEqual(measure(np.ones_like(m,float),m,b)['hit_mask'],0)


if __name__=='__main__':
    unittest.main()
