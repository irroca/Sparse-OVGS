import sys
import unittest
from pathlib import Path
import itertools

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from consensus import agreement, methods, combine, subset_features, topk
from transfer import pixel_ap
from area_check import at_area, exchange
from resplit import draw
from anchor import anchors
from candidate_diagnostic import rank_candidates


class StageTwo(unittest.TestCase):
    def test_top_ties(self):
        masks = np.eye(3,dtype=bool)[:,None,:]
        vote, _, idx = topk(dict(masks=masks, feat=np.ones((3,2))),np.ones((2,2)))
        self.assertEqual(idx.tolist(), [[0,1,2]]*2)
        self.assertTrue(np.array_equal(vote[0], np.tile(np.eye(3),(1,2))))
        self.assertEqual(rank_candidates([.9,.8,.8],[0,.7,.7])['oracle_top3_rank'],2)

    def test_leave_one_out(self):
        n = torch.tensor([[[[1.,0.,0.]], [[0.,1.,0.]]],[[[0.,1.,0.]],[[1.,0.,0.]]]])
        d = torch.ones(2,2,1)
        j = agreement(n,d)
        torch.testing.assert_close(j[:,0],torch.tensor([[0.,1.,0.]]*2))
        # A changed top-1 in this view cannot affect its own other candidates.
        n[0,:,:,0]=0
        self.assertEqual(agreement(n,d)[0,0,1].item(),1.)

    def test_disjoint_fallback(self):
        d = torch.eye(3).unsqueeze(-1)
        n = d[...,None]*torch.rand(3,3,2,3)
        sim = torch.rand(3,2,3).sort(descending=True).values
        feats,meta = methods(n,d,sim)
        self.assertEqual(meta['agreement'].sum().item(),0.)
        torch.testing.assert_close(feats['confidence'],feats['joint'])

    def test_subset_batched(self):
        rng = torch.Generator().manual_seed(19)
        n = torch.rand(5,4,3,generator=rng)
        d = torch.ones(5,4,1)
        s = torch.rand(5,3,generator=rng)*.05
        sets = list(itertools.combinations(range(5),3))
        actual = subset_features(n,d,s,sets,True)
        for row,b in zip(actual,sets):
            ids = list(b)
            w = ((s[ids]-s[ids].amax(0))/.03).exp()
            torch.testing.assert_close(row,combine(n[ids],d[ids],w))

    def test_protection(self):
        n = torch.tensor([[[[1.,0.,0.]],[[0.,1.,0.]]],[[[0.,1.,0.]],[[1.,0.,0.]]]])
        d = torch.ones(2,2,1)
        s = torch.tensor([[[.5,.49,.47]],[[.3,.21,.11]]])
        f,meta = methods(n,d,s)
        a = list(anchors(n,d,s,meta))
        self.assertEqual(meta['rank'].tolist(),[[1],[0]])
        torch.testing.assert_close(a[0],f['joint'])
        torch.testing.assert_close(a[1],f['weighted'])
        torch.testing.assert_close(a[2],a[0])

    def test_ap_ties(self):
        gt = np.array([True,False,True,False])
        self.assertAlmostEqual(pixel_ap(np.ones(4),gt),.5)
        self.assertAlmostEqual(pixel_ap(gt.astype(float),gt),1.)
        self.assertAlmostEqual(pixel_ap(np.array([3.,2.,1.,0.]),gt),.5+1/3)
        self.assertAlmostEqual(pixel_ap(np.ones(4),~np.ones(4,bool)),0.)

    def test_fixed_area(self):
        gt=np.array([[True,False],[True,False]])
        c=np.array([[.1,.9],[.2,.9]])
        j=np.array([[.9,.2],[.7,.3]])
        row=exchange(c,j,gt)
        self.assertEqual((row['ranking'],row['area']),(1.,0.))
        row=exchange(j,j*.1,gt)
        self.assertEqual((row['ranking'],row['area']),(0.,-1.))
        mask,tie=at_area(np.zeros((2,2)),1)
        self.assertTrue(tie and mask[0,0] and mask.sum()==1)

    def test_new_split(self):
        names = [f'frame_{i:05}.png' for i in range(180)]
        old,test = np.arange(10,130,10), np.array([2,57,151])
        selected = draw(names,old,test)
        np.testing.assert_array_equal(selected,draw(names,old,test))
        self.assertEqual(len(set(selected)),12)
        self.assertTrue(np.all(abs(selected[:,None]-np.r_[old,test])>2))


if __name__=='__main__':
    unittest.main()
