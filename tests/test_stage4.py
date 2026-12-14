"""Independent checks on scale, camera exclusion, soft evidence and AP ties."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from support import direct,spatial,support,methods,select
from stage4_eval import average_precision
from transfer import pixel_ap
from condition import conditioned


class TestPropagation(unittest.TestCase):
    def test_no_signal(self):
        xyz = torch.randn(20,3)
        g,r = spatial(xyz,torch.zeros(20,2))
        self.assertEqual(g.count_nonzero(),0)
        self.assertEqual(direct(torch.zeros(20,2),torch.zeros(20,2)).count_nonzero(),0)

    def test_radius_and_invariance(self):
        xyz = torch.tensor([[-1.,0,0],[1.,0,0],[4.,0,0]])
        n = torch.tensor([[3.],[3.],[0.]])
        g,r = spatial(xyz,n)
        torch.testing.assert_close(r,torch.ones(1))
        torch.testing.assert_close(g[:,0],torch.tensor([1.,1.,.25]))
        changed,_ = spatial(xyz[:,[1,0,2]]*7+12,n)
        torch.testing.assert_close(changed,g)

    def test_exclude_self_and_no_overlap(self):
        d = torch.ones(6,2)
        n = d.clone()
        bank = [(n[:,:1],d[:,:1]),(n[:,1:]*0,d[:,1:])]
        e,matched = support(n,d,[0,1],bank)
        self.assertTrue((e[:,0]==0).all())
        torch.testing.assert_close(e[:,1],torch.ones(6)*6/13)
        self.assertEqual(matched[0,0,0],0)
        self.assertEqual(matched[1,1,0],0)
        self.assertEqual(support(n,d,[0,1],[])[0].count_nonzero(),0)

    def test_unseen_target_with_matching_view(self):
        d = torch.tensor([[1.],[1.],[0.],[0.]])
        n = d.clone()
        vote = torch.tensor([[1.,0.],[1.,0.],[1.,0.],[0.,1.]])
        e,_ = support(n,d,[1],[(vote,torch.ones_like(d))])
        self.assertGreater(e[2,0],0)
        self.assertEqual(e[3,0],0)

    def test_budget_and_monotonicity(self):
        from edit_budget import at_count
        gen = torch.Generator().manual_seed(42)
        rnd = lambda *shape:torch.rand(*shape,generator=gen)
        xyz = rnd(100,3)
        n,d = rnd(100,2),torch.ones(100,2)
        z = torch.nn.functional.normalize(rnd(100,4),dim=1)
        p,b = conditioned(z,n,d)
        g,_ = spatial(xyz,n)
        bank = [(n,d[:,:1]),(n.flip(1),d[:,:1])]
        e,_ = support(n,d,[0,1],bank)
        scores = methods(n,d,p,b,g,e)
        self.assertTrue((scores['spatial']<=scores['dual']).all())
        self.assertTrue((scores['supported']>=scores['spatial']-1e-6).all())
        for key in ('dual','spatial','supported'):
            torch.testing.assert_close(scores[key],select(z,xyz,n,d,[0,1],bank,key))
            for ref in ('dual','direct'):
                sel,ties = at_count(scores[key],scores[ref])
                torch.testing.assert_close(sel.sum(0).long(),(scores[ref]>=.5).sum(0))

    def test_ap_merged_ties(self):
        rng = np.random.default_rng(42)
        x = rng.integers(0,4,size=(25,25,6)).astype(np.float32)
        x[...,0]=0
        y = rng.random(x.shape)>.8
        a = average_precision(torch.from_numpy(x),torch.from_numpy(y))
        expected = [pixel_ap(x[...,j],y[...,j]) for j in range(x.shape[-1])]
        np.testing.assert_allclose(a.numpy(),expected,atol=1e-12)

if __name__=='__main__':
    unittest.main()
