from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from condition import conditioned
from edit_budget import at_count
from instance import groups, objective
from stage3 import propagate


class InstanceTests(unittest.TestCase):
    def test_parts_before_whole(self):
        mask=np.array([[1,1,1,1,1,0],[1,0,0,1,0,0],[1,0,0,0,0,0]],bool)
        self.assertEqual([x.tolist() for x in groups(mask,2)],[[0,3],[1,2,4]])

    def test_separation_and_direct_supervision(self):
        pixels=torch.tensor([[[1.,0.],[1.,0.]],[[0.,1.],[0.,1.]]],requires_grad=True)
        single=torch.tensor([[[.1,1.]]],requires_grad=True)
        low = objective(pixels)[0]
        high = objective(pixels[:1].expand(2,-1,-1))[0]
        self.assertLess(low.item(),high.item())
        loss,pull,nce=objective(pixels,True,single=single,classes=torch.tensor([0]))
        torch.testing.assert_close(loss,pull+nce)
        loss.backward()
        self.assertGreater(float(single.grad.norm()),0.)
        self.assertGreater(float(pixels.grad.norm()),0.)

    def test_missing_and_unseen(self):
        z=torch.tensor([[1.,0.],[0.,1.],[1.,0.],[0.,0.]])
        d=torch.tensor([[4.],[4.],[0.],[0.]])
        n=torch.tensor([[4.],[0.],[0.],[0.]])
        prior,refined=conditioned(z,n,d)
        self.assertGreater(float(refined[2]),.9)
        self.assertEqual(float(refined[3]),0.)
        self.assertLess(float(refined[1]),.1)
        self.assertEqual(float(conditioned(z,n*0,d)[1].sum()),0.)
        self.assertEqual(float(propagate(z,n*0).sum()),0.)
        q=conditioned(z,torch.cat([n,d-n],1),d.expand(-1,2))[1]
        torch.testing.assert_close(q[:,0],refined[:,0])
        self.assertTrue(torch.isfinite(q).all())

    def test_lower_confidence_moves_further(self):
        z=torch.tensor([[1.,0.],[0.,1.],[1.,0.]])
        n=torch.tensor([[3.],[0.],[0.]])
        d=torch.tensor([[3.],[3.],[.1]])
        p,r=conditioned(z,n,d)
        torch.testing.assert_close(r*(d+1),n+p)
        self.assertGreater(float(r[-1]),.5)

    def test_fixed_number_and_tie(self):
        s=torch.tensor([[.6,.6],[.4,.6],[.4,.9],[.4,.2]])
        b=torch.tensor([[.7,0.],[.6,0.],[.1,0.],[.2,0.]])
        x,tied=at_count(s,b)
        self.assertEqual(tied.tolist(),[True,False])
        self.assertEqual(x[:,0].tolist(),[1,1,0,0])
        self.assertEqual(x[:,1].sum().item(),0)


if __name__=='__main__':
    unittest.main()
