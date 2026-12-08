import unittest

import torch

from .distal_supervision import DistalModel, supervised_loss, surface_height


class DistalSupervisionTests(unittest.TestCase):
    def test_surface_height_is_local_and_keeps_explicit_air(self):
        points=torch.tensor([[.1,.2,-.08],[.2,.3,.02],[.2,.3,-.09]])
        normal=torch.tensor([0.,0.,1.])
        plane=torch.zeros(3)
        adjusted=surface_height(points,plane,normal,torch.tensor([0.,.04,-.09]))
        torch.testing.assert_close(adjusted[:,2],torch.tensor([0.,.04,-.09]))
        torch.testing.assert_close(adjusted[:,:2],points[:,:2])

    def test_masked_support_has_zero_supervision_and_valid_heads_grad(self):
        model=DistalModel(6)
        x=torch.ones((2,6))
        offsets,dirs,logits=model(x)
        loss=supervised_loss((offsets,dirs,logits),torch.ones_like(offsets)*.03,
            torch.tensor([[1.,0.,0.],[0.,1.,0.]]),torch.tensor([1.,0.]),
            torch.ones_like(offsets,dtype=torch.bool),torch.ones(2,dtype=torch.bool),
            torch.tensor([True,False]))
        logits.retain_grad()
        loss.backward()
        self.assertEqual(logits.grad[1],0.)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
