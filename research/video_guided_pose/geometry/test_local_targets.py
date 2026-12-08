import unittest

import torch

from .local_targets import DistalTargets, surface_sites


class LocalTargetTests(unittest.TestCase):
    def test_training_label_geometry_and_shared_mask_reach_gradient(self):
        vertices=torch.zeros((28,3),dtype=torch.float32)
        vertices[:7,2]=torch.arange(7.)
        vertices[20:23]=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        vertices[24:27]=vertices[20:23]
        joints=torch.zeros((55,3))
        joints[21]=torch.tensor([3.,4.,5.])
        feet=[torch.arange(7)]*4
        patches=torch.tensor([[[20],[21],[22]],[[24],[25],[26]]])
        s=surface_sites(vertices,joints,feet,patches)
        self.assertEqual(s["foot_xyz_m"][0,2].item(),2.5)
        torch.testing.assert_close(s["hand_xyz_m"][1,0],joints[21])
        self.assertEqual(s["palm_normal"][:,2].tolist(),[-1.,1.])
        class Mapping:
            vertex_indices=torch.arange(28)
            def sites(self,v,j):
                return surface_sites(v,j,feet,patches)
        evidence={**s,"foot_confidence":torch.zeros(4),"hand_confidence":torch.zeros((2,4)),
                  "palm_normal_confidence":torch.zeros(2)}
        evidence["hand_confidence"][1,0]=1.
        evidence["hand_xyz_m"]=evidence["hand_xyz_m"]+0.02
        targets=DistalTargets(Mapping(),evidence)
        j=joints.clone().requires_grad_()
        targets.loss(vertices,j).backward()
        self.assertGreater(j.grad[21].norm().item(),0)
        self.assertEqual(j.grad[20].norm().item(),0)
