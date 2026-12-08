import unittest

import numpy as np
import torch

from ..geometry.wholebody_parts import joint_parts, match_parts
from .wholebody_parts import PartWholeBodyNet
from .wholebody import bounded_pose


class WholeBodyPartTests(unittest.TestCase):
    def test_anatomical_sides_and_cutoffs(self):
        labels = joint_parts()
        self.assertEqual(labels[[0,16,17,7,8,25,40]].tolist(),[0,1,2,3,4,1,2])
        y = np.arange(12)
        a = np.column_stack((np.full(12,10),y))
        b = a + [3,0]
        result, pairs = match_parts(a,b,np.ones(12,dtype=int),np.ones(2))
        np.testing.assert_allclose(result[1,[0,2,5,7]],[3.,3.,12.,1.])
        self.assertFalse(result[2].any())
        failed,_ = match_parts(a,b+[40,0],np.ones(12,dtype=int),np.ones(2))
        self.assertFalse(failed.any())

    def test_zero_network_and_bounds(self):
        model = PartWholeBodyNet([0]*54).eval()
        sample = dict(q=torch.randn(55,3),t=torch.randn(3),nodes=torch.randn(22,21),
                      views=torch.rand(3,22,8),valid=torch.ones(3,22,dtype=torch.bool),
                      part_contour=torch.rand(3,5,8),points=torch.randn(22,3),
                      support=torch.ones(22,dtype=torch.bool),distal=torch.ones(4,dtype=torch.bool))
        model_q,t,delta = model(sample)
        torch.testing.assert_close(sample["q"],model_q,atol=0,rtol=0)
        torch.testing.assert_close(sample["t"],t,atol=0,rtol=0)
        self.assertFalse(delta.any())
        q,t,delta = bounded_pose(sample["q"],sample["t"],torch.full((3,),50.),torch.full((22,3),50.),
                                 torch.arange(22)>0)
        self.assertLessEqual(float((t-sample["t"]).norm()),.080001)
        self.assertLessEqual(float(delta.norm(dim=-1).max()),np.deg2rad(15.0001))
        torch.testing.assert_close(q[0],sample["q"][0],atol=0,rtol=0)

