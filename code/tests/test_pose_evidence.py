import unittest
import numpy as np
import torch

from azimuth.body import BodyModel
from azimuth.pose_evidence import direction_error_deg


class PoseEvidenceTests(unittest.TestCase):
    def test_direction_error_is_in_degrees(self):
        self.assertAlmostEqual(direction_error_deg([0,1,0], [0,1,0]), 0.)
        self.assertAlmostEqual(direction_error_deg([0,1,0], [0,0,1]), 90.)
        self.assertAlmostEqual(direction_error_deg([0,1,0], [0,-1,0]), 180.)

    def test_head_vertex_subset_matches_full_forward(self):
        body = BodyModel.__new__(BodyModel)
        torch.nn.Module.__init__(body)
        body.parents = (0,) * 54
        body.register_buffer("joint_offsets", torch.zeros(54,3))
        body.register_buffer("rest_joints", torch.zeros(55,3))
        body.register_buffer("template", torch.tensor([[1.,2.,3.], [0.,-1.,1.], [4.,0.,3.]]))
        body.register_buffer("pose_basis", torch.arange(9*486).reshape(9,486).float()*0.000001)
        body.register_buffer("weights", torch.nn.functional.one_hot(torch.tensor([0,15,1]),55).float())
        body.register_buffer("model_to_chair", torch.eye(3))
        pose, transl = torch.zeros(55,3), torch.tensor([-.2,0.,.1])
        pose[15,0] = .25
        pose.requires_grad_()
        all_vertices, _ = body(pose, transl)
        subset, _ = body(pose, transl, vertex_indices=torch.tensor([2,1]))
        torch.testing.assert_close(subset, all_vertices[[2,1]])
        subset.square().sum().backward()
        self.assertTrue(torch.isfinite(pose.grad).all())
        self.assertGreater(abs(pose.grad[15]).sum().item(), 0.)
