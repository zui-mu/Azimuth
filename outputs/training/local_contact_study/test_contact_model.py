"""Verify frame-relative geometry, target masking and the A–D ablation gates."""
import unittest

import torch

from contact_model import append_geometry, local_geometry, contact_loss, ContactHead, INPUT_WIDTH


def furniture(crossbar):
    return dict(floor_z=-.4, seat_contact=dict(x=[-.4,.4],y=[-.3,.2],z=0.),
                collision_boxes=[dict(name="seat",min=[-.4,-.3,-.03],max=[.4,.2,0.]),
                                 dict(name="brace",min=[-.3,crossbar-.02,-.25],max=[.3,crossbar+.02,-.18])])


class ContactTests(unittest.TestCase):
    def test_identity_geometry_is_not_only_the_old_seat_summary(self):
        rgb = torch.randn(2, 3, INPUT_WIDTH)
        near = append_geometry(rgb, furniture(.25))
        far = append_geometry(rgb, furniture(-.25))
        torch.testing.assert_close(near[..., :INPUT_WIDTH], far[..., :INPUT_WIDTH], rtol=0, atol=0)
        point = torch.tensor([[[.0,.25,-.20]]]).expand(2, 10, 3)
        n = local_geometry(point, near[:, 0, INPUT_WIDTH:])
        f = local_geometry(point, far[:, 0, INPUT_WIDTH:])
        self.assertLess(float(n[0, 0, 4]),0.)
        self.assertGreater(float(f[0, 0, 4]),0.)
        torch.testing.assert_close(n[...,:4], f[...,:4])

    def test_zero_initial_pose_and_contact_feedback_gradient(self):
        torch.manual_seed(12)
        head = ContactHead(16, 30)
        source = torch.randn(2,16)
        anchors = torch.randn(2,6,3)
        result, _, _ = head(source, anchors, True)
        self.assertEqual(int(result.count_nonzero()), 0)
        with torch.no_grad():
            head.pose.weight.fill_(.1)
        r, _, _ = head(source, anchors, False)
        (_, output) = torch.autograd.grad(r.square().sum(), (head.pose.weight,head.state.weight), allow_unused=True)
        self.assertIsNone(output)
        r, _, _ = head(source, anchors, True)
        (_, output) = torch.autograd.grad(r.square().sum(), (head.pose.weight,head.state.weight), allow_unused=True)
        self.assertGreater(float(output.abs().sum()),0.)

    def test_masked_regions_receive_no_supervision(self):
        logits = torch.zeros(1,4,requires_grad=True)
        anchors = torch.zeros(1,6,3,requires_grad=True)
        flags=torch.tensor([[1.,0.,1.,0.]])
        mask=torch.tensor([[True,True,False,False]])
        anchor_mask=torch.tensor([[True,False,False,False,False,False]])
        contact_loss(logits, anchors, (flags,mask,torch.ones_like(anchors),anchor_mask)).backward()
        self.assertGreater(float(logits.grad[0,:2].abs().sum()),0.)
        self.assertTrue(torch.equal(logits.grad[0,2:], torch.zeros(2)))
        self.assertTrue(torch.equal(anchors.grad[0,1:], torch.zeros(5,3)))


if __name__ == "__main__":
    unittest.main()

