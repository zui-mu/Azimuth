import unittest

import numpy as np
import torch

from visible_probe import (
    VisualEvidence,
    line_of_sight,
    observation_inputs,
    visual_features,
)


class VisibleProbeTest(unittest.TestCase):
    def test_own_skin_does_not_hide_joint_but_other_limb_or_furniture_does(self):
        origins = np.array([[0., 0., 0.]])
        target = np.array([[0., 0., 2.]])
        front = np.array([[[-1., -1., 1.95], [1., -1., 1.95], [0., 1., 1.95]]])
        wall = [([-1., -1., 1.], [1., 1., 1.10])]
        self.assertTrue(line_of_sight(origins, target, front, [[True]], [.10], [])[0, 0])
        self.assertFalse(line_of_sight(origins, target, front, [[False]], [.10], [])[0, 0])
        self.assertFalse(line_of_sight(origins, target, front, [[True]], [.10], wall)[0, 0])

        distant = front.copy()
        distant[..., 2] = 1.70
        self.assertFalse(line_of_sight(origins, target, distant, [[True]], [.10], [])[0, 0])

    def test_paired_intervention_changes_locations_with_same_weights(self):
        camera = torch.tensor([[
            [1.,0.,0.,0.,1.,0.,0.,0.,1., .2,0.,1.,1.,1.,.5,.5],
            [1.,0.,0.,0.,1.,0.,0.,0.,1.,-.2,0.,1.,1.,1.,.5,.5],
            [1.,0.,0.,0.,1.,0.,0.,0.,1., 0.,0.,1.,1.,1.,.5,.5],
        ]])
        shape = (1, 3, 10)
        true_xy = torch.full((*shape, 2), .5)
        true_xy[:, 0, :, 0] = .60
        true_xy[:, 1, :, 0] = .40
        pred_xy = true_xy + .02
        framed = torch.ones(shape, dtype=torch.bool)
        visible = framed.clone()
        visible[:, 2, :] = False
        confidence = torch.ones(shape)
        confidence[:, 1, 0] = .10
        evidence = VisualEvidence(camera, pred_xy, confidence, true_xy, visible, framed, torch.zeros(1, 10, 3))
        observed, pred_weights = observation_inputs(evidence, "predicted")
        truth, ref_weights = observation_inputs(evidence, "reference")

        torch.testing.assert_close(pred_weights, ref_weights)
        self.assertEqual(int(ref_weights.sum()), 19)
        self.assertTrue(torch.equal(truth, true_xy))
        self.assertTrue(torch.equal(observed, pred_xy))
        first = visual_features(evidence, "predicted")
        second = visual_features(evidence, "reference")
        self.assertEqual(tuple(first.shape), (1, 40))
        torch.testing.assert_close(first[..., 30:], second[..., 30:])
        self.assertFalse(torch.equal(first[..., :30], second[..., :30]))


if __name__ == "__main__":
    unittest.main()
