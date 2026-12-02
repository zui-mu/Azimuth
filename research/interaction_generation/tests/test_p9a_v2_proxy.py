"""Analytic controls for the research-only P9A-v2 collision proxy."""
from types import SimpleNamespace
import unittest

import torch

from interaction_generation.p9a_v2_proxy import make_proxy, pair_severity, regional_loss


class SelfProxyTest(unittest.TestCase):
    def test_finite_rims_reject_disjoint_triangles_with_crossing_planes(self):
        a = torch.tensor([[[0., 0., 0.], [0., .01, 0.], [.01, 0., 0.]]])
        b = torch.tensor([[[.008, .008, -.008], [.008, .009, .004], [.008, .01, -.006]]])
        self.assertEqual(pair_severity(a, b, 1e-7).item(), 0.)

    def test_crossing_with_no_contained_vertices_has_finite_push_gradient(self):
        a = torch.tensor([[[0., 0., 0.], [0., .025, 0.], [.025, 0., 0.]]])
        b = torch.tensor([[[.007, .006, -.005], [.007, .032, .004], [.007, -.006, .002]]])
        b.requires_grad_()
        severity = pair_severity(a, b, 1e-7)
        self.assertGreater(severity.item(), .002)
        severity.square().sum().backward()
        self.assertTrue(torch.isfinite(b.grad).all())
        self.assertGreater(b.grad.abs().sum().item(), 0.)
        self.assertTrue(torch.equal(severity, pair_severity(b.detach(), a, 1e-7)))

    def test_one_blocker_is_not_diluted_and_pair_regions_remain_separate(self):
        values = torch.tensor([.008, .006, .005, *[0.]*40])
        labels = torch.tensor([0, 0, 1, *[1]*40])
        loss, peaks = regional_loss(values, labels, torch.tensor([.001, .002]))
        torch.testing.assert_close(peaks, torch.tensor([.008, .005]))
        torch.testing.assert_close(loss, torch.tensor(.000058))

    def test_proxy_is_rigid_invariant_and_keeps_mesh_rest_pairs_out_of_loss(self):
        first = torch.tensor([[0., 0., 0.], [0., .025, 0.], [.025, 0., 0.]])
        second = torch.tensor([[.007, .006, -.005], [.007, .032, .004], [.007, -.006, .002]])
        joined = torch.cat((first, second))
        weights = torch.nn.functional.one_hot(torch.tensor([0, 0, 0, 1, 1, 1]), 55).float()
        model = SimpleNamespace(faces=[[0, 1, 2], [3, 4, 5]], weights=weights,
                                template=torch.cat((first, second + torch.tensor([.05, 0., 0.]))))
        proxy = make_proxy(model, {"proxy": {"block_faces": 2}})
        original, evidence = proxy(joined, None)
        translated, shifted = proxy(joined + torch.tensor([.3, .4, .7]), None)
        self.assertEqual(evidence["counts"].sum().item(), 1)
        self.assertGreater(original.item(), 0.)
        torch.testing.assert_close(original, translated, atol=2.e-6, rtol=2.e-5)
        self.assertTrue(torch.equal(evidence["counts"], shifted["counts"]))
        model.template = joined
        rest_proxy = make_proxy(model, {"proxy": {"block_faces": 2}})
        self.assertEqual(rest_proxy(joined, None)[0].item(), 0.)


