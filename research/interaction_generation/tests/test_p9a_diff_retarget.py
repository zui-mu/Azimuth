"""Analytic controls for the opt-in differentiable SDF probe."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from interaction_generation.body import load_shape_pose, save_shape_pose
from interaction_generation.p9a_diff_retarget import planted_seed, sample_sdf, separated_cad_loss


class DifferentialRetargetTest(unittest.TestCase):
    def test_sdf_metric_xyz_gradient_points_outward(self):
        # Store z, y, x with a signed planar field at x=0.002 m.
        x = torch.tensor([-.002, 0., .002])
        field = x.expand(4, 5, 3).contiguous()[None, None]
        origin = torch.zeros(3)
        last = torch.tensor([.004, .008, .006])
        points = torch.tensor([[.001, .0027, .0031], [.003, .0054, .0011]], requires_grad=True)
        signed = sample_sdf(field, points, origin, last)
        torch.testing.assert_close(signed, torch.tensor([-.001, .001]))
        signed.sum().backward()
        torch.testing.assert_close(points.grad, torch.tensor([[1., 0., 0.], [1., 0., 0.]]), atol=1e-6, rtol=1e-6)

    def test_contact_and_noncontact_margins_have_separate_gradients(self):
        values = torch.tensor([.0007, .0007, -.0007, .003], requires_grad=True)
        mask = torch.tensor([True, False, True, True])
        margin = torch.full_like(values, .0015)
        noncontact, contact = separated_cad_loss(values, mask, margin, .002)
        n_grad = torch.autograd.grad(noncontact, values, retain_graph=True)[0]
        c_grad = torch.autograd.grad(contact, values)[0]
        self.assertTrue(torch.equal(n_grad[mask], torch.zeros(3)))
        self.assertLess(n_grad[1], 0.)
        self.assertEqual(c_grad[0].item(), 0.)
        self.assertEqual(c_grad[1].item(), 0.)
        self.assertLess(c_grad[2], 0.)
        self.assertGreater(c_grad[3], 0.)

    def test_sealed_intent_cannot_be_opened_by_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            sample = Path(folder) / "intent.json"
            sample.write_text('{"example":"decoy"}', encoding="utf-8")
            code = """
from pathlib import Path
import sys
from interaction_generation.p9a_diff_retarget import install_intent_read_guard
install_intent_read_guard()
try:
    Path(sys.argv[1]).read_text(encoding="utf-8")
except PermissionError:
    sys.exit(0)
sys.exit(1)
"""
            run = subprocess.run([sys.executable, "-B", "-c", code, str(sample)],
                                 capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_horizontal_backoff_still_plants_both_soles(self):
        class Body:
            model_to_chair = torch.eye(3)

            def __call__(self, pose, translation):
                verts = translation + torch.tensor([[0., 0., .02], [0., 0., .0205]])
                return verts, torch.zeros(55, 3)

        for back_m in (0., .1, .18, .24):
            with self.subTest(back_m=back_m):
                pose, t = planted_seed(Body(), torch.zeros(55, 3), torch.zeros(3),
                                       ([0], [1]), back_m, .0005)
                verts, _ = Body()(pose, t)
                torch.testing.assert_close(t[1], torch.tensor(-back_m))
                torch.testing.assert_close(verts[:, 2], torch.tensor([.0005, .001]))

    def test_native_pose_roundtrip_preserves_parameter_bytes(self):
        q = np.linspace(-.03, .04, 55 * 3, dtype=np.float32).reshape(55, 3)
        t = np.array([.021, .034, -.285], np.float32)
        betas = np.arange(10, dtype=np.float32) * .01
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pose.npz"
            save_shape_pose(path, q, t, betas)
            restored = load_shape_pose(path)
        self.assertEqual([part.tobytes() for part in (q, t, betas)],
                         [part.tobytes() for part in restored])


class DifferentialRetargetV2Test(unittest.TestCase):
    @staticmethod
    def _plane(points, axis, signed_distance, contacts):
        from interaction_generation.p9a_v2_energy import plane_terms

        frame = torch.eye(3, dtype=points.dtype)
        return plane_terms(
            points, signed_distance, torch.full_like(signed_distance, .0017),
            torch.zeros(1, 3, dtype=points.dtype), frame[axis][None],
            frame[[i for i in range(3) if i != axis]][None],
            points.new_tensor([[[1., 0., .1], [-1., 0., .1],
                                [0., 1., .1], [0., -1., .1]]]),
            contacts[None], torch.tensor([False]),
            edge=.002, inset=.006, contact_lo=.0005, contact_hi=.0045,
            center=.0025, center_weight=.05, coverage_lo=-1e-7, coverage_hi=.01,
        )

    def test_finite_outward_barrier_survives_midline_and_backside(self):
        for axis in (1, 2):
            with self.subTest(normal_axis=axis):
                points = torch.zeros(3, 3)
                points[:, axis] = torch.tensor([-.0245, -.060, -.060])
                points[2, 0] = .12
                points.requires_grad_()
                # Negative near the slab's medial axis, positive behind its far side.
                signed = torch.tensor([-.0245, .011, .011])
                terms = self._plane(points, axis, signed, torch.zeros(3, dtype=torch.bool))
                force = -torch.autograd.grad(terms["cad_squared"].sum(), points)[0]
                self.assertTrue((force[:2, axis] > 0).all())
                expected = torch.zeros_like(force)
                expected[:2, axis] = force[:2, axis]
                torch.testing.assert_close(force, expected)
                self.assertEqual(terms["cad_squared"][2].item(), 0.)

    def test_registered_contact_has_no_body_margin_repulsion(self):
        points = torch.tensor([[0., 0., .001], [0., 0., .0045], [0., 0., .010]],
                              requires_grad=True)
        terms = self._plane(points, 2, points[:, 2], torch.ones(3, dtype=torch.bool))
        self.assertTrue(torch.equal(terms["cad_squared"], torch.zeros(3)))
        attractive = terms["contact_squared"].sum()
        force = -torch.autograd.grad(attractive, points)[0]
        self.assertLess(force[-1, 2], 0.)

    def test_v2_lean_reads_neck_and_hips_instead_of_arms(self):
        from interaction_generation.p9a_v2_angles import frozen_lean_deg

        joints = torch.zeros((55, 3), dtype=torch.float64)
        joints[1, 0] = -.15
        joints[2, 0] = .15
        joints[12] = torch.tensor([0., .3, .4], dtype=joints.dtype)
        expected = joints.new_tensor(np.rad2deg(np.arctan2(.3, .4)))
        torch.testing.assert_close(frozen_lean_deg(joints), expected, atol=.01, rtol=0.)
        joints[16:22, 1:] = 3.
        yaw = joints.new_tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        torch.testing.assert_close(frozen_lean_deg(joints @ yaw.T + 2.), expected, atol=.01, rtol=0.)

    def test_v2_runtime_rejects_unallowlisted_label_fields(self):
        from interaction_generation.p9a_v2_gpu import load_input

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runtime.npz"
            np.savez(path, intent_lean_deg=np.float32(19.))
            with self.assertRaisesRegex(ValueError, "closed P9A-v2 runtime contract"):
                load_input(path, 5e-5)
