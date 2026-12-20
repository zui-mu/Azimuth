"""R4-E.1 negative controls. No detector, reference mesh or optimizer."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from azimuth.human.pose import BodyPose
from azimuth.human.serialization import save_pose_archive
from azimuth.verification import environment as env
from azimuth.verification.mesh import component_metrics
from azimuth.pipeline import verify_pose


BOX = dict(name="block", min=[-.01, -.01, -.01], max=[.01, .01, .01])


class EnvironmentTests(unittest.TestCase):
    def test_required(self):
        for checks in ({}, {"ground": {"status": "PASS"}}):
            self.assertEqual(env.verdict("expanded/1", checks), "NOT_CHECKED")
        with self.assertRaises(ValueError):
            env.verdict("unregistered", {})
        self.assertEqual(env.verdict("cad/1", {"ground": {"status": "FAIL"}}), "FAIL")
        self.assertEqual(env.verdict("cad/1", {"ground": {"status": "PASS"},
                                              "cad": {"status": "UNCERTAIN"}}), "UNCERTAIN")

    def test_ground(self):
        for value, expected in ((-.099, "PASS"), (-.1, "PASS"), (-.100213, "FAIL")):
            a = env.ground(value/1000, 0., "expanded/1")
            self.assertEqual(a["status"], expected)
            b = env.ground(-.45 + value/1000, -.45, "expanded/1")
            self.assertAlmostEqual(a["raw"]["gap_mm"], b["raw"]["gap_mm"])
        self.assertEqual(env.ground(-.000100213, 0., "placement/1")["status"], "PASS")
        with self.assertRaises(ValueError):
            env.ground(np.nan, 0., "expanded/1")

    def test_crossing_without_sample(self):
        tri = np.array([[-1., -1., 0.], [3., -1., 0.], [-1., 2., 0.]])
        for dz, count in ((0, 1), (1, 0)):
            c = component_metrics(tri + [0, 0, dz], np.array([[0, 1, 2]]), [BOX])
            self.assertEqual(c["intersecting_triangles_by_component"]["block"], count)
            self.assertEqual(c["maximum_sampled_penetration_mm"], 0.)

    def test_enclosed(self):
        v = np.array([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]])
        f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [3, 2, 1]])
        self.assertEqual(component_metrics(v, f, [BOX])["components_enclosed_by_human_mesh"], ["block"])

    def test_pose_and_identity(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "pose.npz"
            save_pose_archive(path, np.zeros((55, 3), np.float32), np.zeros(3, np.float32))
            original = path.read_bytes()
            template = env.Binding("neutral", "v1", path, "0"*64)
            req = env.Request(path, template, "chair", "v1", {}, "expanded/1")
            with self.assertRaisesRegex(ValueError, "template|digest|SHA"):
                env.verify(req)
            with self.assertRaises(TypeError):
                replace(req, accepted=True, checks={"collision_free": True}, mesh=path)
            self.assertEqual(original, path.read_bytes())
            with np.load(path) as z:
                data = dict(z)
            for field in ("global_orient", "transl"):
                np.savez(path, **{**data, field: np.full_like(data[field], np.nan)})
                with self.assertRaisesRegex(ValueError, "finite"):
                    env.verify(req)

    def test_unimplemented(self):
        c = env._certificate("cad/1", {"ground": {"status": "PASS"}, "cad": {"status": "PASS"}})
        self.assertEqual(c["policy_status"], "PASS")
        self.assertFalse(c["full_physics_certified"])
        for key in ("self_intersection", "joint_limits", "contact", "statics"):
            self.assertEqual(c["checks"][key]["status"], "NOT_CHECKED")

    def test_input_copied(self):
        q, t = np.zeros((55, 3)), np.ones(3)
        x = BodyPose(q, t)
        a, b, _ = env.decode(x)
        a[:] = b[:] = 3
        np.testing.assert_array_equal(x.pose, q)
        np.testing.assert_array_equal(x.translation, t)

    def test_restore(self):
        before = torch.get_num_threads(), torch.get_default_dtype(), torch.get_rng_state()
        with self.assertRaises(RuntimeError), env.cpu_threads(1):
            self.assertEqual(torch.get_num_threads(), 1)
            raise RuntimeError()
        self.assertEqual(before[:2], (torch.get_num_threads(), torch.get_default_dtype()))
        self.assertTrue(torch.equal(before[2], torch.get_rng_state()))

    def test_no_overwrite(self):
        from azimuth.adapters.assets import ProjectContext
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            old = root / "outputs/local_audit/closed/old.json"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"sealed")
            with patch("azimuth.pipeline.research_output.resolve_project_context",
                       return_value=ProjectContext(root, root, root, None)), patch.object(
                           verify_pose, "resolver", side_effect=AssertionError("early access")):
                for target in (old, old.with_name("new.json"), root / "outputs/../x.json", root.parent / "x"):
                    with self.assertRaises(ValueError):
                        verify_pose.run(root, "missing", "chair", target, policy="expanded/1")
            self.assertEqual(old.read_bytes(), b"sealed")

    def test_original_cad(self):
        from types import SimpleNamespace
        try:
            import igl, rtree
            from azimuth.verification.cad import check_meshes
        except ImportError as exc:
            self.skipTest(str(exc))
        v = np.array([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]])
        f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [3, 2, 1]])
        cad = SimpleNamespace(vertices=v.copy(), faces=f.copy(), oriented_closed=True)
        self.assertEqual(check_meshes(v + 5, f, cad)["status"], "pass")
        self.assertGreater(check_meshes(v + .3, f, cad)["surface_pair_count"], 0)
        self.assertEqual(check_meshes(v * 2, f, cad)["inside_cad_vertices"], 4)
        self.assertEqual(check_meshes(v * .5, f, cad)["inside_body_vertices"], 4)
        cad.oriented_closed = False
        self.assertEqual(check_meshes(v + 5, f, cad)["status"], "uncertain")
        np.testing.assert_array_equal(cad.vertices, v)
        np.testing.assert_array_equal(cad.faces, f)

    def test_versioned_rounding(self):
        tri = np.array([[.01 - .000100213, 0., 0.], [.02, .01, 0.], [.02, 0., .01]])
        c = component_metrics(tri, np.array([[0, 1, 2]]), [BOX])
        self.assertGreater(c["maximum_sampled_penetration_mm"], .1)
        self.assertEqual(round(c["maximum_sampled_penetration_mm"], 3), .1)
        self.assertEqual(c["intersecting_triangles_by_component"]["block"], 1)
        self.assertEqual(env.ground(-1e-7, 0., "cad/1")["status"], "PASS")
        self.assertEqual(env.ground(-2e-7, 0., "cad/1")["status"], "FAIL")

    def test_invalid_archive_and_error_receipts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "bad.npz"
            with bad.open("wb") as out:
                np.save(out, np.zeros(5))
            with self.assertRaises(ValueError):
                env.decode(bad)
            for kind, error in (("missing_evidence", FileNotFoundError()),
                                ("invalid_input", ValueError()),
                                ("numerical_failure", FloatingPointError())):
                target = root / (kind + ".json")
                with patch.object(verify_pose, "research_output", return_value=target), patch.object(
                        verify_pose, "request_for", side_effect=error):
                    receipt = verify_pose.run(root, bad, "chair", target, policy="cad/1")
                self.assertEqual(receipt["error"]["kind"], kind)
                self.assertEqual(receipt["executed"], [])
                self.assertFalse(receipt["full_physics_certified"])
                self.assertNotEqual(receipt["policy_status"], "PASS")
                self.assertTrue(target.exists())
