"""E.2 positive and adversarial controls. No registered geometry copied into tests."""
from itertools import combinations
import unittest
from unittest.mock import patch
import json
from pathlib import Path
from types import SimpleNamespace

from azimuth.adapters.replay_assets import resolver
from azimuth.human.pose import BodyPose
from azimuth.pipeline.verify_pose import request_for
from azimuth.human.skeleton import SKELETON_PARENT_INDICES

import numpy as np

from azimuth.human.ownership import ownership
from azimuth.verification import environment as env
from azimuth.verification import self_collision as sc
from azimuth.verification import joint_limits as jl
from azimuth.verification.cad import _triangle_relation


T = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
X = np.array([[.4, .2, -1.], [.4, .2, 1.], [.4, 1., .5]])
F = np.arange(6).reshape(2, 3)


class BodyChecks(unittest.TestCase):
    def test_grid_oracle_and_topology(self):
        triangles = [T, X, T+.0, T+8, X+[0., 0., 1.]]
        v = np.vstack(triangles)
        f = np.vstack([np.arange(len(v)).reshape(-1, 3), [0, 4, 5], [0, 1, 4]])
        raw = sc.crossings(v, f)
        expected = {(a, b) for a, b in combinations(range(len(f)), 2)
                    if not set(f[a]) & set(f[b]) and _triangle_relation(v[f[a]], v[f[b]])[0]}
        self.assertEqual(set(raw["pairs"]), expected)
        self.assertEqual(len(raw["pairs"]), len(expected))
        self.assertIn((0, 1), raw["strict"])
        self.assertIn((0, 2), raw["coplanar"])
        self.assertIn((0, 4), raw["pairs"])
        self.assertFalse({(0, 2), (0, 4), (0, 6), (0, 7), (0, 3)} & set(raw["strict"]))
        self.assertFalse({(0, 6), (0, 7), (0, 3)} & expected)
        self.assertGreater(raw["adjacent_excluded"], 0)

    def test_ownership_and_unregistered_crossing(self):
        w = np.zeros((6, 55), np.float32)
        w[:3, 15] = 1
        w[3:, 20] = 1
        owners, labels = ownership(w, F)
        self.assertEqual(labels, ["head", "left_hand"])
        self.assertNotIn(tuple(labels), sc.checked_region_pairs())
        self.assertTrue(sc.distant(*labels))
        v = np.vstack([T, X])
        result = sc.analyze(v, v + np.repeat([[0., 0., 0.], [4., 0., 0.]], 3, axis=0), F, w,
                            labels, np.zeros((55, 3)))
        self.assertEqual(result["blocking"], [(0, 1)])
        self.assertEqual(result["new"], [(0, 1)])
        w[3] = 0
        w[3, [0, 1, 2]] = 1/3
        self.assertEqual(ownership(w, F)[1][1], "unassigned")
        w[3] = 0
        w[3, [0, 1]] = .5
        owners, labels = ownership(w, F)
        self.assertEqual((owners[3], labels[1]), ("torso", "boundary"))
        for label in ("unassigned", "boundary", "head"):
            result = sc.analyze(v, v, F, w, ["head", label], np.zeros((55, 3)))
            self.assertEqual(result["retained"], [(0, 1)])
            self.assertEqual(result["unexplained"], [(0, 1)])

    def test_rest_id_is_not_permission(self):
        w = np.zeros((6, 55), np.float32)
        w[:, 10] = 1
        v = np.vstack([T, X])
        moved = v.copy()
        moved[4, 2] += .01
        labels = ["left_foot"]*2
        r = sc.analyze(moved, v, F, w, labels, np.zeros((55, 3)))
        self.assertEqual(r["unexplained"], [(0, 1)])
        r = sc.analyze(v, v, F, w, labels, np.zeros((55, 3)))
        self.assertEqual(r["explained"], [(0, 1)])

    def test_bounds_and_sides(self):
        bounds = np.tile([-25., 25.], (55, 3, 1))
        bounds[0, 1:] = 0
        q = np.zeros((55, 3))
        q[0, 1] = 2
        q[18, 2], q[19, 0] = np.radians([-20., 20.])
        self.assertFalse(jl.placement(q, bounds)["violations"])
        q[18, 2], q[19, 0] = np.radians([-22.929, 20.01])
        hits = jl.placement(q, bounds)["violations"]
        self.assertEqual([(x["joint"], x["axis"], x["side"]) for x in hits],
                         [(18, "z", "below"), (19, "x", "above")])
        self.assertEqual(hits[0]["value"], -22.929)
        self.assertEqual(jl.prior(q)["status"], "PASS")
        q[4, 0] = np.radians(-9)
        self.assertEqual(jl.prior(q)["violations"], ["left_knee_bend"])
        for bad in ([-1, 1], [2, 1], [0, np.nan]):
            bounds[3, 0] = bad
            with self.assertRaises(ValueError):
                jl.placement(q, bounds)
        q[0, 0] = np.inf
        with self.assertRaises(ValueError):
            jl.prior(q)

    def test_table_and_binding(self):
        root = next((p for p in Path(__file__).resolve().parents if (p / ".git").is_dir()), None)
        if root is None or not (root / "assets/humans/smplx_neutral/v1/joint_limits.json").is_file():
            self.skipTest("Local neutral table not installed")
        table = resolver(root).resolve(jl.ASSET).require_content_verified()
        data = json.loads(table.path.read_bytes())
        binding = env.Binding(jl.ASSET, "v1", table.path, jl.TABLE)
        body = SimpleNamespace(template_sha256=jl.TEMPLATE, parents=SKELETON_PARENT_INDICES)
        self.assertEqual(jl.load(binding, body).shape, (55, 3, 2))
        body.template_sha256 = "0"*64
        with self.assertRaises(ValueError):
            jl.load(binding, body)
        for change in ("duplicate", "missing", "swapped", "boolean", "fixed", "range"):
            x = json.loads(json.dumps(data))
            rows = x["component_limits_deg"]
            if change == "duplicate":
                rows["25"] = rows["25-39"]
            elif change == "missing":
                del rows["15"]
            elif change == "swapped":
                x["joint_names"][18] = "right_elbow"
            elif change == "boolean":
                rows["0"]["x"][0] = False
            elif change == "fixed":
                rows["0"]["z"] = [4, 4]
            else:
                rows["55"] = rows["0"]
            with self.assertRaises(ValueError):
                jl.parse(json.dumps(x))
        with self.assertRaises(ValueError):
            jl.parse('{"schema": "", "schema": ""}')

    def test_registered_neutral(self):
        root = next((p for p in Path(__file__).resolve().parents if (p / ".git").is_dir()), None)
        if root is None or not (root / "model/characters/smplx_neutral/SMPLX_NEUTRAL.npz").is_file():
            self.skipTest("Local neutral body not installed")
        q = BodyPose(np.zeros((55, 3)), np.zeros(3))
        req = request_for(root, q, "furniture.legacy_hard_chair", policy="placement/1", body_policy="body/1")
        c = env.verify(req)
        self.assertEqual(c["body_status"], "PASS")
        self.assertFalse(c["full_physics_certified"])
        raw = c["checks"]["self_intersection"]
        self.assertEqual(raw["current"]["pairs"], raw["rest"]["pairs"])
        self.assertEqual(raw["current"]["pair_sha256"],
                         "d912a2da03a1e590b2f279527660711b7915f24c41e7d242198a8ec5f6cf3261")
        self.assertEqual(len(raw["explained"]), 320)
        self.assertEqual(len(c["checks"]["placement_pairs"]["by_pair"]), 37)
        self.assertEqual(len(raw["regions"]["excluded_faces"]["boundary"]), 469)
        self.assertEqual(len(raw["regions"]["excluded_faces"]["unassigned"]), 130)

    def test_intrinsic_ignores_root_but_not_elbow(self):
        root = next((p for p in Path(__file__).resolve().parents if (p / ".git").is_dir()), None)
        if root is None or not (root / "model/characters/smplx_neutral/SMPLX_NEUTRAL.npz").is_file():
            self.skipTest("Local neutral body not installed")
        for bend in (0., 2.4):
            results = []
            for x, angle in ((-.4, 0.), (-2., 0.), (2., .9)):
                q = np.zeros((55, 3))
                q[0, 1], q[18, 1] = angle, bend
                req = request_for(root, BodyPose(q, [x, .8518, 0]), "furniture.legacy_hard_chair",
                                  policy="placement/1", body_policy="body/1")
                raw = env.verify(req)["checks"]["self_intersection"]
                results.append([raw[k] for k in ("current", "blocking", "unexplained", "status")])
                self.assertEqual(bool(raw["new"]), bool(bend))
            self.assertEqual(results, [results[0]] * 3)

    def test_missing_geometry_libraries(self):
        with patch.dict("sys.modules", {"scipy.spatial.transform": None, "igl": None}):
            with self.assertRaises(ImportError):
                jl.prior(np.zeros((55, 3)))
            result = env.interrupted("cad/1", "missing_evidence", "dependencies", body_policy="body/1")
            self.assertEqual(result["body_status"], "NOT_CHECKED")
            self.assertFalse(result["full_physics_certified"])

    def test_body_aggregation(self):
        ok = {"status": "PASS"}
        checks = dict(ground=ok, cad=ok, joint_limits=ok)
        def certificate():
            return env._certificate("cad/1", checks, body_policy="body/1")
        self.assertEqual(certificate()["policy_status"], "NOT_CHECKED")
        for state in ("PASS", "FAIL", "UNCERTAIN"):
            checks["self_intersection"] = {"status": state}
            c = certificate()
            self.assertEqual(c["environment_status"], "PASS")
            self.assertEqual(c["policy_status"], state)
            self.assertEqual(c["body_status"], state)
            self.assertFalse(c["full_physics_certified"])
        with self.assertRaises(ValueError):
            env._certificate("cad/1", checks, body_policy="other")
