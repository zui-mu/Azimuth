import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from calibrated_pose.b1_runtime import _load_scene, runtime_policy, solve_runtime, validate_native


class RuntimeB1Tests(unittest.TestCase):
    def test_numeric_contract(self):
        q, t = np.zeros((55, 3), np.float32), np.zeros(3, np.float32)
        validate_native(q, t)
        with self.assertRaisesRegex(ValueError, "float32"):
            validate_native(q.astype(np.float64), t)
        t[0] = np.nan
        with self.assertRaisesRegex(ValueError, "float32"):
            validate_native(q, t)

    def test_no_mask_returns_exact_input_without_scene(self):
        q, t = np.zeros((55, 3), np.float32), np.zeros(3, np.float32)
        actual_q, actual_t, trace = solve_runtime(None, {"quality": {}}, None, q, t)
        self.assertIs(actual_q, q)
        self.assertIs(actual_t, t)
        self.assertEqual(trace["b1_fallback_reason"], "no_valid_masks")
        self.assertFalse(trace["b1_applied"])

    def test_package_policy_is_frozen_and_has_no_external_paths(self):
        policy, digest = runtime_policy()
        self.assertEqual(len(digest), 64)
        self.assertEqual(policy["settings"]["root_bound_m"], .02)
        self.assertEqual(policy["projection"]["maximum_lift_m"], .001)
        self.assertNotIn(":/", json.dumps(policy))

    def test_open_cad_is_ineligible(self):
        from hashlib import sha256

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            cad, surfaces = folder/"cad.obj", folder/"surfaces.json"
            cad.write_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            surfaces.write_text(json.dumps(dict(
                units="m", ground_z_m=0, cad_sha256=sha256(cad.read_bytes()).hexdigest(),
                regions={"seat":[0]}, mesh_sha256="unreachable")), encoding="utf-8")
            scene = _load_scene(None, {"cad": str(cad), "surfaces": str(surfaces)})
            self.assertIsNone(scene)
