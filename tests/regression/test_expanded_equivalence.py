import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("compare_expanded", ROOT / "scripts/compare_expanded.py")
cmp_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp_mod)


def write_outputs(root: Path, pose_val=1.0, mesh_val=2.0, method="image_geometry_fit", collision=True, seat=True):
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        root / "pose.npz",
        global_orient=np.zeros((1, 3, 3), dtype=np.float32),
        body_pose=np.full((1, 21, 3, 3), pose_val, dtype=np.float32),
        jaw_pose=np.zeros((1, 3, 3), dtype=np.float32),
        leye_pose=np.zeros((1, 3, 3), dtype=np.float32),
        reye_pose=np.zeros((1, 3, 3), dtype=np.float32),
        left_hand_pose=np.zeros((1, 15, 3, 3), dtype=np.float32),
        right_hand_pose=np.zeros((1, 15, 3, 3), dtype=np.float32),
        transl=np.zeros((1, 3), dtype=np.float32),
        betas=np.zeros((1, 10), dtype=np.float32),
        expression=np.zeros((1, 10), dtype=np.float32),
        model_to_chair=np.eye(4, dtype=np.float32),
        use_pca=np.zeros((1,), dtype=np.float32),
        flat_hand_mean=np.zeros((1,), dtype=np.float32),
    )
    np.savez_compressed(
        root / "mesh.npz",
        vertices=np.full((3, 3), mesh_val, dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
        joints_m=np.zeros((2, 3), dtype=np.float32),
    )
    checks = {
        "method": method,
        "collision_free": collision,
        "seat_supported": seat,
        "initial": {"ground_penetration_mm": 0.99, "intersecting_triangles_by_component": {"seat": 10}},
        "final": {"ground_penetration_mm": 0.0, "intersecting_triangles_by_component": {"seat": 0}},
        "joint_drift_mm": 0.5,
        "image_error_px_before": 4.9,
        "image_error_px_after": 4.9,
        "image_observations": 28,
    }
    (root / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


class ExpandedEquivalenceRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3a_cmp_"))
        self.a = self.tmp / "a"
        self.b = self.tmp / "b"
        write_outputs(self.a)
        write_outputs(self.b)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_exact_outputs_pass_and_container_metadata_separate(self):
        # Re-save pose.npz uncompressed in B: container differs, arrays must remain exact.
        with np.load(self.b / "pose.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        np.savez(self.b / "pose.npz", **arrays)
        result = cmp_mod.compare_outputs(self.a, self.b)
        self.assertTrue(result["arrays_exact"])
        self.assertTrue(result["checks_exact"])
        self.assertTrue(result["all_required_exact"])
        self.assertNotEqual(result["pose"]["container"]["a"]["container_sha256"], result["pose"]["container"]["b"]["container_sha256"])
        self.assertTrue(result["pose"]["arrays"]["body_pose"]["bytes_equal"])
        self.assertEqual(result["pose"]["arrays"]["body_pose"]["max_abs_diff"], 0.0)

    def test_array_value_change_fails_with_measured_error(self):
        write_outputs(self.b, pose_val=1.25)
        result = cmp_mod.compare_outputs(self.a, self.b)
        self.assertFalse(result["arrays_exact"])
        self.assertFalse(result["all_required_exact"])
        self.assertGreater(result["pose"]["arrays"]["body_pose"]["max_abs_diff"], 0.0)
        self.assertEqual(result["pose"]["arrays"]["body_pose"]["max_abs_diff"], 0.25)

    def test_checks_discrete_change_fails(self):
        write_outputs(self.b, method="unchanged", seat=False)
        result = cmp_mod.compare_outputs(self.a, self.b)
        self.assertFalse(result["checks_exact"])
        self.assertFalse(result["checks"]["discrete"]["method"]["equal"])
        self.assertFalse(result["all_required_exact"])

    def test_input_identity_mismatch_fails(self):
        case_a = self.tmp / "case_a"
        case_b = self.tmp / "case_b"
        for c, cam in ((case_a, "cam_a"), (case_b, "cam_b")):
            (c / "images").mkdir(parents=True)
            (c / "images/v.png").write_bytes(b"same-image")
            (c / "cameras.json").write_text(json.dumps([{"id": cam, "image": "images/v.png", "width": 1, "height": 1}]), encoding="utf-8")
        result = cmp_mod.compare_outputs(self.a, self.b, a_case=case_a, b_case=case_b)
        self.assertFalse(result["input_exact"])
        self.assertFalse(result["all_required_exact"])

    def test_intermediate_mismatch_fails(self):
        ia, ib = self.tmp / "ia", self.tmp / "ib"
        ia.mkdir(); ib.mkdir()
        np.savez(ia / "intermediates.npz", tokens=np.zeros(4, dtype=np.float32))
        np.savez(ib / "intermediates.npz", tokens=np.ones(4, dtype=np.float32))
        (ia / "intermediates.json").write_text('{"capture_meta": {}}', encoding="utf-8")
        (ib / "intermediates.json").write_text('{"capture_meta": {}}', encoding="utf-8")
        result = cmp_mod.compare_outputs(self.a, self.b, a_intermediate_dir=ia, b_intermediate_dir=ib)
        self.assertFalse(result["intermediate"]["all_exact"])
        self.assertFalse(result["intermediate_exact"])
        self.assertFalse(result["all_required_exact"])

    def test_run_metadata_reads_stdout_file_and_compares_exit(self):
        ra, rb = self.tmp / "ra", self.tmp / "rb"
        ra.mkdir(); rb.mkdir()
        (ra / "stdout.txt").write_text("same\n", encoding="utf-8")
        (rb / "stdout.txt").write_text("same\n", encoding="utf-8")
        run_a = {"exit_code": 0, "stdout": str(ra / "stdout.txt")}
        run_b = {"exit_code": 0, "stdout": str(rb / "stdout.txt")}
        result = cmp_mod.compare_outputs(self.a, self.b, run_a, run_b)
        self.assertTrue(result["run_exact"])
        run_b["exit_code"] = 2
        result = cmp_mod.compare_outputs(self.a, self.b, run_a, run_b)
        self.assertFalse(result["run_exact"])


if __name__ == "__main__":
    unittest.main()
