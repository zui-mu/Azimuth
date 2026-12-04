import unittest

from .evaluate import progress_gate


class ConnectionGateTests(unittest.TestCase):
    def test_regression_result_does_not_enter_four_pose_gate(self):
        rows = []
        for i in range(4):
            for arm, scale in (("G1", 1.), ("N1", .5)):
                rows.append(dict(pose_id=str(i), arm=arm, split="train_seen",
                                 pelvis_mm=20.*scale, mpjpe55_mm=30.*scale, pve_mm=40.*scale))
        rows.append(dict(pose_id="fixed", arm="N1", split="regression_seen",
                         pelvis_mm=250., mpjpe55_mm=300., pve_mm=400.))
        self.assertTrue(progress_gate(rows)["pass_gate"])
        self.assertFalse(progress_gate(rows[1:])["pass_gate"])
