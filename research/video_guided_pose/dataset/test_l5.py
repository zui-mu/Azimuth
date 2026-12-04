import unittest
from copy import deepcopy

import numpy as np

from ..camera.track import HEIGHT, INTRINSICS, WIDTH
from .l5_contract import CAD_QUOTAS, check_partition, lock_cameras, validate_camera_lock


def views(prefix, count):
    return [dict(id=f"{prefix}_{i}", width=WIDTH, height=HEIGHT, K=INTRINSICS.tolist(),
                 R=np.eye(3).tolist(), t=[0., 0., 3.], pixel_from_source=np.eye(3).tolist())
            for i in range(count)]


class L5Contracts(unittest.TestCase):
    def test_case_specific_frames_and_camera_binding(self):
        for prefix in ("chair", "table"):
            doc = lock_cameras(views(prefix, 6), ["a"*64]*6, "b"*64)
            validate_camera_lock(doc)
            edited = deepcopy(doc)
            edited["cameras"][0]["t"][0] = .2
            with self.assertRaisesRegex(ValueError, "camera"):
                validate_camera_lock(edited)
            edited = deepcopy(doc)
            edited["fit_ids"][0], edited["score_ids"][0] = edited["score_ids"][0], edited["fit_ids"][0]
            with self.assertRaisesRegex(ValueError, "frame"):
                validate_camera_lock(edited)

    def test_split_counts_failures_without_opening_holdout(self):
        cases = [dict(pose_id="table_a", source_family="seen", parent_pose_id=None,
                      furniture_id="table_variant", split="train", fit_status="fit", source_certificate_status="pass", seen=True,
                      pose_fingerprint="a"*64)]
        stats = check_partition(cases)
        self.assertEqual(stats["targets"], {"train": 20, "validation": 6, "independent": 6})
        self.assertEqual(stats["ready"], {"train": 1, "validation": 0, "independent": 0})
        blocked = check_partition([{**cases[0], "source_certificate_status": "fail"}])
        self.assertEqual(blocked["ready"]["train"], 0)
        self.assertEqual(sum(sum(quotas.values()) for quotas in CAD_QUOTAS.values()), 32)
        with self.assertRaisesRegex(ValueError, "split"):
            check_partition([{**cases[0], "split": "independent"}])
        with self.assertRaisesRegex(ValueError, "lineage"):
            check_partition([cases[0], {**cases[0], "pose_id": "table_b",
                                        "pose_fingerprint": "b"*64, "split": "validation", "seen": False}])

    def test_refuses_dev_seen_in_validation(self):
        with self.assertRaisesRegex(ValueError, "seen"):
            check_partition([dict(pose_id="dev", furniture_id="bench_variant", split="validation",
                                  source_family="dev", parent_pose_id=None, fit_status="fit",
                                  seen=True, pose_fingerprint="c"*64)])
