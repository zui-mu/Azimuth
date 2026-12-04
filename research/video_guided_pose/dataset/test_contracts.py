import unittest

import numpy as np

from ..camera.track import HEIGHT, INTRINSICS, WIDTH
from .contracts import FIT_IDS, RUNTIME_FIELDS, validate_lineage, validate_runtime


class DatasetContracts(unittest.TestCase):
    def test_sibling_cannot_count_twice_or_cross_train(self):
        first = dict(pose_id="one", source_family="a", parent_pose_id=None, split="train_seen")
        second = dict(pose_id="two", source_family="a", parent_pose_id="one", split="train_seen")
        validate_lineage([first])
        with self.assertRaisesRegex(ValueError, "lineage"):
            validate_lineage([first, second])
        with self.assertRaisesRegex(ValueError, "lineage"):
            validate_lineage([first, {**second, "split": "regression_seen"}])

    def test_runtime_refuses_training_supervision(self):
        with self.assertRaisesRegex(ValueError, "runtime"):
            validate_runtime({"ground_truth": "scoring.npz"})

    def test_requires_calibrated_fit_view_order_and_right_handed_rotation(self):
        doc = dict.fromkeys(RUNTIME_FIELDS, None)
        doc.update(schema="azimuth-l4-runtime/1", source_rgb_sha256=["a"] * 4, cameras=[
            dict(id=frame, width=WIDTH, height=HEIGHT, K=INTRINSICS, R=np.eye(3),
                 t=np.zeros(3), pixel_from_source=np.eye(3)) for frame in FIT_IDS
        ])
        validate_runtime(doc)
        with self.assertRaisesRegex(ValueError, "frame order"):
            validate_runtime(dict(doc, cameras=doc["cameras"][::-1]))
        doc["cameras"][0]["R"] = np.diag([-1., 1., 1.])
        with self.assertRaisesRegex(ValueError, "extrinsics"):
            validate_runtime(doc)
