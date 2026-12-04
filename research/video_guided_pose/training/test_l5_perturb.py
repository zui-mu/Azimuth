import unittest

import numpy as np

from ..camera.track import INTRINSICS
from .l5_perturb import crop_roundtrip, n2_packet


class L5PerturbationTests(unittest.TestCase):
    def test_correlated_limb_noise_is_stable(self):
        clean = dict(uv_px=np.full((4,133,2), 120.), confidence=np.ones((4,133)),
                     valid=np.ones((4,133),dtype=bool))
        variant, note = n2_packet(clean, "pose-x", 5)
        again, _ = n2_packet(clean, "pose-x", 5)
        self.assertTrue(np.array_equal(variant["uv_px"],again["uv_px"]))
        self.assertTrue(np.all(clean["uv_px"]==120.))
        self.assertEqual(note["status"],"perturbed")
        joints=note["joint_indices"]
        self.assertFalse(variant["valid"][note["drop_view"],joints].any())
        self.assertTrue(np.array_equal(variant["uv_px"][:,joints]-120.,
                                       np.broadcast_to(note["delta_px"],(4,3,2))))

    def test_crop_preserves_rays_and_rejects_cropped_points(self):
        pixels=np.array([[640.,360.],[-200.,300.]])
        cropped, valid, k = crop_roundtrip(pixels,.92,(25.,-18.))
        np.testing.assert_allclose(np.linalg.solve(k,np.r_[cropped[0],1.]),
                                   np.linalg.solve(INTRINSICS,np.r_[pixels[0],1.]))
        self.assertEqual(valid.tolist(),[True,False])
