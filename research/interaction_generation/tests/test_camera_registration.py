import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from interaction_generation.camera_registration import project, register_camera, silhouette


class CameraRegistrationTests(unittest.TestCase):
    def setUp(self):
        # Connected and disconnected surfaces at distinct depths and orientations.
        box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        faces = np.array([[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7],
                          [0, 4, 1], [1, 4, 5], [2, 3, 6], [3, 7, 6],
                          [0, 2, 4], [2, 6, 4], [1, 5, 3], [3, 5, 7]])
        self.vertices = np.vstack((box * [.43, .34, .27],
                                   box * [.12, .2, .21] + [.29, -.32, .23],
                                   box * [.2, .08, .33] + [-.32, .3, .24]))
        self.faces = np.vstack((faces, faces + 8, faces + 16))
        rotation = Rotation.from_euler("yx", [16, -13], degrees=True).as_matrix()
        self.true = dict(id="left", K=[[365., 0., 160.], [0., 365., 120.], [0., 0., 1.]],
                         R=rotation.tolist(), t=[.04, -.07, 2.25], width=320, height=240,
                         distortion=[0.] * 5)

    def test_clean_camera_is_returned_exactly(self):
        target = silhouette(self.vertices, self.faces, self.true)
        result = register_camera(self.vertices, self.faces, self.true, target)
        self.assertEqual(result.camera, self.true)
        self.assertEqual(result.route, "already_aligned")

    def test_occluded_silhouette_recovers_metric_pixel_alignment(self):
        target = silhouette(self.vertices, self.faces, self.true)
        ignored = np.zeros_like(target)
        ignored[:117, 151:184] = True
        target &= ~ignored
        initial = self.true | dict(
            K=[[379., 0., 160.], [0., 379., 120.], [0., 0., 1.]],
            R=(Rotation.from_euler("yx", [1.9, -2.3], degrees=True).as_matrix()
               @ self.true["R"]).tolist(), t=[.115, -.108, 2.31])
        expected, _ = project(self.vertices, self.true)
        result = register_camera(self.vertices, self.faces, initial, target, occluded=ignored)
        output, _ = project(self.vertices, result.camera)
        self.assertEqual(result.route, "registered")
        self.assertLess(np.median(np.linalg.norm(output - expected, axis=1)), 2.0)
        self.assertGreater(result.after["iou"], result.before["iou"])

    def test_severe_occlusion_keeps_original_camera(self):
        target = silhouette(self.vertices, self.faces, self.true)
        ignore = np.ones_like(target)
        ignore[100:111, 100:111] = False
        result = register_camera(self.vertices, self.faces, self.true, target & ~ignore, occluded=ignore)
        self.assertEqual(result.camera, self.true)
        self.assertEqual(result.route, "insufficient_evidence")

    def test_conflicting_observation_cannot_move_camera_to_bad_overlap(self):
        target = np.zeros((240, 320), dtype=bool)
        target[22:217, 16:304] = True
        result = register_camera(self.vertices, self.faces, self.true, target)
        self.assertEqual(result.camera, self.true)
        self.assertNotEqual(result.route, "registered")


if __name__ == "__main__":
    unittest.main()
