import unittest

import numpy as np

from azimuth.geometry import Camera
from interaction_generation.image_cad_gate import gate


SHAPE = (240, 320)
CAMERA = dict(
    K=[[100., 0., 150.], [0., 140., 110.], [0., 0., 1.]],
    R=[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]],
    t=[.1, -.25, 1.],
    width=SHAPE[1],
    height=SHAPE[0],
)
QUAD = np.array([[0, 1, 2], [0, 2, 3]])


def corners(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def backproject(points, camera_z):
    u, v = np.asarray(points).T
    return np.column_stack((
        (v - 110.) * camera_z / 140. + .25,
        .1 - (u - 150.) * camera_z / 100.,
        np.broadcast_to(camera_z, u.shape) - 1.,
    ))


def mask(*rectangles):
    output = np.zeros(SHAPE, dtype=bool)
    for x0, y0, x1, y1 in rectangles:
        output[y0:y1, x0:x1] = True
    return output


def folded_panel():
    points = [(40, 45), (150, 45), (280, 45), (280, 195), (150, 195), (40, 195)]
    panel = backproject(points, np.array([3., 2., 3., 3., 2., 3.]))
    faces = np.array([[0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4]])
    return panel, faces


class ImageCadGateTests(unittest.TestCase):
    def test_aligned_visible_mask_passes_on_the_native_camera_grid(self):
        rectangle = (35, 26, 251, 194)
        result = gate(backproject(corners(*rectangle), 2.), QUAD, CAMERA, mask(rectangle))

        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["global"]["iou"], 1.)
        self.assertEqual(result["global"]["symmetric_avg_edge_px"], 0.)
        np.testing.assert_array_equal(result["visualization"]["cad_visible_mask"], mask(rectangle))

    def test_core_camera_object_uses_the_same_calibration(self):
        rectangle = (35, 26, 251, 194)
        camera = Camera("front", np.array(CAMERA["K"]), np.array(CAMERA["R"]),
                        np.array(CAMERA["t"]), CAMERA["width"], CAMERA["height"])
        result = gate(backproject(corners(*rectangle), 2.), QUAD, camera, mask(rectangle))

        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["global"]["iou"], 1.)

    def test_global_edge_distance_rejects_even_with_passing_iou(self):
        # A square loses 13% IoU but moves its horizontal and vertical edges by 7 px.
        rectangle = (35, 16, 245, 226)
        result = gate(backproject(corners(*rectangle), 2.), QUAD, CAMERA,
                      mask((42, 23, 252, 233)))

        self.assertEqual(result["status"], "reject")
        self.assertGreaterEqual(result["global"]["iou"], .85)
        self.assertGreater(result["global"]["symmetric_avg_edge_px"], 6.)

    def test_global_iou_rejects_even_with_passing_edge_distance(self):
        rectangle = (35, 26, 55, 194)
        result = gate(backproject(corners(*rectangle), 2.), QUAD, CAMERA,
                      mask((38, 26, 58, 194)))

        self.assertEqual(result["status"], "reject")
        self.assertLess(result["global"]["iou"], .85)
        self.assertLess(result["global"]["symmetric_avg_edge_px"], 6.)

    def test_local_silhouette_mismatch_rejects_a_global_match(self):
        main, detail = (30, 70, 285, 210), (65, 23, 69, 48)
        vertices = backproject(corners(*main) + corners(*detail), 2.)
        result = gate(vertices, np.vstack((QUAD, QUAD + 4)), CAMERA,
                      mask(main, (79, 23, 83, 48)), local_faces=(2, 3))

        self.assertEqual(result["status"], "reject")
        self.assertGreaterEqual(result["global"]["iou"], .85)
        self.assertLessEqual(result["global"]["symmetric_avg_edge_px"], 6.)
        self.assertGreater(result["local"]["silhouette"]["symmetric_avg_edge_px"], 6.)

    def test_shifted_true_crease_rejects_with_identical_silhouettes(self):
        vertices, faces = folded_panel()
        result = gate(vertices, faces, CAMERA, mask((40, 45, 280, 195)),
                      local_faces=(0, 1), observed_edges=mask((163, 45, 164, 195)))

        self.assertEqual(result["global"]["iou"], 1.)
        self.assertEqual(result["local"]["silhouette"]["symmetric_avg_edge_px"], 0.)
        self.assertGreater(result["local"]["crease"]["symmetric_avg_edge_px"], 6.)
        self.assertEqual(result["status"], "reject")

    def test_aligned_true_crease_passes(self):
        vertices, faces = folded_panel()
        result = gate(vertices, faces, CAMERA, mask((40, 45, 280, 195)),
                      local_faces=(0, 1), observed_edges=mask((150, 45, 151, 195)))

        self.assertEqual(result["status"], "pass")
        self.assertGreater(result["local"]["crease"]["cad_edge_pixels"], 0)
        self.assertLessEqual(result["local"]["crease"]["symmetric_avg_edge_px"], 1.)

    def test_nearby_crease_outside_selected_faces_is_not_a_local_edge(self):
        points = (corners(40, 45, 150, 195) + corners(150, 45, 152, 195)
                  + corners(152, 45, 280, 195))
        depths = np.array([3., 2., 2., 3., 2., 3., 3., 2., 3., 3., 3., 3.])
        vertices = backproject(points, depths)
        faces = np.vstack((QUAD, QUAD + 4, QUAD + 8))
        result = gate(vertices, faces, CAMERA, mask((40, 45, 280, 195)),
                      local_faces=(0, 1), observed_edges=mask((150, 45, 151, 195),
                                                              (152, 45, 153, 195)))

        self.assertEqual(result["status"], "pass")
        np.testing.assert_array_equal(
            np.flatnonzero(result["visualization"]["cad_local_edges"][100]), [40, 149, 150])

    def test_mesh_seams_supply_no_local_edge_evidence(self):
        # The inner patch is coplanar with its neighbours, with duplicate vertices at seams.
        vertices = backproject(corners(40, 45, 110, 195) + corners(110, 45, 180, 195)
                               + corners(180, 45, 280, 195), 2.)
        faces = np.vstack((QUAD, QUAD + 4, QUAD + 8))
        # Cover the patch's real top and bottom silhouette; internal seams remain visible.
        occluded = mask((100, 35, 190, 55), (100, 185, 190, 205))
        result = gate(vertices, faces, CAMERA, mask((40, 45, 280, 195)) & ~occluded,
                      occluded=occluded, local_faces=(2, 3),
                      observed_edges=mask((110, 55, 111, 185), (180, 55, 181, 185)))

        self.assertEqual(result["status"], "uncertain")
        self.assertGreater(result["local"]["visible_pixels"], 0)
        self.assertFalse(result["visualization"]["cad_local_edges"].any())

    def test_missing_observed_crease_leaves_visible_local_region_uncertain(self):
        vertices, faces = folded_panel()
        for edges in (None, mask()):
            with self.subTest(edges_provided=edges is not None):
                result = gate(vertices, faces, CAMERA, mask((40, 45, 280, 195)),
                              local_faces=(0, 1), observed_edges=edges)
                self.assertEqual(result["status"], "uncertain")
                self.assertIsNone(result["local"]["crease"]["symmetric_avg_edge_px"])

    def test_person_cutout_does_not_become_silhouette_evidence(self):
        rectangle = (35, 26, 251, 194)
        person = mask((110, 10, 170, 155))
        observed = mask(rectangle) & ~person
        result = gate(backproject(corners(*rectangle), 2.), QUAD, CAMERA,
                      observed, occluded=person, local_faces=(0, 1))

        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["global"]["symmetric_avg_edge_px"], 0.)
        self.assertEqual(result["global"]["iou"], 1.)
        self.assertFalse(result["visualization"]["observed_silhouette"][150, 109])

    def test_a_wholly_person_occluded_local_region_is_uncertain(self):
        main, detail = (30, 70, 285, 210), (65, 23, 69, 48)
        vertices = backproject(corners(*main) + corners(*detail), 2.)
        result = gate(vertices, np.vstack((QUAD, QUAD + 4)), CAMERA,
                      mask(main), occluded=mask(detail), local_faces=(2, 3))

        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["global"]["iou"], 1.)
        self.assertEqual(result["local"]["visible_pixels"], 0)

    def test_front_cad_triangles_hide_selected_back_triangles(self):
        rectangle = (35, 26, 251, 194)
        vertices = np.vstack((backproject(corners(*rectangle), 3.),
                              backproject(corners(*rectangle), 2.)))
        result = gate(vertices, np.vstack((QUAD, QUAD + 4)), CAMERA,
                      mask(rectangle), local_faces=(0, 1))

        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["local"]["visible_pixels"], 0)
        self.assertEqual(result["global"]["iou"], 1.)

    def test_missing_observed_mask_leaves_global_evidence_uncertain(self):
        rectangle = (35, 26, 251, 194)
        for observed in (None, mask()):
            with self.subTest(mask_provided=observed is not None):
                result = gate(backproject(corners(*rectangle), 2.), QUAD, CAMERA, observed)
                self.assertEqual(result["status"], "uncertain")
                self.assertIsNone(result["global"]["iou"])

    def test_wholly_occluded_cad_leaves_global_evidence_uncertain(self):
        rectangle = (35, 26, 251, 194)
        result = gate(backproject(corners(*rectangle), 2.), QUAD, CAMERA,
                      mask(), occluded=mask(rectangle))

        self.assertEqual(result["status"], "uncertain")
        self.assertIsNone(result["global"]["symmetric_avg_edge_px"])
        self.assertFalse(result["visualization"]["cad_visible_mask"].any())

    def test_selected_triangle_ids_must_reference_original_faces(self):
        rectangle = (35, 26, 251, 194)
        for selection in ((-1,), (2,), (1.,), (np.nan,)):
            with self.subTest(selection=selection):
                with self.assertRaises(ValueError):
                    gate(backproject(corners(*rectangle), 2.), QUAD, CAMERA,
                         mask(rectangle), local_faces=selection)

    def test_observations_must_use_the_native_camera_grid(self):
        rectangle = (35, 26, 251, 194)
        with self.assertRaises(ValueError):
            gate(backproject(corners(*rectangle), 2.), QUAD, CAMERA, mask(rectangle)[::2])


if __name__ == "__main__":
    unittest.main()
