import unittest

import numpy as np

from calibrated_pose.cad_exact import OriginalMesh, SMPLX_MOUTH_BOUNDARY_EDGES, check_meshes


def tetrahedron(offset=(0., 0., 0.), scale=1.):
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    return vertices * scale + offset, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


class ExactCadTests(unittest.TestCase):
    def test_original_region_face_id_and_closed_mesh(self):
        v, f = tetrahedron()
        cad = OriginalMesh(v, f, {"floor": [0]})
        nearest = cad.nearest([[.1, .1, -.2]], "floor")
        self.assertTrue(cad.closed)
        np.testing.assert_allclose(nearest.closest_m, [[.1, .1, 0.]])
        self.assertEqual(nearest.face_id.tolist(), [0])
        self.assertEqual(SMPLX_MOUTH_BOUNDARY_EDGES, 32)

    def test_separation_crossing_and_both_containment_directions(self):
        v, f = tetrahedron()
        cad = OriginalMesh(v, f)
        inside, _ = tetrahedron((.1, .1, .1), .1)
        outer, _ = tetrahedron((-1., -1., -1.), 5.)
        crossing, _ = tetrahedron((.25, .25, -.2))
        self.assertEqual(check_meshes(v+3, f, cad)["status"], "pass")
        self.assertEqual(check_meshes(inside, f, cad)["inside_body_vertices"], 4)
        self.assertGreater(check_meshes(outer, f, cad)["inside_cad_vertices"], 0)
        self.assertGreater(check_meshes(crossing, f, cad)["transverse_pair_count"], 0)
