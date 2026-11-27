import unittest

import numpy as np

from interaction_generation.geometry import OriginalMesh, check_meshes, self_crossings


def box(lo, hi):
    x, y, z = lo
    X, Y, Z = hi
    vertices = np.array([[x,y,z], [X,y,z], [X,Y,z], [x,Y,z],
                         [x,y,Z], [X,y,Z], [X,Y,Z], [x,Y,Z]], dtype=float)
    faces = np.array([[0,2,1], [0,3,2], [4,5,6], [4,6,7], [0,1,5], [0,5,4],
                      [1,2,6], [1,6,5], [2,3,7], [2,7,6], [3,0,4], [3,4,7]])
    return vertices, faces


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.vertices, self.faces = box([0,0,0], [1,1,1])
        self.mesh = OriginalMesh(self.vertices, self.faces, {"top":[2,3]})

    def test_finite_surface_distances(self):
        query = self.mesh.nearest([[0.25,0.5,1.002], [1.03,0.5,1.0]], "top")
        np.testing.assert_allclose(query.distance_m, [0.002,0.03])
        np.testing.assert_allclose(query.normal, [[0,0,1], [0,0,1]])
        self.assertTrue(set(query.face_id) <= {2,3})

    def test_crossing_and_containment_are_independent(self):
        for label, lo, hi, inside in [
            ("crossing", [0.5,0.2,0.1], [1.2,0.5,0.4], False),
            ("inside", [0.25,0.25,0.25], [0.5,0.5,0.5], True),
            ("enclosing CAD", [-1,-1,-1], [2,2,2], True),
            ("separate", [0,0,1.001], [1,1,2], False),
        ]:
            with self.subTest(label=label):
                vertices, faces = box(lo, hi)
                result = check_meshes(vertices, faces, self.mesh)
                self.assertEqual(bool(result["surface_pair_count"]), label == "crossing")
                if inside:
                    self.assertGreater(result["inside_body_vertices"] + result["inside_cad_vertices"], 0)
                self.assertEqual(result["status"], "pass" if label == "separate" else "fail")

    def test_open_surface_exposes_unknown_solid(self):
        surface = OriginalMesh(self.vertices, self.faces[2:4], {"top":[0,1]})
        vertices, faces = box([0,0,1.01], [1,1,2])
        self.assertEqual(check_meshes(vertices, faces, surface)["status"], "uncertain")

    def test_open_body_with_possible_containment_is_unknown(self):
        v, f = box([-1,-1,-1], [2,2,2])
        f = np.delete(f, [2,3], axis=0)
        self.assertEqual(check_meshes(v, f, self.mesh)["status"], "uncertain")

    def test_cached_face_indices_own_their_input(self):
        ids = np.array([2])
        cad = OriginalMesh(self.vertices, self.faces, {"top":ids})
        ids[0] = 0
        self.assertEqual(cad.nearest([[.8,.1,1]], "top").face_id.tolist(), [2])

    def test_shared_edge_is_boundary_contact(self):
        v, f = box([1,1,0], [2,2,1])
        seen = check_meshes(v, f, self.mesh)
        self.assertGreater(seen["surface_pair_count"], 0)
        self.assertEqual(seen["transverse_pair_count"], 0)

    def test_nonadjacent_self_crossing_only(self):
        vertices = [[0,0,0], [1,0,0], [0,1,0], [1,1,0],
                    [.2,.2,-1], [.2,.2,1], [.5,.2,1]]
        faces = [[0,1,2], [1,3,2], [4,5,6]]
        result = self_crossings(vertices, faces)
        self.assertEqual(result["pairs"], [[0,2]])
        self.assertEqual(self_crossings(vertices, faces, bulk=True), result)
