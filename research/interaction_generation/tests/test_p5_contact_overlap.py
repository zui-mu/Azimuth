import unittest

import numpy as np

from interaction_generation.geometry import OriginalMesh, check_meshes
from test_geometry import box


def inspect(vertices, faces, cad, contacts, strict, *, area=.005, volume=1e-5):
    from interaction_generation.p5_contact_overlap import OverlapPolicy, inspect_declared_overlap

    return inspect_declared_overlap(
        vertices, faces, cad, contacts, strict, OverlapPolicy(.003, area, volume)
    )


def palm_contact(**kwargs):
    return dict(body_part="right_palm", surface="top", role="support",
                samples=[0, 1, 2, 3], body_face_ids=list(range(12))) | kwargs


class DeclaredOverlapTests(unittest.TestCase):
    def setUp(self):
        self.cad = OriginalMesh(*box([0., 0., 0.], [1., 1., .5]), {"top": [2, 3]})

    def palm(self, low=.498, left=.2):
        return box([left, .2, low], [left + .04, .24, .55])

    def test_shallow_finite_overlap_has_depth_area_volume_and_support_projections(self):
        vertices, faces = self.palm()
        strict = check_meshes(vertices, faces, self.cad)
        self.assertEqual(strict["status"], "fail")
        result = inspect(vertices, faces, self.cad, [palm_contact()], strict)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["allowed_surface_pairs"], strict["surface_pairs"])
        self.assertEqual(result["allowed_inside_body_ids"], [0, 1, 2, 3])
        patch, = result["patches"]
        self.assertAlmostEqual(patch["max_depth_m"], .002)
        self.assertAlmostEqual(patch["area_m2"], .04 * .04 + 4 * .04 * .002)
        self.assertAlmostEqual(patch["volume_proxy_m3"], .04 * .04 * .002)
        self.assertEqual(patch["sample_ids"], [0, 1, 2, 3])
        np.testing.assert_allclose(patch["signed_distances_m"], [-.002] * 4)
        np.testing.assert_allclose(np.asarray(patch["points_m"])[:, 2], .5)
        self.assertTrue(patch["intrusions"])

    def test_touch_uses_its_own_named_patch_and_has_projection_evidence(self):
        vertices, faces = self.palm()
        strict = check_meshes(vertices, faces, self.cad)
        result = inspect(vertices, faces, self.cad, [palm_contact(role="touch")], strict)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["patches"][0]["role"], "touch")

    def test_deep_penetration_and_explicit_area_or_volume_caps(self):
        for depth, caps, reason in [
            (.004, {}, "depth_exceeded"),
            (.002, {"area": .0015}, "area_exceeded"),
            (.002, {"volume": .000003}, "volume_proxy_exceeded"),
        ]:
            with self.subTest(reason=reason):
                vertices, faces = self.palm(low=.5 - depth)
                strict = check_meshes(vertices, faces, self.cad)
                result = inspect(vertices, faces, self.cad, [palm_contact()], strict, **caps)
                self.assertEqual(result["status"], "fail")
                self.assertEqual(result["reason"], reason)
                self.assertAlmostEqual(result["patches"][0]["max_depth_m"], depth)
                self.assertEqual(result["allowed_surface_pairs"], [])

    def test_contact_cannot_exempt_another_body_patch_or_clearance_role(self):
        vertices, faces = self.palm()
        strict = check_meshes(vertices, faces, self.cad)
        for contact in (palm_contact(body_face_ids=[0, 1]), palm_contact(role="clearance")):
            with self.subTest(contact=contact):
                result = inspect(vertices, faces, self.cad, [contact], strict)
                self.assertEqual(result["status"], "fail")
                self.assertEqual(result["reason"], "undeclared_surface_pair")

    def test_same_body_part_touching_another_face_is_blocked_at_patch_edge(self):
        vertices, faces = self.palm(left=.98)
        strict = check_meshes(vertices, faces, self.cad)
        result = inspect(vertices, faces, self.cad, [palm_contact()], strict)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["reason"], "undeclared_surface_pair")

    def test_true_triangle_crossing_without_any_contained_vertices_is_blocked(self):
        cad = OriginalMesh(*box([.30, .30, .495], [.70, .70, .5]), {"top": [2, 3]})
        vertices, faces = box([.10, .45, .497], [.90, .55, .55])
        strict = check_meshes(vertices, faces, cad)
        self.assertEqual(strict["inside_body_vertices"] + strict["inside_cad_vertices"], 0)
        self.assertGreater(strict["transverse_pair_count"], 0)
        result = inspect(vertices, faces, cad, [palm_contact()], strict)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["reason"], "undeclared_surface_pair")

    def test_through_thin_component_is_blocked_even_if_both_sides_share_label(self):
        cad = OriginalMesh(*box([0., 0., .499], [1., 1., .5]), {"top": [0, 1, 2, 3]})
        vertices, faces = self.palm()
        strict = check_meshes(vertices, faces, cad)
        self.assertEqual(strict["inside_body_vertices"], 0)
        self.assertTrue({0, 1, 2, 3} <= {pair[1] for pair in strict["surface_pairs"]})
        result = inspect(vertices, faces, cad, [palm_contact()], strict)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["reason"], "incompatible_contact_patch")

    def test_through_thin_component_is_blocked_with_separately_declared_faces(self):
        cad = OriginalMesh(*box([0., 0., .499], [1., 1., .5]),
                           {"top": [2, 3], "bottom": [0, 1]})
        vertices, faces = self.palm(low=.497)
        mid = vertices[:4].copy()
        mid[:, 2] = .4995
        vertices = np.vstack((vertices, mid))
        lower = np.where(faces[4:] >= 4, faces[4:] + 4, faces[4:])
        upper = np.where(faces[4:] < 4, faces[4:] + 8, faces[4:])
        faces = np.vstack((faces[:4], lower, upper))
        strict = check_meshes(vertices, faces, cad)
        self.assertEqual(strict["inside_body_ids"], [8, 9, 10, 11])
        contacts = [
            palm_contact(samples=[4, 5, 6, 7], body_face_ids=list(range(12, 20))),
            palm_contact(body_part="left_palm", surface="bottom", samples=[0, 1, 2, 3],
                         body_face_ids=list(range(4, 12))),
        ]
        result = inspect(vertices, faces, cad, contacts, strict)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["reason"], "overlap_connects_contact_patches")

    def test_samples_only_allowance_requires_all_vertices_of_original_skin_faces(self):
        vertices, faces = self.palm()
        strict = check_meshes(vertices, faces, self.cad)
        result = inspect(vertices, faces, self.cad, [
            palm_contact(samples=list(range(8)), body_face_ids=None),
        ], strict)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["patches"][0]["sample_ids"], [0, 1, 2, 3])

    def test_void_or_open_mesh_does_not_certify_shallow_overlap(self):
        vertices, faces = self.palm()
        top_only = OriginalMesh(self.cad.vertices, self.cad.faces[[2, 3]], {"top": [0, 1]})
        strict = check_meshes(vertices, faces, top_only)
        result = inspect(vertices, faces, top_only, [palm_contact()], strict)
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["reason"], "unknown_cad_solid")

    def test_reverse_containment_and_open_body_are_never_exempted(self):
        vertices, faces = box([-.1, -.1, -.1], [1.1, 1.1, .6])
        strict = check_meshes(vertices, faces, self.cad)
        result = inspect(vertices, faces, self.cad, [palm_contact()], strict)
        self.assertEqual(result["reason"], "reverse_containment")

        vertices, faces = self.palm()
        faces = np.delete(faces, [2, 3], axis=0)
        strict = check_meshes(vertices, faces, self.cad)
        self.assertEqual(strict["status"], "fail")
        result = inspect(vertices, faces, self.cad, [palm_contact(body_face_ids=None)], strict)
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["reason"], "unknown_containment")
