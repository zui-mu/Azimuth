"""Exact original-face fixtures for the independent furniture surface parser."""

from collections import Counter
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from interaction_generation.surface_parser import BodyReference, bind_surface_regions, parse_surfaces


def edge_pairs(faces):
    for a, b, c in faces:
        yield from ((a, b), (b, c), (c, a))


def rim_edges(faces):
    directed = list(edge_pairs(faces))
    uses = Counter(tuple(sorted(e)) for e in directed)
    return [e for e in directed if uses[tuple(sorted(e))] == 1]


def extrude(points, top_triangles, z0, z1):
    """Close an exact triangulated plane, including concave outlines or holes."""
    points = np.asarray(points, dtype=float)
    top = np.asarray(top_triangles, dtype=np.int64)
    count = len(points)
    vertices = np.vstack([np.column_stack((points, np.full(count, z))) for z in (z0, z1)])
    faces = list(top[:, ::-1]) + list(top + count)
    for a, b in rim_edges(top):
        faces.extend(((a, b, b + count), (a, b + count, a + count)))
    return vertices, np.asarray(faces), np.arange(len(top), 2 * len(top))


def rectangular(x0, x1, y0, y1, z0, z1):
    return extrude([(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
                   [(0, 1, 2), (0, 2, 3)], z0, z1)


def collect(parts):
    """Keep exact source index offsets for separate closed mesh components."""
    vertices, faces, tops = [], [], []
    vertex_offset = face_offset = 0
    for v, f, top in parts:
        vertices.append(v)
        faces.append(f + vertex_offset)
        tops.append(top + face_offset)
        vertex_offset += len(v)
        face_offset += len(f)
    return np.vstack(vertices), np.vstack(faces), tops


def table(top=None, *, leg_centers=None):
    if top is None:
        top = rectangular(-.51, .51, -.34, .34, .722, .740)
    if leg_centers is None:
        leg_centers = [(x, y) for x in (-.43, .43) for y in (-.25, .25)]
    underside = top[0][:, 2].min() - .004
    legs = [rectangular(x - .025, x + .025, y - .025, y + .025, 0., underside)
            for x, y in leg_centers]
    return collect([top, *legs])


def chair():
    seat = rectangular(-.245, .245, -.215, .265, .419, .454)
    back = rectangular(-.233, .233, -.255, -.220, .452, .900)
    legs = [rectangular(x - .024, x + .024, y - .024, y + .024, 0., .415)
            for x in (-.201, .201) for y in (-.176, .223)]
    return collect([seat, back, *legs])


def beveled_top():
    levels = [(.51, .34, .700), (.51, .34, .725), (.482, .312, .753)]
    vertices = np.array([(s * x, t * y, z) for x, y, z in levels
                         for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    faces = [(0, 2, 1), (0, 3, 2)]
    for lower in (0, 4):
        for a in range(4):
            b = (a + 1) % 4
            faces.extend(((lower + a, lower + b, lower + b + 4),
                          (lower + a, lower + b + 4, lower + a + 4)))
    first_top = len(faces)
    faces.extend(((8, 9, 10), (8, 10, 11)))
    return vertices, np.asarray(faces), np.arange(first_top, len(faces))


def normalized_edges(edges):
    return {tuple(sorted(map(int, edge))) for edge in edges}


def geometric_edges(vertices, edges):
    return {tuple(sorted(tuple(vertices[i]) for i in edge)) for edge in edges}


def source_sets(result, semantic):
    return {frozenset(result["regions"][key])
            for key in result["semantic_regions"].get(semantic, ())}


class SurfaceParserRobustnessTests(unittest.TestCase):
    def parse(self, vertices, faces, **options):
        # The parser may repair orientation internally. Its input arrays are immutable evidence.
        v0, f0 = vertices.copy(), faces.copy()
        result = parse_surfaces(vertices, faces, body=BodyReference(), **options)
        np.testing.assert_array_equal(vertices, v0)
        np.testing.assert_array_equal(faces, f0)
        return result

    def patch(self, result, top_ids):
        expected = set(top_ids.tolist())
        matches = [p for p in result["patches"] if set(p["face_ids"]) == expected]
        self.assertEqual(len(matches), 1, (expected, [p["face_ids"] for p in result["patches"]]))
        return matches[0]

    def assert_original_rim(self, result, faces, top_ids):
        patch = self.patch(result, top_ids)
        self.assertEqual(normalized_edges(patch["boundary_edges"]),
                         normalized_edges(rim_edges(faces[top_ids])))

    def test_default_positive_z_up_and_positive_y_forward_understand_a_thin_table(self):
        vertices, faces, tops = table()
        result = self.parse(vertices, faces)
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(result["semantic_regions"]["floor"], ["ground"])
        self.assertNotIn("ground", result["regions"])
        self.assertIn(frozenset(tops[0]), source_sets(result, "work_surface"))
        self.assert_original_rim(result, faces, tops[0])
        undersurface = {0, 1}
        self.assertTrue(all(not (ids & undersurface) for ids in source_sets(result, "work_surface")))
        explicit = self.parse(vertices, faces, up=(0., 0., 1.), forward=(0., 1., 0.), ground_m=0.)
        self.assertEqual(result["status"], explicit["status"])
        self.assertEqual(source_sets(result, "work_surface"), source_sets(explicit, "work_surface"))

    def test_positive_y_defines_the_chair_back_facing_the_seat(self):
        vertices, faces, tops = chair()
        result = self.parse(vertices, faces)
        self.assertEqual(result["status"], "confirmed")
        self.assertIn(frozenset(tops[0]), source_sets(result, "seat"))
        facing_seat = frozenset(np.flatnonzero(np.all(np.isclose(vertices[faces, 1], -.220), axis=1)))
        rear = frozenset(np.flatnonzero(np.all(np.isclose(vertices[faces, 1], -.255), axis=1)))
        self.assertEqual(len(facing_seat), 2)
        self.assertEqual(len(rear), 2)
        regions = source_sets(result, "back") | source_sets(result, "backrest")
        self.assertIn(facing_seat, regions)
        self.assertNotIn(rear, regions)

    def test_rigid_frame_equivalence_with_up_forward_and_ground(self):
        vertices, faces, tops = table(beveled_top())
        original = self.parse(vertices, faces, ground_m=0.)
        rotation = Rotation.from_euler("yxz", [27., -34., 22.], degrees=True).as_matrix()
        shift = np.array([.72, -1.16, .39])
        up, forward = rotation[:, 2], rotation[:, 1]
        posed = self.parse(vertices @ rotation.T + shift, faces, up=up, forward=forward,
                           ground_m=float(shift @ up))
        self.assertEqual(original["status"], "confirmed")
        self.assertEqual(posed["status"], original["status"])
        self.assertEqual(set(posed["semantic_regions"]), set(original["semantic_regions"]))
        self.assertEqual(original["semantic_regions"]["floor"], ["ground"])
        self.assertEqual(posed["semantic_regions"]["floor"], ["ground"])
        for semantic in original["semantic_regions"].keys() - {"floor"}:
            self.assertEqual(source_sets(posed, semantic), source_sets(original, semantic))
        self.assert_original_rim(posed, faces, tops[0])
        with self.assertRaisesRegex(ValueError, "Node B"):
            bind_surface_regions(vertices @ rotation.T + shift, faces, posed)

    def test_reversed_and_partially_flipped_faces_report_closed_repair(self):
        vertices, faces, tops = table()
        clean = self.parse(vertices, faces)
        globally_reversed = faces[:, ::-1].copy()
        partial = faces.copy()
        indices = [tops[0][0], 7, 21]
        partial[indices] = partial[indices, ::-1]
        for f, expected_flips in ((globally_reversed, list(range(len(faces)))),
                                  (partial, indices)):
            with self.subTest(reversed_count=int(np.any(f != faces, axis=1).sum())):
                repaired = self.parse(vertices, f)
                self.assertEqual(repaired["status"], "confirmed")
                self.assertEqual(source_sets(repaired, "work_surface"), source_sets(clean, "work_surface"))
                self.assert_original_rim(repaired, faces, tops[0])
                self.assertNotEqual(repaired["topology"], clean["topology"])
                self.assertTrue(repaired["topology"]["closed"])
                self.assertTrue(repaired["topology"]["winding_repaired"])
                self.assertEqual(repaired["flipped_face_ids"], expected_flips)
                bound, semantics = bind_surface_regions(vertices, f, repaired)
                self.assertTrue(bound.closed)
                np.testing.assert_array_equal(bound.triangles, vertices[faces])
                self.assertEqual(semantics, repaired["semantic_regions"])

    def test_disjoint_coplanar_tops_remain_two_finite_patches(self):
        left = rectangular(-.86, -.055, -.34, .34, .715, .744)
        right = rectangular(.055, .86, -.34, .34, .715, .744)
        feet = [rectangular(x - .023, x + .023, y - .023, y + .023, 0., .711)
                for x in (-.70, -.19, .19, .70) for y in (-.23, .23)]
        vertices, faces, (a, b, *_) = collect([left, right, *feet])
        result = self.parse(vertices, faces)
        self.assertEqual(result["status"], "confirmed")
        self.assert_original_rim(result, faces, a)
        self.assert_original_rim(result, faces, b)
        regions = source_sets(result, "work_surface")
        self.assertIn(frozenset(a), regions)
        self.assertIn(frozenset(b), regions)
        self.assertNotIn(frozenset(np.r_[a, b]), regions)

    def test_slanted_surfaces_do_not_inherit_flat_ground_or_support_status(self):
        for degrees, expected_support in ((5., True), (33., False)):
            with self.subTest(degrees=degrees):
                vertices, faces, top = rectangular(-.51, .51, -.34, .34, .69, .75)
                vertices[:, 2] += vertices[:, 1] * np.tan(np.deg2rad(degrees))
                result = self.parse(vertices, faces, ground_m=0.)
                self.assert_original_rim(result, faces, top)
                surfaces = source_sets(result, "work_surface") | source_sets(result, "seat")
                self.assertEqual(frozenset(top) in surfaces, expected_support)
                self.assertEqual(result["semantic_regions"]["floor"], ["ground"])
                self.assertEqual(self.patch(result, top)["orientation"],
                                 "top" if expected_support else "angled")

    def test_bevel_is_not_inflated_into_the_flat_top(self):
        vertices, faces, tops = table(beveled_top())
        result = self.parse(vertices, faces)
        self.assertEqual(result["status"], "confirmed")
        expected = frozenset(tops[0])
        self.assertIn(expected, source_sets(result, "work_surface"))
        self.assert_original_rim(result, faces, tops[0])
        transition = set(range(10, 18))
        self.assertTrue(all(not (ids & transition) for ids in source_sets(result, "work_surface")))
        for first in range(10, 18, 2):
            self.assertEqual(self.patch(result, np.array([first, first + 1]))["orientation"], "angled")

    def test_hole_and_nonconvex_contour_preserve_all_original_rim_edges(self):
        outer = [(-.54, -.40), (.54, -.40), (.54, .40), (-.54, .40)]
        inner = [(-.17, -.14), (.17, -.14), (.17, .14), (-.17, .14)]
        ring = []
        for a in range(4):
            b = (a + 1) % 4
            ring.extend(((a, b, b + 4), (a, b + 4, a + 4)))
        concave = [(-.55, -.40), (.55, -.40), (.55, -.04), (-.06, -.04), (-.06, .40), (-.55, .40)]
        outline = [(0, 1, 3), (1, 2, 3), (0, 3, 5), (3, 4, 5)]
        for footprint, top_faces, expected_rim in ((outer + inner, ring, 8), (concave, outline, 6)):
            with self.subTest(vertices=len(footprint)):
                solid = extrude(footprint, top_faces, .718, .740)
                legs = None if expected_rim == 8 else [(-.42, -.25), (.42, -.25), (-.42, .25)]
                vertices, faces, tops = table(solid, leg_centers=legs)
                result = self.parse(vertices, faces)
                self.assertEqual(result["status"], "confirmed")
                self.assertIn(frozenset(tops[0]), source_sets(result, "work_surface"))
                self.assert_original_rim(result, faces, tops[0])
                self.assertEqual(len(self.patch(result, tops[0])["boundary_edges"]), expected_rim)

    def test_open_shell_is_uncertain_even_with_a_good_top(self):
        vertices, faces, tops = table()
        first_side = int(tops[0][-1] + 1)
        incomplete = np.delete(faces, first_side, axis=0)
        result = self.parse(vertices, incomplete)
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["topology"]["open_edges"], 3)
        with self.assertRaisesRegex(ValueError, "uncertain CAD"):
            bind_surface_regions(vertices, incomplete, result)

    def test_binding_rejects_foreign_original_mesh_and_face_order(self):
        vertices, faces, _ = table()
        result = self.parse(vertices, faces)
        shifted = vertices.copy()
        shifted[0, 0] += .001
        resampled = faces.copy()
        resampled[[0, 1]] = resampled[[1, 0]]
        for other_v, other_f in ((shifted, faces), (vertices, resampled)):
            with self.subTest(vertices_changed=other_v is shifted):
                with self.assertRaisesRegex(ValueError, "different original CAD"):
                    bind_surface_regions(other_v, other_f, result)

    def test_exact_seam_welding_preserves_source_faces_and_geometric_boundary(self):
        vertices, faces, tops = table()
        flat = self.parse(vertices, faces)
        soup = vertices[faces].reshape(-1, 3)
        soup_faces = np.arange(len(soup)).reshape(-1, 3)
        restored = self.parse(soup, soup_faces)
        self.assertEqual(restored["status"], "confirmed")
        self.assertEqual(restored["topology"]["open_edges"], 0)
        self.assertEqual(source_sets(restored, "work_surface"), source_sets(flat, "work_surface"))
        patch = self.patch(restored, tops[0])
        self.assertEqual(geometric_edges(soup, patch["boundary_edges"]),
                         geometric_edges(vertices, rim_edges(faces[tops[0]])))
        bound, _ = bind_surface_regions(soup, soup_faces, restored)
        self.assertTrue(bound.closed)
        np.testing.assert_array_equal(bound.triangles, vertices[faces])

        cracked = soup.copy()
        cracked[0, 2] -= .0004
        open_result = self.parse(cracked, soup_faces)
        self.assertEqual(open_result["status"], "uncertain")
        self.assertIn("open_edges", open_result["uncertainty"])

    def test_nested_and_intersecting_closed_shells_are_uncertain(self):
        outer = rectangular(-.5, .5, -.4, .4, 0., .74)
        nested = rectangular(-.16, .16, -.20, .20, .15, .30)
        intersecting = rectangular(.24, .72, -.16, .16, .51, .89)
        for part, ambiguity in ((nested, "nested_shells"),
                                (intersecting, "nonadjacent_intersections")):
            with self.subTest(ambiguity=ambiguity):
                vertices, faces, _ = collect([outer, part])
                result = self.parse(vertices, faces)
                self.assertTrue(result["topology"]["closed"])
                self.assertGreater(result["topology"][ambiguity], 0)
                self.assertIn(ambiguity, result["uncertainty"])
                self.assertEqual(result["status"], "uncertain")
                self.assertEqual(result["regions"], {})
                with self.assertRaisesRegex(ValueError, "uncertain CAD"):
                    bind_surface_regions(vertices, faces, result)

    def test_point_touch_is_pinched_without_open_edges(self):
        a = rectangular(-.4, 0., -.4, 0., 0., .3)
        b = rectangular(0., .4, 0., .4, .3, .6)
        vertices, faces, _ = collect([a, b])
        result = self.parse(vertices, faces)
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["topology"]["open_edges"], 0)
        self.assertEqual(result["topology"]["nonmanifold_edges"], 0)
        self.assertEqual(result["topology"]["pinched_vertices"], 1)
        self.assertIn("pinched_vertices", result["uncertainty"])
        self.assertEqual(result["regions"], {})

    def test_under_table_shelf_lacks_headroom_for_seat_semantics(self):
        tabletop = rectangular(-.51, .51, -.34, .34, .722, .740)
        shelf = rectangular(-.27, .27, -.22, .22, .425, .450)
        legs = [rectangular(x - .025, x + .025, y - .025, y + .025, 0., .717)
                for x in (-.43, .43) for y in (-.25, .25)]
        vertices, faces, tops = collect([tabletop, shelf, *legs])
        result = self.parse(vertices, faces)
        self.assertEqual(result["status"], "confirmed")
        patch = self.patch(result, tops[1])
        self.assertEqual(patch["orientation"], "top")
        self.assertAlmostEqual(patch["min_clearance_m"], .272)
        self.assertGreater(patch["clearance_required_m"], .272)
        self.assertEqual(patch["clear_fraction"], 0.)
        self.assertEqual(patch["effective_support_area_m2"], 0.)
        self.assertIn(frozenset(tops[0]), source_sets(result, "work_surface"))
        self.assertTrue(all(not (set(ids) & set(tops[1])) for ids in result["regions"].values()))

    def test_unused_vertices_do_not_bias_inferred_ground(self):
        vertices, faces, tops = table()
        result = self.parse(np.vstack([vertices, [0., 0., -2.]]), faces)
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(result["frame"]["ground_m"], 0.)
        self.assertIn(frozenset(tops[0]), source_sets(result, "work_surface"))

    def test_target_hip_width_screens_seat_without_changing_geometry(self):
        vertices, faces, top = rectangular(-.17, .17, -.22, .22, .42, .45)
        default = self.parse(vertices, faces, ground_m=0.)
        wide = parse_surfaces(vertices, faces, body=BodyReference(hip_width_m=.48), ground_m=0.)
        self.assertIn(frozenset(top), source_sets(default, "seat"))
        self.assertFalse(source_sets(wide, "seat"))
        self.assertEqual(self.patch(default, top)["boundary_edges"], self.patch(wide, top)["boundary_edges"])
