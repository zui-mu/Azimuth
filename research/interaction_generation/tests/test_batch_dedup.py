import json
import unittest

import numpy as np

from interaction_generation.batch_dedup import deduplicate


def seated_joints():
    """A fixed synthetic body in CAD +Z, with no licensed template dependency."""
    j = np.zeros((55, 3))
    j[0] = [0., 0., .49]
    j[1:3] = [[-.11, .01, .48], [.11, .01, .48]]
    j[4:6] = [[-.16, .39, .455], [.16, .39, .455]]
    j[7:9] = [[-.19, .42, .065], [.19, .42, .065]]
    j[10:12] = [[-.19, .55, .035], [.19, .55, .035]]
    j[12] = [0., .025, 1.01]
    j[15] = [0., .03, 1.23]
    j[16:18] = [[-.18, .02, .99], [.18, .02, .99]]
    j[18:20] = [[-.25, .14, .745], [.25, .14, .745]]
    j[20:22] = [[-.22, .31, .56], [.22, .31, .56]]
    return j


def rotate_yaw(joints, angle):
    radians = np.deg2rad(angle)
    c, s = np.cos(radians), np.sin(radians)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    return (joints - joints[0]) @ rotation.T + joints[0]


def rotate_trunk(joints, angle):
    altered = joints.copy()
    radians = np.deg2rad(angle)
    c, s = np.cos(radians), np.sin(radians)
    rotation = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    altered[12] = (joints[12] - joints[0]) @ rotation.T + joints[0]
    return altered


def contact(part, surface, semantic, role="support"):
    return {"body_part": part, "surface": surface, "semantic": semantic, "role": role}


def candidate(case_id, j=None, *, category="sit", contacts=None):
    if contacts is None:
        contacts = [contact("pelvis", "bench_a", "bench_top"),
                    contact("left_sole", "ground", "ground"),
                    contact("right_sole", "ground", "ground")]
    return {"id": case_id, "category": category, "contacts": contacts,
            "joints_m": seated_joints() if j is None else j}


class BatchDedupTests(unittest.TestCase):
    def test_empty_and_exact_repeats_are_json_ready(self):
        empty = deduplicate([])
        self.assertEqual(empty["categories"], [])
        self.assertEqual(empty["category_coverage"], 0)
        self.assertEqual(empty["unique_pose_count"], 0)
        self.assertEqual(empty["placement_variant_count"], 0)
        self.assertEqual(empty["additional_placement_variant_count"], 0)
        a = candidate("same")
        b = candidate("same", a["joints_m"].tolist())
        b["q"] = np.full((55, 3), .5)
        b["t"] = np.array([4., 1., -3.])
        report = deduplicate([a, b, a])
        self.assertEqual(report["unique_pose_count"], 1)
        self.assertEqual(report["placement_variant_count"], 1)
        self.assertEqual(report["additional_placement_variant_count"], 0)
        self.assertEqual(report["clusters"][0]["representative_id"], "same")
        self.assertEqual([x["input_index"] for x in report["assignments"]], [0, 1, 2])
        self.assertEqual([x["placement_representative_index"] for x in report["assignments"]], [0, 0, 0])
        self.assertEqual(json.dumps(deduplicate([a, b, a]), allow_nan=False),
                         json.dumps(report, allow_nan=False))

    def test_translation_and_yaw_change_placement_only(self):
        j = seated_joints()
        report = deduplicate([
            candidate("first", j), candidate("along", j + [.26, 0., 0.]),
            candidate("around", rotate_yaw(j, 65) + [.26, 0., 0.]),
            candidate("repeat", rotate_yaw(j, 65) + [.26, 0., 0.]),
        ])
        self.assertEqual(report["unique_pose_count"], 1)
        self.assertEqual(report["placement_variant_count"], 3)
        self.assertEqual(report["additional_placement_variant_count"], 2)
        a, b, c, d = report["assignments"]
        self.assertEqual([x["pose_representative_id"] for x in (a, b, c, d)], ["first"] * 4)
        self.assertEqual(d["placement_representative_id"], "around")
        self.assertEqual(c["pose"]["decision"], "matched")
        self.assertTrue(any(t["yaw_delta_deg"] > 64.9 for t in c["placement"]["comparisons"]))

    def test_shape_and_uniform_scale_do_not_split_identical_directions(self):
        j = seated_joints()
        root = j[0]
        altered = (j - root) * 1.17 + root
        for hip, knee, ankle, toe in ((1, 4, 7, 10), (2, 5, 8, 11)):
            altered[knee] = altered[hip] + .86 * (j[knee] - j[hip])
            altered[ankle] = altered[knee] + 1.08 * (j[ankle] - j[knee])
            altered[toe] = altered[ankle] + (j[toe] - j[ankle])
        report = deduplicate([candidate("base", j), candidate("different_lengths", altered)])
        self.assertEqual(report["unique_pose_count"], 1)
        self.assertEqual(report["placement_variant_count"], 1)
        self.assertLess(report["assignments"][1]["pose"]["comparisons"][0]["weighted_rms_deg"], 1e-8)

    def test_minor_head_wrist_and_elbow_motion_does_not_split_pose(self):
        j = seated_joints()
        altered = j.copy()
        altered[15] += [.045, -.021, 0.]
        altered[18] += [.013, -.009, -.004]
        altered[20] += [-.007, -.009, .002]
        report = deduplicate([candidate("base", j), candidate("small_motion", altered)])
        self.assertEqual(report["unique_pose_count"], 1)
        self.assertTrue(report["assignments"][1]["pose"]["comparisons"][0]["matched"])

    def test_distinct_torso_lean_splits_and_logs_threshold(self):
        j = seated_joints()
        report = deduplicate([candidate("upright", j), candidate("lean", rotate_trunk(j, 41.))])
        self.assertEqual(report["unique_pose_count"], 2)
        self.assertEqual(report["placement_variant_count"], 2)
        match = report["assignments"][1]["pose"]
        self.assertEqual(match["decision"], "different_pose")
        checked = match["comparisons"][0]
        self.assertIn("max_axial_deg", checked["failed_thresholds"])
        self.assertGreater(checked["segment_deltas_deg"]["trunk"], match["thresholds"]["max_axial_deg"])

    def test_canonical_contacts_split_roles_and_sides_but_not_instances(self):
        l = [contact("left_palm", "rail_a", "left_armrest", "touch")]
        other = [contact("left_palm", "rail_b", "left_armrest", "touch")]
        changed_side = [contact("right_palm", "rail_b", "left_armrest", "touch")]
        changed_load = [contact("right_palm", "rail_b", "left_armrest", "support")]
        report = deduplicate([
            candidate("left", contacts=l),
            candidate("same_contact_new_rail", contacts=other),
            candidate("right", contacts=changed_side),
            candidate("right_load", contacts=changed_load),
            candidate("new_category", category="squat", contacts=l),
            candidate("third_category", category="stand_brace", contacts=l),
        ])
        self.assertEqual(report["category_coverage"], 3)
        self.assertEqual(report["categories"], ["sit", "squat", "stand_brace"])
        self.assertEqual(report["unique_pose_count"], 5)
        self.assertEqual(report["placement_variant_count"], 6)
        self.assertEqual(report["additional_placement_variant_count"], 1)
        self.assertEqual(report["assignments"][1]["pose_representative_id"], "left")
        self.assertEqual(report["assignments"][1]["placement"]["comparisons"][0]["failed_thresholds"],
                         ["surface_instances"])
        self.assertEqual(report["assignments"][2]["pose"]["decision"], "different_contact_topology")

    def test_contact_order_duplicates_aliases_and_free_cues_are_neutral(self):
        a = [contact("left_palm", "top", "tabletop", "touch"),
             contact("right_sole", "ground", "ground")]
        b = [contact("right_sole", "ground", "floor"),
             contact("left_palm", "top", "work_surface", "touch"),
             contact("left_palm", "top", "work_surface", "touch"),
             contact("right_palm", "rail_d", "right_armrest", "clearance"),
             {"body_part": "left_elbow", "role": "free"}]
        report = deduplicate([candidate("a", contacts=a), candidate("b", contacts=b)])
        self.assertEqual(report["unique_pose_count"], 1)
        self.assertEqual(report["placement_variant_count"], 1)

    def test_placement_boundaries_and_yaw_wrap(self):
        j = rotate_yaw(seated_joints(), 179.)
        report = deduplicate([
            candidate("origin", j),
            candidate("inclusive", j + [.075, 0., 0.]),
            candidate("just_out", j + [.075001, 0., 0.]),
            candidate("wrap", rotate_yaw(j, 2.)),
            candidate("angle_inclusive", rotate_yaw(j, 12.)),
            candidate("angle_out", rotate_yaw(j, 12.001)),
        ])
        self.assertEqual(report["unique_pose_count"], 1)
        self.assertEqual(report["placement_variant_count"], 3)
        a = {row["candidate_id"]: row for row in report["assignments"]}
        self.assertEqual(a["inclusive"]["placement_representative_id"], "origin")
        self.assertEqual(a["wrap"]["placement_representative_id"], "origin")
        self.assertEqual(a["angle_inclusive"]["placement_representative_id"], "origin")
        self.assertAlmostEqual(a["wrap"]["placement"]["comparisons"][0]["yaw_delta_deg"], 2.)

    def test_pose_boundary_and_first_representative_break_chains(self):
        j = seated_joints()
        report = deduplicate([candidate("first", j), candidate("at_limit", rotate_trunk(j, 16.)),
                              candidate("beyond", rotate_trunk(j, 16.001))])
        self.assertEqual(report["unique_pose_count"], 2)
        self.assertEqual([x["pose_representative_id"] for x in report["assignments"]],
                         ["first", "first", "beyond"])
        self.assertAlmostEqual(report["assignments"][1]["pose"]["comparisons"][0]["max_axial_deg"], 16.)

    def test_invalid_geometry_and_active_contact_fail_explicitly(self):
        j = seated_joints()
        j[4, 0] = np.nan
        bad = [candidate("nan", j), candidate("short", seated_joints()[:21]),
               candidate("bad_category", category="jump"),
               candidate("no_semantic", contacts=[{"body_part": "left_sole", "surface": "ground",
                                                    "role": "support"}])]
        for row in bad:
            with self.subTest(candidate=row["id"]):
                with self.assertRaises(ValueError):
                    deduplicate([row])
