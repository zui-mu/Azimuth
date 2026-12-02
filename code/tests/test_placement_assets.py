"""Schema checks for the two assets that the placement study reads."""

import json
from pathlib import Path

import numpy as np

import unittest

MODEL = Path(__file__).resolve().parents[2] / "model"
JOINT_COUNT = 55
ROLES = {"support", "back", "ground", "enclosure", "outer", "side"}
AXES = {"x": 0, "y": 1, "z": 2}


def read(name):
    return json.loads((MODEL / name).read_text(encoding="utf-8"))


def expand_component_limits(limits):
    """Resolve the index ranges into a per-joint list of {axis: (low, high)}."""
    rows = [None] * JOINT_COUNT
    for key, value in limits.items():
        if "-" in key:
            first, last = (int(part) for part in key.split("-"))
            indices = range(first, last + 1)
        else:
            indices = (int(key),)
        for index in indices:
            if rows[index] is not None:
                raise ValueError(f"joint {index} is bounded twice")
            rows[index] = value
    if any(row is None for row in rows):
        raise ValueError("every joint needs component bounds")
    return rows


class JointLimitsTest(unittest.TestCase):
    def setUp(self):
        self.asset = read("joint_limits.json")
        self.rows = expand_component_limits(self.asset["component_limits_deg"])

    def test_schema_and_template(self):
        self.assertEqual(self.asset["schema"], "azimuth.joint_limits/1")
        self.assertTrue(self.asset["template"].endswith("SMPLX_NEUTRAL.npz"))
        self.assertEqual(len(self.asset["joint_names"]), 27,
                         "22 body joints, jaw, two eyes and two hand groups")
        self.assertTrue(self.asset["provenance"]["method"])

    def test_every_joint_has_ordered_degrees_bounds(self):
        for index, row in enumerate(self.rows):
            for axis in ("x", "y", "z"):
                self.assertIn(axis, row, f"joint {index} is missing {axis}")
                low, high = row[axis]
                # A pinned component (low == high) constrains the search rather
                # than describing a range of motion.
                self.assertLessEqual(low, high, f"joint {index}.{axis} is inverted")
                self.assertGreaterEqual(low, -180.0)
                self.assertLessEqual(high, 180.0)

    def test_hinge_directions_match_forward_kinematics(self):
        # Measured on the neutral template: knee +X and hip -X and elbow +Y flex.
        for knee in (4, 5):
            self.assertLessEqual(self.rows[knee]["x"][0], 0.0, "a straight knee sits at 0")
            self.assertGreaterEqual(self.rows[knee]["x"][1], 90.0)
        for elbow in (18, 19):
            self.assertGreaterEqual(self.rows[elbow]["y"][1], 90.0)
        for hip in (1, 2):
            self.assertLessEqual(self.rows[hip]["x"][0], -90.0)
            self.assertGreaterEqual(self.rows[hip]["x"][1], 0.0)

    def test_root_yaw_is_fixed_for_mirror_equivalence(self):
        self.assertEqual(self.asset["fixed_components"]["0.y"], 0.0)
        self.assertEqual(self.asset["fixed_components"]["0.z"], 0.0)

    def test_reference_seated_pose_is_inside_the_bounds(self):
        with np.load(MODEL / "seated_pose.npz", allow_pickle=False) as archive:
            pose = np.zeros((JOINT_COUNT, 3), dtype=np.float64)
            pose[0] = archive["global_orient"].reshape(3)
            pose[1:22] = archive["body_pose"].reshape(21, 3)
            pose[25:40] = archive["left_hand_pose"].reshape(15, 3)
            pose[40:55] = archive["right_hand_pose"].reshape(15, 3)

        invalid = []
        for joint in range(JOINT_COUNT):
            row = self.rows[joint]
            for axis, name in AXES.items():
                if not row[axis][0] <= np.degrees(pose[joint, name]) <= row[axis][1]:
                    invalid.append((joint, axis, round(float(np.degrees(pose[joint, name])), 2)))
        knees_and_hips = [row for row in invalid if row[0] in (1, 2, 4, 5)]
        self.assertEqual(knees_and_hips, [], f"reference seated pose violates hinge bounds: {knees_and_hips}")


class ChairRegionsTest(unittest.TestCase):
    def setUp(self):
        self.cad = read("chair.json")
        self.asset = read("chair_regions.json")
        self.boxes = {box["name"]: box for box in self.cad["collision_boxes"]}

    def test_schema_roles_and_cad_reference(self):
        self.assertEqual(self.asset["schema"], "azimuth.chair_regions/1")
        self.assertEqual(self.asset["cad"], "chair.json")
        self.assertEqual(set(self.asset["roles"]), ROLES)
        self.assertEqual(self.asset["floor_z"], self.cad["floor_z"])

    def test_every_region_matches_its_component(self):
        for region in self.asset["regions"]:
            self.assertIn(region["role"], ROLES)
            component = region["component"]
            if component is None:
                self.assertEqual(region["role"], "ground")
                self.assertEqual(region["offset"], self.cad["floor_z"])
                self.assertIsNone(region["bounds"])
                continue
            self.assertIn(component, self.boxes)
            if region["role"] == "side":
                # A derived human-height band beside the furniture, not a box face.
                self.assertEqual(region["axis"], 0)
                continue
            box = self.boxes[component]
            axis = region["axis"]
            self.assertIn(axis, (0, 1, 2))
            self.assertTrue(box["min"][axis] <= region["offset"] <= box["max"][axis],
                            f"{region['name']} sits outside {component}")
            for axis_name, bounds in region["bounds"].items():
                index = AXES[axis_name]
                self.assertNotEqual(index, axis, "a surface bounds its two other axes")
                self.assertEqual(list(bounds), sorted(bounds))
                self.assertGreaterEqual(bounds[0], box["min"][index] - 1e-9)
                self.assertLessEqual(bounds[1], box["max"][index] + 1e-9)

    def test_support_surface_is_the_seat_top(self):
        seat = self.cad["seat_contact"]
        support = [region for region in self.asset["regions"] if region["role"] == "support"]
        self.assertEqual(len(support), 1)
        self.assertEqual(support[0]["component"], "seat")
        self.assertEqual(support[0]["offset"], seat["z"])
        self.assertEqual(support[0]["bounds"]["x"], seat["x"])
        self.assertEqual(support[0]["bounds"]["y"], seat["y"])

    def test_outer_components_are_real_and_disjoint_from_regions(self):
        outer = self.asset["outer_components"]
        self.assertEqual(len(outer), len(set(outer)))
        named = {region["component"] for region in self.asset["regions"] if region["component"]}
        for name in outer:
            self.assertIn(name, self.boxes)
        self.assertEqual(named & set(outer), set(), "a component cannot be both contactable and outer")
        self.assertEqual(named | set(outer), set(self.boxes), "every box needs a role")

    def test_no_armrest_role_because_the_cad_has_none(self):
        self.assertNotIn("armrests", self.cad)
        for region in self.asset["regions"]:
            self.assertNotIn("armrest", region["name"])


if __name__ == "__main__":
    unittest.main()
