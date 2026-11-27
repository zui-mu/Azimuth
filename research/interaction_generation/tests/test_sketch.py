import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from interaction_generation.sketch import CadBinding, SketchValidationError, load_sketch, validate_sketch


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def sample(name):
    return json.loads((ASSETS / f"sketch_{name}.json").read_text(encoding="utf-8"))


def table_binding():
    """Reconstruct the exact preflight tabletop OBJ bytes and its two named regions."""
    profile_xz = ((-.30, .70), (.30, .70), (.30, .72), (.27, .75), (-.30, .75))
    vertices = [f"v {x:.9f} {y:.9f} {z:.9f}\n" for y in (-.22, .22) for x, z in profile_xz]
    faces = ("1 2 3", "1 3 4", "1 4 5", "6 8 7", "6 9 8", "6 10 9", "1 6 7", "1 7 2", "2 7 8",
             "2 8 3", "3 8 9", "3 9 4", "4 9 10", "4 10 5", "5 10 6", "5 6 1")
    obj = "".join(vertices + [f"f {face}\n" for face in faces]).encode("ascii")

    def flat_top(point):
        x, y, z = point
        return -.30 <= x <= .27 and abs(y) <= .22 and abs(z - .75) <= 1e-8

    return CadBinding(hashlib.sha256(obj).hexdigest(), {
        "flat_top": flat_top,
        "ground_plane": lambda point: abs(point[2]) <= 1e-8,
    })


class SketchTests(unittest.TestCase):
    def test_three_grades_preserve_the_same_interaction_and_alternatives(self):
        precise = load_sketch(ASSETS / "sketch_precise.json", cad_binding=table_binding())
        coarse = load_sketch(ASSETS / "sketch_coarse.json")
        ambiguous = load_sketch(ASSETS / "sketch_ambiguous.json")
        self.assertEqual([len(r["hypotheses"]) for r in (precise, coarse, ambiguous)], [1, 1, 2])
        self.assertEqual({r["interaction_id"] for r in (precise, coarse, ambiguous)}, {"table_support_01"})
        self.assertEqual(precise, sample("precise"))
        self.assertEqual(coarse, sample("coarse"))
        self.assertEqual(ambiguous, sample("ambiguous"))
        self.assertEqual(coarse["hypotheses"][0]["pose_observations"][0]["direction_xy"], [-.6, -.8])
        for hypothesis, visible, hidden in zip(ambiguous["hypotheses"], ("left", "right"),
                                               ("right", "left"), strict=True):
            shown, occluded, feet = hypothesis["contacts"]
            self.assertEqual(shown["body_parts"], [f"{visible}_palm"])
            self.assertEqual(occluded["body_parts"], [f"{hidden}_palm"])
            self.assertEqual((occluded["visibility"], occluded["role"], occluded["surface_candidates"]),
                             ("occluded", "unknown", []))
            self.assertEqual(feet["body_parts"], ["left_sole", "right_sole"])

    def test_empty_observation_is_preserved(self):
        observation = sample("coarse")
        observation["hypotheses"] = [{"id": "insufficient_evidence", "contacts": [], "pose_observations": []}]
        self.assertIs(validate_sketch(observation), observation)

    def test_raw_rejects_invented_metric_anchor_or_truth_field(self):
        for key, value in (("target_xyz_m", [0., 0., .75]), ("ground_truth", "support")):
            with self.subTest(key=key), self.assertRaises(SketchValidationError):
                observation = sample("coarse")
                observation["hypotheses"][0]["contacts"][0][key] = value
                validate_sketch(observation)

    def test_bad_observation_identity_or_direction_is_rejected(self):
        for field, value in (("view_id", "missing_view"), ("direction_xy", [0., 0.]),
                             ("direction_xy", [float("nan"), 1.])):
            with self.subTest(field=field, value=value), self.assertRaises(SketchValidationError):
                observation = sample("coarse")
                observation["hypotheses"][0]["pose_observations"][0][field] = value
                validate_sketch(observation)
        observation = sample("coarse")
        observation["hypotheses"][0]["contacts"][0]["view_id"] = "unregistered"
        with self.assertRaisesRegex(SketchValidationError, "view ID"):
            validate_sketch(observation)

    def test_duplicate_view_and_hypothesis_ids_are_rejected_even_if_records_differ(self):
        observation = sample("coarse")
        observation["views"].append({**observation["views"][0], "image_size": [1, 1]})
        with self.assertRaisesRegex(SketchValidationError, "Duplicate view ID"):
            validate_sketch(observation)
        observation = sample("ambiguous")
        observation["hypotheses"][1]["id"] = observation["hypotheses"][0]["id"]
        with self.assertRaisesRegex(SketchValidationError, "Duplicate hypothesis ID"):
            validate_sketch(observation)

    def test_cad_checks_hash_and_authoritative_regions(self):
        binding = table_binding()
        for field, value, pattern in (("asset_sha256", "0" * 64, "digest"),
                                      ("units", "cm", "units"), ("frame", "camera", "frame")):
            with self.subTest(field=field), self.assertRaisesRegex(SketchValidationError, pattern):
                record = sample("precise")
                record[field] = value
                validate_sketch(record, cad_binding=binding)
        record = sample("precise")
        contact = record["hypotheses"][0]["contacts"][0]
        del contact["target_xyz_m"]
        self.assertIs(validate_sketch(record, cad_binding=binding), record)
        contact["region_id"] = "unregistered"
        with self.assertRaisesRegex(SketchValidationError, "region ID"):
            validate_sketch(record, cad_binding=binding)

    def test_cad_metric_coordinates_are_finite_and_checked_against_the_named_region(self):
        for index, point in ((0, [.29, .085, .75]), (0, [.248, .085, .74]), (2, [.53, .11, .1])):
            with self.subTest(point=point), self.assertRaisesRegex(SketchValidationError, "outside"):
                record = sample("precise")
                record["hypotheses"][0]["contacts"][index]["target_xyz_m"] = point
                validate_sketch(record, cad_binding=table_binding())
        for point in ([0., float("nan"), .75], [float("inf"), 0., .75], [0., .75]):
            with self.subTest(point=point), self.assertRaises(SketchValidationError):
                record = sample("precise")
                record["hypotheses"][0]["contacts"][0]["target_xyz_m"] = point
                validate_sketch(record)

    def test_schema_rejects_noncanonical_id(self):
        for value in ("path/segment", "valid-prefix\n", ""):
            with self.subTest(value=value), self.assertRaises(SketchValidationError):
                record = sample("precise")
                record["hypotheses"][0]["id"] = value
                validate_sketch(record)

    def test_load_rejects_duplicate_json_keys_and_non_json_numbers(self):
        for payload in ('{"units": "cm", "units": "m"}', '{"confidence": NaN}'):
            with self.subTest(payload=payload), patch.object(Path, "read_text", return_value=payload):
                with self.assertRaises(SketchValidationError):
                    load_sketch(ASSETS / "stub.json")


if __name__ == "__main__":
    unittest.main()
