from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from unified_v1 import contact_geometry_inputs
from unified_v1._core.case import decode_camera
from unified_v1._core.contact_data import RegisteredTriplet, load_inputs


def _cad():
    return {
        "units": "m",
        "floor_z": -0.45,
        "seat_contact": {"z": 0.0, "x": [-0.23, 0.23], "y": [-0.22, 0.22]},
        "collision_boxes": [
            {"name": "seat", "min": [-0.23, -0.22, -0.03], "max": [0.23, 0.22, 0.0]},
            {"name": "armrest_left", "min": [-0.30, -0.15, 0.20], "max": [-0.22, 0.15, 0.23]},
            {"name": "armrest_right", "min": [0.22, -0.15, 0.20], "max": [0.30, 0.15, 0.23]},
        ],
        "armrests": {
            "left": {"z": 0.23, "x": [-0.30, -0.22], "y": [-0.15, 0.15]},
            "right": {"z": 0.23, "x": [0.22, 0.30], "y": [-0.15, 0.15]},
        },
    }


class UnifiedCadContractTests(unittest.TestCase):
    def test_invalid_cad_geometry_is_rejected(self):
        from unified_v1.cad_contract import validate_cad

        invalid = [
            (("units",), "mm", "units"),
            (("floor_z",), float("inf"), "floor_z"),
            (("floor_z",), "-0.45", "floor_z"),
            (("seat_contact", "z"), float("nan"), r"seat_contact\.z"),
            (("seat_contact", "z"), -0.45, r"seat_contact\.z"),
            (("seat_contact", "z"), -0.46, r"seat_contact\.z"),
            (("seat_contact", "x"), [0.23, -0.23], r"seat_contact\.x"),
            (("seat_contact", "y"), [0.0, 0.0], r"seat_contact\.y"),
            (("seat_contact", "y"), [-0.22], r"seat_contact\.y"),
            (("collision_boxes",), [], "collision_boxes"),
            (("collision_boxes", 0, "min", 0), float("inf"), "collision_boxes"),
            (("collision_boxes", 0, "max", 2), -0.03, "collision_boxes"),
            (("collision_boxes", 1, "name"), "seat", "seat"),
            (("collision_boxes", 1, "name"), "SEAT", "SEAT"),
            (("collision_boxes", 1, "name"), "left_armrest", "armrest_left"),
            (("collision_boxes", 1, "name"), "Armrest_left", "armrest_left"),
            (("collision_boxes", 1, "name"), "side_rail", "armrest_left"),
            (("armrests",), {}, "armrest_left"),
            (("armrests", "left", "z"), 0.22, r"armrests\.left\.z"),
            (("armrests", "left", "x"), [-0.29, -0.22], r"armrests\.left\.x"),
            (("armrests", "right", "y"), [-0.16, 0.15], r"armrests\.right\.y"),
        ]
        for field_path, bad_value, error_field in invalid:
            with self.subTest(field=field_path, value=bad_value):
                cad = _cad()
                parent = cad
                for key in field_path[:-1]:
                    parent = parent[key]
                parent[field_path[-1]] = bad_value
                with self.assertRaisesRegex(ValueError, error_field):
                    validate_cad(cad)

    def test_valid_cad_with_and_without_armrests(self):
        from unified_v1.cad_contract import validate_cad

        cad = _cad()
        validate_cad(cad)
        cad["collision_boxes"] = cad["collision_boxes"][:1]
        del cad["armrests"]
        validate_cad(cad)

    def test_float32_rounding_cannot_collapse_supports_or_boxes(self):
        from unified_v1.cad_contract import validate_cad

        invalid = [
            (("floor_z",), -1e-46, r"seat_contact\.z must be above floor_z"),
            (("seat_contact", "x"), [1.0, 1.00000001], r"seat_contact\.x must be strictly increasing"),
            (("collision_boxes", 0, "min", 0), 0.2299999995, r"collision_boxes\[0\].*positive extent"),
            (("armrests", "right", "y"), [0.14999999999, 0.15], r"armrests\.right\.y must be strictly increasing"),
        ]
        for field_path, value, error in invalid:
            with self.subTest(field=field_path):
                cad = _cad()
                parent = cad
                for key in field_path[:-1]:
                    parent = parent[key]
                parent[field_path[-1]] = value
                with self.assertRaisesRegex(ValueError, error):
                    validate_cad(cad)

    def test_integral_cad_coordinates_produce_float_features(self):
        from unified_v1.cad_contract import validate_cad

        cad = {
            "units": "m",
            "floor_z": -1,
            "seat_contact": {"z": 0, "x": [0, 1], "y": [0, 1]},
            "collision_boxes": [{"name": "seat", "min": [0, 0, -1], "max": [1, 1, 0]}],
        }
        validate_cad(cad)
        boxes, _, supports = contact_geometry_inputs(cad, 1, "cpu")
        self.assertEqual(boxes.dtype, torch.float32)
        self.assertEqual(supports.dtype, torch.float32)
        np.testing.assert_array_equal(boxes[0, 0], [0, 0, -1, 1, 1, 0])
        np.testing.assert_array_equal(supports[0, :6], [-1, 0, 0, 1, 0, 1])


class UnifiedCameraContractTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.views = Path(temporary.name)
        (self.views / "images").mkdir()
        self.records = []
        for index, camera_id in enumerate(("left", "middle", "right")):
            image = f"images/{camera_id}.png"
            Image.new("RGB", (80, 60)).save(self.views / image)
            self.records.append({
                "id": camera_id,
                "image": image,
                "width": 80,
                "height": 60,
                "K": [[100, 0, 40], [0, 90, 30], [0, 0, 1]],
                "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "t": [index / 10, 0, 2],
                "distortion": [0] * 5,
            })
        ordered = tuple(reversed(self.records))
        self.triplet = RegisteredTriplet(
            self.views, _cad(), ("right", "middle", "left"), ordered, np.eye(4),
            tuple((self.views / row["image"]).read_bytes() for row in ordered), "hard_chair",
        )

    def test_decode_camera_rejects_nonzero_skew(self):
        for skew_px in (2e-6, -2e-6):
            with self.subTest(skew_px=skew_px):
                self.records[0]["K"][0][1] = skew_px
                with self.assertRaisesRegex(ValueError, "skew"):
                    decode_camera(self.views, self.records[0], "images")

    def test_decode_camera_rejects_coerced_calibration_values(self):
        invalid = {
            "K": [["100", 0, 40], [0, 90, 30], [0, 0, 1]],
            "R": [[True, 0, 0], [0, 1, 0], [0, 0, 1]],
            "t": [0, 0, "2"],
            "distortion": [False, 0, 0, 0, 0],
        }
        for field, value in invalid.items():
            with self.subTest(field=field):
                record = {**self.records[0], field: value}
                with self.assertRaisesRegex(ValueError, rf"left\.{field}"):
                    decode_camera(self.views, record, "images")

    def test_building_camera_features_rejects_nonzero_skew(self):
        self.records[1]["K"][0][1] = 2e-6
        with self.assertRaisesRegex(ValueError, "skew"):
            load_inputs(self.triplet)

    def test_camera_features_allow_roundoff_and_preserve_order(self):
        self.records[1]["K"][0][1] = -1e-6
        _, features = load_inputs(self.triplet)
        np.testing.assert_allclose(features[:, 9], [0.2, 0.1, 0.0])
        np.testing.assert_allclose(features[1, 12:], [1.25, 1.5, 0.5, 0.5])
