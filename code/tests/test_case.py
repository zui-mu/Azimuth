"""Tests for the calibrated synthetic photo case used by the first milestone."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from azimuth.case import load_cameras, verify_case


WIDTH = 128
HEIGHT = 96


class CaseTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.case = self.root / "case"
        self.output = self.root / "output"
        (self.case / "images").mkdir(parents=True)
        (self.case / "reference").mkdir()

        self.cameras = [
            self.camera("front", [-0.02, 0.0, 3.0]),
            self.camera("left", [0.30, -0.03, 3.1]),
            self.camera("right", [-0.28, 0.06, 2.9]),
        ]
        self.side = self.camera("side", [0.48, 0.08, 3.0], "reference")
        for camera in [*self.cameras, self.side]:
            Image.new("RGB", (WIDTH, HEIGHT)).save(self.case / camera["image"])

        self.write_json("cameras.json", self.cameras)
        self.write_json("reference/eval_camera.json", self.side)
        joints = {
            "left_knee": [-0.11, 0.12, 0.47],
            "right_knee": [0.15, 0.08, 0.42],
        }
        seat_points = {"seat_front_left": [-0.22, 0.25, 0.45]}
        self.points = {
            "joints_m": joints,
            "chair_points_m": seat_points,
            "pixels": {
                camera["id"]: {
                    name: self.project(camera, point)
                    for name, point in {**joints, **seat_points}.items()
                }
                for camera in [*self.cameras, self.side]
            },
        }
        self.write_json("reference/points.json", self.points)

    def write_json(self, name, value):
        (self.case / name).write_text(json.dumps(value), encoding="utf-8")

    @staticmethod
    def camera(camera_id, translation, directory="images"):
        return {
            "id": camera_id,
            "image": f"{directory}/{camera_id}.png",
            "width": WIDTH,
            "height": HEIGHT,
            "K": [[100, 0, WIDTH / 2], [0, 100, HEIGHT / 2], [0, 0, 1]],
            "R": [[-1, 0, 0], [0, 0, -1], [0, -1, 0]],
            "t": translation,
            "distortion": [0] * 5,
        }

    @staticmethod
    def project(camera, point):
        x, y, depth = np.asarray(camera["R"]) @ point + camera["t"]
        return [WIDTH / 2 + 100 * x / depth, HEIGHT / 2 + 100 * y / depth]

    def test_loads_input_without_reference_files(self):
        (self.case / "reference" / "eval_camera.json").unlink()
        (self.case / "reference" / "points.json").unlink()
        cameras = load_cameras(self.case)
        self.assertEqual([camera.id for camera in cameras], ["front", "left", "right"])

    def test_rejects_duplicate_ids(self):
        self.cameras[1]["id"] = self.cameras[0]["id"]
        self.write_json("cameras.json", self.cameras)
        with self.assertRaises(ValueError):
            load_cameras(self.case)

    def test_rejects_reference_image_as_input(self):
        self.cameras[2]["image"] = self.side["image"]
        self.write_json("cameras.json", self.cameras)
        with self.assertRaises(ValueError):
            load_cameras(self.case)

    def test_rejects_two_input_cameras(self):
        self.write_json("cameras.json", self.cameras[:2])
        with self.assertRaises(ValueError):
            load_cameras(self.case)

    def test_rejects_invalid_camera_parameters(self):
        invalid_fields = [
            ("K", [[0, 0, 64], [0, 100, 48], [0, 0, 1]]),
            ("R", [[1, 0, 0], [0, 1, 0], [0, 0, -1]]),
            ("t", [0.0, 0.0]),
            ("t", [0.0, float("nan"), 3.0]),
            ("distortion", [0.1, 0, 0, 0, 0]),
        ]
        for name, value in invalid_fields:
            with self.subTest(field=name, value=value):
                invalid = {**self.cameras[0], name: value}
                self.write_json("cameras.json", [invalid, *self.cameras[1:]])
                with self.assertRaises(ValueError):
                    load_cameras(self.case)

    def test_rejects_decoded_dimensions_mismatch(self):
        Image.new("RGB", (WIDTH + 1, HEIGHT)).save(self.case / self.cameras[0]["image"])
        with self.assertRaises(ValueError):
            load_cameras(self.case)

    def test_checks_four_projections_and_recovers_two_joints_from_three_inputs(self):
        metrics = verify_case(self.case, self.output)
        self.assertEqual(metrics["input_camera_ids"], ["front", "left", "right"])
        self.assertEqual(metrics["evaluation_camera_id"], "side")
        self.assertEqual(metrics["joint_count"], 2)
        self.assertLess(metrics["maximum_projection_error_px"], 1.0)
        self.assertLess(metrics["maximum_joint_error_mm"], 0.05)

    def test_rejects_bad_held_out_projection(self):
        self.points["pixels"]["side"]["left_knee"][0] += 3.0
        self.write_json("reference/points.json", self.points)
        with self.assertRaises(ValueError):
            verify_case(self.case, self.output)


if __name__ == "__main__":
    unittest.main()
