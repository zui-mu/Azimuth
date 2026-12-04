"""Tests for planner-independent furniture-orbit geometry and media identity."""

import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from video_guided_pose.camera import furniture_orbit


class FurnitureOrbitTest(unittest.TestCase):
    def test_orbit_preserves_metric_coordinates_and_periodic_motion(self):
        corners = np.array([[x, y, z] for x in (1.2, 3.4)
                            for y in (-2.1, -1.0) for z in (0., .9)])
        rows, witness = furniture_orbit.orbit_requests(corners, 144, 1280, 720, framing_height_m=0.)
        self.assertEqual(len(rows), 144)
        self.assertEqual((rows[0]["id"], rows[-1]["id"]), ("source_0000", "source_0143"))
        centers = np.array([row["center"] for row in rows])
        self.assertGreater(np.ptp(centers[:, 2]), .4)
        radii = np.linalg.norm(centers - corners.mean(axis=0), axis=1)
        np.testing.assert_allclose(radii, radii[0], rtol=1e-12)
        angles = np.arctan2(centers[:, 1] - corners.mean(axis=0)[1],
                            centers[:, 0] - corners.mean(axis=0)[0])
        steps = np.diff(np.unwrap(np.r_[angles, angles[0]]))
        np.testing.assert_allclose(steps, math.tau / len(rows), atol=1e-12)
        for row in rows:
            rotation = np.asarray(row["R"])
            np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rotation), 1.0)
            local = (witness - row["center"]) @ rotation.T
            f = 1280 * 32 / 36
            uv = f * local[:, :2] / local[:, 2, None] + [640, 360]
            self.assertTrue((local[:, 2] > .04).all())
            self.assertTrue((uv >= [.12 * 1280, .12 * 720]).all())
            self.assertTrue((uv <= [.88 * 1280, .88 * 720]).all())


    def test_low_furniture_default_reserves_ground_to_standing_height(self):
        for furniture_height in (.04, .48):
            with self.subTest(furniture_height=furniture_height):
                points = np.array([[x, y, z] for x in (-.3, .3) for y in (-.2, .2)
                                   for z in (0., furniture_height)])
                rows, corners = furniture_orbit.orbit_requests(points, 24, 1280, 720)
                np.testing.assert_allclose(corners.min(axis=0), [-.3, -.2, 0.])
                np.testing.assert_allclose(corners.max(axis=0), [.3, .2, 1.8])
                for row in rows:
                    local = (corners - row["center"]) @ np.asarray(row["R"]).T
                    uv = (1280 * 32 / 36) * local[:, :2] / local[:, 2, None] + [640, 360]
                    self.assertTrue((uv >= [.12 * 1280, .12 * 720]).all())
                    self.assertTrue((uv <= [.88 * 1280, .88 * 720]).all())

    def test_tall_furniture_preserves_height_and_ground_in_original_coordinates(self):
        points = np.array([[x, y, z] for x in (1., 2.) for y in (-3., -2.)
                           for z in (0., 2.35)])
        rows, corners = furniture_orbit.orbit_requests(points, 24, 1280, 720)
        np.testing.assert_allclose(corners.min(axis=0), points.min(axis=0))
        np.testing.assert_allclose(corners.max(axis=0), points.max(axis=0))
        aim = np.array([1.5, -2.5, 1.175])
        np.testing.assert_allclose(np.asarray(rows[0]["R"])[:2] @ (aim - rows[0]["center"]),
                                   np.zeros(2), atol=1e-12)

    def test_framing_height_override_and_below_ground_rejection(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., .5]])
        _, override = furniture_orbit.orbit_requests(points, 24, 1280, 720,
                                                     framing_height_m=1.2)
        _, furniture_only = furniture_orbit.orbit_requests(points, 24, 1280, 720,
                                                           framing_height_m=0.)
        self.assertEqual(override[:, 2].max(), 1.2)
        self.assertEqual(furniture_only[:, 2].max(), .5)
        with self.assertRaisesRegex(ValueError, "below z=0"):
            furniture_orbit.orbit_requests(points - [0., 0., .08], 24, 1280, 720)
    def test_obj_keeps_original_axes_and_resolves_relative_face_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            mesh = Path(directory) / "table.obj"
            mesh.write_text(
                "v 2 3 0\nv 3 3 0\nv 3 5 0\nv 2 5 0\nv 3 4 1\n"
                "f -5/-1 -4/-1 -3/-1 -2/-1 # base\nf 1//2 2//2 5//2\n",
                encoding="utf-8",
            )
            vertices, faces = furniture_orbit.read_obj_geometry(mesh)
        np.testing.assert_array_equal(vertices[0], [2, 3, 0])
        np.testing.assert_array_equal(vertices[-1], [3, 4, 1])
        self.assertEqual(faces, [(0, 1, 2, 3), (0, 1, 4)])

    def test_media_pts_use_stream_timebase_and_reject_bad_timeline(self):
        stream = {"width": 1280, "height": 720, "codec_name": "h264",
                  "pix_fmt": "yuv420p", "avg_frame_rate": "24/1",
                  "time_base": "1/12288"}
        media = {"streams": [stream], "frames": [{"pts": 0}, {"pts": 512}, {"pts": 1024}]}
        self.assertEqual(furniture_orbit.decoded_timeline(media, 3, 24, 1280, 720),
                         ("1/12288", [0, 512, 1024]))
        media["frames"][1]["pts"] = 513
        with self.assertRaisesRegex(ValueError, "PTS"):
            furniture_orbit.decoded_timeline(media, 3, 24, 1280, 720)

    def test_fractional_duration_must_represent_a_whole_number_of_frames(self):
        with self.assertRaisesRegex(ValueError, "whole number of frames"):
            furniture_orbit.capture_orbit(Path("table.obj"), Path("output"), blender=Path("blender"),
                                          ffmpeg=Path("ffmpeg"), ffprobe=Path("ffprobe"),
                                          duration_s=1.01)

    def test_capture_reports_actionable_worker_input_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mesh, output = root / "table.obj", root / "output"
            mesh.write_text("v 0 0 -1\n", encoding="utf-8")
            reason = "Furniture OBJ extends below z=0"

            def rejected_worker(command, **kwargs):
                (output / "blender_receipt.json").write_text(
                    json.dumps({"input_error": reason}), encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 1)

            with patch.object(furniture_orbit.subprocess, "run", side_effect=rejected_worker):
                with self.assertRaisesRegex(ValueError, "below z=0"):
                    furniture_orbit.capture_orbit(mesh, output, blender=Path("blender"),
                                                  ffmpeg=Path("ffmpeg"), ffprobe=Path("ffprobe"))
