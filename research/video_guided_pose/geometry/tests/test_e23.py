import unittest
from fractions import Fraction

import numpy as np

from azimuth.geometry import look_at
from video_guided_pose.camera.track import camera_from_record, check_frame_times, sample_polyline, verify_cad_witness
from video_guided_pose.geometry.coarse import triangulate_point


class TrackTests(unittest.TestCase):
    def test_polyline_preserves_waypoint_and_distance(self):
        self.assertEqual(sample_polyline([[0, 0, 0], [1, 0, 0], [1, 3, 0]], .5).tolist(), [1, 1, 0])

    def test_frame_times_are_exact_and_ordered(self):
        self.assertEqual(check_frame_times([0, 1000, 2000], Fraction(1, 24000), 3), [0, 1000, 2000])
        with self.assertRaisesRegex(ValueError, "PTS"):
            check_frame_times([0, 2000, 1000], Fraction(1, 24000), 3)

    def test_track_checks_rotation_and_pixel_transform(self):
        row = look_at("source_0000", [2, 0, 1], [.3, .2, .5], focal_length=1280*32/36).calibration()
        row["pixel_from_source"] = np.eye(3).tolist()
        point = [.33, .12, .42]
        np.testing.assert_allclose(camera_from_record(row).project(point)[0],
                                   look_at("source_0000", [2, 0, 1], [.3, .2, .5],
                                           focal_length=1280*32/36).project(point)[0])
        row["pixel_from_source"][0][2] = 35
        with self.assertRaisesRegex(ValueError, "pixel transform"):
            camera_from_record(row)

    def test_cad_witness_rejects_swapped_camera_flipped_axis_and_mm_translation(self):
        a, b = [look_at(f"cam{i}", loc, [.3, .1, .5], focal_length=1280*32/36) for i, loc in
                enumerate(([2, 0, 1], [0., 3., 1.4]))]
        vertices = np.array([[.11, .2, .34], [-.18, .41, .06], [.12, -.05, .9]])
        row = {**a.calibration(), "pixel_from_source": np.eye(3).tolist(),
               "cad_uv_px": [a.project(point)[0].tolist() for point in vertices]}
        self.assertAlmostEqual(verify_cad_witness(row, vertices), 0.)
        flipped = np.diag([1., -1., -1.])
        for mismatch in ({"R": b.R, "t": b.t}, {"R": flipped @ a.R, "t": flipped @ a.t},
                         {"t": 1000*a.t}):
            with self.assertRaisesRegex(ValueError, "CAD"):
                verify_cad_witness({**row, **mismatch}, vertices)


class TriangulationTests(unittest.TestCase):
    def test_recover_known_metric_point_and_reject_wrong_wrist(self):
        xyz = np.array([.15, .19, .8])
        cameras = [look_at(str(i), loc, xyz) for i, loc in
                   enumerate([[3, 0, 1], [0, 3, 1], [-3, 0, 1], [0, -3, 1]])]
        coords = [cam.project(xyz)[0] for cam in cameras]
        coords[-1] = cameras[-1].project(xyz + [.31, .09, .2])[0]
        got = triangulate_point(cameras, coords, np.ones(4), np.ones(4, dtype=bool))
        np.testing.assert_allclose(got["point_m"], xyz, atol=1e-8)
        self.assertEqual(got["support"], ["0", "1", "2"])

    def test_weak_depth_returns_missing(self):
        xyz = np.array([.15, .19, .8])
        cameras = [look_at(str(i), loc, xyz) for i, loc in
                   enumerate([[3, 0, 1], [3, .001, 1]])]
        coords = [cam.project(xyz)[0] for cam in cameras]
        self.assertEqual(triangulate_point(cameras, coords, [1., 1.], [True, False])["status"],
                         "insufficient_views")
        self.assertEqual(triangulate_point(cameras, coords, [1., 1.], [True, True])["status"],
                         "low_parallax")
