"""Regression tests for local video frame selection and camera provenance."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from video_guided_pose.asset_contract import sha256
from video_guided_pose.assets.roundtrip import write_json
from video_guided_pose.video import furniture_frames as frames


def media(pts=(0, 2, 4, 6), *, time_base="1/48", **changes):
    return {
        "width": 100, "height": 100, "pts": list(pts), "time_base": time_base,
        "avg_frame_rate": "24/1", "rotation": 0, "pixel_aspect": "1:1",
        "display_matrix": None, "coded_crop": {}, **changes,
    }


def camera_row(index):
    angle = np.deg2rad(index * 20)
    cosine, sine = np.cos(angle), np.sin(angle)
    return {
        "id": f"source_{index}", "pts": index * 2, "time_base": "1/48", "width": 100, "height": 100,
        "K": [[100, 0, 50], [0, 100, 50], [0, 0, 1]],
        "R": [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]], "t": [0, 0, 3],
    }


def write_pair_manifest(source):
    path = source / "pair_manifest.json"
    write_json(path, {
        "source_kind": "paired_synthetic_blender_render",
        "scene": "paired-table-test",
        "camera_convention": "furniture_to_opencv",
        "source_artifacts": {name: sha256(source / name)
                             for name in ("empty_orbit.mp4", "camera_track.json")},
        "rendered_video_sha256": "a" * 64,
        "frames": [{"id": "source_0", "pts": 0, "time_base": "1/48"}],
    })
    return path


class FurnitureFrameTests(unittest.TestCase):
    def test_timeline_disallows_ambiguous_correspondence(self):
        cases = (
            (media(pts=(0, 2, 5, 6)), "variable_frame_rate"),
            (media(pts=(0, 3, 6, 9), avg_frame_rate="16/1"), "different_playback_duration"),
            (media(rotation=90), "display_geometry_mismatch"),
            (media(coded_crop={"left": 2}), "display_geometry_mismatch"),
            (media(pixel_aspect="4:3"), "display_geometry_mismatch"),
        )
        for candidate, reason in cases:
            with self.subTest(candidate=candidate):
                self.assertEqual(frames.timeline_issue(media(), candidate), reason)

    def test_times_match_through_an_exact_rational_conversion(self):
        candidate = media((0, 1000, 2000, 3000), time_base="1/24000")
        self.assertIsNone(frames.timeline_issue(media(), candidate))

    def test_source_and_generated_frames_map_across_rates_and_origins(self):
        source = media(range(10, 34), time_base="1/24")
        generated = media(range(90, 120), time_base="1/30", avg_frame_rate="30/1")
        self.assertIsNone(frames.timeline_issue(source, generated))
        expected = list(zip(range(0, 24, 4), range(0, 30, 5), strict=True))
        self.assertEqual(frames.matching_frames(source, generated), expected)

    def test_legacy_and_new_frame_indexes_are_equivalent(self):
        rows = [camera_row(i) for i in range(4)]
        legacy = frames.source_cameras({"frames": rows}, media())
        new = [{key: value for key, value in row.items() if key != "time_base"} | {"frame_index": i}
               for i, row in enumerate(rows)]
        self.assertEqual(legacy, frames.source_cameras({"time_base": "1/48", "frames": new}, media()))
        new[0]["frame_index"] = 1
        with self.assertRaisesRegex(ValueError, "frame indexes"):
            frames.source_cameras({"time_base": "1/48", "frames": new}, media())

    def test_body_scoring_retains_usable_partial_views_but_skips_fragments(self):
        xy = np.tile([50.0, 50.0], (133, 1))
        scores = np.full(133, .8)
        box = np.array([20, 15, 80, 90])
        complete = frames.assess_person((xy, scores, box), 100, 100)
        scores[:5] = 0
        scores[17:23] = 0
        partial = frames.assess_person((xy, scores, box), 100, 100)
        self.assertGreater(partial["quality"], 0)
        self.assertLess(partial["quality"], complete["quality"])
        self.assertIsNone(partial["rejection_reason"])
        scores[:] = 0
        scores[5] = .8
        fragment = frames.assess_person((xy, scores, box), 100, 100)
        self.assertEqual(fragment["rejection_reason"], "insufficient_body_landmarks")

    def test_selection_keeps_only_geometry_verified_diverse_original_frames(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source = root / "source"
        source.mkdir()
        empty, clip = source / "empty_orbit.mp4", root / "posed.mp4"
        empty.write_bytes(b"empty fixture")
        clip.write_bytes(b"posed fixture")
        write_json(source / "camera_track.json", {
            "schema_version": "e2-camera-track/1",
            "video_sha256": sha256(empty), "frames": [camera_row(i) for i in range(4)],
        })
        pair_manifest = write_pair_manifest(source)
        images = [np.full((100, 100, 3), (i, i * 2, i * 3), dtype=np.uint8) for i in range(6)]
        candidate_media = media(range(6), time_base="1/36", avg_frame_rate="36/1")
        statuses = {0: "mismatch", 3: "consistent"}

        class Detector:
            def infer(self, image):
                return np.tile([50.0, 50.0], (133, 1)), np.full(133, .9), [20, 15, 80, 90]

        def probe(path, *_):
            return media() if path == empty else candidate_media

        def decode(path, timeline):
            return iter(enumerate(images[:len(timeline["pts"])]))

        def inspect(empty_bgr, bgr, box):
            return {"status": statuses[int(bgr[0, 0, 0])]}

        self.enterContext(patch.object(frames, "probe_media", side_effect=probe))
        self.enterContext(patch.object(frames, "decode_frames", side_effect=decode))
        self.enterContext(patch.object(frames, "load_detector", return_value=(Detector(), {"model": "frozen"})))
        self.enterContext(patch.object(frames, "inspect_frame_alignment", side_effect=inspect))

        out = root / "result"
        report = frames.select_frames(source, clip, out, ffprobe=Path("ffprobe"), weights=root,
                                      sample_stride=1)
        self.assertEqual(report["status"], "insufficient_verified_frames")
        self.assertIs(report["reconstruction_ready"], False)
        self.assertEqual([row["source_camera"]["frame_index"] for row in report["selected"]], [2])
        self.assertEqual([row["generated_frame_index"] for row in report["selected"]], [3])
        self.assertEqual(report["matched_frame_count"], 2)
        self.assertEqual(report["source_pair_manifest"], str(pair_manifest))
        self.assertEqual(report["source_pair_manifest_sha256"], sha256(pair_manifest))
        self.assertEqual([row["camera_geometry_status"] for row in report["selected"]], ["consistent"])
        self.assertEqual(report["alignment_status_counts"], {
            "consistent": 1, "mismatch": 1, "insufficient_evidence": 0,
        })
        for row in report["selected"]:
            png = out / row["image"]
            np.testing.assert_array_equal(cv2.imread(str(png)), images[row["generated_frame_index"]])
            self.assertEqual(row["image_sha256"], sha256(png))

    def legacy_track(self, root):
        empty, clip = root / "empty_orbit.mp4", root / "posed.mp4"
        empty.write_bytes(b"empty fixture")
        clip.write_bytes(b"posed fixture")
        track_path = root / "camera_track.json"
        track = {"schema_version": "e2-camera-track/1", "video_sha256": sha256(empty),
                 "frames": [camera_row(i) for i in range(4)]}
        write_json(track_path, track)
        return clip, track_path, track

    def test_legacy_track_requires_a_provenance_receipt(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        clip, _, _ = self.legacy_track(root)
        with self.assertRaisesRegex(ValueError, r"pair_manifest\.json is required"):
            frames.select_frames(root, clip, root / "result", ffprobe=Path("ffprobe"), weights=root)
        self.assertFalse((root / "result").exists())

    def test_legacy_pair_rejects_permuted_valid_extrinsics(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        clip, track_path, track = self.legacy_track(root)
        first, second = track["frames"][:2]
        second["t"] = [0.2, 0.0, 3.0]
        write_json(track_path, track)
        write_pair_manifest(root)
        for field in ("R", "t"):
            first[field], second[field] = second[field], first[field]
        self.assertEqual(len(frames.source_cameras(track, media())), 4)
        write_json(track_path, track)
        with self.assertRaisesRegex(ValueError, r"pair_manifest\.json checksum"):
            frames.select_frames(root, clip, root / "result", ffprobe=Path("ffprobe"), weights=root)
        self.assertFalse((root / "result").exists())

    def test_legacy_pair_checks_the_source_video_digest(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        clip, _, _ = self.legacy_track(root)
        pair = root / "pair_manifest.json"
        write_json(pair, {"source_artifacts": {
            "camera_track.json": sha256(root / "camera_track.json"),
            "empty_orbit.mp4": "f" * 64,
        }})
        with self.assertRaisesRegex(ValueError, r"pair_manifest\.json checksum"):
            frames.select_frames(root, clip, root / "result", ffprobe=Path("ffprobe"), weights=root)

    def test_legacy_track_accepts_a_standard_handoff(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        clip, _, _ = self.legacy_track(root)
        handoff = root / "handoff.json"
        write_json(handoff, {"schema": "azimuth-furniture-video-handoff/1", "files_sha256": {
            name: sha256(root / name) for name in ("empty_orbit.mp4", "camera_track.json")
        }})
        self.enterContext(patch.object(frames, "probe_media", return_value=media(rotation=90)))
        report = frames.select_frames(root, clip, root / "result", ffprobe=Path("ffprobe"), weights=root)
        self.assertEqual(report["status"], "incompatible_timeline")
        self.assertEqual(report["source_handoff_sha256"], sha256(handoff))
        self.assertIsNone(report["source_pair_manifest"])

    def test_handoff_checksum_rejects_a_replaced_camera_track(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        empty = root / "empty_orbit.mp4"
        track = root / "camera_track.json"
        empty.write_bytes(b"empty fixture")
        track_data = {"schema_version": "azimuth_furniture_orbit_camera_track_v1",
                      "video_sha256": sha256(empty), "frames": [camera_row(0)]}
        write_json(track, track_data)
        write_json(root / "handoff.json", {"files_sha256": {
            "empty_orbit.mp4": sha256(empty), "camera_track.json": sha256(track),
        }})
        write_json(track, track_data | {"frames": [camera_row(1)]})
        clip = root / "posed.mp4"
        clip.write_bytes(b"posed fixture")
        with self.assertRaisesRegex(ValueError, "handoff checksum"):
            frames.select_frames(root, clip, root / "result", ffprobe=Path("ffprobe"), weights=root)

    def test_furniture_capture_requires_a_handoff_receipt(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        empty = root / "empty_orbit.mp4"
        clip = root / "posed.mp4"
        empty.write_bytes(b"empty fixture")
        clip.write_bytes(b"posed fixture")
        write_json(root / "camera_track.json", {
            "schema_version": "azimuth_furniture_orbit_camera_track_v1",
            "video_sha256": sha256(empty), "frames": [camera_row(0)],
        })
        with self.assertRaisesRegex(ValueError, r"handoff\.json is required"):
            frames.select_frames(root, clip, root / "result", ffprobe=Path("ffprobe"), weights=root)

    def test_camera_pan_at_the_same_center_cannot_count_as_a_distinct_view(self):
        cameras = [camera_row(0), camera_row(3)]
        for camera in cameras:
            camera["t"] = [0.0, 0.0, 0.0]
        candidates = [{"source_camera": row, "body": {"quality": .9}, "generated_frame_index": i}
                      for i, row in enumerate(cameras)]
        self.assertEqual(len(frames.choose_views(candidates, 2, 8.0)), 1)
