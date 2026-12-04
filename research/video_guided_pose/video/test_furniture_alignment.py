"""Image-space controls for static furniture visibility in paired orbit frames."""

import os
from pathlib import Path
import unittest

import cv2
import numpy as np

from video_guided_pose.video.furniture_alignment import inspect_alignment


def empty_render():
    image = np.full((220, 360, 3), 199, np.uint8)
    image[:40] = 165  # Floor horizon must never count as furniture.
    color = (143, 92, 43)
    cv2.fillPoly(image, [np.int32([(70, 79), (230, 65), (270, 96), (85, 120)])], color)
    cv2.rectangle(image, (86, 115), (94, 185), color, -1)
    cv2.rectangle(image, (252, 95), (260, 159), color, -1)
    cv2.rectangle(image, (169, 111), (177, 163), color, -1)
    return image


class FurnitureAlignmentTests(unittest.TestCase):
    def test_flat_furniture_and_partial_occlusion(self):
        empty = empty_render()
        person = (119, 15, 164, 177)
        generated = empty.copy()
        cv2.rectangle(generated, person[:2], person[2:], (18, 103, 213), -1)
        evidence = inspect_alignment(empty, generated, person)
        self.assertEqual(evidence["status"], "consistent", evidence)
        self.assertLessEqual(evidence["edge_error_p90_px"], 1.0)
        self.assertGreater(evidence["matched_edge_pixels"], 0)
        self.assertLess(evidence["visible_reference_fraction"], 1.0)

    def test_shift_scale_and_horizontal_flip(self):
        empty = empty_render()
        height, width = empty.shape[:2]
        shifted = cv2.warpAffine(empty, np.float32([[1, 0, 11], [0, 1, 6]]),
                                 (width, height), borderMode=cv2.BORDER_REPLICATE)
        cropped = cv2.resize(empty[12:-12, 21:-21], (width, height))
        for changed in (shifted, cropped, cv2.flip(empty, 1)):
            with self.subTest():
                evidence = inspect_alignment(empty, changed, None)
                self.assertEqual(evidence["status"], "mismatch", evidence)

    def test_background_and_hidden_furniture_do_not_establish_alignment(self):
        empty = empty_render()
        background = np.full_like(empty, 199)
        background[:40] = 165
        for first, second, box in ((background, background, None),
                                   (empty, empty, [60, 50, 290, 195]),
                                   (None, None, None)):
            with self.subTest():
                evidence = inspect_alignment(first, second, box)
                self.assertEqual(evidence["status"], "insufficient_evidence", evidence)

    def test_empty_generated_frame_does_not_pass(self):
        empty = empty_render()
        self.assertEqual(inspect_alignment(empty, np.zeros_like(empty), None)["status"], "mismatch")

    def test_symmetric_reference_cannot_disambiguate_mirroring(self):
        empty = np.full((220, 360, 3), 183, np.uint8)
        cv2.rectangle(empty, (70, 65), (289, 102), (120, 70, 22), -1)
        for left, right in ((76, 83), (276, 283)):
            cv2.rectangle(empty, (left, 100), (right, 176), (120, 70, 22), -1)
        self.assertEqual(inspect_alignment(empty, empty.copy(), None)["status"],
                         "insufficient_evidence")


@unittest.skipUnless(os.environ.get("AZIMUTH_ALIGNMENT_PAIR"), "local paired orbit not supplied")
class HistoricalPairedVideoTests(unittest.TestCase):
    def test_known_paired_frames_and_displaced_table(self):
        folder = Path(os.environ["AZIMUTH_ALIGNMENT_PAIR"])
        empty = cv2.VideoCapture(str(folder / "empty_orbit.mp4"))
        generated = cv2.VideoCapture(str(folder / "posed_orbit.mp4"))
        # Bounding rectangles from archived E4 DWPose detections in native 1280x720 pixels.
        boxes = {54: (612, 15, 841, 561), 84: (572, 73, 784, 557)}
        try:
            for index, box in boxes.items():
                for clip in (empty, generated):
                    clip.set(cv2.CAP_PROP_POS_FRAMES, index)
                success_empty, first = empty.read()
                success_generated, second = generated.read()
                self.assertTrue(success_empty and success_generated)
                with self.subTest(frame=index):
                    result = inspect_alignment(first, second, box)
                    self.assertEqual(result["status"], "consistent", result)
                    h, w = second.shape[:2]
                    shifted = cv2.warpAffine(second, np.float32([[1, 0, 18], [0, 1, 0]]),
                                             (w, h), borderMode=cv2.BORDER_REPLICATE)
                    shifted_box = (box[0] + 18, box[1], box[2] + 18, box[3])
                    result = inspect_alignment(first, shifted, shifted_box)
                    self.assertEqual(result["status"], "mismatch", result)
        finally:
            empty.release()
            generated.release()
