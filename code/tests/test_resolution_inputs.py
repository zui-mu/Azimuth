import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from azimuth.case import write_json
from azimuth.training import pose_train
from azimuth.training.pose_data import load_example
from azimuth.training.pose_net import MultiViewPose


class ResolutionInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.project = Path(directory.name)
        self.case = self.project / "case"
        (self.case / "images").mkdir(parents=True)
        self.pixels = np.random.default_rng(2026).integers(
            0, 256, (192, 256, 3), dtype=np.uint8
        )
        cameras = []
        for index in range(3):
            image_path = f"images/view_{index}.png"
            Image.fromarray(self.pixels).save(self.case / image_path)
            cameras.append({
                "id": f"view_{index}", "image": image_path, "width": 256, "height": 192,
                "K": [[100, 0, 128], [0, 100, 96], [0, 0, 1]],
                "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 1],
                "distortion": [0] * 5,
            })
        write_json(self.case / "cameras.json", cameras)
        self.checkpoint = {
            "format_version": 1, "model_state": MultiViewPose().state_dict(),
            "target_mean": torch.zeros(69), "target_scale": torch.ones(69),
            "fixed_pose": torch.zeros(55, 3), "camera_only": False,
            "split": {"test": [self.case.name]},
        }

    def save_checkpoint(self, path, **metadata):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**self.checkpoint, **metadata}, path)
        return path

    def test_load_original_rgb_at_each_requested_size(self):
        legacy = load_example(self.case)
        native = load_example(self.case, image_size=(256, 192))
        self.assertEqual(legacy["images"].shape, (3, 3, 144, 192))
        self.assertEqual(native["images"].shape, (3, 3, 192, 256))
        torch.testing.assert_close(legacy["cameras"], native["cameras"])
        torch.testing.assert_close(native["images"][0], self.normalized_pixels(self.pixels))
        downsampled = Image.fromarray(self.pixels).resize((192, 144), Image.Resampling.LANCZOS)
        torch.testing.assert_close(legacy["images"][0], self.normalized_pixels(downsampled))

    @staticmethod
    def normalized_pixels(rgb):
        return torch.from_numpy(np.array(rgb, dtype=np.float32).transpose(2, 0, 1)) / 127.5 - 1

    def test_read_checkpoint_rejects_malformed_image_size(self):
        for size in (None, "256x192", [256], [256, 192, 3], [0, 192], [256, -1],
                     [256.0, 192], [True, 192]):
            with self.subTest(size=size):
                path = self.save_checkpoint(self.project / "weights.pt", image_size=size)
                with self.assertRaisesRegex(ValueError, "image_size"):
                    pose_train.read_checkpoint(path)

    def test_predict_example_rejects_wrong_input_shape(self):
        path = self.save_checkpoint(self.project / "weights.pt", image_size=[256, 192])
        model, checkpoint = pose_train.read_checkpoint(path)
        with self.assertRaisesRegex(ValueError, "256x192"):
            pose_train.predict_example(load_example(self.case), model, checkpoint)

    def test_public_prediction_uses_checkpoint_size(self):
        forward = MultiViewPose.forward
        for metadata, shape in (({}, (144, 192)), ({"image_size": [256, 192]}, (192, 256))):
            with self.subTest(metadata=metadata):
                path = self.save_checkpoint(self.project / "weights.pt", **metadata)

                def check_size(model, images, cameras):
                    self.assertEqual(images.shape[-2:], shape)
                    return forward(model, images, cameras)

                # Omit licensed SMPL-X model data from the input-path test fixture.
                with patch.object(MultiViewPose, "forward", check_size), \
                        patch.object(pose_train, "BodyModel") as body:
                    body.return_value.return_value = torch.zeros(3, 3), torch.zeros(55, 3)
                    body.return_value.faces = np.array([[0, 1, 2]])
                    output = self.project / "prediction"
                    pose_train.run_prediction(self.project, self.case, path, output, False)
                self.assertTrue((output / "pose.npz").is_file())

    def test_public_evaluation_uses_each_checkpoints_size(self):
        weights = self.project / "weights"
        self.save_checkpoint(weights / "rgb" / "weights.pt", image_size=[256, 192])
        self.save_checkpoint(weights / "camera_only" / "weights.pt", camera_only=True)
        observed = []
        forward = MultiViewPose.forward

        def record_size(model, images, cameras):
            observed.append(tuple(images.shape[-2:]))
            return forward(model, images, cameras)

        metrics = {name: 1.0 for name in (
            "joint_mpjpe_mm", "mesh_mpvpe_mm", "pelvis_error_mm", "head_direction_error_deg",
        )}
        output = self.project / "evaluation"
        output.mkdir()
        partition = {"test": [(self.case, self.project / "pose.npz")]}
        with patch.object(MultiViewPose, "forward", record_size), \
                patch.object(pose_train, "pilot_partition", return_value=partition), \
                patch("azimuth.training.pose_eval.evaluate_predictions",
                      return_value={"variants": {"rgb": metrics}}):
            pose_train.run_evaluation(self.project, weights, output)
        self.assertEqual(observed, [(192, 256), (144, 192)])
        self.assertTrue((output / "evaluation.json").is_file())
