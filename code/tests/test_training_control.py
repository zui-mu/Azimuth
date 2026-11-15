import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from azimuth.training import train_views


class SmallNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Dropout(.35), nn.Linear(4, 69))

    def forward(self, images, cameras):
        rgb = images.mean(dim=(1, 3, 4))
        return self.layers(torch.cat((rgb, cameras.mean(dim=1)), dim=1))


class SmallDataset:
    pose_splits = {"train": ["one", "two", "three"]}
    camera_splits = {"train": [0, 1, 2, 3, 4]}

    def batch(self, samples, device, *, camera_only):
        values = torch.tensor([self.pose_splits["train"].index(pose) + 1 for pose, _ in samples])
        pose = values[:, None, None].expand(-1, 22, 3).float() / 20
        images = pose[:, :3, :, None, None].expand(-1, -1, -1, 2, 2)
        if camera_only:
            images = torch.zeros_like(images)
        cameras = torch.tensor([triplet for _, triplet in samples], dtype=torch.float32)[..., None]
        return images, cameras, pose, pose[:, 0]


class SmallCrossedDataset(SmallDataset):
    pose_splits = {"train": SmallDataset.pose_splits["train"], "validation": ["two"], "test": ["one"]}
    camera_splits = {
        "train": SmallDataset.camera_splits["train"], "validation": list(range(5, 12)), "test": list(range(12, 19)),
    }
    manifest_sha256 = "fixture"
    manifest = {}

    def __init__(self, project, dataset, *, image_size):
        self.labels = {}
        for pose in self.pose_splits["train"]:
            _, _, q, t = self.batch([(pose, (0, 1, 2))], "cpu", camera_only=True)
            self.labels[pose] = q[0], t[0]

    def load_targets(self, role):
        raise AssertionError(f"Unexpected load of {role} targets in train-only mode")


def fake_joints(body, pose, transl):
    return pose + transl[:, None]


def metric_sequence(*values):
    return patch.object(train_views, "validate", side_effect=values)


class TrainingControlTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.destination = Path(self.temp.name)
        self.args = SimpleNamespace(
            seed=2026, device="cpu", steps=9, batch_size=2, threads=1,
            eval_interval=2, lr_patience=1, lr_factor=.5, min_lr=1e-5,
            improvement_mm=.02, early_stop_patience=None, early_stop_min_steps=0,
            resume=False,
        )
        self.checkpoint = {
            "format_version": 1, "image_size": [192, 144], "target_mean": torch.zeros(69),
            "target_scale": torch.ones(69), "fixed_pose": torch.zeros(22, 3),
            "dataset_manifest_sha256": "fixture",
        }
        self.addCleanup(patch.stopall)
        patch.object(train_views, "MultiViewPose", SmallNetwork).start()
        patch.object(train_views, "reconstruct_joints", side_effect=fake_joints).start()
        patch.object(train_views, "EVAL_JOINTS", [0, 1, 2]).start()

    def train(self, name, camera_only=False):
        output = self.destination / name
        output.mkdir(exist_ok=True)
        return train_views.train_network(
            SmallDataset(), None, output, [("one", (0, 1, 2))], self.checkpoint,
            self.args, camera_only=camera_only,
        )

    def read_state(self, name, filename="training_state.pt"):
        return torch.load(self.destination / name / filename, weights_only=True)

    def assert_nested_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_nested_equal(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for first, second in zip(a, b):
                self.assert_nested_equal(first, second)
        else:
            self.assertEqual(a, b)

    def test_interrupted_and_uninterrupted_states_match_in_both_variants(self):
        for camera_only in (False, True):
            with self.subTest(camera_only=camera_only):
                self.args.resume = False
                full, partial = f"full_{camera_only}", f"partial_{camera_only}"
                with metric_sequence(4., 4., 4.1, 4.2, 3., 3.1):
                    self.train(full, camera_only)
                with metric_sequence(4., 4., 4.1, KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        self.train(partial, camera_only)
                self.assertEqual(self.read_state(partial)["step"], 4)
                torch.rand(3)  # Process RNG may differ when the command restarts.
                self.args.resume = True
                with metric_sequence(4.2, 3., 3.1):
                    result = self.train(partial, camera_only)
                self.assertEqual(result["completed_steps"], 9)
                self.assertEqual(result["stopping_reason"], "max_steps")
                self.assertEqual(result["step"], 8)
                for name in (full, partial):
                    state = self.read_state(name)
                    self.assertEqual(state["optimizer_state"]["param_groups"][0]["lr"], .0005)
                    state.pop("seconds")
                    for row in state["history"]:
                        row.pop("seconds")
                    if name == full:
                        expected = state
                    else:
                        self.assert_nested_equal(expected, state)
                self.assert_nested_equal(
                    self.read_state(full, "weights.pt"), self.read_state(partial, "weights.pt")
                )

    def test_resuming_rejects_a_changed_training_budget(self):
        with metric_sequence(4., KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.train("partial")
        self.args.resume = True
        self.args.steps += 1
        with self.assertRaisesRegex(ValueError, "steps"):
            self.train("partial")

    def test_small_gains_update_best_weights_anyway_and_early_stop_is_final(self):
        self.args.early_stop_patience = 4
        self.args.early_stop_min_steps = 6
        with metric_sequence(4., 3.99, 3.985, 3.981):
            result = self.train("plateau")
        self.assertEqual(result["completed_steps"], 6)
        self.assertEqual(result["stopping_reason"], "early_stopping")
        self.assertEqual(result["validation_joint_mm"], 3.981)
        self.assertEqual(self.read_state("plateau", "weights.pt")["epoch"], 6)
        self.args.resume = True
        with metric_sequence():
            resumed = self.train("plateau")
        self.assertEqual(resumed, result)

    def test_resume_recovers_if_publication_is_interrupted(self):
        atomic_write = train_views.atomic_write

        def stop_before_weights(path, write):
            if path.name == "weights.pt":
                raise KeyboardInterrupt
            atomic_write(path, write)

        self.args.steps = 1
        with metric_sequence(4.), patch.object(train_views, "atomic_write", side_effect=stop_before_weights):
            with self.assertRaises(KeyboardInterrupt):
                self.train("publication")
        output = self.destination / "publication"
        self.assertFalse((output / "weights.pt").exists())
        self.assertFalse((output / "curve.json").exists())
        self.args.resume = True
        with metric_sequence():
            self.assertEqual(self.train("publication")["completed_steps"], 1)
        self.assertEqual(self.read_state("publication", "weights.pt")["epoch"], 1)
        self.assertEqual(train_views.read_json(output / "curve.json")[0]["validation_joint_mm"], 4.)

    def test_run_keeps_evaluation_triplets_frozen_and_rejects_changed_config(self):
        body = SimpleNamespace(to=lambda device: None)
        patch.object(train_views, "BodyModel", return_value=body).start()
        patch.object(train_views, "CrossedViews", SmallCrossedDataset).start()
        old_weights = self.destination / "old.pt"
        old_weights.write_bytes(b"baseline")
        self.args.__dict__.update(
            steps=1, project=self.destination, dataset=self.destination, old_weights=old_weights,
            evaluation_seed=2026, triplets=5, image_width=256, image_height=192, train_only=True,
        )
        reports = []
        for model_seed in (2026, 2027):
            self.args.seed = model_seed
            self.args.output = self.destination / str(model_seed)
            with metric_sequence(4., 5.):
                train_views.run(self.args)
            reports.append(train_views.read_json(self.args.output / "training.json"))
        self.assertEqual(reports[0]["validation_triplets"], reports[1]["validation_triplets"])
        self.assertEqual(reports[0]["test_triplets"], reports[1]["test_triplets"])
        self.assertEqual(reports[1]["image_size"], [256, 192])
        self.assertEqual(reports[1]["training"]["rgb"]["validation_joint_mm"], 4.)
        self.assertEqual(reports[1]["training"]["camera_only"]["validation_joint_mm"], 5.)
        with self.assertRaises(FileExistsError):
            train_views.run(self.args)
        self.args.resume = True
        with metric_sequence():
            train_views.run(self.args)
        self.assertEqual(reports[1], train_views.read_json(self.args.output / "training.json"))
        self.args.evaluation_seed = 2027
        with self.assertRaisesRegex(ValueError, "evaluation_seed"):
            train_views.run(self.args)


class AtomicWriteTest(unittest.TestCase):
    def test_transient_permission_error_retries_the_same_atomic_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "training.json"
            target.write_bytes(b"old")
            original_replace = Path.replace
            attempts = 0

            def replace(source, destination):
                nonlocal attempts
                self.assertEqual(destination.read_bytes(), b"old")
                self.assertEqual(source.read_bytes(), b"new")
                attempts += 1
                if attempts <= 2:
                    raise PermissionError("target held by reader")
                return original_replace(source, destination)

            with patch.object(Path, "replace", new=replace):
                train_views.atomic_write(target, lambda stream: stream.write(b"new"))
            self.assertEqual(attempts, 3)
            self.assertEqual(target.read_bytes(), b"new")
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_persistent_permission_error_preserves_target_and_cleans_temp_file(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "training.json"
            target.write_bytes(b"old")
            with patch.object(Path, "replace", side_effect=PermissionError("target held by reader")) as replace:
                with self.assertRaises(PermissionError):
                    train_views.atomic_write(target, lambda stream: stream.write(b"new"))
            self.assertEqual(replace.call_count, 7)
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(list(target.parent.iterdir()), [target])


class CrossedImageSizeTest(unittest.TestCase):
    def test_mixed_resolution_batches_decode_the_original_png(self):
        with tempfile.TemporaryDirectory() as folder:
            data = train_views.CrossedViews.__new__(train_views.CrossedViews)
            data.directory = Path(folder)
            data.image_size = (8, 6)
            data.labels = {"one": (torch.zeros(22, 3), torch.zeros(3))}
            data.records = {"camera": {"width": 8, "height": 6}}
            data.cameras = {"camera": torch.arange(16)}
            data.buffer = {}
            path = data.image_path("one", "camera")
            path.parent.mkdir(parents=True)
            original = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
            Image.fromarray(original).save(path)
            samples = [("one", ("camera",) * 3)]
            lower, lower_cameras, _, _ = data.batch(samples, "cpu", image_size=(4, 3))
            native, native_cameras, _, _ = data.batch(samples, "cpu")
            zero, _, _, _ = data.batch(samples, "cpu", image_size=(4, 3), camera_only=True)
            self.assertEqual(lower.shape, (1, 3, 3, 3, 4))
            self.assertEqual(native.shape, (1, 3, 3, 6, 8))
            self.assertEqual(zero.shape, lower.shape)
            self.assertEqual(torch.count_nonzero(zero).item(), 0)
            torch.testing.assert_close(lower_cameras, native_cameras, rtol=0, atol=0)
            full_image = torch.from_numpy(original.transpose(2, 0, 1)).float().div(127.5).sub(1)
            torch.testing.assert_close(native[0, 0], full_image, rtol=0, atol=0)
            reduced_image = np.array(Image.fromarray(original).resize((4, 3), Image.Resampling.LANCZOS))
            reduced = torch.from_numpy(reduced_image.transpose(2, 0, 1)).float().div(127.5).sub(1)
            torch.testing.assert_close(lower[0, 0], reduced, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
