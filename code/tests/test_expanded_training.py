import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from azimuth.training import train_views, view_manifest


class PoseCatalogTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name)
        self.splits = {"train": ["old_train", "new_train"], "validation": ["val"], "test": ["test"]}
        self.manifest = {"format_version": 2, "pose_splits": self.splits,
                         "poses": ["old_train", "new_train", "val", "test"], "pose_files": {}, "sources": {}}
        for pose in self.manifest["poses"]:
            label, geometry = f"{pose}_pose.npz", f"{pose}.npz"
            self.manifest["pose_files"][pose] = {
                "label": label, "geometry": geometry, "group_id": pose,
                "origin": "pilot" if pose.startswith("old") else "expanded",
            }
            for name in (label, geometry):
                (self.project / name).write_text(name, encoding="utf-8")
            self.manifest["sources"][pose] = {
                "_pose": hashlib.sha256(label.encode()).hexdigest(),
                "": hashlib.sha256(geometry.encode()).hexdigest(),
            }

    def test_complete_catalog_returns_label_paths(self):
        splits, paths = view_manifest.validate_pose_catalog(self.project, self.manifest)
        self.assertEqual(splits, self.splits)
        self.assertEqual(paths["old_train"], self.project / "old_train_pose.npz")

    def test_group_cannot_cross_splits(self):
        self.manifest["pose_files"]["test"]["group_id"] = "OLD_TRAIN"
        with self.assertRaisesRegex(ValueError, "group"):
            view_manifest.validate_pose_catalog(self.project, self.manifest)

    def test_hash_covers_geometry_and_labels(self):
        for field in ("geometry", "label"):
            with self.subTest(field=field):
                path = self.project / self.manifest["pose_files"]["test"][field]
                original = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    view_manifest.validate_pose_catalog(self.project, self.manifest)
                path.write_bytes(original)

    def test_unsafe_ids_and_paths(self):
        for name in ("NUL", "COM1.jpg", "pose.", "pose:stream", "../pose", "pose\\one"):
            with self.subTest(name=name):
                self.assertFalse(view_manifest.safe_id(name))
        for path in ("../old_train.npz", "C:old_train.npz", r"\old_train.npz", "old_train.npz:stream"):
            with self.subTest(path=path):
                self.manifest["pose_files"]["old_train"]["geometry"] = path
                with self.assertRaisesRegex(ValueError, "path"):
                    view_manifest.validate_pose_catalog(self.project, self.manifest)

    def test_subset_is_eligible_unique_and_fingerprinted(self):
        selection = self.project / "subset.json"
        for values in ([], ["val"], ["test"], ["old_train", "old_train"], "old_train"):
            with self.subTest(values=values):
                selection.write_text(json.dumps(values), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "training"):
                    train_views.training_selection(selection, self.splits["train"])
        selection.write_bytes(b'["old_train"]')
        before = train_views.training_selection(selection, self.splits["train"])
        self.assertEqual(before["training_pose_ids"], ["old_train"])
        self.assertEqual(before["training_pose_ids_sha256"], hashlib.sha256(selection.read_bytes()).hexdigest())
        selection.write_bytes(b'["old_train"]\n')
        after = train_views.training_selection(selection, self.splits["train"])
        with self.assertRaisesRegex(ValueError, "training_pose_ids_sha256"):
            train_views.verify_resume_config(before, after)

    def test_split_rows_are_disjoint_and_cover_catalog(self):
        self.splits["test"].append("old_train")
        with self.assertRaisesRegex(ValueError, "split"):
            view_manifest.validate_pose_catalog(self.project, self.manifest)

    def test_within_origin_donors_are_distinct_and_ignore_training_subset(self):
        poses = ["old_a", "new_a", "old_b", "new_b", "new_c"]
        files = {pose: {"origin": "pilot" if pose.startswith("old") else "expanded"} for pose in poses}
        restricted = dict(pose_files=files, training_pose_ids=poses[:1])
        full = dict(pose_files=files, training_pose_ids=poses)
        donors, reason = train_views.within_origin_donors(poses, restricted)
        self.assertIsNone(reason)
        self.assertEqual(donors, train_views.within_origin_donors(poses, full)[0])
        self.assertEqual(set(donors), set(poses))
        for pose, donor in donors.items():
            self.assertNotEqual(donor, pose)
            self.assertEqual(files[pose]["origin"], files[donor]["origin"])

    def test_singleton_origin_disables_the_optional_control(self):
        donors, reason = train_views.within_origin_donors(self.splits["train"], self.manifest)
        self.assertIsNone(donors)
        self.assertIn("pilot", reason)
        self.assertIn("expanded", reason)

    def test_evaluation_uses_same_camera_triplet_for_wrong_pose_images(self):
        poses = ["old_a", "old_b", "new_a", "new_b"]
        heldout = ["old_c", "old_d", "new_c", "new_d"]
        files = {pose: {"origin": "pilot" if pose.startswith("old") else "expanded"}
                 for pose in poses + heldout}
        triplet = ("a", "b", "c")
        splits = {"train": poses, "test": heldout}
        checkpoint = {
            "split": splits, "training_pose_ids": poses[:2], "image_size": [2, 2],
            "target_mean": torch.zeros(69), "target_scale": torch.ones(69),
            "fixed_pose": torch.zeros((55, 3)), "camera_only": False,
        }
        data = SimpleNamespace(pose_splits=splits, manifest={"format_version": 2, "pose_files": files})

        def batch(samples, device, **kwargs):
            return (torch.zeros(len(samples)),) * 4

        args = SimpleNamespace(project=self.project, batch_size=4, old_weights=self.project / "old.pt")
        with (
            patch.object(train_views, "read_checkpoint", return_value=(None, checkpoint)),
            patch.object(train_views, "read_json", return_value={}),
            patch.object(train_views, "write_json"),
            patch.object(train_views, "save_estimate", return_value={}),
            patch.object(train_views, "joint_error_mm", return_value=torch.zeros((4, 13))),
            patch.object(train_views, "infer", return_value=(torch.zeros(4), torch.zeros(4))),
            patch.object(data, "batch", side_effect=batch, create=True) as calls,
        ):
            result = train_views.evaluate(data, None, self.project, args, [triplet])
            control = result["pilot_unseen_poses_unseen_cameras"]["rgb_shuffled_within_origin"]
            self.assertEqual(control["donors"], {"old_c": "old_d", "old_d": "old_c"})
            right_samples = [(pose, triplet) for pose in heldout]
            calls.assert_any_call(right_samples, "cpu", image_size=(2, 2),
                                  image_source=["old_d", "old_c", "new_d", "new_c"])
            self.assertIn("rgb_shuffled_within_origin", result["unseen_poses_unseen_cameras"]["variants"])

            data.manifest["pose_files"]["old_c"]["origin"] = "expanded"
            singleton = train_views.evaluate(data, None, self.project, args, [triplet])
            heldout_result = singleton["unseen_poses_unseen_cameras"]
            self.assertEqual(heldout_result["rgb_shuffled_within_origin"]["status"], "not_available")
            self.assertNotIn("rgb_shuffled_within_origin", heldout_result["variants"])

            data.manifest = {"format_version": 1}
            legacy = train_views.evaluate(data, None, self.project, args, [triplet])
            self.assertEqual(set(legacy["unseen_poses_unseen_cameras"]["variants"]),
                             {"rgb", "old_rgb", "camera_only", "training_mean", "rgb_shuffled"})

    def test_active_subset_normalization_and_checkpoint_keep_full_pool(self):
        selection = self.project / "subset.json"
        selection.write_text('["old_train"]', encoding="utf-8")
        labels = {
            "old_train": (torch.full((55, 3), .25), torch.full((3,), .5)),
            "new_train": (torch.full((55, 3), 100.), torch.full((3,), 100.)),
        }
        data = SimpleNamespace(
            manifest=self.manifest, manifest_sha256="fixture", labels=labels,
            pose_splits=self.splits,
            camera_splits={"train": ["a", "b", "c"], "validation": ["d", "e", "f"], "test": ["g", "h", "i"]},
        )
        args = SimpleNamespace(
            project=self.project, dataset=self.project, output=self.project / "out",
            image_width=192, image_height=144, device="cpu", threads=1, steps=1,
            eval_interval=1, lr_patience=None, lr_factor=.5, min_lr=1e-5, improvement_mm=.02,
            early_stop_patience=None, early_stop_min_steps=0, batch_size=8, triplets=32,
            seed=2026, evaluation_seed=2026, train_only=True, resume=False,
            training_pose_ids=selection,
        )
        with (
            patch.object(train_views, "CrossedViews", return_value=data),
            patch.object(train_views, "BodyModel"),
            patch.object(train_views, "train_network") as train,
        ):
            train_views.run(args)
            self.assertEqual(train.call_count, 2)
            _, _, _, validation, checkpoint, _ = train.call_args.args
            self.assertEqual(validation, [("val", ("d", "e", "f"))])
            self.assertEqual(checkpoint["split"], self.splits)
            self.assertEqual(checkpoint["training_pose_ids"], ["old_train"])
            torch.testing.assert_close(checkpoint["target_mean"], torch.tensor([.25] * 66 + [.5] * 3))
            torch.testing.assert_close(checkpoint["target_scale"], torch.tensor([.025] * 66 + [.008] * 3))
            torch.testing.assert_close(checkpoint["fixed_pose"], labels["old_train"][0])
            report = train_views.read_json(args.output / "training.json")
            self.assertEqual(report["input_image_count"], 3)
            self.assertEqual(report["training_pool_image_count"], 6)
            args.resume = True
            selection.write_text('["new_train"]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training_pose_ids"):
                train_views.run(args)
