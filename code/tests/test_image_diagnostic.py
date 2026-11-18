import copy
from pathlib import Path
import unittest

import torch
import azimuth.training

if (Path(__file__).parent / 'image_diagnostic.py').exists():
    azimuth.training.__path__.insert(0, str(Path(__file__).parent))

from azimuth.training.image_diagnostic import (
    choose_snapshot, image_response, learning_gate, validate_selection, validate_probe_source,
)


class ImageDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.poses = {'train': ['a', 'b', 'c', 'd'], 'validation': ['v'], 'test': ['t']}
        self.cameras = {'train': ['x', 'y', 'z'], 'validation': ['cv'], 'test': ['ct']}
        self.selection = {'pose_ids': ['a', 'b', 'c', 'd'], 'camera_ids': ['x', 'y', 'z']}

    def test_selection_rejects_validation_test_and_repeated_inputs(self):
        validate_selection(self.selection, self.poses, self.cameras)
        for field, bad in [('pose_ids', ['a','b','c','v']), ('pose_ids', ['a','b','c','t']),
                           ('pose_ids', ['a','a','c','d']), ('camera_ids', ['x','y','ct']),
                           ('camera_ids', ['x','x','z'])]:
            value = dict(self.selection, **{field: bad})
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                validate_selection(value, self.poses, self.cameras)

    def test_last_snapshot_uses_final_state_and_step_not_validation_winner(self):
        weights = {'epoch': 1, 'model_state': {'x': torch.tensor([1.])},
                   'dataset_manifest_sha256': 'same', 'training_pose_ids': ['a']}
        journal = {'step': 12000, 'best_step': 1,
                   'model_state': {'x': torch.tensor([12.])},
                   'best_model_state': {'x': torch.tensor([1.])},
                   'config': {'dataset_manifest_sha256': 'same', 'training_pose_ids': ['a']}}
        last = choose_snapshot(weights, journal, 'last')
        self.assertEqual(last['epoch'], 12000)
        self.assertEqual(last['model_state']['x'].item(), 12)
        self.assertEqual(choose_snapshot(weights, journal, 'best')['epoch'], 1)
        self.assertEqual(weights['model_state']['x'].item(), 1)
        journal['config']['training_pose_ids'] = ['different']
        with self.assertRaises(ValueError):
            choose_snapshot(weights, journal, 'last')

    def test_donor_metric_distinguishes_following_image_from_random_change(self):
        targets = torch.zeros(4, 13, 3)
        targets[:, :, 0] = torch.tensor([0., .1, .2, .3])[:, None]
        donors = [1, 2, 3, 0]
        response = image_response(targets, targets[donors], torch.zeros_like(targets), targets, donors)
        self.assertEqual(response['correct']['mean_13_joint_mm'], 0)
        self.assertEqual(response['swapped_vs_donor']['mean_13_joint_mm'], 0)
        self.assertAlmostEqual(response['swapped_vs_original']['mean_13_joint_mm'], 150, places=4)
        self.assertEqual(response['swapped_nearest_pose_indices'], donors)
        self.assertTrue(learning_gate(response))
        random_changed = image_response(targets, targets.flip(0), torch.zeros_like(targets), targets, donors)
        self.assertFalse(learning_gate(random_changed))

    def test_constant_predictor_and_one_bad_pose_cannot_pass(self):
        targets = torch.zeros(4, 13, 3)
        targets[:, :, 0] = torch.tensor([0., .1, .2, .3])[:, None]
        donors = [1,2,3,0]
        constant = targets.mean(0, keepdim=True).expand_as(targets)
        self.assertFalse(learning_gate(image_response(constant, constant, constant, targets, donors)))
        imperfect = targets.clone()
        imperfect[0, :, 1] += .006
        response = image_response(imperfect, imperfect[donors], constant, targets, donors)
        self.assertLess(response['correct']['mean_13_joint_mm'], 5)
        self.assertFalse(learning_gate(response))
        imperfect[0,0,0] = float('nan')
        with self.assertRaises(ValueError):
            image_response(imperfect, targets[donors], constant, targets, donors)

    def test_probe_rejects_subset_or_resolution_that_would_mislabel_training_examples(self):
        config = {'training_pose_ids': ['a','b','c','d'], 'image_size': [192,144],
                  'dataset_manifest_sha256': 'known', 'camera_only': False}
        validate_probe_source(config, ['a','b','c','d'], 'known')
        for field, value in [('training_pose_ids', ['a','b']), ('image_size', [256,192]),
                             ('dataset_manifest_sha256', 'different'), ('camera_only', True)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_probe_source(dict(config, **{field:value}), ['a','b','c','d'], 'known')


if __name__ == '__main__':
    unittest.main()
