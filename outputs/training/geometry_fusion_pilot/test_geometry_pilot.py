import unittest

try:
    from azimuth.training.geometry_pilot import phase_plan, training_schedule, validate_roles
except ModuleNotFoundError as error:
    if error.name != 'azimuth.training.geometry_pilot':
        raise
    from geometry_pilot import phase_plan, training_schedule, validate_roles


class PilotProtocolTests(unittest.TestCase):
    def setUp(self):
        self.plan = {
            'pilot_pose_ids': [f'p{i}' for i in range(6)],
            'pilot_fixed_triplet': ['a', 'b', 'c'],
            'train_pose_ids': [f'p{i}' for i in range(12)],
            'validation_pose_ids': ['v0', 'v1'],
            'training_camera_ids': ['a', 'b', 'c', 'd'],
            'validation_triplets': [['e', 'f', 'g']],
            'camera_azimuth_deg': dict(zip('abcdefg', [0, 100, 210, 290, 0, 120, 240])),
        }
        self.pose_splits = {'train':self.plan['train_pose_ids'], 'validation':['v0','v1'], 'test':['t0']}
        self.camera_splits = {'train':list('abcd'), 'validation':list('efg'), 'test':['h']}

    def test_validation_image_camera_cannot_leak_into_training(self):
        validate_roles(self.plan, self.pose_splits, self.camera_splits)
        self.plan['validation_triplets'] = [['a','f','g']]
        with self.assertRaises(ValueError):
            validate_roles(self.plan, self.pose_splits, self.camera_splits)

    def test_resume_reconstructs_same_batches_and_camera_triplets(self):
        first = training_schedule(self.plan, 'development', 25, 2026)
        extended = training_schedule(self.plan, 'development', 50, 2026)
        self.assertEqual(first, extended[:25])
        for step in first:
            self.assertEqual(len(step), 6)
            self.assertEqual(len({pose for pose, _ in step}), 6)
            self.assertEqual(len({triplet for _, triplet in step}), 1)

    def test_proof_uses_same_six_and_anchor_triple(self):
        training, evaluations = phase_plan(self.plan, 'fixed')
        self.assertEqual(training, self.plan['pilot_pose_ids'])
        self.assertEqual(evaluations['fixed_camera'][1], (('a','b','c'),))
        expected = tuple((pose, ('a','b','c')) for pose in training)
        self.assertEqual(training_schedule(self.plan, 'fixed', 2, 2026), [expected, expected])


if __name__ == '__main__':
    unittest.main()
