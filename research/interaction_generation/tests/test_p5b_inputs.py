import unittest
from pathlib import Path
from unittest.mock import patch

from interaction_generation.p5b_inputs import _bind_gate_mask


class P5BInputTests(unittest.TestCase):
    def setUp(self):
        self.camera = {'id': 'main', 'width': 64, 'height': 48, 'K': [], 'R': [], 't': [0., 0., 2.]}
        self.rgb = Path('tests')/'fixtures'/'main.png'
        self.row = {'view': 'main', 'observation': 'main-masks.npz', 'rgb': str(self.rgb),
                    'initial': self.camera.copy(), 'observation_sha256': 'expected-digest'}

    @patch('interaction_generation.p5b_inputs._mask', return_value=('visible', 'occluded'))
    def test_mask_receipt_is_bound_to_the_camera_and_hash(self, mask):
        result = _bind_gate_mask(None, Path('archive'), self.camera, self.rgb.resolve(), self.row)
        self.assertEqual(result, ('visible', 'occluded'))
        mask.assert_called_once_with(None, Path('archive')/'main-masks.npz', 'expected-digest')

    def test_wrong_extrinsics_reject_the_mask(self):
        self.camera['t'] = [.1, 0., 2.]
        with self.assertRaisesRegex(ValueError, 'different capture or camera'):
            _bind_gate_mask(None, Path('archive'), self.camera, self.rgb.resolve(), self.row)
