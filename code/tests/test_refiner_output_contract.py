import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from geometry_refiner import GeometryRefiner


class RefinerOutputContractTests(unittest.TestCase):
    def test_fallback_predictions_are_independently_mutable(self):
        body = SimpleNamespace(model_to_chair=torch.eye(3))
        raw = {
            'pose': torch.zeros(55, 3), 'translation': torch.zeros(3),
            'packed': torch.zeros(69), 'vertices': torch.ones(5, 3),
            'joints': torch.ones(55, 3), 'trace': {'route': [2, 2]},
        }
        asset = {
            'units': 'm', 'floor_z': -.5, 'seat_contact': {'x': [-.3, .3], 'y': [-.25, .25], 'z': 0.},
            'collision_boxes': [{'name': 'seat', 'min': [-.3, -.25, -.05], 'max': [.3, .25, 0.]}],
        }
        refiner = GeometryRefiner(SimpleNamespace(body=body))
        with patch('geometry_refiner.lower_refiner.refine_lower',
                   return_value=(raw['pose'], raw['translation'], {'mode': 'unchanged'})):
            refined = refiner.refine(raw, asset, {})
        self.assertEqual(refined['refiner_trace']['chosen'], 'v1')
        for name in ('pose', 'translation', 'packed', 'vertices', 'joints'):
            with self.subTest(name=name):
                before = raw[name].clone()
                self.assertTrue(torch.equal(refined[name], before))
                refined[name].add_(10.)
                self.assertTrue(torch.equal(raw[name], before))


if __name__ == '__main__':
    unittest.main()
