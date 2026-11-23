import unittest

import torch

from geometry_probe import make_geometry_probe
from bar_data import engine, matched, training_data
from bar_model import CrossbarPose


class GeometryProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        runtime, source, norm, _ = engine()
        _, validation = training_data(runtime)
        pairs = matched(validation)
        selected = torch.cat((pairs['conflict'][0], pairs['far'][0]))
        cls.tokens = validation.tokens[selected, :3]
        cls.models = {}
        cls.stamps = set()
        for mode in ('raw', 'base', 'spatial'):
            torch.manual_seed(27043)
            model, stamp = make_geometry_probe(runtime, source, norm, 343701, mode)
            cls.models[mode] = model
            cls.stamps.add(stamp)
        cls.legacy = CrossbarPose(cls.models['raw'].previous, runtime.body, 'shin')

    @torch.no_grad()
    def test_raw_preserves_original_geometry_and_baseline(self):
        original_pose, original_features = self.legacy.extract(self.tokens)
        pose, features = self.models['raw'].extract(self.tokens)
        torch.testing.assert_close(pose, original_pose, atol=0, rtol=0)
        torch.testing.assert_close(features[:, :original_features.shape[1]], original_features, atol=0, rtol=0)
        self.assertEqual(torch.count_nonzero(features[:, original_features.shape[1]:]).item(), 0)

    @torch.no_grad()
    def test_query_anchor_and_spatial_features_change_only_intended_inputs(self):
        pose, raw = self.models['raw'].extract(self.tokens)
        base_pose, base = self.models['base'].extract(self.tokens)
        spatial_pose, spatial = self.models['spatial'].extract(self.tokens)
        torch.testing.assert_close(base_pose, pose, atol=0, rtol=0)
        torch.testing.assert_close(spatial_pose, pose, atol=0, rtol=0)
        core = self.legacy.head[0].normalized_shape[0]
        torch.testing.assert_close(raw[:, :core - 16], base[:, :core - 16], atol=0, rtol=0)
        self.assertGreater(float((raw[:, core - 16:core] - base[:, core - 16:core]).abs().max()), 1e-4)
        torch.testing.assert_close(base[:, :core], spatial[:, :core], atol=0, rtol=0)
        self.assertEqual(torch.count_nonzero(base[:, core:]).item(), 0)
        self.assertEqual(spatial[:, core:].shape, (len(pose), 112))
        self.assertTrue(torch.isfinite(spatial).all())
        self.assertGreater(torch.count_nonzero(spatial[:, core:]).item(), 0)

    @torch.no_grad()
    def test_seeded_heads_and_forward_contract_match(self):
        self.assertEqual(len(self.stamps), 1)
        start = self.models['raw'].head.state_dict()
        for model in self.models.values():
            for name, params in model.head.state_dict().items():
                torch.testing.assert_close(params, start[name], atol=0, rtol=0)
            pose, features = model.extract(self.tokens)
            decoded = model(self.tokens)
            self.assertEqual(decoded.shape, (len(self.tokens), 69))
            torch.testing.assert_close(decoded, pose, atol=0, rtol=0)
            torch.testing.assert_close(decoded, model.predict_from_features(pose, features), atol=0, rtol=0)
            self.assertTrue(all(not value.requires_grad for value in model.previous.parameters()))


if __name__ == '__main__':
    unittest.main()
