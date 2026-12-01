import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from interaction_generation.p5b_route_b import RouteB, _chair_binding
from unified_v1.cad_contract import validate_cad


def camera(name, center):
    return dict(id=name, width=32, height=24, K=[[74, 0, 16], [0, 74, 12], [0, 0, 1]],
                R=np.eye(3).tolist(), t=(-np.asarray(center)).tolist())


class RouteBTests(unittest.TestCase):
    def test_native_root_and_metric_translation_from_three_views(self):
        basis = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
        rest = np.random.default_rng(21).normal(0, .09, (55, 3))
        body = SimpleNamespace(model_to_chair=basis, rest_joints=rest, parents=(0,) * 54,
                               betas=np.zeros(10))
        q = np.zeros((55, 3))
        q[0] = [.2, .3, -.1]
        q[4] = [.1, .4, 0.]
        q[22] = [0.1, 0.2, 0.3]
        q[26] = [0., .13, 0.]
        t = np.array([.16, 3.2, .3])
        pelvis = basis @ (rest[0] + t)
        cameras = [camera(str(i), [x, 0, 0]) for i, x in enumerate((-.8, .0, .8))]
        predictions = {}
        for i, view in enumerate(cameras):
            rotation = Rotation.from_euler('z', (i - 1) * .18).as_matrix()
            view['R'] = rotation.tolist()
            view['t'] = (rotation @ view['t']).tolist()
            rotvec = np.vstack((q[:22], q[25:], q[22]))
            rotvec[0] = Rotation.from_matrix(rotation @ basis @ Rotation.from_rotvec(q[0]).as_matrix()).as_rotvec()
            camera_pelvis = rotation @ pelvis + view['t']
            camera_pelvis *= 1.25  # Shared projection, biased monocular depth at the pelvis.
            predictions[view['id']] = dict(status='ok', score=.9, axis_angle=rotvec,
                                           root_translation_camera_m=camera_pelvis)
        route = RouteB('unused.npz', 'unused')
        with patch.object(route, 'run_multihmr', return_value={'demo': predictions}):
            result_q, result_t, meta = route.predict_hmr('demo', cameras, ['unused'] * 3, body,
                                                        (np.zeros((55, 3)), t + .05))
        np.testing.assert_allclose(result_q, q, atol=1e-6)
        np.testing.assert_allclose(result_t, t, atol=.04)
        self.assertEqual(meta['translation']['views'], ['0', '1', '2'])

    def test_unavailable_views_return_labelled_anchor(self):
        route = RouteB('unused.npz', 'unused')
        cameras = [camera(str(i), [0, 0, 0]) for i in range(3)]
        q, t = np.zeros((55, 3)), np.array([.1, .2, .3])
        with patch.object(route, 'run_multihmr', return_value={'demo': {}}):
            pose, translation, meta = route.predict_hmr('demo', cameras, ['unused'] * 3, None, (q, t))
        np.testing.assert_array_equal(pose, q.astype(np.float32))
        np.testing.assert_array_equal(translation, t.astype(np.float32))
        self.assertEqual(meta['status'], 'anchor_fallback')

    def test_composite_proxy_keeps_separate_boxes_and_maps_legacy_floor(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                      [0, 0, .4], [1, 0, .4], [1, 1, .4], [0, 1, .4]])
        f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        cad = SimpleNamespace(vertices=np.vstack([v, v + [0, 3, 0]]), faces=np.vstack([f, f + len(v)]),
                              regions={'seat': [2, 3]})
        asset, origin, bank, binding = _chair_binding(cad, 'seat', None)
        validate_cad(asset)
        np.testing.assert_allclose(origin, [.5, .5, .4])
        self.assertEqual(binding, 'original_seat_proxy')
        self.assertEqual(bank, 'hard_chair')
        self.assertEqual(len(asset['collision_boxes']), 2)
        self.assertLess(asset['collision_boxes'][0]['max'][1], asset['collision_boxes'][1]['min'][1])
        _, legacy_origin, _, binding = _chair_binding(cad, 'seat', asset)
        np.testing.assert_allclose(legacy_origin, origin)
        self.assertEqual(binding, 'legacy_asset')

    def test_submits_one_request_for_duplicate_frames_and_reuses_only_exact_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb = root / 'image.png'
            Image.new('RGB', (32, 24)).save(rgb)
            route = RouteB('unused.npz', root)
            views = [camera(str(i), [i, 0, 0]) for i in range(3)]

            def infer(requests):
                return {key: row | {'status': 'no_person'} for key, row in requests.items()}

            args = [('demo', views, [rgb] * 3)]
            with patch.object(route, '_produce_hmr', side_effect=infer) as worker, \
                    patch.object(route, '_archived_hmr', return_value=({}, {})), \
                    patch.object(route, '_local_hmr', return_value={}):
                first = route.run_multihmr(args)
                second = route.run_multihmr(args)
                Image.new('RGB', (32, 24), 'blue').save(rgb)
                third = route.run_multihmr(args)
            self.assertEqual(worker.call_count, 2)
            self.assertEqual(len(worker.call_args.args[0]), 1)
            self.assertEqual(first['demo']['0']['frame_id'], second['demo']['0']['frame_id'])
            self.assertNotEqual(first['demo']['0']['frame_id'], third['demo']['0']['frame_id'])


if __name__ == '__main__':
    unittest.main()
