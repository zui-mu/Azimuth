import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workbench.data import digest
from workbench.measurement import (CHAINS, JOINT_IDS, POINT_NAMES, checked_final,
                                   flexion, measurements, selected_evidence)


def body12():
    return dict(joint_ids=np.array(JOINT_IDS), joint_names=np.array(POINT_NAMES),
                valid_3d=np.ones(12, bool), support_views=np.ones((12, 3), bool),
                reliability_3d=np.full(12, .55), assignment=np.tile(np.arange(12), (3, 1)),
                occluded=np.zeros((12, 3), bool))


class Flexion(unittest.TestCase):
    def test_space_and_arc(self):
        rotation, _ = np.linalg.qr(np.random.default_rng(28).normal(size=(3, 3)))
        for deg in (0, 43, 90, 147, 180):
            t = np.radians(deg)
            base = np.array([[-.4, 0, 0], [0, 0, 0], [.3*np.cos(t), .3*np.sin(t), 0]])
            for p in (base, 1.7 * base @ rotation + [1.5, 2, -.2], base * [-1, 1, 1]):
                result = flexion(p)
                self.assertAlmostEqual(result['degrees'], deg, places=9)
                a, b, c = p
                if deg not in (0, 180):
                    cos = (a-b) @ (c-b) / np.linalg.norm(a-b) / np.linalg.norm(c-b)
                    self.assertAlmostEqual(result['degrees'], 180-np.degrees(np.arccos(cos)))
                rays = np.array(result['arc']) - b
                radii = np.linalg.norm(rays, axis=1)
                np.testing.assert_allclose(radii, radii[0])
                np.testing.assert_allclose(rays[0]/radii[0], (b-a)/np.linalg.norm(b-a), atol=1e-12)
                np.testing.assert_allclose(rays[-1]/radii[-1], (c-b)/np.linalg.norm(c-b), atol=1e-12)
                np.testing.assert_allclose(rays[len(rays)//2] @ rays[0] / radii[0]**2,
                                           np.cos(t/2), atol=1e-12)

    def test_invalid_is_never_straight(self):
        for invalid in (None, [], [[0, 0, 0]]*3, np.full((3, 3), np.nan),
                        np.full((3, 3), np.inf), np.eye(3)*1e-10, [[0], [1]]):
            self.assertEqual(flexion(invalid), dict(degrees=None, arc=[]))

    def setUp(self):
        self.joints = np.random.default_rng(9).random((55, 3))
        self.choice = {'selected_stage': 'T4'}

    def read(self, obs):
        return measurements(self.joints, obs, self.choice)

    def test_missing_and_column_order(self):
        self.assertEqual(list(CHAINS.values()), [(1, 4, 7), (2, 5, 8), (16, 18, 20), (17, 19, 21)])
        z = body12()
        z['valid_3d'][[2, 4]] = False
        z['support_views'][[2, 4]] = False
        z['support_views'][0, 0] = False
        result = self.read(z)
        self.assertEqual(result['left_elbow']['missing'], ['左肘', '左腕'])
        self.assertFalse(result['left_elbow']['display'])
        self.assertEqual(result['right_elbow']['status'], 'supported')
        self.assertEqual(result, self.read({k: v[:, ::-1] if k == 'assignment' else v[::-1]
                                            for k, v in z.items()}))
        z['joint_ids'][2] = 3
        with self.assertRaises(ValueError):
            self.read(z)

    def test_low_unknown_and_identity(self):
        z = body12()
        z['reliability_3d'][8:10] = [.15, .16]
        z['assignment'][2, 2:4] = [3, 2]
        z['occluded'][7, 1] = True
        result = self.read(z)
        self.assertEqual(result['left_knee']['status'], 'low')
        self.assertEqual(result['right_knee']['points'][0]['occluded'], 1)
        self.assertEqual(result['right_knee']['status'], 'supported')
        self.assertEqual(result['left_elbow']['status'], 'review')
        self.assertFalse(result['left_elbow']['conflict'])
        z['assignment'][2, 3] = 3
        self.assertEqual(self.read(z)['left_elbow']['status'], 'conflict')
        del z['reliability_3d']
        for obs in (z, None):
            self.assertEqual(self.read(obs)['left_knee']['status'], 'unknown')
            self.assertFalse(self.read(obs)['left_knee']['display'])
        self.choice['decision'] = {'deltas': {'C2': {'identity': {'0': 'uncertain'}},
                                               'T4': {'alerts': ['identity_loss:1']}}}
        self.assertEqual(self.read(body12())['left_elbow']['status'], 'supported')
        self.assertFalse(self.read(body12())['left_knee']['display'])

    def test_branch_binding_no_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            f = root/'skeleton'
            f.mkdir()
            obs = body12()
            np.savez(f/'selected.npz', **obs)
            np.savez(f/'calibrated.npz', **obs)
            self.assertIsNone(selected_evidence(root, self.choice))
            del obs['reliability_3d']
            np.savez(f/'corrected_triangulation.npz', **obs)
            partial = selected_evidence(root, self.choice)
            self.assertEqual(self.read(partial)['right_knee']['status'], 'unknown')
            obs['valid_3d'][0] = False
            np.savez(f/'corrected_triangulation.npz', **obs)
            with self.assertRaises(ValueError):
                selected_evidence(root, self.choice)

    def test_final_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            f = root / 'final'
            f.mkdir()
            v = np.zeros((10475, 3))
            np.savez(f/'pose.npz', joints=self.joints, vertices=v)
            np.savez(f/'mesh.npz', joints=self.joints, vertices=v, faces=[])
            run = dict(branch='raw', selected_stage='T4', pose_sha256=digest(f/'pose.npz'),
                       status='COMPLETE', selection_policy='legacy')
            (f/'checks.json').write_text(json.dumps(run))
            choice = dict(run, selected_branch='raw', actual_policy='legacy',
                          mesh_sha256=digest(f/'mesh.npz'))
            np.testing.assert_array_equal(checked_final(root, run, choice)[0], self.joints)
            for bad in (dict(actual_policy='cp2_recovery_v2'), dict(selected_branch='cp2'),
                        dict(selected_stage='C3'), dict(pose_sha256=''), dict(mesh_sha256='')):
                with self.assertRaises(ValueError):
                    checked_final(root, run, {**choice, **bad})
            np.savez(f/'mesh.npz', joints=self.joints+.02, vertices=v, faces=[])
            choice['mesh_sha256'] = digest(f/'mesh.npz')
            with self.assertRaises(ValueError):
                checked_final(root, run, choice)
