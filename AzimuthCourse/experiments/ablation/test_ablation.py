"""Run against a completed Course-9 directory. No optimization or data writes."""
import unittest
import numpy as np
import torch
from .runner import D, P, Z, sha, read, validate, Zero
from .scoring import seat, verify


class Contract(unittest.TestCase):
    def test_no_fake_contact(self):
        def geom(l,r):
            return {'seat_gap_mm':dict(left=l,right=r)}
        a=seat(geom(None,2),geom(None,2))
        self.assertFalse(a['seat_pattern_match'])
        self.assertIsNone(a['seat_gap_mae_mm'])
        self.assertEqual(a['left_state'],'unknown')
        b=seat(geom(-1,7),geom(0,5))
        self.assertEqual((b['left_state'],b['right_state']),('penetration','away'))
        self.assertTrue(b['reference_seat_bilateral'])

    def test_zero(self):
        y=Zero()(torch.ones(8,2,17))
        self.assertEqual(tuple(y.shape),(8,2,7))
        self.assertFalse(y.any())

    def test_bad_result(self):
        with np.load(D/'A0/000.npz') as z:
            q=dict(z)
        q['post_translation'][0]=np.inf
        with self.assertRaises(ValueError):
            validate(q)
        del q['post_translation']
        with self.assertRaises(KeyError):
            validate(q)

    def test_identity(self):
        self.assertEqual(sha(P),P.with_suffix('.sha256').read_text().strip())
        p=read(P)
        self.assertEqual([k for k,v in p['budgets'][0].items() if v!=p['budgets'][1][k]],
                         ['name','obstacle_aware_upper'])
        for a in range(10):
            verify(a)

    def test_switches(self):
        for i in range(48):
            def load(a):
                return read(D/f'A{a}/{i:03}.json')
            base=load(0)
            for a in range(10):
                x=load(a)
                self.assertEqual(x['counts']['regress'],1)
                self.assertEqual(x['counts']['gate'],1)
                self.assertEqual(x['counts'].get('upper0',0),int(a!=3))
                if a>=3:
                    self.assertEqual(x['evidence'],base['evidence'])
                if a==3:
                    self.assertEqual(x['upper']['seed_pose'],x['upper']['final_pose'])
                if a==5:
                    for c in x['calls']:
                        self.assertFalse(np.any(c['mapping_output_7d']))
                        self.assertTrue(np.array_equal(c['goal_m'],c['mapping_anchor_m']))
                if a==6:
                    self.assertFalse(x['calls'])
                if a==7:
                    self.assertEqual(x['primary'],len(x['calls']))
                    self.assertEqual(x['solver']['applied_route'],x['solver']['frozen_hand_route'])
                    self.assertFalse(any('upper' in v for v in x['solver']['proposals']))
                if a==9:
                    self.assertFalse(any(h.get('obstacle_aware_candidates_generated') for h in
                                         (x['solver'].get('hand_candidate_counts') or {}).values()))

    def test_frozen(self):
        for i in range(48):
            def arrays(a):
                with np.load(D/f'A{a}/{i:03}.npz') as q:
                    return dict(q)
            base=arrays(0)
            with np.load(Z/f'predictions/{i:03}.npz') as ref:
                for k,v in base.items():
                    self.assertEqual(v.tobytes(),ref[k].tobytes())
            for a in range(3,10):
                q=arrays(a)
                np.testing.assert_array_equal(base['pre_translation'],q['pre_translation'])
                locked=[n for n in range(55) if n not in (13,14,16,17,18,19,20,21)]
                np.testing.assert_array_equal(base['pre_pose'][locked],q['pre_pose'][locked])
                if a==8:
                    np.testing.assert_array_equal(q['pre_translation'],q['post_translation'])
                    np.testing.assert_array_equal(q['pre_pose'][locked],q['post_pose'][locked])
