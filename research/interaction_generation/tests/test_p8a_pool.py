"""Tests for the runtime-only sort and sealed-archive boundaries."""
from pathlib import Path
import unittest

import numpy as np

from interaction_generation.p8a_pool import _candidate_order, _locked_runtime_intent, _state


class PoolContractTests(unittest.TestCase):
    def test_order_skips_proven_exclusions_and_byte_identical_poses(self):
        q = np.zeros((55,3),dtype=np.float32)
        candidates = [(q,np.array([n,0,0],dtype=np.float32),
                       dict(rank_key=[rank],geometry_proven_excluded=excluded))
                      for n,rank,excluded in ((1,0,True),(2,1,False),(2,2,False),(4,3,False),(5,3,False))]
        rows,top4 = _candidate_order(candidates)
        self.assertEqual(top4, [rows[i]['candidate_id'] for i in (1,3,4)])
        self.assertEqual(rows[2]['duplicate_of'],rows[1]['candidate_id'])
        self.assertTrue(rows[0]['excluded'])

    def test_sealed_reference_opens_resolve_to_absence_or_decoy(self):
        intent = Path('intent.json')
        with _locked_runtime_intent('missing'):
            with self.assertRaises(FileNotFoundError):
                intent.read_text()
        with _locked_runtime_intent('substituted'):
            self.assertEqual(intent.read_text(),'{"decoy":true}')
            with self.assertRaises(FileNotFoundError):
                Path('coupled-final.npz').open('rb')

    def test_time_cutoff_is_distinct_from_certified_physical_failure(self):
        self.assertEqual(_state(dict(timed_out=True),True),'timed_out')
        self.assertEqual(_state(dict(track_a=False,track_b=False),True),'completed_physical_failure')
        self.assertEqual(_state({},False),'not_run')
