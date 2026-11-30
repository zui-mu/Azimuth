import unittest

import numpy as np

from interaction_generation.p4_protection import CertifiedCandidate, protect


def candidate(value, *, physical=True, intent=True, checked=True):
    report = dict(status="pass" if physical else "fail",
                  checks={k: "pass" for k in ("geometry", "support", "contacts", "naturalness")},
                  cad=dict(status="pass", surface_pair_count=0, inside_body_vertices=0, inside_cad_vertices=0),
                  self_intersection=dict(status="pass" if checked else "not_checked", new_pair_count=0))
    return CertifiedCandidate.from_report(np.full((55, 3), value), np.zeros(3), report, intent=intent)


class P4Protection(unittest.TestCase):
    def test_protection_selects_after_the_identical_stream_was_consumed(self):
        seed, middle, terminal = candidate(0), candidate(1), candidate(2, physical=False)
        observed = {}
        results = {}
        for enabled in (False, True):
            observed[enabled] = []

            def trajectory():
                for pose in (seed, middle, terminal):
                    observed[enabled].append(int(pose.q[0, 0]))
                    yield pose

            results[enabled] = protect(trajectory(), protection=enabled)
        self.assertEqual(observed[False], observed[True])
        self.assertEqual(results[False].reason, "failed")
        self.assertEqual(results[True].reason, "rollback_preserved")
        self.assertEqual(results[True].candidate.q[0, 0], 1)
        self.assertEqual(results[True].terminal.q[0, 0], 2)

    def test_direct_and_incomplete_intent_are_distinct(self):
        self.assertEqual(protect(iter([candidate(1)]), protection=True).reason, "direct_pass")
        self.assertEqual(protect(iter([candidate(1, intent=False)]), protection=True).reason, "intent_incomplete")
        self.assertEqual(protect(iter([candidate(1, checked=False)]), protection=True).reason, "failed")

    def test_candidates_copy_input_and_refuse_incomplete_receipts(self):
        source = np.zeros((55, 3))
        snapshot = CertifiedCandidate.from_report(source, np.zeros(3), {"status": "pass"})
        source[0, 0] = 1
        self.assertEqual(snapshot.q[0, 0], 0)
        self.assertFalse(snapshot.complete)
        self.assertFalse(snapshot.q.flags.writeable)
