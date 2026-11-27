import unittest
from unittest.mock import patch

import numpy as np
import torch

from interaction_generation.acceptance import StaticVerifier


def fixed_verifier():
    def body(*args):
        return torch.tensor([[0., 0., .1], [0., 1., .1], [1., 0., .1]]), torch.zeros(55, 3)
    body.faces = np.array([[0, 1, 2]])
    scorer = object.__new__(StaticVerifier)
    scorer.body = body
    scorer.baseline_pairs = set()
    scorer.intrinsic_patch_pairs = set()
    scorer.eyeball_interfaces = set()
    scorer.fold_classifier = None
    scorer.toe_classifier = None
    return scorer


class AcceptanceScreenTests(unittest.TestCase):
    def setUp(self):
        self.scorer = fixed_verifier()
        self.args = np.zeros((55, 3)), np.zeros(3), None, [{"role":"support"}]

    def verify(self, cad, contact, repair_witnesses):
        observed = {"status":contact, "role":"support", "body_part":"left_sole",
                    "points_m":[[0., 0., 0.]], "normals":[[0., 0., 1.]]}
        with (patch("interaction_generation.acceptance.check_meshes", return_value={"status":cad}),
              patch("interaction_generation.acceptance.contact_measurement", return_value=observed),
              patch("interaction_generation.acceptance.support_equilibrium", return_value={"status":"pass"}),
              patch("interaction_generation.acceptance.self_crossings",
                    return_value={"status":"pass", "count":0, "pairs":[]}) as scan):
            result = self.scorer.evaluate(*self.args, repair_witnesses=repair_witnesses)
            return result, scan.call_count

    def test_failed_contact_never_needs_self_witness(self):
        result, scans = self.verify("fail", "fail", True)
        self.assertEqual(scans, 0)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["self_intersection"]["status"], "not_checked")
        self.assertIsNone(result["self_intersection"]["new_pair_count"])

    def test_near_candidate_keeps_witness_if_retry_possible(self):
        repair, repair_scans = self.verify("fail", "pass", True)
        done, done_scans = self.verify("fail", "pass", False)
        self.assertEqual((repair_scans, done_scans), (1, 0))
        self.assertEqual((repair["status"], done["status"]), ("fail", "fail"))

    def test_viable_candidate_and_full_audit_always_scan(self):
        for cad, contact, request in (("pass", "pass", False), ("fail", "fail", None)):
            result, scans = self.verify(cad, contact, request)
            self.assertEqual(scans, 1)
            self.assertEqual(result["self_intersection"]["status"], "pass")
