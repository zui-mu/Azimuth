import unittest

from interaction_generation.seat_reanchor import can_reanchor_left_sole


class SeatedReanchorTests(unittest.TestCase):
    def setUp(self):
        self.contacts = [dict(body_part="pelvis",role="support",surface="seat"),
                         dict(body_part="left_sole",role="support",surface="ground")]
        self.report = dict(cad={"status":"pass"}, ground_min_mm=.4,
                           checks=dict(contacts="pass",support="pass",naturalness="pass"),
                           self_intersection=dict(new_pairs=[[4, 6]],
                              intrinsic_toe_audit=[dict(pair=[4, 6],knee_joint_id=4,
                                                       reason="outside_shallow_bounds")]))

    def test_reanchor_requires_all_other_constraints_pass(self):
        self.assertTrue(can_reanchor_left_sole(self.report,self.contacts))
        self.report["cad"]["status"] = "fail"
        self.assertFalse(can_reanchor_left_sole(self.report,self.contacts))

    def test_reanchor_does_not_handle_crosstissue_or_raised_foot(self):
        self.report["self_intersection"]["new_pairs"].append([7, 8])
        self.assertFalse(can_reanchor_left_sole(self.report,self.contacts))
        self.report["self_intersection"]["new_pairs"].pop()
        self.contacts[1]["surface"] = "seat"
        self.assertFalse(can_reanchor_left_sole(self.report,self.contacts))
