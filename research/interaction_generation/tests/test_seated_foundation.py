import unittest
from unittest.mock import patch

import numpy as np

from interaction_generation.seated_foundation import find_foundations
from test_geometry import box
from interaction_generation.geometry import OriginalMesh


class SeatedFoundationTests(unittest.TestCase):
    def setUp(self):
        v,f = box([-.25,-.22,.38],[.25,.22,.45])
        self.cad = OriginalMesh(v,f,{"seat":[2,3]})
        self.contacts = [dict(body_part=part, surface=surface, role="support", samples=[1,2,3])
                         for part,surface in (("pelvis","seat"),("left_sole","ground"),
                                              ("right_sole","ground"))]

    def test_zero_budget_is_empty_without_building_model(self):
        result = find_foundations(None,None,self.cad,self.contacts,max_starts=0,max_iterations=1)
        self.assertEqual(result["starts_used"],0)
        self.assertEqual(result["solutions"],[])
        self.assertEqual(result["logs"],[])
        self.assertIsNone(result["diagnostic"])

    def test_rejects_hand_as_foundation_support(self):
        rows = self.contacts+[dict(body_part="left_palm",surface="seat",role="support",samples=[4,5])]
        with self.assertRaisesRegex(ValueError,"only"):
            find_foundations(None,None,self.cad,rows,max_starts=1)

    def test_requires_finite_seat_and_both_foot_supports(self):
        for rows in (self.contacts[:2], [dict(self.contacts[0],surface="ground"),*self.contacts[1:]]):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    find_foundations(None,None,self.cad,rows,max_starts=1)

    def test_attempt_budget_rejects_invalid_values(self):
        for value in (-1,9,True,2.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    find_foundations(None,None,self.cad,self.contacts,max_starts=value)
