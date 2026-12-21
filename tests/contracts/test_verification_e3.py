"""Finite-contact, provenance and independent force controls."""
from dataclasses import replace
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from azimuth.furniture.geometry import Furniture, Rectangle
from azimuth.interaction.intent import bind
from azimuth.verification import contact as ct
from azimuth.verification import legacy_contact as legacy
from azimuth.verification.environment import _certificate
from azimuth.verification.statics import equilibrium


UP = [0., 0., 1.]
COM = [0., 0., 1.]
O = [0., 0., 0.]


def split_arms():
    v = np.array([[-2., -1, 0], [-1., -1, 0], [-1, 1., 0],
                  [1., -1, 0], [2., -1, 0], [1., 1, 0]])
    f = np.arange(6).reshape(2, 3)
    return Furniture("chair", "v1", "cad", "mesh", v, f, (0, 1), ("left", "right"),
                     np.array([UP, UP]), False, (), {"arms": (0, 1), "left": (0,), "alias": (0,)},
                     {}, -.5, None, {})


def row(xyz, surface="ground", role="support", part="left_sole"):
    edge = dict(body_part=part, target_object="ground" if surface == "ground" else "chair",
                target_surface=surface, role=role)
    return ct.measure(np.asarray(xyz, float), {part: np.arange(len(xyz))}, split_arms(), edge)


class Finite(unittest.TestCase):
    def test_armrest_gap_and_reverse(self):
        r = row([O], "arms")
        self.assertEqual(r["status"], "FAIL")
        self.assertEqual(r["min_signed_normal_mm"], 0.)
        self.assertEqual(r["min_distance_mm"], 1000.)
        self.assertEqual(row([[-1., 0., -.001]], "left")["close_count"], 0)
        self.assertEqual(row([O], "unregistered")["status"], "NOT_CHECKED")

    def test_seat_and_virtual(self):
        seat = Rectangle("seat", 2, 0., 1, ((-1., 1.), (-1., 1.)))
        chair = SimpleNamespace(box_distance=lambda *a, **kw: 0.)
        def gap(x):
            return legacy.witness(np.array([[x, 0., 0.]]), np.array([0]), seat, "seat_top", "thigh", chair)
        self.assertTrue(gap(1.)["contact"])
        self.assertEqual(gap(1.01)["reason"], "outside_bounds")
        parts = {"left_thigh": gap(0.), "right_thigh": gap(1.)}
        evidence = dict(seat_top=parts)
        self.assertTrue(legacy._class_checks("sit_seat", evidence, None, [])[0]["passed"])
        parts["right_thigh"] = gap(2.)
        self.assertFalse(legacy._class_checks("sit_seat", evidence, None, [])[0]["passed"])
        evidence.update(backrest_front=dict(left_hand=gap(0.)), backrest_top={})
        reasons = []
        rows = legacy._class_checks("touch_back", evidence, None, reasons)
        self.assertTrue(rows[1]["passed"])
        self.assertIn("incidental_but_seat_is_loaded", reasons)
        sides = dict(lateral_outside={"torso": {"gap_mm": 50.}}, lateral_outside_mirror={})
        rows = legacy._class_checks("stand_beside", sides, 5., [])
        self.assertEqual([r["passed"] for r in rows], [False, True])
        sides["lateral_outside"]["torso"]["gap_mm"] = 5.
        rows = legacy._class_checks("stand_beside", sides, 50., [])
        self.assertEqual([r["passed"] for r in rows], [True, False])

    def test_coverage_hover_and_internal(self):
        points = [[0., 0., -.495]] + [O] * 19
        self.assertEqual(row(points, role="hover")["status"], "FAIL")
        self.assertEqual(row(points, role="touch")["status"], "PASS")
        self.assertEqual(row(points)["status"], "FAIL")
        self.assertEqual(row(points[:1])["status"], "PASS")
        self.assertEqual(row([[0, 0, -.6]], role="clearance")["status"], "FAIL")
        r = ct.measure(None, {}, None, dict(body_part="left_palm", role="support",
                                           target_object="body", target_surface="left_thigh"))
        self.assertEqual(ct.support_sets([r], COM)[1]["status"], "NOT_CHECKED")
        self.assertEqual(ct.support_sets([row(points, role="touch")], COM)[1]["status"], "NOT_CHECKED")

    def test_aliases_and_overlap(self):
        a, b, c = [row([[-1, 0, 0]], name) for name in ("arms", "left", "alias")]
        group, result = ct.support_sets([a, b, c], [-1, 0, 1])
        self.assertEqual(result["point_count"], 1)
        self.assertEqual(len(group["groups"]), 1)
        self.assertEqual(ct.support_sets([a, dict(a, body_part="right_sole")], COM)[0]["status"], "UNCERTAIN")
        same = dict(a, body_part="right_sole", samples=[dict(a["samples"][0], vertex=2)])
        self.assertEqual(ct.support_sets([a, same], COM)[1]["point_count"], 2)
        self.assertRaises(ValueError, ct.measure, np.zeros((1, 3)), {"left_sole": [0, 0]},
                          split_arms(), dict(body_part="left_sole", target_object="ground",
                                             target_surface="ground", role="support"))

    def test_orientation(self):
        cad = replace(split_arms(), vertices=np.array([O, UP, [1., 0., 0.], [0., 1., 0.]]),
                      faces=np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]), oriented_closed=True)
        self.assertTrue(ct.outward(cad))
        self.assertFalse(ct.outward(replace(cad, faces=cad.faces[:, ::-1])))
        self.assertFalse(ct.outward(split_arms()))


class Balance(unittest.TestCase):
    def test_wrench(self):
        self.assertEqual(equilibrium(COM, [O], [UP], ["a"])["status"], "PASS")
        self.assertEqual(equilibrium([1., 0., 1.], [O], [UP], ["a"])["status"], "FAIL")
        pts = [[-1., 0., 0.], [1., 0., 0.]]
        r = equilibrium(COM, pts, [UP]*2, ["a", "b"])
        self.assertEqual(r["status"], "PASS")
        self.assertAlmostEqual(r["normal_load_fractions"]["b"], .5)
        self.assertEqual(equilibrium(COM, pts, [UP]*2, ["a", "b"], {"b": .6})["status"], "FAIL")
        self.assertEqual(equilibrium(COM, [], [], [])["status"], "NOT_CHECKED")
        for n in ([1, 0, 0], [.8, 0, .6], [0, 0, -1]):
            self.assertEqual(equilibrium(COM, [O], [n], ["a"])["status"], "FAIL")
        self.assertEqual(equilibrium(COM, [O], [O], ["a"])["status"], "UNCERTAIN")

    def test_false_success(self):
        def solve():
            return equilibrium(COM, [O], [UP], ["a"])["status"]
        for result in (SimpleNamespace(status=4, success=False, message="stalled"),
                       *(SimpleNamespace(status=0, success=True, message="ok", x=x)
                         for x in ([0.]*4, [np.inf]*4, [np.nan]*4, [1., -1., .5, .5], [1.]))):
            with patch("scipy.optimize.linprog", return_value=result):
                self.assertEqual(solve(), "UNCERTAIN")
        with patch.dict(sys.modules, {"scipy.optimize": None}):
            self.assertEqual(solve(), "NOT_CHECKED")


class Contract(unittest.TestCase):
    def test_binding(self):
        edge = dict(body_part="left_sole", target_surface="ground", target_object="ground", role="load")
        task = dict(schema="azimuth.intent/1", source="user", policy="static/1", task="stand",
                    template="neutral", cad="mesh", surfaces="surface", furniture="chair", relations=[edge])
        raw = json.dumps(task).encode()
        digest = sha256(raw).hexdigest()
        args = ("chair", "neutral", "mesh", "surface")
        self.assertEqual(bind(raw, digest, *args)[0], raw)
        self.assertRaises(ValueError, bind, raw, digest, *args[:3], "changed")
        for change in ([], [dict(edge, samples=[2])], [dict(edge, minimum_load=-1)],
                       [dict(edge, target_object="chair")], [dict(edge, role="fake")]):
            altered = json.dumps(dict(task, relations=change)).encode()
            self.assertRaises(ValueError, bind, altered, digest, *args)
            self.assertRaises(ValueError, bind, altered, sha256(altered).hexdigest(), *args)

    def test_combined(self):
        required = ("ground", "cad", "joint_limits", "self_intersection", *ct.REQUIRED)
        ok = {k: dict(status="PASS") for k in required}
        def certificate(data):
            return _certificate("cad/1", data, body_policy="body/1", interaction={"task": "static/1"})
        self.assertFalse(certificate(ok)["full_physics_certified"])
        for key in required:
            for state in ("NOT_CHECKED", "FAIL", "UNCERTAIN", None):
                rows = ok.copy()
                rows.pop(key)
                if state:
                    rows[key] = dict(status=state)
                c = certificate(rows)
                self.assertEqual(c["policy_status"], state or "NOT_CHECKED")
                self.assertFalse(c["full_physics_certified"])
