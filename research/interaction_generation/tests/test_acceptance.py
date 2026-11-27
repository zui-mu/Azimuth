import unittest

import numpy as np

from interaction_generation.acceptance import contact_measurement, joint_prior, support_equilibrium
from interaction_generation.geometry import OriginalMesh
from test_geometry import box


class AcceptanceTests(unittest.TestCase):
    def test_support_must_be_within_finite_face(self):
        cad = OriginalMesh(*box([0,0,0], [1,1,1]), {"top":[2,3]})
        front = np.array([[.5,.3,1.002], [.5,.4,1.003], [.6,.4,1.002]])
        graph = {"body_part":"hand","surface":"top","role":"support","samples":[0,1,2]}
        self.assertEqual(contact_measurement(front, cad, graph)["status"], "pass")
        self.assertEqual(contact_measurement(front+[0,.9,0], cad, graph)["status"], "fail")
        graph["role"], graph["min_gap_m"] = "clearance", .01
        self.assertEqual(contact_measurement(front, cad, graph)["status"], "fail")
        self.assertEqual(contact_measurement(front+[0,0,.02], cad, graph)["status"], "pass")
        self.assertEqual(contact_measurement(front+[.9,0,-.02], cad, graph)["status"], "pass")

    def test_nominal_equilibrium_has_distinct_geometry(self):
        floor = np.array([[-.2,-.1,0], [.2,-.1,0], [.2,.1,0], [-.2,.1,0]])
        normals = np.repeat([[0,0,1.]], 4, axis=0)
        self.assertEqual(support_equilibrium([0,0,1], floor, normals)["status"], "pass")
        self.assertEqual(support_equilibrium([.5,0,1], floor, normals)["status"], "fail")
        self.assertEqual(support_equilibrium([0,0,1], floor[:0], normals[:0])["status"], "uncertain")

    def test_extreme_head_twist_is_detected_without_action_label(self):
        q = np.zeros((55,3))
        self.assertEqual(joint_prior(q)["status"], "pass")
        q[15,1] = np.deg2rad(120)
        self.assertEqual(joint_prior(q)["violations"], ["head_axial_rotation"])

    def test_extreme_wrist_axial_twist_is_detected(self):
        q = np.zeros((55,3))
        q[20,0] = np.deg2rad(110)
        self.assertEqual(joint_prior(q)["violations"], ["left_wrist_axial_rotation"])
