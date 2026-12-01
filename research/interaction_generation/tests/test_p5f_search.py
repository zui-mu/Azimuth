import unittest

import numpy as np

from interaction_generation.p4_escape import Penetration
from interaction_generation.p5f_search import (ResearchOptions, arm_escape_axes, contacts_preserved, escape_progress,
                                              head_proxy_rows, measured_radius, next_damping,
                                              stage_a_budget, stage_free_axes, witness_indices)


class NetEscapeTests(unittest.TestCase):
    def test_options_are_off_by_default(self):
        self.assertFalse(ResearchOptions().enabled)

    def test_depth_can_decrease_while_active_footprint_grows(self):
        before = Penetration(True, .006, 1.e-5), Penetration(False)
        after = Penetration(True, .004, 1.6e-5), Penetration(False)
        self.assertTrue(escape_progress(before, after, (), ()))

    def test_clean_geometry_and_present_contacts_are_protected(self):
        before = Penetration(True, .006, 1.e-5), Penetration(False)
        after = Penetration(True, .004, 1.e-5), Penetration(True, .0002, 1.e-7)
        self.assertFalse(escape_progress(before, after, (), ()))
        self.assertFalse(escape_progress(before, (after[0],before[1]), (0.,2.), (1.,0.)))

    def test_contact_only_deficit_can_escape_with_clean_geometry(self):
        clean = Penetration(False), Penetration(False)
        self.assertTrue(escape_progress(clean, clean, (4.,0.), (2.,0.)))
        self.assertFalse(escape_progress(clean, clean, (4.,0.), (4.2,0.)))

    def test_non_escape_descent_still_checks_completed_contact(self):
        self.assertFalse(contacts_preserved((0.,0.),(.001,0.)))
        self.assertTrue(contacts_preserved((0.,0.),(0.,0.)))

    def test_stalled_violated_search_keeps_budget_without_runaway_damping(self):
        self.assertEqual(next_damping(.024, False, True), .024)
        self.assertEqual(next_damping(.024, False, False), .096)


class StageArmsTests(unittest.TestCase):
    def test_witness_opens_the_affected_side_and_preserves_total_budget(self):
        base = np.array([(i, a) for i in (0,3,13,14,16,17,18,19,20,21) for a in range(3)])
        axes = arm_escape_axes(base, {(6,17),(0,2)})
        self.assertEqual(set(axes[:,0]), {14,17,19,21})
        self.assertEqual(stage_a_budget(8,axes),4)
        self.assertEqual(stage_a_budget(8,arm_escape_axes(base,{(0,2)})),6)


class WitnessTests(unittest.TestCase):
    def test_overflow_keeps_a_deep_face_from_each_active_region(self):
        groups = [(1,2)]*95+[(9,16)]*6+[(15,22)]*3
        chosen = witness_indices(groups, {(1,2),(9,16),(15,22)}, cap=80)
        self.assertEqual(len(set(chosen)), 80)
        self.assertTrue({0,95,101} <= set(chosen))
        self.assertEqual(witness_indices(groups[-3:], set(), cap=80), [0,1,2])


class ShapeProxyTests(unittest.TestCase):
    def test_added_head_and_jaw_axes_have_aligned_non_free_entries(self):
        base = np.array([[13,0],[14,0],[16,1],[17,1]])
        selected = np.array([[17,1],[13,0],[15,0],[22,1]])
        np.testing.assert_array_equal(stage_free_axes(base,[True,False,True,False],selected),
                                      [False,True,False,False])

    def test_local_skin_radius_changes_with_shape_without_changing_skeleton(self):
        axis = np.array([[0.,0.,0.],[0.,1.,0.]])
        skin = np.array([[.08,.2,0.],[.07,.4,0.],[.075,.6,0.],[.08,.8,0.]])
        self.assertGreater(measured_radius(skin*1.5, *axis, .08), measured_radius(skin,*axis,.08))

    def test_head_proxy_only_penalizes_pair_overlap(self):
        joints = np.zeros((2,55,3))
        joints[:,(16,18,17,19),0] = 1.
        joints[1, (16,18),0] = 0.
        values = head_proxy_rows(joints, np.array([.08,.05,.04,.04]))
        np.testing.assert_array_equal(values[0],np.zeros(4))
        self.assertGreater(values[1,0],0.)
