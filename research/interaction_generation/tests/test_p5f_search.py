import unittest

from interaction_generation.p4_escape import Penetration
from interaction_generation.p5f_search import ResearchOptions, escape_progress, next_damping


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

    def test_stalled_violated_search_keeps_budget_without_runaway_damping(self):
        self.assertEqual(next_damping(.024, False, True), .024)
        self.assertEqual(next_damping(.024, False, False), .096)
