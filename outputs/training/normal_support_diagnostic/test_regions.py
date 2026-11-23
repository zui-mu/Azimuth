import unittest

from audit_regions import contact_state, foot_failure


class ContactRegionTest(unittest.TestCase):
    def test_project_thresholds_are_inclusive(self):
        self.assertEqual([contact_state(v) for v in (-.1001, -.1, 5., 5.0001)],
                         ["penetration", "contact", "contact", "floating"])

    def test_any_penetrating_part_fails_and_otherwise_uses_lowest_part(self):
        self.assertEqual(foot_failure({"heel": -.5, "forefoot": 4})["state"], "penetration")
        self.assertEqual(foot_failure({"heel": 6, "forefoot": 3})["state"], "contact")
        self.assertEqual(foot_failure({"heel": 6, "forefoot": 7})["state"], "floating")
        self.assertEqual(foot_failure({"heel": -.5, "forefoot": -.7})["low_part"], "forefoot")


if __name__ == "__main__":
    unittest.main()
