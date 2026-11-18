import unittest

try:
    from azimuth.training.phase45_eval import contact_details
except ModuleNotFoundError as error:
    if error.name != "azimuth.training.phase45_eval":
        raise
    from phase45_eval import contact_details


class ContactDetailsTests(unittest.TestCase):
    def test_missing_footprint_and_penetration_are_counted(self):
        expected = {
            "seat_gap_mm": {"left": 1., "right": 15.},
            "feet_gap_mm": {
                "left": {"heel": -.05, "forefoot": 2.},
                "right": {"heel": 6., "forefoot": 8.},
            },
        }
        predicted = {
            "seat_gap_mm": {"left": None, "right": 2.},
            "feet_gap_mm": {
                "left": {"heel": -1., "forefoot": 10.},
                "right": {"heel": 4., "forefoot": 8.},
            },
        }

        scored = contact_details(predicted, expected)
        seat = scored["seat"]
        feet = scored["feet"]
        self.assertEqual(seat["true_contact_count"], 1)
        self.assertEqual(seat["missing_predicted_gap_count"], 1)
        self.assertEqual(seat["predicted_contact_count"], 0)
        self.assertIsNone(seat["gap_mae_observed_mm"])
        self.assertEqual(feet["true_contact_count"], 2)
        self.assertEqual(feet["penetrating_count"], 1)
        self.assertEqual(feet["floating_count"], 1)
        self.assertAlmostEqual(feet["gap_mae_observed_mm"], 4.475)


if __name__ == "__main__":
    unittest.main()
