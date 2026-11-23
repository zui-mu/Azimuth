import unittest

from review_vertical import summarize_directions


class DirectionMetricsTest(unittest.TestCase):
    def test_signed_floor_and_drift_are_kept_separate(self):
        sample = dict(action="base", complete=True, planted=True, seat_supported=True,
                      collision_free=True, crossbar_collision=False, floor_hit=0.,
                      metrics={"good": True}, fixed_side="right", fixed_foot_supported=False,
                      fixed_pad_xy_motion_mm=3., fixed_pad_z_motion_mm=2., pelvis_z_change_mm=-1.,
                      pads=[
                          dict(pad="right_heel", error_mm=5., horizontal_error_mm=3., height_error_mm=-4.),
                          dict(pad="right_forefoot", error_mm=0., horizontal_error_mm=0., height_error_mm=0.),
                          dict(pad="left_heel", error_mm=500., horizontal_error_mm=300., height_error_mm=-400.),
                      ])
        forward = dict(sample, direction="base_to_lift", fixed_foot_height_mm=-.2, planted=False,
                       response={"eligible": True, "passes": True}, stable_response=True)
        reverse = dict(sample, direction="lift_to_base", fixed_foot_height_mm=6., planted=False)

        directions = summarize_directions([forward, reverse])
        lift = directions["base_to_lift"]
        land = directions["lift_to_base"]
        self.assertEqual((lift["fixed_foot_penetrated"], lift["fixed_foot_high"]), (1, 0))
        self.assertEqual((land["fixed_foot_penetrated"], land["fixed_foot_high"]), (0, 1))
        self.assertEqual(lift["fixed_pad_mm"]["vertical_abs_mm"]["mean"], 2.)
        self.assertEqual(lift["fixed_pad_mm"]["horizontal_mm"]["mean"], 1.5)
        self.assertEqual(lift["fixed_pad_xy_motion_mm"], 3.)
        self.assertEqual(lift["fixed_pad_z_motion_mm"], 2.)
        self.assertEqual(lift["pelvis_z_change_abs_mm"], 1.)
        self.assertEqual(lift["target_direction_pass"], 1)
        self.assertIsNone(land["target_direction_pass"])


if __name__ == "__main__":
    unittest.main()
