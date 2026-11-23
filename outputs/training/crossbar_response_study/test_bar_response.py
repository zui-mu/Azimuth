import unittest
import torch

from bar_model import closest_obstacle, paired_displacement
from contact_model import asset_tensor


class BarTest(unittest.TestCase):
    def test_pooled_surface_finds_conflict_outside_center_point(self):
        asset={"floor_z":0., "seat_contact":{"z":.44,"x":[-.52,.52],"y":[-.3,.22]},
               "collision_boxes":[{"name":"bar","min":[-.5,.19,.13],"max":[.5,.22,.17]}]}
        geometry=asset_tensor(asset)[None]
        inside=closest_obstacle(torch.tensor([[[0.,.28,.16],[0.,.20,.15]]]),geometry)
        outside=closest_obstacle(torch.tensor([[[0.,.28,.16]]]),geometry)
        self.assertLess(float(inside[0,0]),0.)
        self.assertGreater(float(outside[0,0]),0.)

    def test_pair_is_translation_invariant_and_penalizes_wrong_direction(self):
        joints=torch.zeros(2,22,3)
        joints[1,7,1]=.04
        prediction=joints.clone()
        prediction[1]+=torch.tensor([.07,.09,.12])
        torch.testing.assert_close(paired_displacement(prediction),paired_displacement(joints),rtol=0.,atol=1e-8)
        opposite=joints.clone()
        opposite[1,7,1]=-.04
        self.assertGreater((paired_displacement(joints)-paired_displacement(opposite)).abs().sum(),0.)


if __name__=="__main__":
    unittest.main()
