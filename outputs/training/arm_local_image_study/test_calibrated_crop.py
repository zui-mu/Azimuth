import unittest
import numpy as np
import torch
from experiment import arm,bounds,crop_record

class CropCalibrationTests(unittest.TestCase):
    def test_crop_changes_pixel_origin_and_preserves_the_ray(self):
        rec={'width':256,'height':192,'K':[[230,0,128],[0,230,96],[0,0,1]],
             'R':np.eye(3).tolist(),'t':[0,0,2]}
        box=(30,20,230,170)
        point=torch.tensor([[[.2,.3,0.]]])
        before,_=arm.project_joints(point,arm.lift.camera_vector(rec)[None,None])
        after,_=arm.project_joints(point,arm.lift.camera_vector(crop_record(rec,box))[None,None])
        torch.testing.assert_close(before*torch.tensor([256,192]),after*torch.tensor([200,150])+torch.tensor([30,20]))

    def test_invalid_crop_is_rejected(self):
        with self.assertRaises(ValueError):crop_record({},(5,5,5,9))

if __name__=='__main__':unittest.main()
