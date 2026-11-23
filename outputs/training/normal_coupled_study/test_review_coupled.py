import math
import unittest

import torch

from review_coupled import pose_errors, relative_errors


class PoseDiagnosticsTest(unittest.TestCase):
    def test_relative_offsets_cancel_scene_translation_and_use_support_labels(self):
        pad_z_error = torch.tensor([[9., 12., 9., 12.], [1., 2., 3., 7.], [8., 9., 0., 4.]])
        pelvis_z_error = torch.tensor([10., 1., 2.])
        support = torch.tensor([[True, True], [True, True], [False, True]])
        errors = relative_errors(pad_z_error, pelvis_z_error, support)
        torch.testing.assert_close(errors["bilateral_pad_delta_abs_mm"], torch.tensor([[0., 0.], [2., 5.]]))
        torch.testing.assert_close(errors["pelvis_to_support_pad_abs_mm"], torch.tensor([1., 2., 1., 2., 0., 1., 2., 6., 2., 2.]))
        translated = relative_errors(pad_z_error + 7., pelvis_z_error + 7., support)
        for name in errors:
            torch.testing.assert_close(errors[name], translated[name])

    def test_world_yaw_does_not_change_tilt_and_native_y_is_scene_z(self):
        # SMPL-X native y is the chair's up axis.
        transform = torch.tensor([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
        angles = torch.tensor([[0., math.pi / 2, 0.], [math.pi / 6, 0., 0.]], dtype=torch.float64)
        offsets = torch.tensor([[.003, .007, -.004], [0., -.005, 0.]], dtype=torch.float64)
        evidence = pose_errors(angles, torch.zeros_like(angles), offsets, torch.zeros_like(offsets), transform)
        torch.testing.assert_close(evidence["root_tilt_deg"], angles.new_tensor([0., 30.]))
        torch.testing.assert_close(evidence["root_rotation_deg"], angles.new_tensor([90., 30.]))
        torch.testing.assert_close(evidence["scene_z_abs_mm"], angles.new_tensor([7., 5.]))
        torch.testing.assert_close(evidence["scene_xy_mm"], angles.new_tensor([5., 0.]))


if __name__ == "__main__":
    unittest.main()
