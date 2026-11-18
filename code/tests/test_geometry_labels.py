import unittest

import torch

from azimuth.training.pose_train import EVAL_JOINTS
try:
    from azimuth.training.geometry_labels import joint_visibility
except ModuleNotFoundError as error:
    if error.name != 'azimuth.training.geometry_labels':
        raise
    from geometry_labels import joint_visibility


class JointVisibilityTests(unittest.TestCase):
    @staticmethod
    def camera(position=(0.0, 0.0, 0.0), rotation=None):
        rotation = torch.eye(3) if rotation is None else rotation
        translation = -(rotation @ torch.tensor(position))
        return torch.cat((rotation.flatten(), translation, torch.tensor([0.5] * 4)))

    @staticmethod
    def skeleton():
        joints = torch.tensor([6.0, 0.0, 2.0]).repeat(1, 55, 1)
        joints[:, 18] = torch.tensor([0.0, 0.0, 2.0])  # left elbow
        return joints

    def test_frame_visibility_uses_positive_depth_and_image_bounds(self):
        joints = self.skeleton().repeat(3, 1, 1)
        joints[1, 18] = torch.tensor([3.0, 0.0, 2.0])
        joints[2, 18] = torch.tensor([0.0, 0.0, -2.0])
        cameras = self.camera().expand(3, 1, 16)

        result = joint_visibility(joints, cameras, {"collision_boxes": []})

        self.assertEqual(result.shape, (3, 1, 13))
        self.assertEqual(result.dtype, torch.bool)
        self.assertListEqual(result[:, 0, EVAL_JOINTS.index(18)].tolist(), [True, False, False])

    def test_chair_blocks_one_view_and_not_another(self):
        rotation = torch.diag(torch.tensor([-1.0, 1.0, -1.0]))
        cameras = torch.stack((self.camera(), self.camera((0.0, 0.0, 4.0), rotation)))[None]
        chair = {"collision_boxes": [{"min": [-0.1, -0.1, 0.8], "max": [0.1, 0.1, 1.2]}]}

        result = joint_visibility(self.skeleton(), cameras, chair)

        self.assertListEqual(result[0, :, EVAL_JOINTS.index(18)].tolist(), [False, True])

    def test_foreign_arm_blocks_joint_without_hiding_it_in_own_skin(self):
        joints = self.skeleton().repeat(2, 1, 1)
        joints[:, 16] = torch.tensor([0.15, 0.0, 1.8])  # shoulder on the same arm
        joints[:, 20] = torch.tensor([0.0, 0.0, 2.2])
        joints[1, 17] = torch.tensor([-0.2, 0.0, 1.0])  # opposite arm crosses the ray
        joints[1, 19] = torch.tensor([0.2, 0.0, 1.0])

        result = joint_visibility(joints, self.camera().expand(2, 1, 16), {"collision_boxes": []})

        self.assertListEqual(result[:, 0, EVAL_JOINTS.index(18)].tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
