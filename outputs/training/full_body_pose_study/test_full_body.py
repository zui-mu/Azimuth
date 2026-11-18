import unittest
import torch
from full_body import FullBodyNet,decode,pack_pose

class FullBodyContractTests(unittest.TestCase):
    def test_lower_features_keep_full_body_output_and_view_invariance(self):
        torch.manual_seed(4)
        net=FullBodyNet(2384).eval()
        with torch.no_grad():net.head[-1].weight.normal_(std=.01)
        tokens=torch.randn(2,3,2384)
        result=net(tokens)
        self.assertEqual(tuple(result.shape),(2,69))
        torch.testing.assert_close(result,net(tokens[:,[1,2,0]]))

    def test_calibrated_view_order_is_irrelevant(self):
        torch.manual_seed(2)
        net=FullBodyNet().eval()
        with torch.no_grad():net.head[-1].weight.normal_(std=.01)
        tokens=torch.randn(2,3,1186)
        torch.testing.assert_close(net(tokens),net(tokens[:,[2,0,1]]))

    def test_supervision_updates_all_body_rotations_and_translation(self):
        torch.manual_seed(3)
        model=FullBodyNet()
        normal=dict(mean=torch.zeros(69),scale=torch.ones(69),fixed=torch.randn(55,3))
        q,t,raw=decode(model,torch.randn(4,3,1186),normal)
        self.assertEqual(tuple(q.shape),(4,55,3))
        torch.testing.assert_close(q[:,22:],normal['fixed'][22:].expand(4,-1,-1))
        target=torch.randn(4,69)
        (pack_pose(q,t)-target).square().mean().backward()
        grad=model.head[-1].weight.grad
        self.assertTrue(torch.all(grad.abs().sum(1)>0))

if __name__=='__main__':unittest.main()
