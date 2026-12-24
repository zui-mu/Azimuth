import unittest
from training.datasets.transfer import indices,pairs
from training.evaluation.upper_transfer import evaluate
from training.losses.paired_upper import forward,loss
from azimuth.prediction.unified._core.upper_model import ARM
import torch
from types import SimpleNamespace

class Transfer(unittest.TestCase):
    def test_pair_sampling(self):
        rows=[dict(numeric_pose_sha256=i,active='left' if i<6 else 'right') for i in range(12) for _ in range(2)]
        args=([range(531),rows,[]],1,91223)
        new,old=indices(*args)
        self.assertEqual((new,old),indices(*args))
        self.assertEqual(len(set(new)),16)
        self.assertEqual(len(set(old)),16)
        self.assertEqual(sum(i<12 for i in new),8)
        self.assertTrue(all(new[i]//2==new[i+1]//2 for i in range(0,16,2)))
        with self.assertRaises(AssertionError):
            pairs(rows[:-1])

    def test_arm_scope_and_gradient(self):
        net=SimpleNamespace(checkpoint_stats=lambda:dict(target_scale=torch.ones(66)),
            regressors=[torch.nn.Linear(174,12) for _ in ARM])
        body=lambda q,t,mesh:(None,q+t)
        data=dict(seed=torch.zeros(32,55,3),ctx=torch.ones(32,2,174),
            base=torch.zeros(32,2,12),t=torch.zeros(32,3),target=torch.zeros(32,55,3),truth=torch.zeros(32,55,3))
        q,_=forward(net,body,data)
        self.assertTrue((q.abs()<=.65).all())
        self.assertFalse(q[:,sorted(set(range(55))-set(sum(ARM,())))].any())
        value,parts=loss(net,body,data)
        value.backward()
        self.assertEqual(parts['pair'].item(),0)
        for head in net.regressors:
            self.assertGreater(head.weight.grad.norm().item(),0)
