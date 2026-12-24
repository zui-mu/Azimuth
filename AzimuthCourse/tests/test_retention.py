import unittest
from types import SimpleNamespace
import torch
from training.losses.retention import Retention


class TestRetention(unittest.TestCase):
    def test_teacher_rejects_bad_side(self):
        net=SimpleNamespace(checkpoint_stats=lambda:dict(target_scale=torch.ones(66)),
                            regressors=[torch.nn.Linear(174,12) for _ in range(2)])
        for m in net.regressors:
            torch.nn.init.zeros_(m.weight)
            torch.nn.init.constant_(m.bias,.01)
        obj=object.__new__(Retention)
        obj.body=lambda q,t,mesh:(None,q+t)
        z=torch.zeros(32,55,3)
        b=dict(seed=z,ctx=torch.ones(32,2,174),base=torch.zeros(32,2,12),
               target=z,t=torch.zeros(32,3),teacher=z.clone(),truth=z)
        b['teacher'][:,20,0]=.05
        terms,d=obj.terms(net,b,[],False)
        self.assertEqual(int(d['kept']),32)
        terms[1].backward()
        self.assertEqual(net.regressors[0].bias.grad.norm().item(),0.)
        self.assertGreater(net.regressors[1].bias.grad.norm().item(),0.)
        b['teacher'][:,21,0]=.05
        self.assertEqual(obj.terms(net,b,[],False)[0][1].item(),0.)
