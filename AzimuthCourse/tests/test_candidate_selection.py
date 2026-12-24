"""Check production decision keys without importing a scorer."""
import unittest
from copy import deepcopy
import torch
from azimuth.prediction.dual_regression import check_shared, swap, _Continuation
from azimuth.solver.candidate_selection import select


class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('scale', torch.ones(2))
        self.regressors = torch.nn.Linear(2, 2)

    def checkpoint_stats(self):
        return dict(target_scale=self.scale, target_mean=self.scale)


def metric(**kwargs):
    return dict(dict(body=False, environment=False, missing=0, px=2.), **kwargs)


class TestCandidateSelection(unittest.TestCase):
    def test_only_body_trigger(self):
        self.assertEqual(select(metric(), metric(missing=2), 'P2')[0], 'B')
        self.assertEqual(select(metric(), metric(body=True), 'P2')[0], 'A')
        self.assertEqual(select(metric(environment=True), metric(body=True), 'P2')[0], 'B')

    def test_order_tie_and_no_metadata(self):
        for policy in ('P3','P4'):
            self.assertEqual(select(metric(),metric(),policy), ('B','tie'))
            for k in ['body','environment','missing','px']:
                self.assertEqual(select(metric(),metric(**{k:3}),policy),('A',k))
            self.assertEqual(select(metric(body=True),metric(missing=2),policy)[0],'B')
            self.assertEqual(select(metric(strict=True, family='test'),metric(strict=False),policy)[0],'B')

    def test_refuse_mismatched_buffer(self):
        a=Fixture().eval()
        b=deepcopy(a)
        check_shared(a,b)
        b.scale.zero_()
        with self.assertRaises(ValueError):
            check_shared(a,b)

    def test_plantar_trace_survives_continuation(self):
        net=Fixture()
        net.regressors=torch.nn.ModuleList([torch.nn.Linear(2,12) for _ in range(2)])
        net.checkpoint_stats=lambda:dict(target_scale=torch.ones(69),target_mean=torch.zeros(69))
        shot=dict(seed_pose=torch.zeros(1,55,3), translation=torch.zeros(1,3))
        plantar=dict(planted_probability=torch.tensor([[.3,.9]]))
        cache=[(torch.ones(1,2),torch.zeros(1,12))]*2
        _,trace=_Continuation(net,dict(upper=shot,plantar=plantar),cache)()
        self.assertIs(trace['plantar'],plantar)
        self.assertNotIn('final_pose',shot)

    def test_restore_after_failure(self):
        a=Fixture().eval()
        head=a.regressors
        with self.assertRaisesRegex(RuntimeError,'stop'):
            with swap(a,'regressors',Fixture()):
                raise RuntimeError('stop')
        self.assertIs(a.regressors,head)
