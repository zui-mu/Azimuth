"""Opt-in serial paired inference. Cache lifetime is exactly one input."""
from contextlib import contextmanager

import torch
from torch import nn

from .unified._core.upper_model import ARM, SIDES, pack_pose


def check_shared(a, b):
    left, right = a.state_dict(), b.state_dict()
    if left.keys() != right.keys():
        raise ValueError('Different model schemas')
    for name, value in left.items():
        if not name.startswith('regressors.') and not torch.equal(value, right[name]):
            raise ValueError('Non-head difference: ' + name)
    for name in ('target_scale', 'target_mean'):
        if not torch.equal(a.checkpoint_stats()[name], b.checkpoint_stats()[name]):
            raise ValueError(name)
    if a.training or b.training or any(getattr(x, 'seed_only', False) for x in (a, b)):
        raise ValueError('Expected frozen full heads')


class _Continuation(nn.Module):
    def __init__(self, network, seed, cache):
        super().__init__()
        self.network = network
        self.diagnostic = seed
        self.seed = seed['upper']
        self.cache = cache

    def checkpoint_stats(self):
        return self.network.checkpoint_stats()

    def forward(self, *args, **kwargs):
        stats = self.checkpoint_stats()
        scale = stats['target_scale'][:66].reshape(22, 3)
        pose = self.seed['seed_pose'].clone()
        for i, joints in enumerate(ARM):
            ctx, base = self.cache[i]
            residual = self.network.regressors[i](ctx) - base
            diff = residual.reshape(-1, 4, 3) * scale[list(joints)]
            pose[:, list(joints)] += .65 * (diff / .65).tanh()
        raw = (pack_pose(pose, self.seed['translation']) - stats['target_mean']) / stats['target_scale']
        return raw, dict(self.diagnostic, upper=dict(self.seed, final_pose=pose))


@contextmanager
def swap(module, name, replacement):
    original = getattr(module, name)
    try:
        setattr(module, name, replacement)
        yield
    finally:
        setattr(module, name, original)


class DualRegression:
    def __init__(self, a, b):
        check_shared(a.regress, b.regress)
        self.a, self.b = a, b

    @torch.inference_mode()
    def predict(self, images, cameras, asset, evidence):
        inputs = images, cameras, asset, evidence
        cache, hooks = {}, []
        try:
            for i, side in enumerate(SIDES):
                layer = self.a.regress.backbone.base.part_residual[side + '_hand']
                def record(module, args, result, i=i):
                    cache[i] = (args[0], result)
                hooks.append(layer.register_forward_hook(record))
            first = self.a.predict_tensors(*inputs)
        finally:
            for hook in hooks:
                hook.remove()
        seed = first['trace']['diagnostic']
        with swap(self.b, 'regress', _Continuation(self.b.regress, seed, cache)):
            second = self.b.predict_tensors(*inputs)
        return (first, second), cache
