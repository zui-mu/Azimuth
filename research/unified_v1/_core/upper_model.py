"""Frozen inference subset of upper_model.py."""

from .stability_model import StabilityPose

from copy import deepcopy

import torch

from torch import nn

from .contact_model import PART_DOFS

from .geometry_pilot import parameters

from .pose_net import pack_pose

SIDES = ('left', 'right')

ARM = tuple((PART_DOFS[f'{side}_hand'] for side in SIDES))

class UpperPose(nn.Module):
    """One upper/lower forward with immutable legs, trunk, shape, and translation."""

    def __init__(self, body, state):
        super().__init__()
        self.backbone = StabilityPose(body, {name.removeprefix('backbone.'): value for name, value in state.items() if name.startswith('backbone.')})
        self.regressors = deepcopy(nn.ModuleList([self.backbone.base.part_residual[f'{side}_hand'] for side in SIDES]))
        width = self.regressors[0][0].in_features
        self.states = nn.Linear(width, 3)
        self.load_state_dict(state, strict=True)
        self.requires_grad_(False)

    def checkpoint_stats(self):
        return self.backbone.checkpoint_stats()

    def forward(self, images, cameras, boxes, box_mask, supports, evidence=None):
        evidence = {} if evidence is None else evidence
        handles, cache = ([], {})

        def arm_input(side):

            def capture(_, args, result):
                cache[side] = (args[0], result)
            return capture
        self.backbone.eval()
        try:
            for side in SIDES:
                old = self.backbone.base.part_residual[f'{side}_hand']
                handles.append(old.register_forward_hook(arm_input(side)))
            with torch.no_grad():
                raw, details = self.backbone(images, cameras, boxes, box_mask, supports, evidence=evidence)
                seed, t = parameters(raw, self.checkpoint_stats())
        finally:
            for handle in handles:
                handle.remove()
        scale = self.checkpoint_stats()['target_scale'][:66].reshape(22, 3)
        pose = seed.clone()
        contexts = []
        for i, (side, joints) in enumerate(zip(SIDES, ARM, strict=True)):
            context, baseline = cache[side]
            difference = (self.regressors[i](context) - baseline).reshape(-1, 4, 3) * scale[list(joints)]
            pose[:, list(joints)] = seed[:, list(joints)] + 0.65 * (difference / 0.65).tanh()
            contexts.append(context)
        features = torch.stack(contexts, dim=1)
        logits = self.states(features)
        auxiliary = {}
        details['upper'] = dict(logits=logits, seed_pose=seed, final_pose=pose, translation=t, **auxiliary)
        return ((pack_pose(pose, t) - self.checkpoint_stats()['target_mean']) / self.checkpoint_stats()['target_scale'], details)
