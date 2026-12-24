"""Frozen inference subset of upper_model.py."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch

from torch import nn

from .stability_model import StabilityPose

from .contact_model import PART_DOFS

from .geometry_pilot import parameters

from .pose_net import pack_pose

SIDES = ('left', 'right')

ARM = tuple((PART_DOFS[f'{side}_hand'] for side in SIDES))

REGRESSION_CANDIDATE_SCHEMA = 'course81_regression_checkpoint_v1'
REGRESSION_EXPECTED_TRAINABLE = 24485
REGRESSION_EXPECTED_FROZEN = 1154287
REGRESSION_EXPECTED_TOTAL = REGRESSION_EXPECTED_TRAINABLE + REGRESSION_EXPECTED_FROZEN
REGRESSION_EXPECTED_INITIALIZER_SHA = '40b87e7bbc8b0fb15aa4d77c9134ae25cdbcf36ab1d4a77e2bb2fe16b0bee9b2'


def _state_digest(state):
    hasher = sha256()
    for name in sorted(state):
        value = state[name]
        hasher.update(name.encode('utf-8'))
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            hasher.update(str(tensor.dtype).encode('ascii'))
            hasher.update(str(tuple(tensor.shape)).encode('ascii'))
            hasher.update(tensor.numpy().tobytes())
        else:
            hasher.update(repr(value).encode('utf-8'))
    return hasher.hexdigest()


def validate_regression_checkpoint(checkpoint, *, base_state, require_candidate=False):
    path = None
    raw_digest = None
    if isinstance(checkpoint, (str, Path)):
        path = Path(checkpoint).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        raw_digest = sha256(path.read_bytes()).hexdigest()
        payload = torch.load(path, map_location='cpu', weights_only=False)
    elif isinstance(checkpoint, dict):
        payload = checkpoint
    else:
        raise ValueError('Regression candidate must be a path or payload')
    if not isinstance(payload, dict):
        raise ValueError('Regression candidate payload must be a dictionary')
    schema = payload.get('schema')
    if schema != REGRESSION_CANDIDATE_SCHEMA:
        raise ValueError(f'Unsupported Regression candidate schema: {schema!r}')
    if payload.get('variant') != 'regress':
        raise ValueError(f'Regression candidate variant must be regress, got {payload.get("variant")!r}')
    if payload.get('model_version') != 'upper_regress_v1':
        raise ValueError('Regression candidate model_version differs')
    step = payload.get('step')
    if type(step) is not int or step < 0:
        raise ValueError('Regression candidate step must be a nonnegative integer')
    state = payload.get('model_state')
    if not isinstance(state, dict) or set(state) != set(base_state):
        raise ValueError('Regression candidate model_state keys differ from the shared inference network')
    for name, base in base_state.items():
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f'Regression candidate state is not a tensor: {name}')
        if tuple(value.shape) != tuple(base.shape) or value.dtype != base.dtype:
            raise ValueError(f'Regression candidate shape/dtype mismatch: {name}')
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f'Regression candidate contains nonfinite values: {name}')
    trainable = sum(value.numel() for name, value in state.items()
                    if name.startswith(('regressors.', 'states.')))
    frozen = REGRESSION_EXPECTED_FROZEN
    if trainable != REGRESSION_EXPECTED_TRAINABLE:
        raise ValueError(f'Regression candidate trainable parameter count differs: {trainable}')
    for name in base_state:
        if name.startswith('backbone.'):
            if not torch.equal(state[name], base_state[name]):
                raise ValueError(f'Regression candidate changed frozen backbone tensor: {name}')
            continue
    stats_keys = ('backbone.base.target_mean', 'backbone.base.target_scale', 'backbone.base.fixed_pose')
    for name in stats_keys:
        if not torch.equal(state[name], base_state[name]):
            raise ValueError(f'Regression candidate output statistics differ: {name}')
    stats_digest = _state_digest({name: state[name] for name in stats_keys})
    if payload.get('output_stats_sha256') != stats_digest:
        raise ValueError('Regression candidate output statistics identity differs')
    initializer = payload.get('initializer')
    if not isinstance(initializer, dict):
        raise ValueError('Regression candidate lacks initializer identity')
    if (initializer.get('variant') != 'frozen' or initializer.get('step') != 1200
            or initializer.get('sha256') != REGRESSION_EXPECTED_INITIALIZER_SHA):
        raise ValueError('Regression candidate initializer identity differs from the frozen lower checkpoint')
    parameter_counts = payload.get('parameter_counts')
    if parameter_counts != {'trainable': trainable, 'frozen': REGRESSION_EXPECTED_FROZEN,
                            'total': REGRESSION_EXPECTED_TOTAL}:
        raise ValueError('Regression candidate parameter count metadata mismatch')
    if payload.get('model_state_sha256') != _state_digest(state):
        raise ValueError('Regression candidate model state digest mismatch')
    if require_candidate and schema != REGRESSION_CANDIDATE_SCHEMA:
        raise ValueError('Expected a Course-8.1 Regression candidate')
    metadata = {
        'kind': 'course81_regression_candidate', 'schema': schema,
        'path': str(path) if path is not None else None, 'sha256': raw_digest,
        'variant': 'regress', 'model_version': payload['model_version'], 'step': step,
        'seed': payload.get('seed'), 'model_class': payload.get('model_class'),
        'shared_inference_network': payload.get('shared_inference_network'),
        'trainable_parameter_count': trainable, 'frozen_parameter_count': frozen,
        'total_parameter_count': trainable + frozen,
        'model_state_sha256': _state_digest(state),
        'output_stats_sha256': stats_digest,
        'initializer': initializer,
        'protocol_sha256': payload.get('protocol'),
        'rank': payload.get('rank'), 'passed': payload.get('passed'),
        'selected_step': payload.get('selected_step') if 'selected_step' in payload else None,
        'selection': payload.get('selection'),
        'data_identity': payload.get('data_identity'),
        'config_sha256': payload.get('config_sha256'),
        'source_identity_sha256': payload.get('source_identity_sha256'),
    }
    return {name: value.detach().clone() for name, value in state.items()}, metadata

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
            residual = (torch.zeros_like(baseline) if getattr(self, "seed_only", False)
                        else self.regressors[i](context) - baseline)
            difference = residual.reshape(-1, 4, 3) * scale[list(joints)]
            pose[:, list(joints)] = seed[:, list(joints)] + 0.65 * (difference / 0.65).tanh()
            contexts.append(context)
        features = torch.stack(contexts, dim=1)
        logits = self.states(features)
        auxiliary = {}
        details['upper'] = dict(logits=logits, seed_pose=seed, final_pose=pose, translation=t, **auxiliary)
        return ((pack_pose(pose, t) - self.checkpoint_stats()['target_mean']) / self.checkpoint_stats()['target_scale'], details)
