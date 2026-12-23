"""Frozen inference subset of mirror_gate.py plus Course-8.2 candidate contract."""

from copy import deepcopy
from hashlib import sha256
import json
from io import BytesIO

from azimuth.core.assets import asset_entry
from pathlib import Path

import torch
from torch import nn

from .hand_geometry import HandGeometry, nearest

SIDES = ('left', 'right')
ORDER = ('rail', 'thigh', 'free')
FEATURES = ('rail_second_patch_m', 'thigh_second_patch_m', 'valid_patch_fraction',
            'multi_view_palm_confidence', 'normal_available', 'canonical_normal_down')
RELATIVE_UPDATE_FRACTION = 0.04

GATE_CANDIDATE_SCHEMA = 'course82_gate_checkpoint_v1'
GATE_MODEL_VERSION = 'unified_gate_v1'
GATE_PARAMETER_COUNT = 12
GATE_STATE_KEYS = ('anchors_m', 'margins_m', 'confidence.weight', 'confidence.bias', 'scale')
GATE_FORMAL_STEPS = 240
GATE_EXPECTED_UPSTREAM = {
    'regression_checkpoint_sha256': 'b016cdfe0aec36228da304d2b0766f367de6409119038e967f01aa6d48f0837f',
    'local_checkpoint_sha256': 'c74fa3b275f9ea84bbef1a77293bdbb9cdd26e6e0f93da518fddc0b2b941b474',
    'regression_output': 'upper.seed_pose',
    'feature_frame': 'sagittal_right_hand',
    'smplx_sha256': '376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992',
}
# Reviewed artifacts only. A newly trained checkpoint requires separate enrollment.
GATE_PROTOCOL = 'a0d660e7ee74ab81d00777805e7ed19a45a882326001eba2a714ea323378a5fc'
GATE_ARTIFACTS = {
    0: 'fe11d926b9446334dd8c49b0fc765c415bac00527a8d15c0c2c07127c92f57c0',
    12: 'c96f173ecfd4f306b1f90b897e63102c8b4a9a0d469354a9156f6987f74c5362',
    14: '996238969e0c7af08fad53ab4a9589b86ba8505038218c2328677477890a206c',
    240: 'fc698cd2ad7ed42d8f7fcd13131477c42f41ff1b0df1af13333a98c82773f6fa',
}
GATE_ALLOWED_ROLES = ('formal_accepted', 'short_diagnostic', 'initial_diagnostic')


def support_features(frame, points, valid, confidence, normal, normal_valid, rail,
                     triangle_vertices, origin, *, left):
    """Return metrically preserved geometry after transforming coordinates to one right-hand frame."""
    marks = points[1:][valid[1:]]
    available = len(marks) >= 2
    if not available:
        return ([1.0, 1.0, len(marks) / 3.0, 0.0, 0.0, 0.0], False)
    low = marks.new_tensor([rail['x'][0], rail['y'][0]])
    high = marks.new_tensor([rail['x'][1], rail['y'][1]])
    clips = torch.cat((marks[:, :2].clamp(low, high),
                       marks.new_full((len(marks), 1), rail['z'])), dim=1)
    canon = lambda values: frame.points(values[None], origin.reshape(1, 3), left=left)[0]
    palms = canon(marks)
    rails = canon(clips)
    thighs = canon(triangle_vertices.flatten(0, 1)).reshape(-1, 3, 3).double().numpy()
    rail_d2 = float(torch.linalg.vector_norm(palms - rails, dim=-1).sort().values[1])
    thigh_d2 = sorted((nearest(p, thighs) for p in palms.double().numpy()))[1]
    grip = float(confidence[1:][valid[1:]].mean())
    downward = -float(frame.vectors(normal.reshape(1, 1, 3), left=left)[0, 0, 2]) if normal_valid else 0.0
    return ([rail_d2, thigh_d2, len(marks) / 3.0, grip, float(normal_valid), downward], True)


class DistanceGate(nn.Module):
    def __init__(self, anchors_m, margins_m):
        super().__init__()
        self.register_buffer('anchors_m', anchors_m)
        self.register_buffer('margins_m', margins_m)
        self.confidence = nn.Linear(4, 2)
        self.scale = nn.Parameter(torch.zeros(2))
        nn.init.zeros_(self.confidence.weight)
        nn.init.zeros_(self.confidence.bias)

    def forward(self, features):
        conditioned = self.confidence(features[..., 2:] - 0.5).tanh() * self.margins_m * RELATIVE_UPDATE_FRACTION
        boundaries = self.anchors_m + conditioned
        temperature = self.margins_m * (0.12 + 0.28 * self.scale.sigmoid())
        active = ((boundaries - features[..., :2]) / temperature).clamp(-4.5, 4.5)
        return torch.cat((active, torch.zeros_like(active[..., :1])), dim=-1)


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
            hasher.update(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode('utf-8'))
    return hasher.hexdigest()


def _gate_state_shapes():
    return {
        'anchors_m': (2,), 'margins_m': (2,), 'confidence.weight': (2, 4),
        'confidence.bias': (2,), 'scale': (2,),
    }


def _validate_gate_state(state, *, context='Gate'):
    if not isinstance(state, dict) or set(state) != set(GATE_STATE_KEYS):
        raise ValueError(f'{context} state keys differ from DistanceGate')
    shapes = _gate_state_shapes()
    for name, shape in shapes.items():
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f'{context} state is not a tensor: {name}')
        if tuple(value.shape) != shape or value.dtype != torch.float32:
            raise ValueError(f'{context} tensor shape/dtype mismatch: {name}')
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f'{context} contains nonfinite values: {name}')
    if not bool((state['margins_m'] > 0).all()):
        raise ValueError(f'{context} margins_m must be positive')
    parameter_count = sum(state[name].numel() for name in ('confidence.weight', 'confidence.bias', 'scale'))
    if parameter_count != GATE_PARAMETER_COUNT:
        raise ValueError(f'{context} trainable parameter count {parameter_count} != {GATE_PARAMETER_COUNT}')
    return state


def _meta_gate(net, anchors, margins):
    net.eval()
    return net


def _build_gate(state):
    _validate_gate_state(state)
    net = DistanceGate(state['anchors_m'].detach().clone(), state['margins_m'].detach().clone())
    net.load_state_dict(state, strict=True)
    net.eval()
    return net


def validate_gate_checkpoint(checkpoint, *, require_accepted=False, expected_upstream=None,
                             expected_protocol=GATE_PROTOCOL):
    """Validate legacy gate_240 or Course-8.2 candidate before any inference.

    A diagnostic candidate (G0/initial or short) is only accepted with
    require_accepted=False and is always identified as diagnostic; formal
    acceptance requires strict schema, steps=240, passed=True and gates.
    """
    path = None
    raw_digest = None
    if isinstance(checkpoint, (str, Path)):
        path = Path(checkpoint).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_bytes()
        raw_digest = sha256(raw).hexdigest()
        try:
            payload = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
        except Exception as exc:
            raise ValueError(f'Unable to load Gate checkpoint: {path}') from exc
    elif isinstance(checkpoint, dict):
        payload = deepcopy(checkpoint)
    else:
        raise ValueError('Gate checkpoint must be a path or mapping')
    if not isinstance(payload, dict):
        raise ValueError('Gate checkpoint must be a mapping')
    expected = dict(GATE_EXPECTED_UPSTREAM)
    if expected_upstream:
        expected.update(expected_upstream)
    # Legacy historical checkpoint compatibility.
    if payload.get('schema') is None and 'model' in payload:
        if raw_digest is None or raw_digest != asset_entry('unified.gate_240')['sha256']:
            raise ValueError('Unregistered legacy Gate digest')
        state = payload.get('model')
        if not isinstance(state, dict) or set(state) != set(GATE_STATE_KEYS):
            raise ValueError('Legacy Gate checkpoint state keys differ')
        state = _validate_gate_state(state, context='Legacy Gate')
        if payload.get('state_order') != list(ORDER) or payload.get('features') != list(FEATURES):
            raise ValueError('Legacy Gate checkpoint state_order/features differ')
        steps = payload.get('steps')
        if type(steps) is not int or steps < 0:
            raise ValueError('Legacy Gate checkpoint steps invalid')
        net = _build_gate(state)
        kind = 'legacy_formal' if steps == GATE_FORMAL_STEPS else 'legacy_diagnostic'
        if require_accepted and kind != 'legacy_formal':
            raise ValueError('Legacy Gate checkpoint is not the formal 240-step model')
        metadata = {
            'kind': kind, 'usage': kind, 'schema': None, 'path': str(path) if path else None, 'sha256': raw_digest,
            'steps': steps, 'seed': None, 'state_order': list(ORDER), 'features': list(FEATURES),
            'anchors_m': state['anchors_m'].tolist(), 'margins_m': state['margins_m'].tolist(),
            'parameter_count': GATE_PARAMETER_COUNT, 'model_state_sha256': _state_digest(state),
            'is_formal_accepted': kind == 'legacy_formal', 'is_diagnostic': kind != 'legacy_formal',
            'validation_metrics': None, 'passed': kind == 'legacy_formal',
            'candidate_role': None, 'upstream_identity': None,
        }
        return net, metadata
    if payload.get('schema') != GATE_CANDIDATE_SCHEMA:
        raise ValueError(f'Unsupported Gate checkpoint schema: {payload.get("schema")!r}')
    required = ('schema', 'model_version', 'candidate_role', 'steps', 'seed', 'state_order', 'features',
                'model_state', 'anchors_m', 'margins_m', 'parameter_count', 'optimizer_state', 'rng_state',
                'torch_rng_state', 'augmentation_state', 'data_identity', 'upstream_identity',
                'config_sha256', 'protocol_sha256', 'model_state_sha256', 'validation_metrics', 'passed')
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f'Gate candidate missing metadata: {missing}')
    if payload['model_version'] != GATE_MODEL_VERSION:
        raise ValueError('Gate candidate model_version differs')
    if payload['state_order'] != list(ORDER):
        raise ValueError('Gate candidate state_order differs')
    if payload['features'] != list(FEATURES):
        raise ValueError('Gate candidate features differ')
    state = _validate_gate_state(payload['model_state'], context='Gate candidate')
    for name in ('anchors_m', 'margins_m'):
        value = payload[name]
        tensor = torch.as_tensor(value, dtype=torch.float32)
        if tuple(tensor.shape) != (2,) or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f'Gate candidate {name} invalid')
        if not torch.allclose(tensor, state[name], atol=0.0, rtol=0.0):
            raise ValueError(f'Gate candidate {name} differs from model_state')
    if payload['parameter_count'] != GATE_PARAMETER_COUNT:
        raise ValueError('Gate candidate parameter_count differs')
    if type(payload['steps']) is not int or payload['steps'] < 0:
        raise ValueError('Gate candidate steps invalid')
    if type(payload['seed']) is not int or payload['seed'] < 0:
        raise ValueError('Gate candidate seed invalid')
    if payload['model_state_sha256'] != _state_digest(state):
        raise ValueError('Gate candidate model_state_sha256 mismatch')
    for key in ('config_sha256', 'protocol_sha256'):
        value = payload[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value.lower()):
            raise ValueError(f'Gate candidate {key} invalid')
    if not isinstance(payload['optimizer_state'], dict) or not isinstance(payload['data_identity'], dict):
        raise ValueError('Gate candidate optimizer_state/data_identity invalid')
    if payload['rng_state'] is None or payload['torch_rng_state'] is None or payload['augmentation_state'] is None:
        raise ValueError('Gate candidate lacks RNG state')
    upstream = payload['upstream_identity']
    if not isinstance(upstream, dict):
        raise ValueError('Gate candidate upstream_identity invalid')
    for key, wanted in expected.items():
        if upstream.get(key) != wanted:
            raise ValueError(f'Gate candidate upstream_identity mismatch: {key}')
    for key in ('regression_checkpoint_sha256', 'local_checkpoint_sha256',
                'regression_output', 'feature_frame'):
        if upstream.get(key) != expected[key]:
            raise ValueError(f'Gate candidate upstream_identity missing/wrong: {key}')
    role = payload['candidate_role']
    if role not in GATE_ALLOWED_ROLES:
        raise ValueError(f'Gate candidate role is not eligible: {role!r}')
    steps = payload['steps']
    passed = payload['passed']
    if type(passed) is not bool:
        raise ValueError('Gate candidate passed must be Boolean')
    metrics = payload['validation_metrics']
    if not isinstance(metrics, dict):
        raise ValueError('Gate candidate validation_metrics must be a mapping')
    confusion = metrics.get('active_confusion')
    if not isinstance(confusion, dict) or set(confusion) != set(ORDER):
        raise ValueError('Gate candidate validation_metrics active_confusion invalid')
    for row in confusion.values():
        if (not isinstance(row, dict) or set(row) != set(ORDER)
                or any(type(v) is not int or v < 0 for v in row.values()) or sum(row.values()) != 16):
            raise ValueError('Gate requires three nonnegative integer rows of 16')
    correct = sum(confusion[k][k] for k in ORDER)
    inactive = metrics.get('inactive_false')
    if type(inactive) is not int or not 0 <= inactive <= 48:
        raise ValueError('Invalid inactive count')
    recall = {k: confusion[k][k] / 16 for k in ORDER}
    gates_passed = min(recall.values()) >= 15 / 16 and inactive == 0
    expected_metrics = dict(active_correct=correct, active_total=48, inactive_total=48,
                            inactive_false_activation=inactive, active_accuracy=correct / 48,
                            active_accuracy_percent=100. * correct / 48, recall=recall,
                            gates_passed=gates_passed, passed=gates_passed, groups=48,
                            state_order=list(ORDER), features=list(FEATURES))
    for key, value in expected_metrics.items():
        actual = metrics.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f'Inconsistent Gate metric: {key}')
    if any(type(v) is not float for v in metrics['recall'].values()):
        raise ValueError('Invalid recall values')
    data = payload['data_identity']
    if (payload['protocol_sha256'] != expected_protocol or data.get('counts') != {'new_train': 192, 'new_validation': 96}
            or data.get('groups') != {'new_train': 96, 'new_validation': 48}
            or data.get('content_sha256') != '2b4542f087a78f16418841e3892bf8229f783a0071cb5063f106cfaf99c208e9'
            or data.get('sample_order_sha256') != 'c72a8ee5a9b756976d61d510e008464843696d939d0e12b901276c3d722a8fdd'
            or payload['seed'] != 91423
            or payload['config_sha256'] != '1f85c237e1bd034cd00f97970c132b96c3eb68ec6a5406ff5ff93d9be516ac38'):
        raise ValueError('Gate data or configuration differs')
    if role == 'formal_accepted':
        if steps != GATE_FORMAL_STEPS or passed is not True or not gates_passed:
            raise ValueError('Gate candidate formal acceptance conflicts with steps/passed/gates (NOT_ELIGIBLE)')
        if metrics.get('passed') is not True:
            raise ValueError('Gate candidate formal validation_metrics passed mismatch')
    elif role == 'short_diagnostic':
        if not (0 < steps < GATE_FORMAL_STEPS) or passed is not False:
            raise ValueError('Gate candidate short_diagnostic conflicts with steps/passed')
        if payload.get('short_passed') is not True:
            raise ValueError('Gate candidate short_diagnostic lacks short_passed=True')
    elif role == 'initial_diagnostic':
        if steps != 0 or passed is not False:
            raise ValueError('Gate candidate initial_diagnostic conflicts with steps/passed')
    if require_accepted and role != 'formal_accepted':
        raise ValueError('Gate candidate is diagnostic, not a formally accepted 240-step candidate')
    if path is not None and expected_protocol == GATE_PROTOCOL and GATE_ARTIFACTS.get(steps) != raw_digest:
        raise ValueError("Unregistered historical Gate candidate")
    net = _build_gate(state)
    metadata = {
        'usage': 'course_candidate_accepted' if role == 'formal_accepted' else 'diagnostic_only',
        'kind': 'course82_formal_accepted_candidate' if role == 'formal_accepted' else (
            'course82_short_diagnostic_candidate' if role == 'short_diagnostic' else 'course82_initial_diagnostic_candidate'),
        'schema': GATE_CANDIDATE_SCHEMA, 'path': str(path) if path else None, 'sha256': raw_digest,
        'steps': steps, 'seed': payload['seed'], 'state_order': list(ORDER), 'features': list(FEATURES),
        'anchors_m': state['anchors_m'].tolist(), 'margins_m': state['margins_m'].tolist(),
        'parameter_count': GATE_PARAMETER_COUNT, 'model_state_sha256': _state_digest(state),
        'candidate_role': role, 'passed': passed, 'short_passed': payload.get('short_passed'),
        'is_formal_accepted': role == 'formal_accepted', 'is_diagnostic': role != 'formal_accepted',
        'validation_metrics': metrics, 'upstream_identity': upstream, 'data_identity': payload['data_identity'],
        'config_sha256': payload['config_sha256'], 'protocol_sha256': payload['protocol_sha256'],
        'model_version': payload['model_version'],
    }
    return net, metadata


def _require_registered(metadata, allow_diagnostic):
    if metadata['usage'] == 'legacy_formal':
        return
    if metadata['is_diagnostic'] and not allow_diagnostic:
        raise ValueError('Diagnostic Gate requires --allow-diagnostic-checkpoint')
    if not metadata['sha256'] or GATE_ARTIFACTS.get(metadata['steps']) != metadata['sha256']:
        raise ValueError('Gate checkpoint not registered for inference')


def load_gate(path, *, require_accepted=True):
    net, metadata = validate_gate_checkpoint(path, require_accepted=require_accepted)
    # Preserve the historical tuple contract; legacy also returns its raw payload.
    if isinstance(path, (str, Path)):
        _require_registered(metadata, not require_accepted)
        content = Path(path).read_bytes()
        if sha256(content).hexdigest() != metadata['sha256']:
            raise ValueError('Gate file changed during load')
        raw = torch.load(BytesIO(content), map_location='cpu', weights_only=True)
        return net, raw
    return net, metadata


class GeometryFeatures:
    def __init__(self, body, regions):
        self.surfaces = HandGeometry(body.faces, body.weights.detach().cpu().numpy(), regions)

    def extract(self, evidence, vertices, asset, frame, origin):
        rails = asset.get('armrests', {})
        if not all((side in rails for side in SIDES)) or 'hand_xyz_m' not in evidence:
            return (torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 2), [False, False])
        points, valid, confidence, normal, normal_valid = (
            torch.as_tensor(evidence[name]).detach().cpu()
            for name in ('hand_xyz_m', 'hand_valid', 'hand_confidence', 'palm_normal', 'palm_normal_valid'))
        if (points.shape, valid.shape, confidence.shape, normal.shape, normal_valid.shape) != (
                (2, 4, 3), (2, 4), (2, 4), (2, 3), (2,)):
            raise ValueError('Expected unbatched registered hand coordinates and validity')
        v = torch.as_tensor(vertices).detach().cpu()
        samples = []
        for i, side in enumerate(SIDES):
            samples.append(support_features(
                frame, points[i], valid[i], confidence[i], normal[i], bool(normal_valid[i]),
                rails[side], v[self.surfaces.thigh[side]], origin, left=side == 'left'))
        return (torch.tensor([row[0] for row in samples], dtype=torch.float32),
                [row[1] for row in samples])


class MirrorGateInference:
    def __init__(self, body, palm_regions, checkpoint, *, require_accepted=True):
        self.gate, self.checkpoint_identity = validate_gate_checkpoint(
            checkpoint, require_accepted=require_accepted)
        if isinstance(checkpoint, (str, Path)):
            _require_registered(self.checkpoint_identity, not require_accepted)
        elif require_accepted:
            raise ValueError('Inference requires a registered Gate artifact')
        self.saved = self.checkpoint_identity
        self.geometry = GeometryFeatures(body, palm_regions)

    @torch.inference_mode()
    def predict(self, evidence, vertices, asset, frame, origin):
        x, valid = self.geometry.extract(evidence, vertices, asset, frame, origin)
        logits = self.gate(x)
        raw_probabilities = logits.softmax(-1)
        conditioned = (self.gate.confidence(x[..., 2:] - 0.5).tanh()
                       * self.gate.margins_m * RELATIVE_UPDATE_FRACTION)
        boundaries = self.gate.anchors_m + conditioned
        temperature = self.gate.margins_m * (0.12 + 0.28 * self.gate.scale.sigmoid())
        probabilities = raw_probabilities.tolist()
        sides = {}
        for i, side in enumerate(SIDES):
            state = (ORDER[max(range(3), key=probabilities[i].__getitem__)]
                     if valid[i] else 'free')
            sides[side] = {
                'state': state,
                'probabilities': probabilities[i] if valid[i] else [0.0, 0.0, 1.0],
                'raw_model_probabilities': probabilities[i],
                'logits': logits[i].tolist(),
                'valid': bool(valid[i]),
                'features': x[i].tolist(),
                'feature_fields': list(FEATURES),
                'distance_baselines_m': self.gate.anchors_m.tolist(),
                'margins_m': self.gate.margins_m.tolist(),
                'boundaries_m': boundaries[i].tolist(),
                'temperature': float(temperature[i]),
                'gate_checkpoint_identity': self.checkpoint_identity,
            }
        return dict(state_order=list(ORDER), sides=sides,
                    gate_checkpoint_identity=self.checkpoint_identity)
