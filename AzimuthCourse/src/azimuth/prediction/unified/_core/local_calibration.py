"""Frozen inference subset of stage1.py."""

import hashlib
import json
from pathlib import Path

import numpy as np

import torch

from torch import nn

from torch.nn import functional as F

POINT_NAMES = ['left_heel', 'left_forefoot', 'right_heel', 'right_forefoot', 'left_ankle', 'right_ankle', 'left_knee', 'right_knee', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_body_wrist', 'right_body_wrist', 'left_hand_wrist', 'right_hand_wrist', 'left_index_mcp', 'right_index_mcp', 'left_pinky_mcp', 'right_pinky_mcp']

OUTPUTS = ('foot_m', 'hand_m', 'palm_normal', 'pelvis_z_m')

VALID_KEYS = {'foot_m': 'foot_valid', 'hand_m': 'hand_valid', 'palm_normal': 'palm_normal_valid', 'pelvis_z_m': 'pelvis_valid'}

CAP = {'foot_m': 0.015, 'hand_m': 0.025, 'palm_normal': 0.35, 'pelvis_z_m': 0.015}

INPUT_SIZE = 211

OUTPUT_DIM = 43

HIDDEN_WIDTHS = (96, 96)

PARAMETER_COUNT = 34027

STATE_SHAPES = {
    'network.0.weight': (96, INPUT_SIZE), 'network.0.bias': (96,),
    'network.1.weight': (96,), 'network.1.bias': (96,),
    'network.3.weight': (96, 96), 'network.3.bias': (96,),
    'network.5.weight': (OUTPUT_DIM, 96), 'network.5.bias': (OUTPUT_DIM,),
}

I = np.eye(3)

WORLD_UP = I[:, 2]

def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-09)

def foot_frame(heel, toe, shin):
    if heel is None or toe is None or np.linalg.norm(toe - heel) < 0.02:
        return (I.copy(), False)
    forward = unit(toe - heel)

    def perpendicular(axis):
        return axis - axis @ forward * forward
    upper = perpendicular(unit(shin)) if shin is not None and np.linalg.norm(shin) >= 0.03 else np.zeros(3)
    limit = np.sin(np.deg2rad(15.0))
    if np.linalg.norm(upper) < limit:
        upper = perpendicular(WORLD_UP)
    reliable = np.linalg.norm(upper) >= limit
    if reliable and upper @ WORLD_UP < 0.0:
        upper = -upper
    if not reliable:
        upper = perpendicular(I[:, np.argmin(np.abs(forward))])
    lateral = unit(np.cross(forward, upper))
    return (np.column_stack((lateral, forward, np.cross(lateral, forward))), bool(reliable))

def palm_frame(wrist, index, pinky, sign):
    if wrist is None or index is None or pinky is None:
        return (I.copy(), None)
    u, v = (index - wrist, pinky - wrist)
    lengths = [np.linalg.norm(e) for e in (u, v, pinky - index)]
    cross = np.cross(u, v)
    if min(lengths) < 0.015 or np.linalg.norm(cross) < 0.2 * lengths[0] * lengths[1]:
        return (I.copy(), None)
    normal = sign * unit(cross)
    forward = unit((u + v) * 0.5)
    lateral = unit(np.cross(forward, normal))
    return (np.column_stack((lateral, forward, normal)), normal)

def finite_array(value, shape):
    if value is None:
        return np.full(shape, np.nan)
    result = np.asarray(value, dtype=float)
    if result.shape != shape:
        raise ValueError(f'Unexpected geometry shape {result.shape}; expected {shape}')
    return result

def camera_centers(row):
    return row['camera_centers_furniture_m']

def elevation_features(points, valid, centers, diagnostics, groups):
    features = []
    for group in groups:
        used = set()
        elevation = []
        for index in group:
            if not valid[index]:
                continue
            for camera in diagnostics.get(POINT_NAMES[index], {}).get('used_views', []):
                if camera not in centers:
                    continue
                vector = centers[camera] - points[index]
                length = np.linalg.norm(vector)
                if length > 1e-07:
                    used.add(camera)
                    elevation.append(vector[2] / length)
        features.append([float(np.mean(elevation)), float(np.std(elevation)), len(used) / len(centers)] if elevation else [0.0, 0.0, 0.0])
    return np.asarray(features)

def source_geometry(row):
    points = finite_array(row['points_m'], (22, 3))
    quality = finite_array(row['quality'], (22, 4))
    valid = (quality[:, 0] > 0.5) & np.isfinite(points).all(axis=1)
    quality = np.nan_to_num(quality, nan=0.0, posinf=0.0, neginf=0.0)
    quality[:, 0] = valid
    quality[:, 1:] = np.clip(quality[:, 1:], 0.0, [1.0, 1.0, 4.0])
    quality[:, 3] /= 4.0
    seat, floor = (float(row['seat_z_m']), float(row['floor_z_m']))
    if not np.isfinite([seat, floor]).all() or seat <= floor:
        raise ValueError(f"Missing valid seat/floor for {row['id']}")

    def observed(index):
        return points[index] if valid[index] else None
    feet, feet_reliable = ([], [])
    hands = np.zeros((2, 4, 3))
    hands_valid = np.zeros((2, 4), dtype=bool)
    palm_bases = []
    normals = np.zeros((2, 3))
    normal_valid = np.zeros(2, dtype=bool)
    diagnostics = row.get('fused_diagnostics')
    hand_groups = []
    for side in range(2):
        shin = points[6 + side] - points[4 + side] if valid[[6 + side, 4 + side]].all() else None
        frame, reliable = foot_frame(observed(2 * side), observed(2 * side + 1), shin)
        feet.append(frame if reliable else I.copy())
        feet_reliable.append(reliable)
        wrist_index = (16 if valid[16 + side] else 14) + side
        hand_groups.append((wrist_index, 18 + side, 20 + side))
        wrist = observed(wrist_index)
        i, p = (observed(18 + side), observed(20 + side))
        if wrist is not None:
            hands[side, 0] = wrist
            hands_valid[side, 0] = True
        if wrist is not None and i is not None and (p is not None):
            hands[side, 1] = wrist + 0.38 * (0.18 * i + 0.82 * p - wrist)
            hands[side, 2] = wrist + 0.68 * (0.78 * i + 0.22 * p - wrist)
            hands[side, 3] = wrist + 0.7 * (0.22 * i + 0.78 * p - wrist)
            hands_valid[side, 1:] = True
        frame, normal = palm_frame(wrist, i, p, (-1.0, 1.0)[side])
        if diagnostics is not None and normal is not None:
            used_views = [set(diagnostics[POINT_NAMES[i]]['used_views']) for i in (wrist_index, 18 + side, 20 + side)]
            if len(set.intersection(*used_views)) < 2:
                frame, normal = (I.copy(), None)
        palm_bases.append(frame)
        if normal is not None:
            normals[side], normal_valid[side] = (normal, True)
    foot_bases = np.repeat(feet, 2, axis=0)
    palm_bases = np.asarray(palm_bases)
    root_valid = valid[[8, 9]].all()
    root = points[[8, 9], 2].mean() if root_valid else 0.0
    raw = dict(foot_m=np.where(valid[:4, None], points[:4], 0.0), hand_m=hands, palm_normal=normals, pelvis_z_m=np.asarray(root))
    coverage = dict(foot_m=valid[:4], hand_m=hands_valid, palm_normal=normal_valid, pelvis_z_m=np.asarray(root_valid))
    angles = elevation_features(points, valid, camera_centers(row), diagnostics or {}, [(0, 1), (2, 3), *hand_groups, (8, 9)])
    features = np.concatenate((np.where(valid[:, None], (points - [0.0, 0.0, seat]) * 2.0, 0.0).ravel(), quality.ravel(), np.asarray(feet).ravel(), palm_bases.ravel(), feet_reliable, normal_valid, [seat, seat - floor], angles.ravel())).astype(np.float32)
    return dict(raw=raw, coverage=coverage, basis=foot_bases, palm_basis=palm_bases, features=features, foot_reliable=np.asarray(feet_reliable), palm_reliable=normal_valid, camera_elevation=angles)

def rotate_numpy(key, delta, feature, *, transpose=False):
    if key == 'pelvis_z_m':
        return delta
    frame = feature['basis'] if key == 'foot_m' else feature['palm_basis']
    if transpose:
        frame = frame.swapaxes(-1, -2)
    if key == 'hand_m':
        frame = frame[:, None]
    return (frame @ delta[..., None]).squeeze(-1)

def initial_geometry(feature, constants, mode):
    output = {key: value.copy() for key, value in feature['raw'].items()}
    if mode != 'raw':
        if constants is None:
            raise ValueError('Calibrated prediction requires training constants')
        coordinate = 'local' if mode == 'local_constant' else 'world'
        for key, values in constants['offsets'][coordinate].items():
            delta = np.asarray(values, dtype=float)
            output[key] += rotate_numpy(key, delta, feature) if coordinate == 'local' else delta
    normal = output['palm_normal']
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    raw_normal = feature['raw']['palm_normal']
    output['palm_normal'] = np.where(length > 1e-09, normal / np.maximum(length, 1e-09), raw_normal)
    return output

def batch(rows, constants, *, mode='world_constant', with_targets=True, device='cpu'):
    features = [source_geometry(row) for row in rows]
    init = [initial_geometry(f, constants, mode) for f in features]

    def stack(values, dtype=torch.float32):
        return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)
    output = dict(x=stack([row['features'] for row in features]), foot_basis=stack([row['basis'] for row in features]), palm_basis=stack([row['palm_basis'] for row in features]), foot_reliable=stack([row['foot_reliable'] for row in features], torch.bool), palm_reliable=stack([row['palm_reliable'] for row in features], torch.bool), baseline={key: stack([coords[key] for coords in init]) for key in OUTPUTS}, coverage={key: stack([f['coverage'][key] for f in features], torch.bool) for key in OUTPUTS})
    return output

def bounded(delta, radius):
    norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    ratio = torch.where(norm > 1e-06, norm.tanh() / norm.clamp_min(1e-06), 1.0)
    return radius * ratio * delta

class ResidualModel(nn.Module):

    def __init__(self, mode):
        super().__init__()
        if mode not in ('world', 'local'):
            raise ValueError(f'Unsupported learned mode {mode}')
        self.mode = mode
        self.network = nn.Sequential(nn.Linear(INPUT_SIZE, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 43))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, data):
        raw = self.network(data['x'])
        f, h, n, r = raw.split((12, 24, 6, 1), dim=-1)
        f = bounded(f.reshape(-1, 4, 3), CAP['foot_m'])
        h = bounded(h.reshape(-1, 2, 4, 3), CAP['hand_m'])
        n = bounded(n.reshape(-1, 2, 3), CAP['palm_normal'])
        if self.mode == 'local':
            f = torch.einsum('bsij,bsj->bsi', data['foot_basis'], f)
            h = torch.einsum('bsij,bspj->bspi', data['palm_basis'], h)
            n = torch.einsum('bsij,bsj->bsi', data['palm_basis'], n)
        prior = data['baseline']
        return dict(foot_m=prior['foot_m'] + f, hand_m=prior['hand_m'] + h, palm_normal=F.normalize(prior['palm_normal'] + n, dim=-1), pelvis_z_m=prior['pelvis_z_m'] + CAP['pelvis_z_m'] * r[:, 0].tanh())

def _constants_core(constants):
    if not isinstance(constants, dict):
        return None
    return {key: constants.get(key) for key in
            ('offsets', 'counts', 'n_train', 'pelvis_fit_banks', 'seed')}


def constants_equivalent(actual, expected):
    """Compare training constants numerically and by identity hashes, ignoring receipt paths."""
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return False
    if _constants_core(actual) != _constants_core(expected):
        return False
    a_receipts = actual.get('train_receipts')
    e_receipts = expected.get('train_receipts')
    if a_receipts is not None and e_receipts is not None:
        try:
            if [row.get('sha256') for row in a_receipts] != [row.get('sha256') for row in e_receipts]:
                return False
        except AttributeError:
            return False
    return True


def _state_digest(state):
    hasher = hashlib.sha256()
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


def validate_local_checkpoint(checkpoint, *, expected_constants=None, expected_mode='local',
                              require_candidate=False):
    """Validate a legacy formal or Course-8 Local checkpoint without mutating RNG."""
    path = None
    raw_digest = None
    if isinstance(checkpoint, (str, Path)):
        path = Path(checkpoint).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        raw_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            payload = torch.load(path, map_location='cpu', weights_only=True)
        except Exception as exc:
            raise ValueError(f'Unable to load Local checkpoint {path}') from exc
    elif isinstance(checkpoint, dict):
        payload = checkpoint
    else:
        raise ValueError('Local checkpoint must be a path or mapping')
    if not isinstance(payload, dict):
        raise ValueError('Local checkpoint must be a dictionary payload')
    schema = payload.get('schema')
    if schema is not None and schema not in ('course8_local_checkpoint_v1',):
        raise ValueError(f'Unsupported Local checkpoint schema: {schema!r}')
    if require_candidate and schema != 'course8_local_checkpoint_v1':
        raise ValueError('Expected a Course-8 Local candidate checkpoint')
    mode = payload.get('mode')
    if mode not in ('world', 'local'):
        raise ValueError(f'Unsupported Local checkpoint mode: {mode!r}')
    if expected_mode is not None and mode != expected_mode:
        raise ValueError(f'Local checkpoint mode {mode!r} differs from requested {expected_mode!r}')
    state = payload.get('model_state')
    if not isinstance(state, dict) or set(state) != set(STATE_SHAPES):
        raise ValueError('Local checkpoint model_state keys differ from ResidualModel')
    for name, shape in STATE_SHAPES.items():
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f'Local checkpoint state is not a tensor: {name}')
        if tuple(value.shape) != shape or value.dtype != torch.float32:
            raise ValueError(f'Local checkpoint tensor shape/dtype mismatch: {name} {tuple(value.shape)} {value.dtype}')
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f'Local checkpoint tensor contains nonfinite values: {name}')
    parameter_count = int(sum(state[name].numel() for name in state))
    if parameter_count != PARAMETER_COUNT:
        raise ValueError(f'Local checkpoint parameter count {parameter_count} != {PARAMETER_COUNT}')
    constants = payload.get('constants')
    if not isinstance(constants, dict) or _constants_core(constants) is None:
        raise ValueError('Local checkpoint lacks training constants')
    for key in ('offsets', 'counts', 'n_train', 'pelvis_fit_banks', 'seed'):
        if key not in constants:
            raise ValueError(f'Local checkpoint constants missing {key}')
    if expected_constants is not None and not constants_equivalent(constants, expected_constants):
        raise ValueError('Local checkpoint constants differ from expected frozen training constants')
    step = payload.get('step')
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError('Local checkpoint step must be a nonnegative integer')
    validation_loss = payload.get('validation_loss')
    if validation_loss is not None and (not isinstance(validation_loss, (int, float)) or not np.isfinite(validation_loss)):
        raise ValueError('Local checkpoint validation_loss must be finite')
    if schema == 'course8_local_checkpoint_v1':
        if payload.get('input_size') != INPUT_SIZE or payload.get('output_dim') != OUTPUT_DIM:
            raise ValueError('Course-8 Local checkpoint feature/output dimensions differ')
        if list(payload.get('hidden_widths', ())) != list(HIDDEN_WIDTHS):
            raise ValueError('Course-8 Local checkpoint hidden widths differ')
        if payload.get('bounded_caps') != CAP:
            raise ValueError('Course-8 Local checkpoint bounded caps differ')
        if not isinstance(payload.get('seed'), int):
            raise ValueError('Course-8 Local checkpoint seed is missing or invalid')
    metadata = {
        'kind': 'course8_local_candidate' if schema == 'course8_local_checkpoint_v1' else 'legacy_formal',
        'schema': schema,
        'path': str(path) if path is not None else None,
        'sha256': raw_digest,
        'mode': mode,
        'step': step,
        'validation_loss': float(validation_loss) if validation_loss is not None else None,
        'seed': payload.get('seed'),
        'input_size': INPUT_SIZE,
        'hidden_widths': list(HIDDEN_WIDTHS),
        'output_dim': OUTPUT_DIM,
        'parameter_count': parameter_count,
        'bounded_caps': dict(CAP),
        'constants_sha256': hashlib.sha256(json.dumps(constants, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest(),
        'model_state_sha256': _state_digest(state),
    }
    for key in ('best_step', 'best_validation', 'config_sha256', 'feature_schema_sha256', 'data_identity'):
        if key in payload:
            metadata[key] = payload[key]
    return payload, metadata


def masked_list(array, mask):
    if isinstance(mask, bool):
        if mask:
            return array
        return [None] * len(array) if isinstance(array, list) else None
    return [masked_list(item, valid) for item, valid in zip(array, mask, strict=True)]

@torch.inference_mode()
def predict_rows(rows, mode, constants, checkpoint=None, batch_size=64, device='cpu'):
    model = None
    if mode in ('world', 'local'):
        validated, metadata = validate_local_checkpoint(
            checkpoint, expected_constants=constants, expected_mode=mode)
        model = ResidualModel(mode).to(device)
        model.load_state_dict(validated['model_state'], strict=True)
        model.eval()
    result = []
    for start in range(0, len(rows), batch_size):
        subset = rows[start:start + batch_size]
        packing_mode = 'world_constant' if model is not None else mode
        packed = batch(subset, constants, mode=packing_mode, with_targets=False, device=device)
        prediction = model(packed) if model is not None else packed['baseline']
        for index, row in enumerate(subset):
            identity = ('id', 'case', 'source_case', 'views', 'family', 'bank', 'anchor', 'pose_anchor', 'appearance')
            record = {name: row[name] for name in identity if name in row}
            record.setdefault('views', row['anchor'])
            record.setdefault('case', row['id'])
            for key in OUTPUTS:
                available = packed['coverage'][key][index].tolist()
                record[key] = masked_list(prediction[key][index].tolist(), available)
                record[VALID_KEYS[key]] = available
            record['foot_basis_reliable'] = packed['foot_reliable'][index].tolist()
            record['palm_basis_reliable'] = packed['palm_reliable'][index].tolist()
            result.append(record)
    return result
