"""Frozen inference subset of mirror_gate.py."""

import torch

from torch import nn

from .hand_geometry import HandGeometry, nearest

SIDES = ('left', 'right')

ORDER = ('rail', 'thigh', 'free')

FEATURES = ('rail_second_patch_m', 'thigh_second_patch_m', 'valid_patch_fraction', 'multi_view_palm_confidence', 'normal_available', 'canonical_normal_down')

RELATIVE_UPDATE_FRACTION = 0.04

def support_features(frame, points, valid, confidence, normal, normal_valid, rail, triangle_vertices, origin, *, left):
    """Return metrically preserved geometry after transforming coordinates to one right-hand frame."""
    marks = points[1:][valid[1:]]
    available = len(marks) >= 2
    if not available:
        return ([1.0, 1.0, len(marks) / 3.0, 0.0, 0.0, 0.0], False)
    low = marks.new_tensor([rail['x'][0], rail['y'][0]])
    high = marks.new_tensor([rail['x'][1], rail['y'][1]])
    clips = torch.cat((marks[:, :2].clamp(low, high), marks.new_full((len(marks), 1), rail['z'])), dim=1)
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

def load_gate(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['state_order'] != list(ORDER) or saved['features'] != list(FEATURES):
        raise ValueError('Saved mirror gate schema differs')
    state = saved['model']
    net = DistanceGate(state['anchors_m'].clone(), state['margins_m'].clone())
    net.load_state_dict(state, strict=True)
    return (net.eval(), saved)

class GeometryFeatures:

    def __init__(self, body, regions):
        self.surfaces = HandGeometry(body.faces, body.weights.detach().cpu().numpy(), regions)

    def extract(self, evidence, vertices, asset, frame, origin):
        rails = asset.get('armrests', {})
        if not all((side in rails for side in SIDES)) or 'hand_xyz_m' not in evidence:
            return (torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 2), [False, False])
        points, valid, confidence, normal, normal_valid = (torch.as_tensor(evidence[name]).detach().cpu() for name in ('hand_xyz_m', 'hand_valid', 'hand_confidence', 'palm_normal', 'palm_normal_valid'))
        if (points.shape, valid.shape, confidence.shape, normal.shape, normal_valid.shape) != ((2, 4, 3), (2, 4), (2, 4), (2, 3), (2,)):
            raise ValueError('Expected unbatched registered hand coordinates and validity')
        v = torch.as_tensor(vertices).detach().cpu()
        samples = [support_features(frame, points[i], valid[i], confidence[i], normal[i], bool(normal_valid[i]), rails[side], v[self.surfaces.thigh[side]], origin, left=side == 'left') for i, side in enumerate(SIDES)]
        return (torch.tensor([row[0] for row in samples], dtype=torch.float32), [row[1] for row in samples])

class MirrorGateInference:

    def __init__(self, body, palm_regions, checkpoint):
        self.gate, self.saved = load_gate(checkpoint)
        self.geometry = GeometryFeatures(body, palm_regions)

    @torch.inference_mode()
    def predict(self, evidence, vertices, asset, frame, origin):
        x, valid = self.geometry.extract(evidence, vertices, asset, frame, origin)
        probabilities = self.gate(x).softmax(-1).tolist()
        return dict(state_order=list(ORDER), sides={side: dict(state=ORDER[max(range(3), key=probabilities[i].__getitem__)] if valid[i] else 'free', probabilities=probabilities[i] if valid[i] else [0.0, 0.0, 1.0], valid=valid[i]) for i, side in enumerate(SIDES)})
