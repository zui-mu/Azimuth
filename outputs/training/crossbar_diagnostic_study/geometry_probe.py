"""Matched raw-anchor, base-anchor, and spatial surface feature ablations."""

from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.with_name('crossbar_response_study')))

from bar_data import frozen_source
from bar_model import ShinSurface
from contact_model import INPUT_WIDTH, local_geometry
from azimuth.training.pose_net import unpack_pose


MODES = ('raw', 'base', 'spatial')
NEAREST_WIDTH = 4 * 4
SPATIAL_WIDTH = 4 * 4 * 7
POSITION_SCALE_M = .25


class ShinProbeSurface(ShinSurface):
    """Keep global per-band minima and add minima from fixed rest-space sectors."""

    def __init__(self, body):
        super().__init__(body)
        for band, rest in enumerate(self.skin.template.split(self.counts, dim=0)):
            axes = rest[:, [0, 2]]
            upper = axes >= axes.median(dim=0).values
            sector_ids = upper[:, 0].long() * 2 + upper[:, 1].long()
            for sector in range(4):
                indices = (sector_ids == sector).nonzero().flatten()
                if not len(indices):
                    raise ValueError(f'Empty shin sector {sector} in band {band}')
                self.register_buffer(f'sector_{band}_{sector}', indices, persistent=False)

    def forward(self, q, t, geometry, with_spatial):
        vertices, _ = torch.vmap(self.skin)(q, t)
        geometry_rows = local_geometry(vertices, geometry)[..., 4:8]
        nearest = []
        sectors = []
        batch = torch.arange(len(vertices), device=vertices.device)
        for band, (positions, obstacles) in enumerate(zip(vertices.split(self.counts, dim=1),
                                                         geometry_rows.split(self.counts, dim=1), strict=True)):
            point = obstacles[..., 0].argmin(dim=1)
            nearest.append(obstacles[batch, point])
            if with_spatial:
                for sector in range(4):
                    indices = getattr(self, f'sector_{band}_{sector}')
                    point = indices[obstacles[:, indices, 0].argmin(dim=1)]
                    sectors.append(torch.cat((obstacles[batch, point], positions[batch, point] / POSITION_SCALE_M), dim=1))
        nearest = torch.cat(nearest, dim=1)
        spatial = torch.cat(sectors, dim=1) if with_spatial else nearest.new_zeros((len(nearest), SPATIAL_WIDTH))
        return torch.cat((nearest, spatial), dim=1)


class PoseHead(nn.Module):
    def __init__(self, core_width, output_width):
        super().__init__()
        self.normalizer = nn.LayerNorm(core_width)
        self.predict = nn.Sequential(nn.Linear(core_width + SPATIAL_WIDTH, 80), nn.SiLU(),
                                     nn.Linear(80, output_width))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, features):
        core, spatial = features.split((self.normalizer.normalized_shape[0], SPATIAL_WIDTH), dim=1)
        # Spatial values use physical units with fixed scales. Keep core normalization identical across arms.
        return self.predict(torch.cat((self.normalizer(core), spatial), dim=1))


class GeometryProbe(nn.Module):
    def __init__(self, previous, body, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'Unknown query mode: {mode}')
        self.previous = previous.requires_grad_(False).eval()
        self.surface = ShinProbeSurface(body)
        self.mode = mode
        core_width = previous.head.encode[0].normalized_shape[0] + NEAREST_WIDTH
        self.head = PoseHead(core_width, len(previous.indices))

    def train(self, mode=True):
        super().train(mode)
        self.previous.eval()
        return self

    @torch.no_grad()
    def extract(self, tokens):
        prior = self.previous
        raw, cues, anchors = prior.evidence(tokens)
        correction, _, _ = prior.head(torch.cat((raw, cues), dim=1), anchors, False)
        base = raw.index_add(1, prior.indices, correction)
        query = raw if self.mode == 'raw' else base
        q, t = unpack_pose(query * prior.scale + prior.mean, prior.fixed)
        geometry = self.surface(q, t, tokens[:, 0, INPUT_WIDTH:], self.mode == 'spatial')
        return base, torch.cat((base, cues, geometry), dim=1)

    def predict_from_features(self, base, features):
        return base.index_add(1, self.previous.indices, self.head(features))

    def forward(self, tokens):
        return self.predict_from_features(*self.extract(tokens))


def make_geometry_probe(runtime, source, norm, seed, mode, seal=None):
    previous, weight = frozen_source(runtime, source, norm, seed, seal)
    return GeometryProbe(previous, runtime.body, mode), weight
