"""Frozen inference subset of rail_box.py."""

import torch

from torch import nn

def box_sdf(points, low, high):
    """Signed Euclidean distance to the CAD box in chair-frame metres."""
    face_distances = torch.maximum(low - points, points - high)
    exterior = face_distances.relu().norm(dim=-1)
    interior = face_distances.amax(dim=-1).clamp_max(0.0)
    return exterior + interior

def segment_box_witness(endpoints, low, high):
    """Sample the interior of an edge clipped against the finite solid box."""
    with torch.no_grad():
        origin, finish = endpoints.unbind(dim=1)
        direction = finish - origin
        parallel = direction.abs() <= 1e-08
        overflow = parallel & ((origin <= low) | (origin >= high))
        inverse = torch.where(parallel, 1.0, direction).reciprocal()
        lo, hi = ((low - origin) * inverse, (high - origin) * inverse)
        entry = torch.where(parallel, -torch.inf, torch.minimum(lo, hi)).amax(dim=-1).clamp_min(0.0)
        exit = torch.where(parallel, torch.inf, torch.maximum(lo, hi)).amin(dim=-1).clamp_max(1.0)
        valid = ~overflow.any(dim=-1) & (entry < exit)
        fraction = 0.5 * (entry[valid] + exit[valid])
    a, b = endpoints[valid].unbind(dim=1)
    return (a.lerp(b, fraction[:, None]), valid)

def rail_bounds(asset, like):
    rails = rail_components(asset)
    if not rails:
        empty = like.new_empty((0, 3))
        return (empty, empty)
    return (like.new_tensor([box['min'] for box in rails]), like.new_tensor([box['max'] for box in rails]))

def rail_components(asset):
    return [box for box in asset['collision_boxes'] if box['name'].lower().startswith('armrest_') or box['name'].lower().endswith('_armrest')]

class RailBoxSDF(nn.Module):
    """Sample both hand surfaces, preserving vertex, edge and face coverage."""

    def __init__(self, body, contact):
        super().__init__()
        hand_groups = (contact.left_hand, contact.right_hand)
        faces = torch.as_tensor(body.faces, dtype=torch.long, device=hand_groups[0].device)
        belongs = torch.stack([torch.isin(faces, hand) for hand in hand_groups])
        face_ids = (belongs.sum(dim=-1) >= 2).any(dim=0).nonzero().flatten()
        selected = faces[face_ids]
        edges = torch.cat((selected[:, [0, 1]], selected[:, [1, 2]], selected[:, [2, 0]]))
        edges = edges.sort(dim=-1).values.unique(dim=0)
        hands = torch.cat(hand_groups).unique(sorted=True)
        for name, indices in (('hand_ids', hands), ('edges', edges), ('faces', selected), ('face_ids', face_ids)):
            self.register_buffer(name, indices)
        indices = torch.cat((hands, selected.flatten())).unique(sorted=True)
        self.register_buffer('extra_indices', indices)

    @staticmethod
    def _storage_indices(indices, mesh):
        if mesh is None:
            return indices
        positions = torch.searchsorted(mesh.vertex_indices, indices)
        if not torch.equal(mesh.vertex_indices[positions.clamp_max(len(mesh.vertex_indices) - 1)], indices):
            raise ValueError('The SMPL-X subset must contain RailBoxSDF.extra_indices')
        return positions

    def world_samples(self, vertices, mesh):
        """Return B×S×3 hand vertices, edge midpoints and face centroids."""
        hand = vertices[:, self._storage_indices(self.hand_ids, mesh)]
        edge = vertices[:, self._storage_indices(self.edges, mesh)].mean(dim=-2)
        face = vertices[:, self._storage_indices(self.faces, mesh)].mean(dim=-2)
        return torch.cat((hand, edge, face), dim=1)

    def edge_distances(self, vertices, mesh, low, high):
        """Return one interior crossing witness per case and rail, when present."""
        edges = vertices[:, self._storage_indices(self.edges, mesh)]
        first, second = edges.unbind(dim=2)
        with torch.no_grad():
            first, second = (first[:, :, None], second[:, :, None])
            overlap = ((torch.maximum(first, second) > low) & (torch.minimum(first, second) < high)).all(dim=-1)
            batch, edge, box = overlap.nonzero(as_tuple=True)
        points, valid = segment_box_witness(edges[batch, edge], low[box], high[box])
        rail_count = len(low)
        distances = box_sdf(points, low[box[valid]], high[box[valid]])
        compound_index = batch[valid] * rail_count + box[valid]
        output = vertices.new_full((len(vertices) * rail_count,), torch.inf)
        output = output.scatter_reduce(0, compound_index, distances, 'amin', include_self=True)
        return output.reshape(len(vertices), 1, rail_count)

    def distances(self, vertices, mesh, asset):
        low, high = rail_bounds(asset, vertices)
        samples = self.world_samples(vertices, mesh)
        direct = box_sdf(samples[:, :, None, :], low, high)
        return torch.cat((direct, self.edge_distances(vertices, mesh, low, high)), dim=1)

    @staticmethod
    def reduce(distances, *, margin_m=0.0012, scale_m=0.004):
        violations = ((margin_m - distances).relu() / scale_m).square().flatten(1)
        if not violations.shape[1]:
            return violations.sum()
        strongest = violations.topk(min(8, violations.shape[1]), dim=1).values
        return 0.5 * (strongest[:, 0] + strongest.mean(dim=1)).mean()

    def loss(self, vertices, mesh, asset, *, margin_m=0.0012, scale_m=0.004):
        return self.reduce(self.distances(vertices, mesh, asset), margin_m=margin_m, scale_m=scale_m)
