"""Frozen inference subset of unified_study.py."""

import torch

IMAGE_SIZE = (160, 120)

def geometry_inputs(asset, count, device):
    boxes = torch.tensor([box['min'] + box['max'] for box in asset['collision_boxes']],
                         dtype=torch.float32, device=device)
    if not len(boxes) or not torch.isfinite(boxes).all() or (not (boxes[:, :3] < boxes[:, 3:]).all()):
        raise ValueError('Expected finite positive-size furniture collision boxes')
    seat = asset['seat_contact']
    support = torch.tensor([asset['floor_z'], seat['z'], *seat['x'], *seat['y']],
                           dtype=torch.float32, device=device)
    return (boxes.expand(count, -1, -1), torch.ones(count, len(boxes), device=device, dtype=torch.bool), support.expand(count, -1))
