"""Frozen inference subset of contact_data.py."""

from dataclasses import field

import json

from pathlib import Path

import numpy as np

from PIL import Image

import torch

EVIDENCE = {'foot_xyz_m': ('foot_m', 'foot_valid', (4, 3)), 'hand_xyz_m': ('hand_m', 'hand_valid', (2, 4, 3)), 'palm_normal': ('palm_normal', 'palm_normal_valid', (2, 3)), 'pelvis_z_m': ('pelvis_z_m', 'pelvis_valid', ())}

from .case import decode_camera

from .unified_study import IMAGE_SIZE

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def bank_for(furniture, source=None):
    asset = read(furniture)
    if source in ('hard_chair', 'armchair', 'bench', 'bed'):
        return source
    if furniture.name == 'chair.json':
        return 'hard_chair'
    kind = asset.get('kind', asset.get('id', '')).lower()
    for name in ('armchair', 'bench', 'bed'):
        if name in kind or name in asset.get('id', '').lower():
            return name
    raise ValueError(f'Unsupported furniture kind {kind}: {furniture}')

def decode_records(views, camera_ids=None):
    rows = read(views / 'cameras.json')
    index = {item['id']: item for item in rows}
    if len(index) != len(rows):
        raise ValueError(f'Duplicate camera IDs in {views}')
    ordered = tuple(camera_ids) if camera_ids is not None else tuple(sorted(index))
    if len(ordered) != 3 or len(set(ordered)) != 3 or (not set(ordered) <= index.keys()):
        raise ValueError(f'Expected an explicit, unique registered triplet in {views}')
    return (ordered, [index[key] for key in ordered])

def registration(views, asset):
    path = views / 'registration.json'
    if not path.is_file():
        if 'id' in asset:
            raise ValueError(f'Missing furniture registration: {views}')
        return np.eye(4)
    record = read(path)
    if record['furniture'] != asset.get('id'):
        raise ValueError(f'Image triplet and furniture differ: {views}')
    world = np.asarray(record['world_from_furniture'], dtype=float)
    rotation = world[:3, :3]
    if world.shape != (4, 4) or not np.isfinite(world).all() or (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-05)) or (not np.isclose(np.linalg.det(rotation), 1.0)) or (not np.allclose(rotation[:, 2], (0.0, 0.0, 1.0))) or (not np.allclose(world[3], (0.0, 0.0, 0.0, 1.0))):
        raise ValueError(f'Invalid rigid furniture registration: {views}')
    return world

def load_inputs(sample, asset, image_size=IMAGE_SIZE):
    _, records = decode_records(sample.views, sample.camera_ids)
    world = registration(sample.views, asset)
    images, features = ([], [])
    for row in records:
        cam = decode_camera(sample.views, row, 'images')
        with Image.open(sample.views / row['image']) as rgb:
            image = rgb.convert('RGB').resize(image_size, Image.Resampling.LANCZOS)
            images.append(np.asarray(image).transpose(2, 0, 1))
        rotation = cam.R @ world[:3, :3]
        translation = cam.R @ world[:3, 3] + cam.t
        k, w, h = (cam.K, cam.width, cam.height)
        features.append(np.r_[rotation.ravel(), translation, k[0, 0] / w, k[1, 1] / h, k[0, 2] / w, k[1, 2] / h])
    return (torch.from_numpy(np.stack(images)), torch.as_tensor(np.asarray(features), dtype=torch.float32))

def tensor_evidence(prediction, source):
    evidence = {}
    for key, (output, mask_key, shape) in EVIDENCE.items():
        valid = torch.as_tensor(prediction[mask_key], dtype=torch.bool)
        values = torch.tensor(np.asarray(prediction[output], dtype=np.float32).reshape(shape))
        mask = valid.unsqueeze(-1) if shape else valid
        if not torch.isfinite(values.masked_select(mask)).all():
            raise ValueError(f"Invalid coordinates for marked evidence {source['id']}/{key}")
        evidence[key] = torch.where(mask, values, 0.0)
        evidence[mask_key] = valid
    confidence = np.asarray(source['quality'], dtype=np.float32)[:, 1]
    detected = np.asarray(source['quality'], dtype=np.float32)[:, 0] > 0.5
    hand, normal = ([], [])
    for side in range(2):
        wrist = confidence[16 + side] if detected[16 + side] else confidence[14 + side]
        palm = min(wrist, confidence[18 + side], confidence[20 + side])
        hand.append([wrist, palm, palm, palm])
        normal.append(palm)
    for name, values in (('foot', confidence[:4]), ('hand', hand), ('palm_normal', normal), ('pelvis', min(confidence[8], confidence[9]))):
        field = torch.as_tensor(np.asarray(values), dtype=torch.float32)
        evidence[f'{name}_confidence'] = field * evidence[f'{name}_valid']
    return evidence
