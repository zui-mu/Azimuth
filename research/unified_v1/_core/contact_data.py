"""Frozen inference subset of contact_data.py."""

from dataclasses import dataclass
from io import BytesIO

import json

from pathlib import Path

import numpy as np

from PIL import Image

import torch

EVIDENCE = {'foot_xyz_m': ('foot_m', 'foot_valid', (4, 3)), 'hand_xyz_m': ('hand_m', 'hand_valid', (2, 4, 3)), 'palm_normal': ('palm_normal', 'palm_normal_valid', (2, 3)), 'pelvis_z_m': ('pelvis_z_m', 'pelvis_valid', ())}

from ..cad_contract import validate_cad
from .case import camera_image_path, decode_camera, finite_array

from .unified_study import IMAGE_SIZE

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def bank_for(furniture, source=None, *, asset=None):
    if asset is None:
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
    if not isinstance(rows, list) or not all(isinstance(row, dict) and
            isinstance(row.get('id'), str) and row['id'] for row in rows):
        raise ValueError(f'Expected camera records with IDs in {views}')
    index = {item['id']: item for item in rows}
    if len(index) != len(rows):
        raise ValueError(f'Duplicate camera IDs in {views}')
    message = f'Expected an explicit, unique registered triplet in {views}'
    if isinstance(camera_ids, str):
        raise ValueError(message)
    try:
        ordered = tuple(camera_ids) if camera_ids is not None else tuple(sorted(index))
    except TypeError as exc:
        raise ValueError(message) from exc
    if (len(ordered) != 3 or not all(isinstance(name, str) and name in index for name in ordered)
            or len(set(ordered)) != 3):
        raise ValueError(message)
    return (ordered, [index[key] for key in ordered])

def registration(views, asset):
    path = views / 'registration.json'
    if not path.is_file():
        if 'id' in asset:
            raise ValueError(f'Missing furniture registration: {views}')
        return np.eye(4)
    record = read(path)
    if not isinstance(record, dict) or 'furniture' not in record:
        raise ValueError(f'Invalid furniture registration: {views}')
    if record['furniture'] != asset.get('id'):
        raise ValueError(f'Image triplet and furniture differ: {views}')
    world = finite_array(record.get('world_from_furniture'), (4, 4), f'furniture registration in {views}')
    rotation = world[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-05) or
            not np.isclose(np.linalg.det(rotation), 1.0) or
            not np.allclose(rotation[:, 2], (0.0, 0.0, 1.0)) or
            not np.allclose(world[3], (0.0, 0.0, 0.0, 1.0))):
        raise ValueError(f'Invalid rigid furniture registration: {views}')
    return world

@dataclass(frozen=True)
class RegisteredTriplet:
    views: Path
    asset: dict
    camera_ids: tuple[str, ...]
    records: tuple[dict, ...]
    world: np.ndarray
    rgb_bytes: tuple[bytes, ...]
    bank: str


def read_triplet(views, furniture, camera_ids=None):
    views, furniture = Path(views).resolve(), Path(furniture)
    asset = read(furniture)
    validate_cad(asset)
    ids, records = decode_records(views, camera_ids)
    world = registration(views, asset)
    rgb_bytes = tuple(camera_image_path(views, row, 'images').read_bytes() for row in records)
    return RegisteredTriplet(views, asset, ids, tuple(records), world, rgb_bytes,
                             bank_for(furniture, asset=asset))


def load_inputs(triplet, image_size=IMAGE_SIZE):
    images, features = ([], [])
    world = triplet.world
    for row, data in zip(triplet.records, triplet.rgb_bytes, strict=True):
        cam = decode_camera(triplet.views, row, 'images', image_bytes=data)
        with Image.open(BytesIO(data)) as rgb:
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
