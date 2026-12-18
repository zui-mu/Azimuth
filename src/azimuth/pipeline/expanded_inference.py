"""Standalone expanded inference pipeline (R3-C optimized expanded runtime)."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from azimuth.adapters.assets import RuntimeAssets
from azimuth.camera.calibration import (
    CalibratedViewSet, load_calibrated_view_set, validate_expanded_camera_view_set,
)
from azimuth.camera.io import camera_vector, load_case_cameras, load_case_camera_bundle
from azimuth.furniture.chair import load_chair
from azimuth.human.body import BodyModel
from azimuth.perception.images import frames, normalize, observations
from azimuth.perception.lower_body import encode_lower
from azimuth.perception.locators import load_locator
from azimuth.perception.upper_body_net import decode_pixels
from azimuth.pipeline.output import export, write_json
from azimuth.pipeline.expanded_selection import load_model, validate_decision_binding
from azimuth.reconstruction.decoding import decode
from azimuth.refinement.mesh import MeshTraining
from azimuth.refinement.refiner import Refiner
from azimuth.verification.mesh import assess_mesh
from azimuth.verification.rules import build_checks, clear, foot_heights, seat_gap, within_motion_budget


def _verification_contract():
    return SimpleNamespace(
        assess_mesh=assess_mesh,
        clear=clear,
        foot_heights=foot_heights,
        seat_gap=seat_gap,
        within_motion_budget=within_motion_budget,
        build_checks=build_checks,
    )


def _runtime(assets):
    template_id = assets.role_id('neutral_template')
    body = BodyModel(assets.path_role('neutral_template'), expected_sha256=assets.digest(template_id))
    chair = load_chair(assets.path_role('chair'))
    locator = load_locator(assets.path_role('upper_encoder'), 'cpu').requires_grad_(False)
    return body, chair, locator


@torch.no_grad()
def encode_tokens(locator, folder, records, lower_encoder_path, *, images=None):
    if images is None:
        view_set = load_calibrated_view_set(
            folder, records, require_count=3, require_sorted_ids=True,
            require_furniture=True, require_rectified=True)
    else:
        if not isinstance(images, CalibratedViewSet):
            raise ValueError("A loader-issued CalibratedViewSet is required for expanded camera input")
        validate_expanded_camera_view_set(folder, records, images)
        view_set = images
    pictures = frames(folder, records, images=view_set)
    spatial = []
    hook = locator.location.register_forward_pre_hook(lambda _, x: spatial.append(x[0][:, :24]))
    try:
        maps, confidence = locator(normalize(pictures))
    finally:
        hook.remove()
    visual = F.adaptive_avg_pool2d(spatial.pop(), (6, 8)).flatten(1)
    camera = torch.stack([camera_vector(r) for r in records])
    upper = torch.cat((visual, decode_pixels(maps).flatten(1) * 2 - 1, confidence.sigmoid(), camera), 1)
    _, lower, _, crop_camera = observations(folder, records, images=view_set)
    return torch.cat((upper, encode_lower(lower, crop_camera, lower_encoder_path)), 1)


def build_refiner(assets, verification):
    body, chair, locator = _runtime(assets)
    mesh = MeshTraining(body, chair)
    mode = assets.read_json_role('geometry_decision')['selected']
    if mode != 'geometry':
        raise ValueError(f'Unsupported geometry model mode for expanded runtime: {mode!r}')
    return Refiner(body, chair, locator, mesh, None, None, mode, verification)


def predict_case(refiner, folder, output, lower_encoder_path, *, case_bundle=None):
    if case_bundle is None:
        case_bundle = load_case_camera_bundle(folder)
    else:
        if not isinstance(case_bundle, CalibratedViewSet):
            raise ValueError("case_bundle must be a loader-issued CalibratedViewSet")
    records = case_bundle.to_records()
    validate_expanded_camera_view_set(folder, records, case_bundle)
    tokens = encode_tokens(refiner.locator, folder, records, lower_encoder_path, images=case_bundle)
    with torch.no_grad():
        q, t, _ = decode(refiner.model, tokens[None], refiner.normal)
    pose, translation, checks = refiner.refine(q[0], t[0], tokens)
    export(output, refiner.body, pose, translation)
    write_json(output / 'checks.json', checks)
    return checks


def run_expanded(case, destination, asset_root, manifest_path=None):
    case_bundle = load_case_camera_bundle(case)
    verification = _verification_contract()
    assets = RuntimeAssets(asset_root, manifest_path)
    outcome = validate_decision_binding(assets)
    name = outcome['recommended']
    if name != 'expanded':
        raise ValueError(f'Unsupported model selection for the optimized expanded runtime: {name!r}')
    refiner = build_refiner(assets, verification)
    refiner.model, refiner.normal = load_model(name, assets)
    checks = predict_case(refiner, case, destination, assets.path_role('lower_encoder'), case_bundle=case_bundle)
    return checks, name
