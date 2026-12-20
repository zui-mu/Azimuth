"""Standalone expanded inference pipeline (R3-C optimized expanded runtime)."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from azimuth.adapters.assets import (
    AssetResolver, DEFAULT_MANIFEST_PATH, RuntimeAssets, parse_runtime_manifest,
    resolve_project_context, resolve_project_target, verify_loaded_source_root, AssetManifest,
)
from azimuth.camera.calibration import (
    CalibratedViewSet, load_calibrated_view_set, validate_expanded_camera_view_set,
)
from azimuth.camera.io import camera_vector, load_case_cameras, load_case_camera_bundle
from azimuth.furniture.chair import load_chair
from azimuth.furniture.geometry import load_furniture, rectangles
from azimuth.human.body import BodyModel
from azimuth.perception.images import frames, normalize, observations
from azimuth.perception.lower_body import encode_lower
from azimuth.perception.locators import load_locator
from azimuth.perception.upper_body_net import decode_pixels
from azimuth.pipeline.output import export, write_json
from azimuth.pipeline.expanded_selection import load_model, validate_decision_binding
from azimuth.pipeline.run_lock import (
    build_run_assets_lock, collect_input_identity, collect_output_identity,
    collect_source_identity, write_run_assets_lock,
)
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


def _legacy_path_aliases(manifest_path):
    registry_path = Path(__file__).resolve().parents[3] / "configs/assets/project_assets_v1.json"
    if not registry_path.is_file():
        return {}
    registry_manifest = AssetManifest.from_file(registry_path)
    target = DEFAULT_MANIFEST_PATH if manifest_path is None else Path(manifest_path).expanduser()
    parsed = parse_runtime_manifest(target.resolve())
    aliases = {}
    for entry in parsed["entries"]:
        lid = entry["logical_id"]
        ref = registry_manifest.alias_map.get(lid) or registry_manifest.canonical_by_id.get(lid)
        if ref is not None:
            aliases[lid] = ref.relative_path
    return aliases


def _legacy_alias_root():
    source_root = Path(__file__).resolve().parents[3]
    if source_root.parent.name == ".worktrees":
        return source_root.parent.parent
    return source_root


EXPANDED_REQUIRED_ROLES = (
    "neutral_template", "chair", "upper_encoder", "lower_encoder", "expanded_weights",
    "expanded_outcome", "expanded_decision", "expanded_training",
    "geometry_decision", "geometry_training",
)
EXPANDED_REQUIRED_BUNDLES = ("character.smplx_neutral", "furniture.legacy_hard_chair")


def registered_furniture(assets, role):
    bundle = assets.resolve_bundle_role(
        role, expected_kind="furniture_bundle", verify_content=True).require_content_verified()
    members = {m.role: (m.path, m.sha256) for m in bundle.members if m.content_verified}
    return load_furniture(bundle.bundle.logical_id, bundle.bundle.version, members)


def _runtime(assets):
    chair_path = region_path = None
    if hasattr(assets, "resolve_bundle_role") and hasattr(assets, "validate_bundle_roles"):
        bundle = assets.resolve_bundle_role(
            "character.smplx_neutral", expected_kind="character_bundle", verify_content=True)
        template_member = next((member for member in bundle.members if member.role == "template"), None)
        if template_member is None or not template_member.content_verified:
            raise ValueError("Character bundle is missing a verified template member")
        template_path, template_sha = template_member.path, template_member.sha256
        if "furniture.legacy_hard_chair" in getattr(assets.manifest, "bundle_role_map", {}):
            furniture_bundle = assets.resolve_bundle_role(
                "furniture.legacy_hard_chair", expected_kind="furniture_bundle", verify_content=True)
            chair_member = next((member for member in furniture_bundle.members if member.role == "collision_contract"), None)
            if chair_member is None or not chair_member.content_verified:
                raise ValueError("Furniture bundle is missing a verified collision_contract member")
            chair_path = chair_member.path
            for member in furniture_bundle.members:
                if member.role == "collision_regions":
                    if not member.content_verified:
                        raise ValueError("Unverified furniture regions")
                    region_path = member.path
    elif hasattr(assets, "resolve_role"):
        template = assets.resolve_role("neutral_template", expected_kind="human_template", verify_content=True)
        template_path, template_sha = template.path, template.ref.sha256
    else:
        template_id = assets.role_id('neutral_template')
        template_path, template_sha = assets.path_role('neutral_template'), assets.digest(template_id)
    chair = load_chair(chair_path if chair_path is not None else assets.path_role('chair'))
    if region_path is not None:
        import json
        rectangles(chair, json.loads(region_path.read_bytes()))
    body = BodyModel(template_path, expected_sha256=template_sha)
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


def run_expanded(case, destination, asset_root=None, manifest_path=None, *, asset_registry=None,
                 project_root=None, source_root=None, expected_registry_sha256=None,
                 asset_lock_path=None, run_id=None):
    destination = Path(destination)
    case_bundle = load_case_camera_bundle(case)
    verification = _verification_contract()
    input_identity = collect_input_identity(case, case_bundle)
    if asset_registry is None:
        assets = RuntimeAssets(asset_root, manifest_path, path_aliases=_legacy_path_aliases(manifest_path),
                               alias_root=_legacy_alias_root())
        outcome = validate_decision_binding(assets)
        name = outcome['recommended']
        if name != 'expanded':
            raise ValueError(f'Unsupported model selection for the optimized expanded runtime: {name!r}')
        refiner = build_refiner(assets, verification)
        refiner.model, refiner.normal = load_model(name, assets)
        checks = predict_case(refiner, case, destination, assets.path_role('lower_encoder'), case_bundle=case_bundle)
        return checks, name

    run_id = run_id or f"registry-{Path(case).name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    context = None
    assets = None
    lock_path = None
    manifest_identity = None
    compatibility = {
        "resolution_mode": "project_registry",
        "access_policy": "runtime_inference",
        "verification_mode": "required_dependency_content_before_inference",
        "required_roles": list(EXPANDED_REQUIRED_ROLES),
        "required_bundles": list(EXPANDED_REQUIRED_BUNDLES),
        "fallback_used": False,
        "legacy_runtime_assets_used": False,
        "decision_selection": "expanded",
    }
    configuration = {
        "asset_registry": str(asset_registry),
        "expected_registry_sha256": expected_registry_sha256,
        "project_root": str(project_root) if project_root is not None else None,
        "source_root": str(source_root) if source_root is not None else None,
        "asset_root": str(asset_root) if asset_root is not None else None,
        "asset_lock_path": str(asset_lock_path) if asset_lock_path is not None else None,
    }
    entry = "azimuth.pipeline.expanded_inference:registry"
    try:
        context = resolve_project_context(
            project_root, source_root=source_root, asset_root=asset_root, run_root=destination)
        verify_loaded_source_root(context)
        raw_destination = context.run_root if context.run_root is not None else destination
        destination = resolve_project_target(
            context, raw_destination, label="RunRoot", must_not_exist=True, allow_missing_parent=True)
        if asset_lock_path is None:
            raw_lock = destination / "run_assets.lock.json"
            allow_missing_lock_parent = True
        else:
            raw_lock = Path(asset_lock_path).expanduser()
            if not raw_lock.is_absolute():
                raw_lock = context.project_root / raw_lock
            allow_missing_lock_parent = raw_lock.parent == destination
        lock_path = resolve_project_target(
            context, raw_lock, label="RunAssetLock", must_not_exist=True,
            allow_missing_parent=allow_missing_lock_parent)
        configuration.update({
            "project_root": str(context.project_root),
            "source_root": str(context.source_root),
            "asset_root": str(context.asset_root),
            "run_root": str(destination),
            "asset_lock_path": str(lock_path),
        })
        assets = AssetResolver.from_registry_file(
            asset_registry, project_root=project_root, source_root=source_root, asset_root=asset_root,
            run_root=destination, expected_registry_sha256=expected_registry_sha256,
            verify_content=True, access_policy="runtime_inference")
        manifest_identity = {
            **assets.manifest.identity(),
            "source_path": str(assets.manifest.source_path),
        }
        assets.validate_bundle_roles(EXPANDED_REQUIRED_BUNDLES)
        assets.validate_roles(EXPANDED_REQUIRED_ROLES)
        outcome = validate_decision_binding(assets)
        name = outcome['recommended']
        if name != 'expanded':
            raise ValueError(f'Unsupported model selection for the optimized expanded runtime: {name!r}')
        refiner = build_refiner(assets, verification)
        refiner.model, refiner.normal = load_model(name, assets)
        checks = predict_case(refiner, case, destination, assets.path_role('lower_encoder'), case_bundle=case_bundle)
        record = build_run_assets_lock(
            run_id=run_id, status="success", entry=entry, context=context.as_dict(),
            manifest_identity=manifest_identity, verified_assets=assets.verified_assets(),
            consumed_assets=assets.access_records(), input_identity=input_identity,
            source_identity=collect_source_identity(context.source_root), compatibility=compatibility,
            failures=[], error=None, output_identity=collect_output_identity(destination),
            declared_assets=assets.asset_states(), verified_bundles=assets.verified_bundles(),
            consumed_bundles=assets.bundle_access_records(), configuration=configuration,
        )
        write_run_assets_lock(lock_path, record)
        return checks, name
    except Exception as exc:
        if context is not None and lock_path is not None:
            lock_internal = lock_path.resolve(strict=False).is_relative_to(context.project_root.resolve())
            if lock_internal and not lock_path.exists() and lock_path.parent.is_dir():
                try:
                    record = build_run_assets_lock(
                        run_id=run_id, status="failed", entry=entry, context=context.as_dict(),
                        manifest_identity=manifest_identity or {},
                        verified_assets=(assets.verified_assets() if assets is not None else []),
                        consumed_assets=(assets.access_records() if assets is not None else []),
                        input_identity=input_identity,
                        source_identity=collect_source_identity(context.source_root),
                        compatibility=compatibility,
                        failures=[{"stage": "run_expanded", "error": f"{type(exc).__name__}: {exc}"}],
                        error=f"{type(exc).__name__}: {exc}",
                        declared_assets=(assets.asset_states() if assets is not None else []),
                        verified_bundles=(assets.verified_bundles() if assets is not None else []),
                        consumed_bundles=(assets.bundle_access_records() if assets is not None else []),
                        configuration=configuration,
                    )
                    write_run_assets_lock(lock_path, record)
                except Exception as lock_exc:
                    raise RuntimeError(
                        f"Failed to write failure run asset lock {lock_path}: {lock_exc}") from exc
        raise
