"""Check archived Expanded registry locks against an independently pinned runtime contract."""
import argparse
import json
from pathlib import Path

from azimuth.adapters.assets import AssetResolver, resolve_project_target
from azimuth.pipeline.candidate_replay import ROOT, REGISTRY
from azimuth.pipeline.expanded_inference import EXPANDED_REQUIRED_BUNDLES, EXPANDED_REQUIRED_ROLES

REGISTRY_SHA256 = "baf7b33bb49f110bbad52e7407b2fc572418fc5c8b77ebffb1748ec934376f1b"


def expected_scope(project):
    assets = AssetResolver.from_registry_file(
        REGISTRY, project_root=project, source_root=ROOT, asset_root=project,
        expected_registry_sha256=REGISTRY_SHA256, access_policy="runtime_inference")
    assets.validate_bundle_roles(EXPANDED_REQUIRED_BUNDLES)
    assets.validate_roles(EXPANDED_REQUIRED_ROLES)
    for role in ("research_control_weights", "research_control_training"):
        try:
            assets.resolve_role(role, verify_content=False)
        except ValueError as exc:
            if "Access denied" not in str(exc):
                raise
        else:
            raise ValueError("Control unexpectedly accessible to runtime")
    return assets


def check_scope(lock, project):
    return _compare_scope(lock, expected_scope(project))


def _compare_scope(lock, assets):
    if (not assets.verified_assets() or assets.access_policy != "runtime_inference"
            or assets.manifest.identity()["manifest_sha256"] != REGISTRY_SHA256):
        raise ValueError("Expected pinned runtime registry")
    expected = dict(status="success", failures=[], missing_or_invalid=[],
                    entry="azimuth.pipeline.expanded_inference:registry",
                    registry=dict(**assets.manifest.identity(), source_path=str(assets.manifest.source_path)),
                    compatibility=dict(resolution_mode="project_registry", access_policy="runtime_inference",
                                       verification_mode="required_dependency_content_before_inference",
                                       required_roles=list(EXPANDED_REQUIRED_ROLES),
                                       required_bundles=list(EXPANDED_REQUIRED_BUNDLES),
                                       fallback_used=False, legacy_runtime_assets_used=False,
                                       decision_selection="expanded"),
                    declared_assets=assets.asset_states(), verified_assets=assets.verified_assets(),
                    consumed_assets=assets.access_records(), verified_bundles=assets.verified_bundles(),
                    consumed_bundles=assets.bundle_access_records())
    for field, value in expected.items():
        if lock.get(field) != value:
            raise ValueError(f"Invalid Expanded asset lock: {field}")
    return {k: len(expected[k]) for k in ("declared_assets", "verified_assets", "consumed_assets")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("locks", nargs="+", type=Path)
    args = parser.parse_args()
    assets = expected_scope(args.project)
    for name in args.locks:
        lock = resolve_project_target(assets.context, name, label="asset lock", allow_missing_parent=True)
        print(name, _compare_scope(json.loads(lock.read_bytes()), assets))


if __name__ == "__main__":
    main()
