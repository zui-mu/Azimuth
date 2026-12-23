"""Minimal plan/execute helper for the standalone AzimuthCourse asset layout."""

from __future__ import annotations

from pathlib import Path
import shutil

from .assets import AssetError, AssetResolver, course_root, digest


def standalone_plan(manifest=None, *, manifest_path=None):
    path = Path(manifest_path) if manifest_path else course_root() / "configs" / "assets_manifest.json"
    import json
    data = json.loads(path.read_text(encoding="utf-8")) if manifest is None else manifest
    rows = []
    for name in sorted(data["assets"]):
        entry = data["assets"][name]
        rows.append({
            "logical_id": name,
            "development_path": entry.get("path"),
            "standalone_path": entry.get("course_path"),
            "bytes": entry.get("bytes"),
            "sha256": entry.get("sha256"),
            "purpose": entry.get("purpose"),
            "source": entry.get("source"),
            "license": entry.get("license"),
            "distribution_status": entry.get("distribution_status"),
        })
    return {"mode": "standalone", "target_root": str(course_root()),
            "manifest": str(path), "assets": rows,
            "requires_authorization_for_copy": True}


def verify_standalone_layout(root=None, manifest=None, *, manifest_path=None):
    from .assets import AssetResolver, course_root
    path = Path(manifest_path) if manifest_path else course_root() / "configs" / "assets_manifest.json"
    import json
    data = json.loads(path.read_text(encoding="utf-8")) if manifest is None else manifest
    target = Path(root) if root is not None else course_root()
    return AssetResolver(target, data, mode="standalone", manifest_path=path).verify_all()


def copy_standalone_assets(source_root, target_root=None, manifest=None, *, manifest_path=None,
                           execute=False):
    """Plan or copy assets into course-local layout; default is dry-run plan only."""
    import json
    path = Path(manifest_path) if manifest_path else course_root() / "configs" / "assets_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8")) if manifest is None else manifest
    source = Path(source_root).resolve()
    target = Path(target_root).resolve() if target_root is not None else course_root().resolve()
    plan = []
    for name in sorted(data["assets"]):
        entry = data["assets"][name]
        if entry.get("development_base") == "course":
            src = (course_root() / entry["path"]).resolve()
        else:
            src = (source / entry["path"]).resolve()
        dst = (target / entry["course_path"]).resolve()
        plan.append({"logical_id": name, "source": str(src), "target": str(dst),
                     "bytes": entry["bytes"], "sha256": entry["sha256"],
                     "exists_source": src.is_file(), "exists_target": dst.is_file()})
    if not execute:
        return {"executed": False, "mode": "standalone", "target_root": str(target), "plan": plan}
    for row in plan:
        if not row["exists_source"]:
            raise AssetError(f"Requested standalone preparation source missing: {row['source']}")
        if digest(Path(row["source"])) != row["sha256"] or Path(row["source"]).stat().st_size != row["bytes"]:
            raise AssetError(f"Requested standalone preparation source mismatch: {row['source']}")
        if row["exists_target"]:
            if digest(Path(row["target"])) != row["sha256"] or Path(row["target"]).stat().st_size != row["bytes"]:
                raise AssetError(f"Target asset exists with different identity: {row['target']}")
            continue
        dst = Path(row["target"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["source"], dst)
    return {"executed": True, "mode": "standalone", "target_root": str(target), "plan": plan}
