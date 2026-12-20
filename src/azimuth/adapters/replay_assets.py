"""Resolve registered project inputs or explicit, digest-pinned research evidence."""
from hashlib import sha256
import json
from pathlib import Path

from azimuth.adapters.assets import AssetResolver

CALIBRATOR = "f2faaac3a673761c54e87e25b813db6217aaa1cc076ff870b77265bd80eaca0b"


def resolver(project_root):
    return AssetResolver.from_registry_file(
        "configs/assets/project_assets_v1.json", project_root=project_root,
        source_root=Path(__file__).resolve().parents[3], access_policy="runtime_inference")


def research_weight(directory):
    """Only the Pilot CP2 final artifact, never an arbitrary pickle or model choice."""
    if directory is None:
        raise ValueError("explicit CP2 asset directory required for m1")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["schema"] != "calibrated_pose/assets/1" or len(manifest["files"]) != 1:
        raise ValueError("invalid CP2 manifest")
    entry = manifest["files"][0]
    if (entry["path"], entry["sha256"], entry["bytes"], entry["parameters"]) != (
            "calibrator_cp2_final.pt", CALIBRATOR, 6307, 963):
        raise ValueError("unexpected CP2 identity")
    data = (directory / entry["path"]).read_bytes()
    if len(data) != 6307 or sha256(data).hexdigest() != CALIBRATOR:
        raise ValueError("CP2 checksum mismatch")
    return data


def cad_inputs(registry, source, historical_cad):
    paths = []
    for role, filename in (("cad", "furniture.obj"), ("surfaces", "surfaces.json")):
        key = source[role]
        registered = [a for a in registry.manifest.entries if a.sha256 == key]
        if registered:
            ref, = registered
            path = registry.path(ref.logical_id, version=ref.version)
        elif historical_cad is not None:
            # Stage 2 external replay bundle. Never substitute for a registered asset.
            path = Path(historical_cad) / filename
            if path.resolve().is_relative_to(registry.context.project_root):
                raise ValueError("project CAD must resolve through the registry")
        else:
            raise ValueError("explicit Stage 2 CAD directory required")
        data = path.read_bytes()
        if sha256(data).hexdigest() != key:
            raise ValueError("CAD archive mismatch")
        paths.append(data)
    return paths
