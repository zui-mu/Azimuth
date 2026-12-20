"""Offline extraction of input-only receipts from independently pinned archives."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from azimuth.adapters.assets import resolve_project_context, resolve_project_target
from azimuth.perception.observations import digest
from azimuth.reconstruction.landmarks import BODY_ALIAS, mapping


def research_output(project_root, target, *, directory=False):
    """Use one fresh run per write. Never append to an existing evidence tree."""
    context = resolve_project_context(project_root)
    raw = Path(target)
    if raw.anchor and not raw.is_absolute():
        raise ValueError("Ambiguous research output path")
    path = resolve_project_target(context, raw, label="research output",
                                  must_not_exist=True, allow_missing_parent=True)
    parts = path.relative_to(context.project_root).parts
    if (parts[:2] not in (("outputs", "local_audit"), ("outputs", "runs"))
            or len(parts) not in ((3, 4) if directory else (4,))
            or any(":" in part or part.endswith((" ", ".")) or Path(part).is_reserved()
                   for part in parts)
            or (not directory and path.suffix.lower() != ".json")):
        raise ValueError("Expected fresh research output in outputs/local_audit or outputs/runs")
    for ancestor in path.parents:
        if ancestor == context.project_root:
            break
        if ancestor.exists() and not ancestor.is_dir():
            raise ValueError("Research output parent is not a directory")
    if len(parts) == 4 and path.parent.exists() and any(path.parent.iterdir()):
        raise ValueError("Research run directory must be new or empty")
    return path


def _read(path, expected):
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError("archive SHA-256 mismatch")
    return payload


def _camera(row):
    return {k: row[k] for k in ("id", "width", "height", "K", "R", "t")}


def compile_job(root, *, runtime_sha256):
    """The pin must come from the archive custodian, never the replay job."""
    root = Path(root)
    receipt = json.loads(_read(root / "runtime.json", runtime_sha256))
    inputs, seal = receipt["inputs"], receipt["seal"]

    def read(name):
        return json.loads(_read(root / name, seal[name]))

    packet = read("views.json")
    meta_path = "observations/observations.json"
    meta = read(meta_path)
    ids = meta["frame_ids"]
    rgb = inputs["rgb_sha256"]
    native = inputs["cameras"]
    if (not len(ids) == len(rgb) == len(native) == len(set(ids)) == 3
            or packet["rgb_hashes"] != rgb or packet["cameras"] != meta["cameras"]
            or packet.get("native_cameras", packet["cameras"]) != native
            or receipt["detector_sha256"] != meta["weights_sha256"]
            or meta["npz_sha256"] != seal["observations/observations.npz"]):
        raise ValueError("unverified camera, image or detector binding")
    mask_paths, mask_hashes, slots = [], [], []
    aliases = {v: k for k, v in BODY_ALIAS.items()}
    for cid, image, row in zip(ids, rgb, packet["observed"], strict=True):
        if (row["camera_id"], row["rgb_sha256"]) != (cid, image):
            raise ValueError("detector image mismatch")
        points = row["points"]
        values = []
        for p in mapping("pilot"):
            item = points[aliases.get(p.name, p.name)]
            if item["model_index"] != p.source_index:
                raise ValueError("detector column mismatch")
            values.append([item["pixel"], item["visibility"], item["valid"]])
        slots.append(values)
        path = f"masks/{cid}.png"
        mask_paths.append(str(root / path))
        mask_hashes.append(seal[path])
    paths = list(map(Path, inputs["rgb"]))
    if len({p.parent for p in paths}) != 1:
        raise ValueError("expected a single RGB directory")
    transforms = [np.eye(3).tolist() for _ in ids]
    if "native_cameras" in packet:
        optics = read("optics.json")["bindings"]
        if ([b["native"] for b in optics] != native or [b["work"] for b in optics] != meta["cameras"]
                or [b["rgb_sha256"] for b in optics] != rgb):
            raise ValueError("optics binding mismatch")
        transforms = [b["H"] for b in optics]
    source = dict(schema="sealed-body12/1", archive=runtime_sha256, views=seal["views.json"],
                  metadata=seal[meta_path], rgb=rgb, native=list(map(_camera, native)),
                  H=transforms, slots=slots, masks=mask_hashes,
                  included=[receipt["quality"][cid]["included"] for cid in ids],
                  cad=inputs["cad_sha256"], surfaces=inputs["surface_sha256"],
                  template=inputs["template_sha256"])
    return dict(metadata=str(root / meta_path), metadata_sha256=seal[meta_path],
                rgb_root=str(paths[0].parent), rgb=[p.name for p in paths], rgb_sha256=rgb,
                source=source, masks=mask_paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    output = research_output(args.project_root, args.output)
    job = compile_job(args.root, runtime_sha256=args.runtime_sha256)
    output = research_output(args.project_root, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(job, stream, allow_nan=False)
    print(digest(job["source"]))


if __name__ == "__main__":
    main()
