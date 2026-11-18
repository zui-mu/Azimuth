"""Verify the rendered images and invariants of the material-only ablation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image


STUDY = Path(__file__).resolve().parent
VARIANTS = ("standard", "body", "floor", "both")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(record):
    return record["K"], record["R"], record["t"]


def verify_phase(phase):
    root = STUDY / "captures"
    reference = STUDY / "references/examples.json"
    rows = [row for row in read(reference)["examples"] if (row["split"] == "test") == (phase == "test")]
    views, role = (3, "holdout") if phase == "test" else (6, "train")
    plans = {variant: read(root / variant / f"{phase}_plan.json") for variant in VARIANTS}
    reports = {variant: read(root / variant / f"{phase}_report.json") for variant in VARIANTS}
    control = plans["standard"]
    records = control["camera_records"]
    if len(records) != views or len({r["id"] for r in records}) != views or any(r["split"] != role for r in records):
        raise ValueError(f"Unexpected camera membership in {phase}")
    if phase == "test":
        known_paths = (
            STUDY.with_name("lower_body_lift_study") / "dataset/capture_plan.json",
            STUDY.with_name("lower_body_appearance_study") / "captures/fresh_eevee/capture_plan.json",
        )
        previous = [fingerprint(r) for path in known_paths for r in read(path)["camera_records"]]
        if any(fingerprint(r) in previous for r in records):
            raise ValueError("A held-out camera reuses a known calibration")
    for family, original in control["material_palette"].items():
        body, floor, both = (plans[variant]["material_palette"][family] for variant in VARIANTS[1:])
        if (body["floor"] != original["floor"] or floor["body"] != original["body"]
                or body["body"] == original["body"] or floor["floor"] == original["floor"]
                or both != {"body": body["body"], "floor": floor["floor"]}):
            raise ValueError(f"Ablation materials do not form independent paired factors at {family}")
    expected_paths = {
        f"cases/{row['id']}/views/{r['image']}" for row in rows for r in records
    }
    keep_fixed = ("lights", "chair_sha256", "reference_mesh_sha256", "camera_records", "case_families", "samples", "render_engine")
    for variant in VARIANTS:
        output, plan, report = root / variant, plans[variant], reports[variant]
        if any(plan[key] != control[key] for key in keep_fixed):
            raise ValueError(f"A non-material parameter changed at {phase}/{variant}")
        if plan["examples_sha256"] != digest(reference) or report["capture_plan_sha256"] != digest(output / f"{phase}_plan.json"):
            raise ValueError(f"Capture manifest fingerprint mismatch at {phase}/{variant}")
        if not report["complete"] or not report["chair_preserved"] or not report["lights_preserved"]:
            raise ValueError(f"Capture incomplete at {phase}/{variant}")
        if (report["image_count"] != len(expected_paths) or set(report["images_sha256"]) != expected_paths
                or report["max_blender_projection_error_px"] >= .01 or report["min_full_mesh_image_margin_px"] < 3.):
            raise ValueError(f"Capture count or projection failed at {phase}/{variant}")
        for row in rows:
            name = row["id"]
            if read(output / f"cases/{name}/views/cameras.json") != records:
                raise ValueError(f"Incorrect local calibration record at {phase}/{variant}/{name}")
            if plan["reference_mesh_sha256"][name] != digest(reference.parent / f"cases/{name}/reference/mesh.npz"):
                raise ValueError(f"Reference mesh mismatch in {name}")
        for rel, sha in report["images_sha256"].items():
            image = output / rel
            if digest(image) != sha or (variant != "standard" and sha == reports["standard"]["images_sha256"][rel]):
                raise ValueError(f"Missing or unchanged render at {phase}/{variant}/{rel}")
            with Image.open(image) as png:
                png.load()
                if png.mode != "RGB" or png.size != (256, 192):
                    raise ValueError(f"Unexpected decoded image at {phase}/{variant}/{rel}")
    return {"cases": len(rows), "views_per_case": views, "matched_appearances": len(VARIANTS),
            "images_verified": len(expected_paths) * len(VARIANTS),
            "minimum_margin_px": min(r["min_full_mesh_image_margin_px"] for r in reports.values()),
            "maximum_projection_discrepancy_px": max(r["max_blender_projection_error_px"] for r in reports.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "test", "all"))
    args = parser.parse_args()
    phases = ("development", "test") if args.phase == "all" else (args.phase,)
    results = {phase: verify_phase(phase) for phase in phases}
    if "test" in phases:
        for variant in VARIANTS:
            root = STUDY / "captures" / variant
            development, test = (read(root / f"{phase}_plan.json")["material_palette"] for phase in ("development", "test"))
            changed = ("body",) if variant == "body" else ("floor",) if variant == "floor" else ("body", "floor") if variant == "both" else ()
            for component in changed:
                prior = {tuple(v[component]) for v in development.values()}
                novel = {tuple(v[component]) for v in test.values()}
                if prior & novel:
                    raise ValueError(f"Holdout reuses a development material: {component}")
    print(json.dumps(results, indent=2))
    output = STUDY / f"capture_verification_{args.phase}.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
