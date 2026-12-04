"""Stage only certified, lineage-distinct local development assets."""

from pathlib import Path

from azimuth.body import load_pose
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from .contracts import check_hash, validate_lineage


def build(sources, assets, output):
    catalog = read_json(sources)["sources"]
    validate_lineage(catalog)
    accepted, rejected = [], []
    for row in catalog:
        try:
            pose, receipt_path = Path(row["pose"]), Path(row["certificate"])
            receipt = read_json(receipt_path)
            if (row["authorized_use"] != "local_development"
                    or receipt["authorized_use"] != "local_development"
                    or receipt["pose_id"] != row["pose_id"] or receipt["status"] != "pass"
                    or receipt["certificate"]["status"] != "pass"):
                raise ValueError("Missing local scope or frozen positive certificate")
            check_hash(pose, receipt["pose_sha256"])
            check_hash(assets["template"], receipt["template_sha256"])
            check_hash(assets["cad"], receipt["cad_sha256"])
            load_pose(pose)
            if any(item["pose_sha256"] == receipt["pose_sha256"] for item in accepted):
                raise ValueError("Repeated exact pose")
        except (OSError, KeyError, ValueError) as error:
            rejected.append(dict(pose_id=row["pose_id"], reason=str(error)))
        else:
            accepted.append(dict(row, pose_sha256=sha256(pose), certificate_sha256=sha256(receipt_path),
                                 cad_sha256=receipt["cad_sha256"], template_sha256=receipt["template_sha256"]))
    write_json(output, dict(schema="azimuth-l4-inventory/1", source_catalog_sha256=sha256(sources),
                            accepted=accepted, rejected=rejected,
                            train_count=sum(row["split"] == "train_seen" for row in accepted),
                            regression_count=sum(row["split"] == "regression_seen" for row in accepted)))
