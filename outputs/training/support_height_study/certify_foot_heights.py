"""Check the registered height features against archived full-body references."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from azimuth.collision import _body_regions
from foot_heights import PAD_ORDER, FootPads, floor_heights, height_conditions


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("support_landing_study")))
from train_state import engine, freeze_features, labels, make_geometry_probe, prepare
from bar_data import LOCAL
from direct_model import decode, digest


def archived_pads(data, body):
    regions = _body_regions(body.template)
    rows = []
    for item in data.items:
        record = item["row"]
        source = LOCAL / "references" / "cases" / record["id"] / "reference" / "mesh.npz"
        if digest(source) != record["reference_sha256"]["mesh.npz"]:
            raise RuntimeError(f"Stored mesh hash changed for {record['id']}")
        with np.load(source, allow_pickle=False) as archive:
            mesh = torch.as_tensor(archive["vertices"])
        pads = []
        for side, part in PAD_ORDER:
            points = mesh[regions[side][part]]
            indices = points[:, 2].topk(min(6, len(points)), largest=False).indices
            pads.append(points[indices].mean(0))
        rows.append(torch.stack(pads))
    return torch.stack(rows)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    runtime, source, norm, _ = engine()
    data, pairs = prepare(runtime)
    pads = FootPads(runtime.body)
    model, checkpoint = make_geometry_probe(runtime, source, norm, 343701, "base")
    result = {}
    for split, examples in data.items():
        reference = pads(examples.q, examples.t)
        archived = archived_pads(examples, runtime.body)
        torch.testing.assert_close(reference, archived, rtol=0., atol=6e-6)
        floors = floor_heights(examples)
        heights = height_conditions(examples, reference)
        raw_base, _ = freeze_features(model, examples)
        q, t, _ = decode(lambda _: raw_base, examples.tokens, norm)
        initial = pads(q, t)
        residual = height_conditions(examples, reference, initial)
        torch.testing.assert_close(residual, heights - height_conditions(examples, initial),
                                   atol=1e-7, rtol=0.)
        use_state = labels(examples).to(heights)
        state_only = torch.cat((use_state, torch.zeros_like(residual)), dim=1)
        state_and_height = torch.cat((use_state, residual), dim=1)
        torch.testing.assert_close(state_only[:, :2], state_and_height[:, :2], atol=0., rtol=0.)
        assert torch.isfinite(state_and_height).all()
        false_target = reference.clone()
        false_target[:, 0, 2] += .020
        changed = height_conditions(examples, false_target, initial) - residual
        expected = torch.zeros_like(changed)
        expected[:, 0] = .020
        torch.testing.assert_close(changed, expected, atol=1e-7, rtol=0.)
        row = {
            "samples": len(reference),
            "maximum_xyz_error_vs_archive_mm": (reference - archived).abs().max().item() * 1000,
            "floor_z_mm": [floors.min().item() * 1000, floors.max().item() * 1000],
            "target_heights_mm": [heights.min().item() * 1000, heights.max().item() * 1000],
            "mean_absolute_correction_mm": residual.abs().mean().item() * 1000,
            "nonzero_oracle_cue_rows": int((residual.abs() > 1e-6).any(dim=1).sum()),
        }
        if split == "role_val":
            a, b = pairs["role_val"].unbind(1)
            displacement = heights[b] - heights[a]
            row["role_pair_mean_absolute_pad_height_change_mm"] = displacement.abs().mean().item() * 1000
        result[split] = row
        print(split, row, flush=True)
    report = {
        "parent_base_hash": checkpoint,
        "foot_heights_hash": digest(HERE / "foot_heights.py"),
        "roles_hash": digest(HERE.with_name("support_landing_study") / "role_pairs.json"),
        "report": result,
    }
    (HERE / "foot_height_certification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
