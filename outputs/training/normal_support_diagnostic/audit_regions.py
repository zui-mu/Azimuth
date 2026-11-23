"""Read signed support errors from unchanged, fully skinned normal predictions."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("support_height_study")))

import training as previous
from azimuth.collision import _body_regions
from azimuth.training.mesh_training import REFERENCE_CONTACT_LIMIT_M, TRIANGLE_TOLERANCE_M


MODES = {"control": "support_anchor_study", "vertical": "support_vertical_study"}
SPLITS = ("fixed_train", "fixed_val", "role_val")
PARTS = ("heel", "forefoot")


def contact_state(gap_mm):
    if gap_mm < -.1:
        return "penetration"
    if gap_mm > 5.:
        return "floating"
    return "contact"


def foot_failure(gaps):
    part = min(gaps, key=gaps.get)
    return dict(state=contact_state(gaps[part]), low_part=part, minimum_mm=gaps[part])


def gap_heights(vertices, floor, selected):
    heights = vertices[selected, 2].double().sort().values
    return 1000. * float(heights[0] - floor), 1000. * float(heights[:6].mean() - floor)


def part_heights(points, reference, floor, regions, support):
    output = {}
    for side in support:
        parts = {}
        for part in PARTS:
            selected = regions[side][part]
            minimum, pad = gap_heights(points, floor, selected)
            ref_min, ref_pad = gap_heights(reference, floor, selected)
            parts[part] = dict(minimum_mm=minimum, pad_mm=pad, reference_minimum_mm=ref_min,
                               reference_pad_mm=ref_pad, pad_error_mm=pad - ref_pad,
                               normal_sole_label=(-TRIANGLE_TOLERANCE_M * 1000 <= ref_min
                                                  <= REFERENCE_CONTACT_LIMIT_M * 1000))
        detail = foot_failure({part: v["minimum_mm"] for part, v in parts.items()})
        detail["parts"] = parts
        output[side] = detail
    return output


def summarize(rows):
    feet = [foot for row in rows for foot in row["feet"].values()]
    states = Counter(foot["state"] for foot in feet)
    below = [foot for foot in feet if foot["state"] == "penetration"]
    lowest = Counter(foot["low_part"] for foot in below)
    return dict(
        cases=len(rows), foot_count=len(feet), support_cases=sum(row["planted"] for row in rows),
        cases_both_foot_labels=sum(len(row["feet"]) == 2 for row in rows),
        cases_penetration=sum(any(f["state"] == "penetration" for f in row["feet"].values()) for row in rows),
        cases_floating=sum(any(f["state"] == "floating" for f in row["feet"].values()) for row in rows),
        cases_mix=sum({f["state"] for f in row["feet"].values()} >= {"floating", "penetration"} for row in rows),
        feet_states=dict(states), deepest_part=dict(lowest),
        feet_penetrating_with_pad_in_contact_window=sum(
            contact_state(f["parts"][f["low_part"]]["pad_mm"]) == "contact" for f in below),
        feet_penetrating_with_pad_error_le_2mm=sum(
            abs(f["parts"][f["low_part"]]["pad_error_mm"]) <= 2. for f in below),
        deepest_part_has_ordinary_sole_label=sum(f["parts"][f["low_part"]]["normal_sole_label"] for f in below),
        ground_failures=sum(r["full_minimum_mm"] < -.1 for r in rows),
        ground_failures_covered_by_training=sum(
            r["full_minimum_mm"] < -.1 and r["sampled_minimum_mm"] < -.1 for r in rows),
        sampled_to_full_max_error_mm=max(r["sampled_minimum_mm"] - r["full_minimum_mm"] for r in rows),
        normal_support_lowest_gap_error_mm=mean(abs(f["minimum_mm"] - min(
            v["reference_minimum_mm"] for v in f["parts"].values())) for f in feet),
    )


@torch.no_grad()
def main():
    runtime, source, norm, _ = previous.engine()
    datasets, _ = previous.prepare(runtime)
    regions = _body_regions(runtime.body.template)
    references = {split: [runtime.body(q, t)[0] for q, t in zip(datasets[split].q, datasets[split].t, strict=True)]
                  for split in SPLITS}
    manifests = {group: HERE.with_name(name) / "results" for group, name in MODES.items()}
    results = {}
    for group, source_root in manifests.items():
        sealed = previous.read(source_root / "selection.json")
        assert sealed["protocol_sha256"] == previous.digest(source_root / "protocol.json")
        results[group] = {}
        for run in sealed["modes"][group]:
            seed = run["seed"]
            model = previous.Pilot(runtime, source, norm, datasets, seed, "C")
            assert model.parent_sha == run["parent_sha256"]
            results[group][str(seed)] = {}
            for tag, weight_hash in (("selected", run["selected"]["sha256"]), ("final", run["final_sha256"])):
                folder = source_root / group / f"seed_{seed}"
                assert previous.read(folder / "run.json") == run
                ck = folder / f"{tag}.pt"
                assert previous.digest(ck) == weight_hash
                model.head.load_state_dict(torch.load(ck, weights_only=True, map_location="cpu"))
                archive = previous.read(folder / f"{tag}.json")
                result = {}
                for split in SPLITS:
                    data = datasets[split]
                    predictions = model.emit(split)
                    recorded = predictions.new_tensor([r["raw_69"] for r in archive[split]["cases"]])
                    torch.testing.assert_close(recorded, predictions, rtol=0., atol=0.)
                    q, t = model.decode(predictions)
                    rows = []
                    for i, before in enumerate(archive[split]["cases"]):
                        item = data.items[i]["row"]
                        assert item["id"] == before["id"]
                        floor = float(data.assets[item["furniture"]]["floor_z"])
                        points, joints = runtime.body(q[i], t[i])
                        feet = part_heights(points, references[split][i], floor, regions, data.support[item["id"]])
                        z = points[:, 2].double()
                        full = 1000. * (float(z.min()) - floor)
                        widget = data.widgets[int(data.groups[i])]
                        sampled = 1000. * (float(z[widget.vertex_indices].min()) - floor)
                        planted = all(f["state"] == "contact" for f in feet.values())
                        assert planted == before["planted"]
                        assert abs(max(0., -full) - before["floor_hit"]) < 1e-6
                        rows.append(dict(id=item["id"], furniture=item["furniture"], action=item["action"],
                                         planted=planted, feet=feet, full_minimum_mm=full,
                                         sampled_minimum_mm=sampled, seat_gap_mm=before["seat_gap_mm"],
                                         pelvis_dz_mm=1000. * float(joints[0, 2] - data.joints[i, 0, 2])))
                    result[split] = dict(summary=summarize(rows), rows=rows)
                results[group][str(seed)][tag] = dict(report_sha256=previous.digest(folder / f"{tag}.json"),
                                                       weight_sha256=weight_hash, splits=result)
                print(group, seed, tag, result["fixed_val"]["summary"], flush=True)
    previous.persist(HERE / "region_audit.json", dict(
        selections={group: previous.digest(path / "selection.json") for group, path in manifests.items()},
        source_sha256=previous.digest(Path(__file__)), modes=results))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
