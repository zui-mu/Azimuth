"""Replay sealed normal inputs and isolate root versus leg prediction errors."""
import argparse
from pathlib import Path
import sys
from statistics import mean

import torch


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT / "support_height_study"))

import training as prior
from azimuth.body import JOINT_INDEX
from freedom import MeasurementLedger, joint_ok, physical, replace, train_direct


LEG_JOINTS = ("hip", "knee", "ankle", "foot")
LEGS = tuple(sorted(3 * JOINT_INDEX[f"{side}_{joint}"] + axis for side in ("left", "right")
                    for joint in LEG_JOINTS for axis in range(3)))
ROOT = (0, 1, 2, 66, 67, 68)
HEAD = tuple(sorted(ROOT + LEGS))
RUNS = {"control": PARENT / "support_anchor_study", "vertical": PARENT / "support_vertical_study"}
TOLERANCE_MM = 0.1
MAX_SUPPORT_GAP_MM = 5.0


class Ledger(MeasurementLedger):
    def __init__(self, runtime):
        super().__init__(runtime)
        self.checks = []

    def measurement(self, pose, translation, asset):
        checks, joints = super().measurement(pose, translation, asset)
        self.checks.append(checks)
        return checks, joints


def score(runtime, norm, dataset, indices, values):
    wrapped = Ledger(runtime)
    rows = train_direct.evaluate(wrapped, lambda _: values, norm, dataset, dataset.neutral, indices=indices)
    signed = lambda value: "penetration" if value < -TOLERANCE_MM else ("gap" if value > MAX_SUPPORT_GAP_MM else "pass")
    result = []
    for row, check, bar in zip(rows, wrapped.checks, wrapped.bar, strict=True):
        support = dataset.support[row["id"]]
        most_low = dict(zip(("left", "right"), row["metrics"]["feet_mm"], strict=True))
        row.update(
            expected_support=list(support),
            planted=all(signed(most_low[side]) == "pass" for side in support),
            crossbar_collision=bar,
        )
        result.append(dict(
            id=row["id"], action=row["action"], asset=row["asset"], expected_support=list(support),
            support_status={side: signed(most_low[side]) for side in support},
            lowest_foot_mm=most_low,
            heel_forefoot_mm=check["feet_gap_mm"],
            planted=row["planted"], strict=joint_ok(row), physical=physical(row),
            good_action=row["metrics"]["good"], seat_supported=row["seat_supported"],
            seat_gap_mm=row["seat_gap_mm"], seat_sides_mm=check["seat_gap_mm"],
            floor_hit_mm=row["floor_hit"], crossbar_collision=bar,
            furniture_collision=(row["furniture_hit"] > TOLERANCE_MM or bool(row["enclosed"])
                                 or row["intersecting_triangles"] > 0),
            projection_px=row["projection_px"],
            pelvis_scene_m=row["joints"][0],
        ))
    return result


def summarize(rows, before):
    assert [r["id"] for r in rows] == [r["id"] for r in before]
    pairs = list(zip(before, rows, strict=True))
    return dict(
        count=len(rows), planted=sum(r["planted"] for r in rows),
        strict=sum(r["strict"] for r in rows), physical=sum(r["physical"] for r in rows),
        good_action=sum(r["good_action"] for r in rows), seat_supported=sum(r["seat_supported"] for r in rows),
        floor_fail=sum(r["floor_hit_mm"] > TOLERANCE_MM for r in rows),
        deep_floor=sum(r["floor_hit_mm"] > 5. for r in rows),
        furniture_collision=sum(r["furniture_collision"] for r in rows),
        crossbar_collision=sum(r["crossbar_collision"] for r in rows),
        reference_projection_px=mean(r["projection_px"] for r in rows),
        strict_with_projection_le5=sum(r["strict"] and r["projection_px"] <= 5. for r in rows),
        rescue=sum(not a["planted"] and b["planted"] for a, b in pairs),
        rescue_with_strict=sum(not a["planted"] and b["strict"] for a, b in pairs),
        regression=sum(a["planted"] and not b["planted"] for a, b in pairs),
    )


def load_group(root):
    selection_path = root / "results/selection.json"
    protocol_path = root / "results/protocol.json"
    protocol = prior.read(protocol_path)
    for key, value in protocol["hashes"].items():
        assert prior.digest(PARENT / key) == value, key
    prior_rows = prior.read(prior.PROTOCOL)["rows"]
    assert protocol.get("rows", protocol.get("source_rows")) == prior_rows
    selection = prior.read(selection_path)
    assert selection["protocol_sha256"] == prior.digest(protocol_path)
    return selection, {str(path.relative_to(PARENT)): prior.digest(path) for path in (protocol_path, selection_path)}


def variants(predicted, reference, z):
    return dict(
        predicted=predicted,
        reference_scene_z=replace(predicted, reference, (z,)),
        reference_legs=replace(predicted, reference, LEGS),
        reference_z_and_legs=replace(predicted, reference, tuple(sorted((z,) + LEGS))),
        reference_head30=replace(predicted, reference, HEAD),
    )


@torch.no_grad()
def main(cohort_mode):
    prior_protocol = prior.read(prior.PROTOCOL)
    assert prior_protocol["hashes"] == prior.manifest()
    runtime, source, norm, _ = prior.engine()
    data, _ = prior.prepare(runtime)
    assert prior_protocol["rows"] == {name: [x["row"]["id"] for x in subset.items] for name, subset in data.items()}
    torch.testing.assert_close(runtime.body.model_to_chair[2],
                               runtime.body.model_to_chair.new_tensor([0., 1., 0.]), atol=0., rtol=0.)
    z = 67
    seen = set(prior_protocol["rows"]["fixed_val"])
    groups = {"fixed_val": list(range(len(seen)))}
    assert len(seen) == 24
    if cohort_mode == "all":
        groups["role_val_only"] = [i for i, case_id in enumerate(prior_protocol["rows"]["role_val"]) if case_id not in seen]
        assert len(groups["role_val_only"]) == 6
    sources = {group: data["role_val" if group == "role_val_only" else group] for group in groups}
    references = {}
    for name, indices in groups.items():
        dataset = sources[name]
        raw = (prior.pack_pose(dataset.q, dataset.t) - norm["mean"]) / norm["scale"]
        reference = score(runtime, norm, dataset, indices, raw[indices])
        assert all(r["strict"] and r["projection_px"] < .01 for r in reference)
        references[name] = dict(raw=raw, cases=reference)
    all_runs = {}
    hashes = {str(prior.PROTOCOL.relative_to(PARENT)): prior.digest(prior.PROTOCOL)}
    selection_by_group = {}
    for name, path in RUNS.items():
        selection_by_group[name], source_hashes = load_group(path)
        hashes.update(source_hashes)
        all_runs[name] = {}
    for seed in prior.SEEDS:
        model = prior.Pilot(runtime, source, norm, data, seed, "C")
        assert tuple(sorted(model.indices.tolist())) == HEAD
        for name, root in RUNS.items():
            result = {}
            path = root / "results" / name / f"seed_{seed}"
            runfile = path / "run.json"
            receipt = prior.read(runfile)
            assert receipt["seed"] == seed and receipt["parent_sha256"] == model.parent_sha
            assert receipt in selection_by_group[name]["modes"][name]
            assert receipt["protocol_sha256"] == selection_by_group[name]["protocol_sha256"]
            cache = {}
            for tag in ("selected", "final"):
                weights = path / f"{tag}.pt"
                recorded_path = path / f"{tag}.json"
                checkpoint_sha = prior.digest(weights)
                expected_sha = receipt["selected"]["sha256"] if tag == "selected" else receipt["final_sha256"]
                assert checkpoint_sha == expected_sha
                step = receipt["selected"]["step"] if tag == "selected" else receipt["history"][-1]["step"]
                recorded = prior.read(recorded_path)
                checkpoint = dict(step=step, weights_sha256=checkpoint_sha, archive_sha256=prior.digest(recorded_path),
                                  cohorts={})
                model.head.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
                for group, indices in groups.items():
                    archive_key = "role_val" if group == "role_val_only" else group
                    predicted = model.emit(archive_key)
                    archived = recorded[archive_key]["cases"]
                    torch.testing.assert_close(predicted, predicted.new_tensor([r["raw_69"] for r in archived]),
                                               atol=0., rtol=0.)
                    k = checkpoint_sha, group
                    if k not in cache:
                        b = references[group]
                        dataset = sources[group]
                        scores = {"reference_full69": b["cases"]}
                        for variant, values in variants(predicted, b["raw"], z).items():
                            scores[variant] = score(runtime, norm, dataset, indices, values[indices])
                        ordinary = scores["predicted"]
                        for index, checked in zip(indices, ordinary, strict=True):
                            original = archived[index]
                            for field in ("id", "planted", "seat_supported", "crossbar_collision"):
                                assert original[field] == checked[field], (name, seed, tag, group, index, field)
                        cache[k] = {key: dict(summary=summarize(rows, ordinary), cases=rows) for key, rows in scores.items()}
                    checkpoint["cohorts"][group] = cache[k]
                result[tag] = checkpoint
                print(name, seed, tag, step, "fixed_val",
                      {k: (v["summary"]["planted"], v["summary"]["strict"], v["summary"]["rescue"],
                           v["summary"]["regression"]) for k, v in checkpoint["cohorts"]["fixed_val"].items()},
                      flush=True)
            all_runs[name][str(seed)] = dict(run_sha256=prior.digest(runfile), **result)
    document = dict(
        method="Ground-truth replacement is diagnostic only. The original three-image inputs and "
               "the archived known support and height conditions are unchanged. Each intervention "
               "changes only the indicated output slots before full mesh evaluation.",
        source_sha256=prior.digest(Path(__file__)), input_sha256=hashes, scene_z_slot=z, leg_slots=LEGS, head_slots=HEAD,
        counts={k: len(v) for k, v in groups.items()}, runs=all_runs,
    )
    target = HERE / ("oracle_replay.json" if cohort_mode == "all" else "oracle_fixed_replay.json")
    prior.persist(target, document)
    print("saved", target, prior.digest(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("all", "fixed"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main(args.cohort)
