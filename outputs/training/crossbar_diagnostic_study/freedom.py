"""Substitute ground-truth root/leg coordinates and seek fixed-upper-body witnesses."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BAR = HERE.with_name("crossbar_response_study")
sys.path.insert(0, str(BAR))

from assess_bar import load as load_crossbar
from azimuth.training.mesh_training import _BodySubset
from azimuth.training.pose_net import pack_pose, unpack_pose
from bar_data import engine, training_data
from bar_metrics import MeasurementLedger, joint_ok, measure, physical
from direct_model import digest, project_joints, read, write
import train_direct


ROOT = (0, 1, 2, 66, 67, 68)
LEGS = tuple(3 * joint + axis for joint in (1, 2, 4, 5, 7, 8, 10, 11) for axis in range(3))
LOWER = tuple(sorted(ROOT + LEGS))
TORSO = tuple(3 * joint + axis for joint in (3, 6, 9, 12, 13, 14) for axis in range(3))
REFERENCE_PX = 5.0


def subset(data, cohort):
    ids, cameras = cohort["indices"], cohort["cameras"]
    assert [item for pair in cohort["pairs"] for item in pair["indices"]] == ids
    indices = torch.tensor(ids)
    values = dict(vars(data), items=[data.items[i] for i in ids], tokens=data.tokens[indices][:, cameras])
    for name in ("q", "t", "joints", "surfaces", "groups"):
        values[name] = getattr(data, name)[indices]
    for pair_index, pair in enumerate(cohort["pairs"]):
        assert [item["row"]["id"] for item in values["items"][2 * pair_index:2 * pair_index + 2]] == pair["pose_ids"]
    return SimpleNamespace(**values)


def replace(output, reference, slots):
    replaced = output.clone()
    replaced[..., slots] = reference[..., slots]
    return replaced


def evaluate_values(runtime, norm, data, values):
    observations = iter(values)
    scores = measure(runtime, lambda _: next(observations)[None], norm, data)
    assert next(observations, None) is None
    return scores


def summarize(scores):
    return dict(
        cases=len(scores["cases"]),
        local=sum(joint_ok(row) for row in scores["cases"]),
        projection_gate=sum(joint_ok(row) and row["projection_px"] <= REFERENCE_PX for row in scores["cases"]),
        physical=sum(physical(row) for row in scores["cases"]),
        crossbar=sum(row["crossbar_collision"] for row in scores["cases"]),
        action=scores["all"]["pose"]["action"],
        projection_px=scores["all"]["pose"]["projection_px"],
        paired=scores["paired"],
    )


def assess_single(runtime, norm, data, index, raw):
    ledger = MeasurementLedger(runtime)
    row = train_direct.evaluate(ledger, lambda _: raw[None], norm, data, data.neutral, indices=[index])[0]
    feet = row["metrics"]["feet_mm"]
    row["planted"] = all(-.1 <= feet[side == "right"] <= 5. for side in data.support[row["id"]])
    row["crossbar_collision"] = ledger.bar[0]
    return row


def candidate_rank(row):
    return (
        not (joint_ok(row) and row["projection_px"] <= REFERENCE_PX),
        not joint_ok(row), not physical(row), row["crossbar_collision"], not row["planted"],
        not row["metrics"]["good"], row["floor_hit"] + row["furniture_hit"], row["projection_px"],
    )


def accepted(row):
    return not candidate_rank(row)[0]


def search(runtime, norm, data, index, raw_start, active):
    """Optimize a diagnostic objective using reference projections and surface support."""
    sample, tokens = data.items[index]["row"], data.tokens[index]
    asset = data.assets[sample["furniture"]]
    mesh = runtime.constraints(asset)
    body = runtime.body
    # Reuse the mesh-loss support sites and add the shin vertices that were queried in the preceding study.
    shins = body.weights[:, (4, 5, 7, 8, 10, 11)].sum(1) > .65
    indices = torch.cat((mesh.vertex_indices, shins.nonzero().flatten())).unique()
    surface = _BodySubset(body, indices)
    original = torch.searchsorted(indices, mesh.vertex_indices)
    reference = data.surfaces[index:index + 1]
    cameras = tokens[None, :, 1170:1186]
    target, depth = project_joints(data.joints[index:index + 1, :22], cameras)
    in_frame = (depth > .05) & ((target >= 0) & (target <= 1)).all(-1)
    assert in_frame.any()
    resolution = tokens.new_tensor([512., 384.])
    low, high = mesh.chair_boxes.unbind(1)
    base = raw_start * norm["scale"] + norm["mean"]
    active = torch.tensor(active, dtype=torch.long)
    delta = torch.zeros(len(active), requires_grad=True)
    radians_or_metres = torch.where(active >= 66, .045, .30)

    def output():
        return base.index_add(0, active, delta * radians_or_metres)

    def loss(geometry_weight):
        pose, translation = unpack_pose(output(), norm["fixed"])
        vertices, joints = surface(pose, translation)
        projection, positive = project_joints(joints[None, :22], cameras)
        error = ((projection - target) * resolution)[in_frame]
        visual = F.smooth_l1_loss(error / 5., torch.zeros_like(error), beta=.6)
        visual = visual + (.05 - positive[in_frame]).relu().mean() * 10.
        # Signed depth for indoor-box faces. A small margin leaves space for mesh triangles
        # that can intersect between the sampled vertices. The final test uses the full mesh.
        voxels = vertices[:, None]
        worst = torch.minimum(voxels - low, high - voxels).amin(-1).amax(0)
        collision = ((worst + .00035).relu() / .004).square().sum()
        floor = ((mesh.floor_z + .00035 - vertices[:, 2].min()).relu() / .004).square()
        support = mesh.losses(vertices[original][None], reference)
        contact = support["seat_contact"] + support["sole_contact"]
        return visual + .01 * delta.square().mean() + geometry_weight * (collision + floor + 1.5 * contact)

    trials = []
    for geometry_weight, budget in ((3., 42), (24., 52)):
        solver = torch.optim.LBFGS([delta], max_iter=budget, line_search_fn="strong_wolfe")
        counter = 0

        def closure():
            nonlocal counter
            solver.zero_grad()
            objective = loss(geometry_weight)
            objective.backward()
            counter += 1
            return objective

        solver.step(closure)
        with torch.no_grad():
            raw = (output() - norm["mean"]) / norm["scale"]
            # Keep locked joints bitwise equal in normalized space.
            raw = replace(raw_start, raw, active)
            if not torch.isfinite(raw).all():
                trials.append(dict(weight=geometry_weight, evaluations=counter, nonfinite=True))
                break
            row = assess_single(runtime, norm, data, index, raw)
        trials.append(dict(weight=geometry_weight, evaluations=counter, row=row))
        if accepted(row):
            break
    return trials


def inspect(runtime, norm, data, cohort, model, do_search):
    with torch.no_grad():
        # The legacy evaluator forwards one case at a time. Match its numerical route.
        predicted = torch.cat([model(tokens[None]) for tokens in data.tokens])
    reference = (pack_pose(data.q, data.t) - norm["mean"]) / norm["scale"]
    per_mode = {
        "predicted": predicted,
        "reference_all": reference,
        "reference_root_only": replace(predicted, reference, ROOT),
        "reference_legs_only": replace(predicted, reference, LEGS),
        "reference_root_legs": replace(predicted, reference, LOWER),
    }
    scored = {}
    for name, values in per_mode.items():
        scores = evaluate_values(runtime, norm, data, values)
        scored[name] = dict(summary=summarize(scores), cases=scores["cases"])
        print(name, {k: v for k, v in scored[name]["summary"].items() if k != "paired"}, flush=True)
    search_results = []
    if do_search:
        for index, item in enumerate(data.items):
            pair = cohort["pairs"][index // 2]
            if pair["tag"] != "conflict":
                continue
            initial = scored["reference_root_legs"]["cases"][index]
            if accepted(initial):
                continue
            trials = {}
            for start in ("reference_root_legs", "predicted"):
                trials["locked_" + start] = search(runtime, norm, data, index, per_mode[start][index], LOWER)
            passing = any(accepted(check["row"]) for steps in trials.values() for check in steps if "row" in check)
            if not passing:
                trials["release_torso"] = search(
                    runtime, norm, data, index, per_mode["reference_root_legs"][index], tuple(sorted(LOWER + TORSO))
                )
            candidates = [(name, check["row"]) for name, steps in trials.items() for check in steps if "row" in check]
            best_name, best = min(candidates, key=lambda entry: candidate_rank(entry[1]), default=(None, None))
            search_results.append(dict(
                index=index, id=item["row"]["id"], starts=trials, locked_witness=passing,
                found_witness=best is not None and accepted(best), best_start=best_name, best=best,
            ))
            print("search", item["row"]["id"], "locked", passing, "best", best_name,
                  None if best is None else candidate_rank(best), flush=True)
    return dict(modes=scored, search=search_results)


def main(phase, do_search):
    cohort_path = HERE / "cohort.json"
    cohort = read(cohort_path)
    assert digest(BAR / "prepared.json") == cohort["prepared_sha256"]
    assert digest(BAR / "prepared.pt") == cohort["cache_sha256"]
    runtime, source, norm, _ = engine()
    prepared = dict(zip(("train", "val"), training_data(runtime), strict=True))
    record = read(BAR / "results/selection.json")["modes"]["shin_pair"]["representative"]
    model = load_crossbar(runtime, source, norm, record)
    assert tuple(sorted(model.previous.indices.tolist())) == LOWER
    selected = ("train", "val") if phase == "both" else (phase,)
    reports = {name: inspect(runtime, norm, subset(prepared[name], cohort["split"][name]),
                            cohort["split"][name], model, do_search) for name in selected}
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    report = dict(sealed_cohort_sha256=digest(cohort_path), parent_head=record, active_slots=list(LOWER),
                  released_torso_slots=list(TORSO),
                  projection_definition="Mean Euclidean distance to in-frame oracle 2D joints, 512x384 px. "
                  "This mask uses image bounds/positive depth, not occlusion.",
                  projection_gate_px=REFERENCE_PX, splits=reports)
    name = "freedom.json" if phase == "both" and do_search else f"freedom_{phase}_preview.json"
    target = folder / name
    temporary = target.with_suffix(".tmp")
    write(temporary, report)
    temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train", "val", "both"), default="both")
    parser.add_argument("--no-search", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    main(args.phase, not args.no_search)
