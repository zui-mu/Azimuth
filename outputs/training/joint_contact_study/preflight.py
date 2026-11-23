"""Audit contact violations and derivatives on the locked training meshes."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.with_name("crossbar_diagnostic_study")
sys.path.insert(0, str(DIAGNOSTIC))

from run_diagnostics import engine, load_sets
from direct_model import digest, read, write
from joint_loss import ContactViolations


TERMS = ("floor", "planted_foot", "seat", "crossbar")
MILLIMETRES_PER_METRE = 1000.
FLOOR_TOLERANCE_MM = .1
CONTACT_LIMIT_MM = 5.


def contact_gap(check):
    return min((value for value in check["seat_gap_mm"].values() if value is not None), default=None)


def exact_checks(runtime, data, index, pose, translation):
    item = data.items[index]["row"]
    with torch.no_grad():
        check, _ = runtime.measurement(pose.detach(), translation.detach(), data.assets[item["furniture"]])
    feet = {side: min(values.values()) for side, values in check["feet_gap_mm"].items()}
    support = list(data.support[item["id"]])
    gap = contact_gap(check)
    bar = "geometry_crossbar"
    triangles = check["intersecting_triangles_by_component"]
    depth = check["sampled_penetration_mm_by_component"]
    enclosed = check["components_enclosed_by_human_mesh"]
    ground = check["ground_penetration_mm"]
    return dict(id=item["id"], asset=item["furniture"], support=support, feet_gap_mm=feet,
                seat_gap_mm=gap, ground_penetration_mm=ground,
                furniture_contact_ok=(ground <= FLOOR_TOLERANCE_MM
                                      and check["maximum_sampled_penetration_mm"] <= FLOOR_TOLERANCE_MM
                                      and not any(triangles.values()) and not enclosed),
                seat_supported=(gap is not None and -FLOOR_TOLERANCE_MM <= gap <= CONTACT_LIMIT_MM),
                feet_supported=all(-FLOOR_TOLERANCE_MM <= feet[side] <= CONTACT_LIMIT_MM for side in support),
                crossbar_triangles=triangles.get(bar, 0), crossbar_exact_depth_mm=depth.get(bar, 0.),
                crossbar_collision=(triangles.get(bar, 0) > 0 or depth.get(bar, 0.) > FLOOR_TOLERANCE_MM
                                    or bar in enclosed))


def evaluate(runtime, data, objective, index, source, end_pose, end_translation, fractions):
    ids = torch.tensor([index])
    active = objective.active_mask(ids)
    assert active.dtype == torch.bool and active.shape == (1, len(TERMS))
    start_pose, start_translation = data.q[source], data.t[source]
    pose_delta = end_pose - start_pose
    translation_delta = end_translation - start_translation
    observations = []
    for fraction in fractions:
        path = torch.tensor(fraction, dtype=start_pose.dtype, requires_grad=True)
        pose = start_pose + path * pose_delta
        translation = start_translation + path * translation_delta
        terms = objective(pose[None], translation[None], ids)
        assert terms.shape == (1, len(TERMS))
        assert torch.isfinite(terms).all() and (terms >= 0).all()
        values = terms[0] * MILLIMETRES_PER_METRE
        gradients = [torch.autograd.grad(output, path, retain_graph=True)[0] if output.requires_grad
                     else torch.zeros_like(path) for output in values]
        assert all(torch.isfinite(gradient) for gradient in gradients)
        row = exact_checks(runtime, data, index, pose, translation)
        row.update(
            fraction=fraction,
            violations_mm=dict(zip(TERMS, values.detach().tolist(), strict=True)),
            active=dict(zip(TERMS, active[0].tolist(), strict=True)),
            derivative_mm_per_path_fraction=dict(zip(TERMS, [g.item() for g in gradients], strict=True)),
        )
        observations.append(row)
    return observations


def shifted(runtime, data, objective, index, xyz):
    translation = data.t[index]
    native_delta = translation.new_tensor(xyz) @ runtime.body.model_to_chair
    return evaluate(runtime, data, objective, index, index, data.q[index], translation + native_delta, (0., .5, 1.))


def rotated(runtime, data, objective, index, joint, axis, radians):
    pose = data.q[index].clone()
    pose[joint, axis] += radians
    return evaluate(runtime, data, objective, index, index, pose, data.t[index], (0., .5, 1.))


def rises(example, term, amount_mm=1.):
    before, after = example[0], example[-1]
    return (after["active"][term]
            and after["violations_mm"][term] > before["violations_mm"][term] + amount_mm
            and after["derivative_mm_per_path_fraction"][term] > 0.)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    runtime, _, _, _ = engine()
    data = load_sets(runtime)["train"]
    objective = ContactViolations(runtime.body, data)
    train_index = torch.arange(len(data.items))
    with torch.no_grad():
        reference_violations = objective(data.q, data.t, train_index) * MILLIMETRES_PER_METRE
        inactive_reference_mask = ~objective.active_mask(train_index)
    reference = []
    for index in train_index.tolist():
        row = exact_checks(runtime, data, index, data.q[index], data.t[index])
        row["violations_mm"] = dict(zip(TERMS, reference_violations[index].tolist(), strict=True))
        reference.append(row)

    cohort = DIAGNOSTIC / "cohort.json"
    locked = read(cohort)["split"]["train"]
    pairs = [(2*i, 2*i+1) for i, pair in enumerate(locked["pairs"]) if pair["tag"] == "conflict"]
    support_case = next(i for i, row in enumerate(reference) if len(row["support"]) == 2)
    raised_case = next(i for i, row in enumerate(reference)
                       if row["support"] == ["right"] and row["feet_gap_mm"]["left"] >= 20.)
    perturbations = dict(
        translate_up=shifted(runtime, data, objective, support_case, (0., 0., .018)),
        translate_down=shifted(runtime, data, objective, support_case, (0., 0., -.018)),
        translate_outside_seat=shifted(runtime, data, objective, support_case, (.8, 0., 0.)),
        rotate_support_knee=rotated(runtime, data, objective, support_case, 4, 0, .2),
        rotate_support_ankle=rotated(runtime, data, objective, support_case, 7, 0, .2),
        rotate_raised_ankle_higher=rotated(runtime, data, objective, raised_case, 7, 2, .2),
        rotate_raised_ankle_below_floor=rotated(runtime, data, objective, raised_case, 7, 0, .2),
    )
    bar_paths = []
    for a, b in pairs:
        points = evaluate(runtime, data, objective, b, b, data.q[a], data.t[a],
                          (0., .15, .3, .45, .6, .75, .9, 1.))
        bar_paths.append(dict(source_a=data.items[a]["row"]["id"], layout_b=data.items[b]["row"]["id"],
                              observations=points))
    bar_observations = [row for pair in bar_paths for row in pair["observations"]]
    bar_endpoints = [pair["observations"][-1] for pair in bar_paths]
    bar_exact_hits = [row for row in bar_observations if row["crossbar_collision"]]
    strong_endpoint_hits = [row for row in bar_endpoints if row["crossbar_exact_depth_mm"] >= 1.]
    detected = lambda row: row["active"]["crossbar"] and row["violations_mm"]["crossbar"] > 0.
    actionable_bar_paths = sum(any(row["crossbar_collision"] and detected(row)
                                   and row["derivative_mm_per_path_fraction"]["crossbar"] > 0.
                                   for row in pair["observations"]) for pair in bar_paths)

    high, low, out = (perturbations[key] for key in ("translate_up", "translate_down", "translate_outside_seat"))
    knee, ankle = (perturbations[key] for key in ("rotate_support_knee", "rotate_support_ankle"))
    raised = perturbations["rotate_raised_ankle_higher"]
    raised_floor = perturbations["rotate_raised_ankle_below_floor"]
    checks = dict(
        exact_reference_all_pass=all(row["furniture_contact_ok"] and row["seat_supported"] and row["feet_supported"]
                                     for row in reference),
        reference_violations_finite_nonnegative=bool(torch.isfinite(reference_violations).all()
                                                     and (reference_violations >= 0.).all()),
        inactive_terms_zero=bool((reference_violations[inactive_reference_mask] == 0.).all()),
        translate_up_lifts_feet_and_seat=(not high[-1]["feet_supported"] and not high[-1]["seat_supported"]
                                         and rises(high, "planted_foot") and rises(high, "seat")),
        translate_down_penetrates_floor_and_seat=(low[-1]["ground_penetration_mm"] > CONTACT_LIMIT_MM
                                                 and not low[-1]["seat_supported"]
                                                 and rises(low, "floor") and rises(low, "seat")),
        outside_seat_has_recovery_gradient=out[-1]["seat_gap_mm"] is None and rises(out, "seat"),
        support_knee_can_penetrate_floor=knee[-1]["ground_penetration_mm"] > 1. and rises(knee, "floor"),
        support_ankle_can_penetrate_floor=ankle[-1]["ground_penetration_mm"] > 1. and rises(ankle, "floor"),
        raised_foot_lift_not_treated_as_support=(raised[-1]["feet_gap_mm"]["left"]
                                                 > raised[0]["feet_gap_mm"]["left"] + 1.
                                                 and raised[-1]["feet_supported"]
                                                 and abs(raised[-1]["violations_mm"]["planted_foot"]
                                                         - raised[0]["violations_mm"]["planted_foot"]) < .1),
        raised_foot_still_checked_for_floor=(raised_floor[-1]["feet_gap_mm"]["left"] < -1.
                                            and raised_floor[-1]["feet_supported"]
                                            and rises(raised_floor, "floor")),
        every_a_to_b_endpoint_collides_exactly=bool(bar_endpoints)
                                               and all(row["crossbar_collision"] for row in bar_endpoints),
        strong_a_to_b_hits_visible_to_loss=bool(strong_endpoint_hits)
                                         and all(detected(row) for row in strong_endpoint_hits),
        crossbar_has_recovery_gradients=actionable_bar_paths > 0,
    )
    coverage = dict(interpolation_exact_hits=len(bar_exact_hits),
                    interpolation_detected_hits=sum(detected(row) for row in bar_exact_hits),
                    interpolation_positive_without_exact_hit=sum(detected(row) and not row["crossbar_collision"]
                                                                  for row in bar_observations),
                    endpoints_exact_hits=sum(row["crossbar_collision"] for row in bar_endpoints),
                    endpoints_detected_hits=sum(detected(row) for row in bar_endpoints),
                    definite_endpoints_over_1mm=len(strong_endpoint_hits),
                    paths_with_positive_collision_gradient=actionable_bar_paths)
    report = dict(
        cohort_sha256=digest(cohort), joint_loss_sha256=digest(HERE / "joint_loss.py"),
        references=reference, perturbations=perturbations, crossbar_paths=bar_paths,
        crossbar_coverage=coverage,
        reference_maxima_mm=dict(zip(TERMS, reference_violations.max(0).values.tolist(), strict=True)),
        checks=checks, **{"pass": all(checks.values())},
    )
    output = HERE / "results" / "preflight.json"
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix(".tmp")
    write(temporary, report)
    temporary.replace(output)
    print("preflight checks:", checks, flush=True)
    print("exact mesh vs sampled bar coverage:", coverage, flush=True)
    print("reference maxima mm:", report["reference_maxima_mm"], flush=True)
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
