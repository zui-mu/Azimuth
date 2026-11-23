"""Find the rigid vertical offsets compatible with planted feet, ground and seat."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("support_height_study")))

import training as trunk
from bar_metrics import joint_ok, physical
from freedom import assess_single

TOLERANCE_MM = .1
CONTACT_CAP_MM = 5.
KINDS = {"control": "support_anchor_study", "vertical": "support_vertical_study"}


def allowable_shift(feet_mm, floor_mm, seat_mm):
    """Use the existing acceptance windows. None means an unbounded endpoint."""
    if not feet_mm:
        raise ValueError("Expected at least one reference-supported foot")
    low_foot = -TOLERANCE_MM - min(feet_mm)
    high_foot = CONTACT_CAP_MM - max(feet_mm)
    low_ground = -TOLERANCE_MM - floor_mm
    if seat_mm is None:
        seat = None
        total = None
    else:
        seat = [-TOLERANCE_MM - seat_mm, CONTACT_CAP_MM - seat_mm]
        total = [max(low_foot, low_ground, seat[0]), min(high_foot, seat[1])]
    blockers = [
        (low_foot > high_foot, "foot_height_difference"),
        (low_ground > high_foot, "ground_vs_support"),
        (seat is None, "seat_footprint_missing"),
    ]
    if seat is not None:
        blockers.extend((
            (low_foot > seat[1] or seat[0] > high_foot, "seat_vs_support"),
            (low_ground > seat[1], "ground_vs_seat"),
        ))
    reasons = [name for blocked, name in blockers if blocked]
    feasible = total is not None and total[0] <= total[1]
    assert feasible == (not reasons)
    return dict(feasible=feasible, feasible_shift_mm=total, feet_shift_mm=[low_foot, high_foot],
                ground_minimum_shift_mm=low_ground, seat_shift_mm=seat, reasons=reasons)


def candidate(interval):
    """Nearest zero with up to a 0.001 mm inset to guard roundoff."""
    low, high = interval
    if low <= 0 <= high:
        return 0.
    margin = min(.001, (high - low) / 2)
    return low + margin if low > 0 else high - margin


def details(row):
    return dict(planted=row["planted"], physical=physical(row), strict=joint_ok(row),
                furniture_ok=(not row["intersecting_triangles"] and not row["enclosed"]
                              and row["furniture_hit"] <= TOLERANCE_MM),
                seat=row["seat_supported"], floor=row["floor_hit"] <= TOLERANCE_MM,
                projection_px=row["projection_px"], action=row["metrics"]["good"],
                feet_mm=row["metrics"]["feet_mm"], seat_gap_mm=row["seat_gap_mm"],
                floor_hit_mm=row["floor_hit"])


@torch.no_grad()
def audit_run(name, seed, runtime, source, norm, datasets):
    source_results = HERE.with_name(KINDS[name]) / "results"
    source_selection = trunk.read(source_results / "selection.json")
    assert source_selection["protocol_sha256"] == trunk.digest(source_results / "protocol.json")
    matches = [r for r in source_selection["modes"][name] if r["seed"] == seed]
    assert len(matches) == 1
    receipt = matches[0]
    dest = source_results / name / f"seed_{seed}"
    assert receipt == trunk.read(dest / "run.json")
    weights = dest / "selected.pt"
    archived = dest / "selected.json"
    assert receipt["selected"]["sha256"] == trunk.digest(weights)
    assert source_results.parent / receipt["selected"]["path"] == weights

    model = trunk.Pilot(runtime, source, norm, datasets, seed, "C")
    assert model.parent_sha == receipt["parent_sha256"]
    model.head.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    data = datasets["fixed_val"]
    raw = model.emit("fixed_val")
    untouched = trunk.read(archived)["fixed_val"]["cases"]
    torch.testing.assert_close(raw, raw.new_tensor([r["raw_69"] for r in untouched]), rtol=0., atol=0.)
    q, t = model.decode(raw)
    cases = []
    for i, row in enumerate(untouched):
        asset = data.assets[row["asset"]]
        assert data.items[i]["row"]["id"] == row["id"]
        check, _ = runtime.measurement(q[i], t[i], asset)
        planted = data.support[row["id"]]
        all_feet = {side: min(gaps.values()) for side, gaps in check["feet_gap_mm"].items()}
        feet = [all_feet[side] for side in planted]
        seat = min((h for h in check["seat_gap_mm"].values() if h is not None), default=None)
        floor = check["floor_minimum_gap_mm"]
        original = details(row)
        assert abs(check["ground_penetration_mm"] - row["floor_hit"]) < 1e-5
        assert seat == row["seat_gap_mm"] or abs(seat - row["seat_gap_mm"]) < 1e-5
        assert all(abs(z - original["feet_mm"][side == "right"]) < 1e-5 for side, z in all_feet.items())
        interval = allowable_shift(feet, floor, seat)
        zero_feasible = interval["feasible"] and interval["feasible_shift_mm"][0] <= 0 <= interval["feasible_shift_mm"][1]
        assert zero_feasible == (original["planted"] and original["floor"] and original["seat"])
        shifted = None
        offset_mm = None
        if interval["feasible"]:
            offset_mm = candidate(interval["feasible_shift_mm"])
            if offset_mm == 0.:
                shifted = original
            else:
                altered = raw[i].clone()
                scene_offset = t.new_tensor([0., 0., offset_mm / 1000.])
                native_offset = scene_offset @ runtime.body.model_to_chair
                altered[-3:] += native_offset / norm["scale"][-3:]
                q_after, t_after = model.decode(altered[None])
                torch.testing.assert_close(q_after[0], q[i], rtol=0., atol=0.)
                assert all(t_after[0][axis] == t[i][axis] for axis in (0, 2))
                actual_scene_offset = (t_after[0] - t[i]) @ runtime.body.model_to_chair.T
                torch.testing.assert_close(actual_scene_offset, scene_offset, rtol=0., atol=2e-7)
                shifted = details(assess_single(runtime, norm, data, i, altered))
                assert all(abs(new - old - offset_mm) < 3e-4
                           for old, new in zip(original["feet_mm"], shifted["feet_mm"], strict=True))
                assert abs(shifted["seat_gap_mm"] - seat - offset_mm) < 3e-4
        cases.append(dict(id=row["id"], action=row["action"], asset=row["asset"],
                          supported_feet=planted, previous=original, floor_gap_mm=floor,
                          feet_parts_mm=check["feet_gap_mm"], seat_parts_mm=check["seat_gap_mm"],
                          interval=interval, candidate_shift_mm=offset_mm, candidate=shifted))

    failed = [r for r in cases if not r["previous"]["planted"]]
    feasible = [r for r in failed if r["interval"]["feasible"]]
    keysets = sorted({name for r in failed for name in r["interval"]["reasons"]})
    totals = dict(cases=len(cases), support_failed=len(failed), support_failed_feasible=len(feasible),
                  whole_feasible=sum(r["interval"]["feasible"] for r in cases),
                  candidate_recovered_support_floor_seat=sum(
                      r["candidate"]["planted"] and r["candidate"]["floor"] and r["candidate"]["seat"]
                      for r in feasible),
                  candidate_recovered_fully_physical=sum(r["candidate"]["planted"] and r["candidate"]["physical"]
                                                        for r in feasible),
                  candidate_recovered_strict=sum(r["candidate"]["strict"] for r in feasible),
                  blockers_among_support_failed={
                      key: sum(key in r["interval"]["reasons"] for r in failed) for key in keysets})
    print(name, seed, totals, flush=True)
    return dict(step=receipt["selected"]["step"], weights_sha256=trunk.digest(weights),
                archive_sha256=trunk.digest(archived), report=totals, cases=cases)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    runtime, source, norm, _ = trunk.engine()
    datasets, _ = trunk.prepare(runtime)
    results = {group: {str(seed): audit_run(group, seed, runtime, source, norm, datasets)
                       for seed in trunk.SEEDS}
               for group in KINDS}
    trunk.persist(HERE / "rigid_z.json", dict(
        description="Plane-constraint interval is necessary under rigid vertical translation. Exact furniture "
                    "collision and action are checked at one near-zero candidate, not across the whole interval.",
        selected_only=True, analysis_sha256=trunk.digest(Path(__file__)), modes=results))


if __name__ == "__main__":
    main()
