"""Seal archived same-furniture, fixed-upper-body support-role pairs."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BAR = HERE.with_name("crossbar_response_study")
sys.path.insert(0, str(BAR))

from azimuth.collision import _body_regions
from bar_data import LOCAL, engine, training_data
from direct_model import digest, read, write


SIDES = ("left", "right")
UPPER = tuple(j for j in range(55) if j not in (1, 2, 4, 5, 7, 8, 10, 11))
SEAT_DRIFT_MM = 2.
STATION_DRIFT_MM = 4.
EXCURSION_MM = 9.
TRAIN_LAYOUTS = (("bench", "near"), ("bed", "near"), ("bench", "far"),
                 ("bed", "far"), ("bench", "near"), ("bed", "far"))


def inspect_reference(row, regions, receipts):
    ref = LOCAL / "references/cases" / row["id"] / "reference"
    for file, expected in row["reference_sha256"].items():
        path = ref / file
        actual = digest(path)
        assert actual == expected, f"Reference changed: {row['id']}/{file}"
        receipts[path.relative_to(LOCAL).as_posix()] = actual

    geometry = read(ref / "quality.json")["geometry"]
    assert geometry["ground_penetration_mm"] <= .1
    assert geometry["maximum_sampled_penetration_mm"] <= .1
    assert not any(geometry["intersecting_triangles_by_component"].values())
    assert not geometry["components_enclosed_by_human_mesh"]
    seat = min(g for g in geometry["seat_gap_mm"].values() if g is not None)
    assert -.1 <= seat <= 5.
    minima = {side: min(geometry["feet_gap_mm"][side].values()) for side in SIDES}
    assert all(9.5 <= minima[side] <= 66. if row["lifted_side"] == side else
               -.1 <= minima[side] <= 5. for side in SIDES)
    with np.load(ref / "mesh.npz", allow_pickle=False) as data:
        mesh = data["vertices"]
    stations = {}
    for side in SIDES:
        parts = [mesh[regions[side][name]] for name in ("heel", "forefoot")]
        stations[side] = np.stack([points[np.argsort(points[:, 2])[:6]].mean(0) for points in parts])
    return seat, minima, stations


def inspect_pairs(data, template, receipts):
    families = defaultdict(dict)
    for index, sample in enumerate(data.items):
        row = sample["row"]
        action = row["action"]
        if sample["look"] == "plain" and action in ("base", *SIDES):
            assert action not in families[row["family"]], row["id"]
            families[row["family"]][action] = (index, row)
    surface = _body_regions(template)
    pairs = {}
    for family, terms in sorted(families.items()):
        assert set(terms) == {"base", *SIDES}, family
        a, base = terms["base"]
        seat_base, gap_base, pad_base = inspect_reference(base, surface, receipts)
        options = []
        for side in SIDES:
            b, lifted = terms[side]
            assert lifted["lifted_side"] == side and base["lifted_side"] is None
            assert (base["furniture"], base["paired_family"], base["variant"], base["split"]) == (
                lifted["furniture"], lifted["paired_family"], lifted["variant"], lifted["split"]
            )
            assert torch.equal(data.q[a, UPPER, :], data.q[b, UPPER, :])
            assert torch.equal(data.t[a], data.t[b])
            assert set(data.support[base["id"]]) == set(SIDES)
            other = SIDES[1 - SIDES.index(side)]
            assert set(data.support[lifted["id"]]) == {other}
            seat, gap, pad = inspect_reference(lifted, surface, receipts)
            seat_drift = abs(seat - seat_base)
            planted_drift = float(np.linalg.norm(pad[other] - pad_base[other], axis=1).max() * 1000.)
            gap_excursion = gap[side] - gap_base[side]
            pad_excursion = float((pad[side][:, 2] - pad_base[side][:, 2]).max() * 1000.)
            excursion = min(gap_excursion, pad_excursion)
            if seat_drift <= SEAT_DRIFT_MM and planted_drift <= STATION_DRIFT_MM and excursion >= EXCURSION_MM:
                options.append(dict(indices=[a, b], ids=[base["id"], lifted["id"]],
                                    side=side, family=family, kind=base["kind"], furniture=base["furniture"],
                                    paired_family=base["paired_family"], pair_type=base["pair_type"],
                                    seat_gap_drift_mm=seat_drift, planted_pad_xyz_drift_mm=planted_drift,
                                    lifted_excursion_mm=excursion))
        if options:
            pairs[family] = options
    return pairs


def train_selection(groups):
    selected, layouts = [], set()
    for kind, pair_type in TRAIN_LAYOUTS:
        candidates = []
        for family, options in groups.items():
            if len(options) != 2 or (options[0]["kind"], options[0]["pair_type"]) != (kind, pair_type):
                continue
            layout = options[0]["paired_family"].rsplit("_family_", 1)[0]
            if layout not in layouts:
                # Prefer robust lifts on both sides before the absolute largest single lift.
                candidates.append((-min(row["lifted_excursion_mm"] for row in options), family, layout, options))
        _, _, layout, options = min(candidates)
        layouts.add(layout)
        selected.extend(options)
    assert len(selected) == 12 and len({row["family"] for row in selected}) == 6
    assert sum(row["kind"] == "bench" for row in selected) == 6
    assert sum(row["side"] == "left" for row in selected) == 6
    return selected


def val_selection(groups):
    candidates = [(row["family"], row["side"], row) for options in groups.values() for row in options]
    assert len(groups) == 8 and 12 <= len(candidates) <= 16
    best = None
    for options in combinations(candidates, 12):
        if len({family for family, _, _ in options}) != len(groups):
            continue
        rows = [row for _, _, row in options]
        left = sum(side == "left" for _, side, _ in options)
        bench = sum(row["kind"] == "bench" for row in rows)
        rank = (abs(left - 6), abs(bench - 6), -sum(row["lifted_excursion_mm"] for row in rows),
                tuple(row["ids"][1] for row in rows))
        if best is None or rank < best[0]:
            best = rank, rows
    assert best is not None
    return best[1]


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    runtime, _, _, _ = engine()
    train_data, val_data = training_data(runtime)
    reference_hashes = {}
    train, val = [inspect_pairs(data, runtime.body.template, reference_hashes)
                  for data in (train_data, val_data)]
    groups = {"train": train_selection(train), "val": val_selection(val)}
    assert not ({r["furniture"] for r in groups["train"]} & {r["furniture"] for r in groups["val"]})
    assert not ({r["paired_family"] for r in groups["train"]} & {r["paired_family"] for r in groups["val"]})
    receipt = dict(
        index_space="bar_data.training_data(runtime) unfiltered indices, plain appearance",
        archive="local_contact_study",
        prepared_sha256=digest(BAR / "prepared.json"),
        prepared_cache_sha256=read(BAR / "prepared.json")["cache_sha256"],
        prepared_train_reference_sha256=digest(LOCAL / "references/train.json"),
        prepared_val_reference_sha256=digest(LOCAL / "references/val.json"),
        selector_sha256=digest(Path(__file__)),
        thresholds=dict(seat_gap_drift_max_mm=SEAT_DRIFT_MM, planted_pad_xyz_drift_max_mm=STATION_DRIFT_MM,
                        lifted_excursion_min_mm=EXCURSION_MM),
        eligible_pairs=dict(train=sum(map(len, train.values())), val=sum(map(len, val.values()))),
        reference_hashes=reference_hashes,
    )
    value = dict(**groups, receipt=receipt)
    path = HERE / "role_pairs.json"
    if path.exists():
        assert read(path) == value, "Existing sealed role pairs disagree"
    else:
        partial = path.with_suffix(".partial")
        write(partial, value)
        partial.replace(path)
    for split, rows in groups.items():
        print(split, "pairs", len(rows), "families", len({r["family"] for r in rows}),
              "side L/R", [sum(row["side"] == s for row in rows) for s in SIDES],
              "kind bench/bed", [sum(row["kind"] == k for row in rows) for k in ("bench", "bed")],
              "excursion mm", [round(min(r["lifted_excursion_mm"] for r in rows), 2),
                               round(max(r["lifted_excursion_mm"] for r in rows), 2)])
    print("sealed", path.name, digest(path))


if __name__ == "__main__":
    main()
