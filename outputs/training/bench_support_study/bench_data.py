"""Checked datasets for the bench experiment and the old training replay."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.with_name("direct_contact_continuation")
ORIGINAL = HERE.with_name("direct_pose_geometry_study")
sys.path.insert(0, str(ORIGINAL))
from direct_data import capture, labels, reference
from direct_model import BASE, digest, feet, read

SIZES = {"train": (60, 6), "val": (20, 3), "blind": (30, 3)}
SIDES = ("left", "right")
TENSORS = ("tokens", "q", "t", "joints", "surfaces")


@torch.no_grad()
def bench_capture(runtime, split):
    count, views = SIZES[split]
    manifest = HERE / "references" / f"{split}.json"
    rows = read(manifest)["examples"]
    assets = {name: feet.geometry(HERE / "furniture" / name) for name in sorted({row["furniture"] for row in rows})}
    widgets = {name: runtime.constraints(asset) for name, asset in assets.items()}
    first = next(iter(widgets.values())).vertex_indices
    assert all(torch.equal(widget.vertex_indices, first) for widget in widgets.values())
    receipt = {str(manifest): digest(manifest)}
    photo_receipt = HERE / "captures" / f"{split}.json"
    log = read(photo_receipt)
    receipt[str(photo_receipt)] = digest(photo_receipt)
    assert log["manifest"] == receipt[str(manifest)] and log["projection_max_px"] < .01
    assert len(rows) == count and len(log["images"]) == count * 2 * views
    items, tokens, poses, translations, joints, surfaces, groups = [], [], [], [], [], [], []
    neutral, support = {}, {}
    for row in rows:
        case, name = row["id"], row["furniture"]
        ref = reference(HERE, case)
        q, t, j, v = labels(HERE, row)
        quality = read(ref / "quality.json")["geometry"]
        assert BASE.clear(quality) and -.1 <= BASE.seat_gap(quality) <= 5.
        planted = tuple(side for side in SIDES if side != row["lifted_side"])
        assert all(-.1 <= row["height_mm"][side] <= 5. for side in planted)
        if row["lifted_side"]:
            assert row["height_mm"][row["lifted_side"]] >= 9.5
        support[case] = planted
        if row["action"] == "base":
            neutral[row["family"]] = j
        receipt.update({str(ref / name): digest(ref / name) for name in row["reference_sha256"]})
        for look in ("plain", "varied"):
            photo = HERE / "captures" / look / "cases" / case / "views"
            records = sorted(read(photo / "cameras.json"), key=lambda record: record["id"])
            registration = read(photo / "registration.json")
            assert registration["furniture"] == name and len(records) == len({r["id"] for r in records}) == views
            for file in (photo / "cameras.json", photo / "registration.json"):
                receipt[str(file)] = digest(file)
            for rec in records:
                file = photo / rec["image"]
                stamp = digest(file)
                assert stamp == log["images"][file.relative_to(HERE).as_posix()]
                receipt[str(file)] = stamp
            cameras = feet.local_cameras(records, registration["world_from_furniture"])
            tokens.append(runtime.tokens(photo, cameras, assets[name]))
            items.append(dict(row=row, look=look, folder=photo, records=cameras))
            poses.append(q)
            translations.append(t)
            joints.append(j)
            surfaces.append(v[first])
            groups.append(list(widgets).index(name))
    for name, asset in assets.items():
        for file in ("furniture.json", asset["mesh"]):
            path = HERE / "furniture" / name / file
            receipt[str(path)] = digest(path)
    arrays = (torch.stack(tokens), *(torch.as_tensor(np.asarray(a), dtype=torch.float32)
                                     for a in (poses, translations, joints, surfaces)))
    return SimpleNamespace(**dict(zip(TENSORS, arrays, strict=True)), items=items, groups=torch.tensor(groups),
                           widgets=list(widgets.values()), assets=assets, receipt=receipt, neutral=neutral,
                           support=support)


def merged(left, right):
    assert not (set(left.assets) & set(right.assets))
    arrays = {key: torch.cat((getattr(left, key), getattr(right, key))) for key in TENSORS}
    return SimpleNamespace(**arrays, items=left.items + right.items,
                           groups=torch.cat((left.groups, right.groups + len(left.widgets))),
                           widgets=left.widgets + right.widgets, assets=left.assets | right.assets)


def partitions(data):
    rows = [item["row"] for item in data.items]
    geometry = [asset["collision_boxes"] for asset in data.assets.values()]
    return [set(row["family"] for row in rows), set(row["reference_sha256"]["pose.npz"] for row in rows),
            {str(g) for g in geometry},
            {str((c["K"], c["R"], c["t"])) for item in data.items for c in item["records"]}]


def verify_disjoint(a, b):
    assert all(not (left & right) for left, right in zip(partitions(a), partitions(b), strict=True))
