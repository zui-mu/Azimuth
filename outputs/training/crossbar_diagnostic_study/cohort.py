"""Lock a small, stratified set of existing paired train/validation captures."""
from collections import defaultdict
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name("crossbar_response_study")
sys.path.insert(0, str(PRIOR))
from bar_data import CACHE, HERE as SOURCE, matched
from direct_model import digest, read, write

CAMERA_INDICES = {"train": (0, 2, 4), "val": (0, 1, 2)}
LOCK = HERE / "cohort.json"


def pick(values, split):
    item = values["items"]
    pools = defaultdict(lambda: defaultdict(list))
    for tag, count in (("conflict", 8), ("far", 4)):
        for a, b in matched(type("Rows", (), {"items": item})())[tag].tolist():
            row = item[a]["row"]
            if item[a]["look"] == item[b]["look"] == "plain":
                pools[tag][row["kind"]].append((a, b))
        assert all(len(pools[tag][kind]) >= count // 2 for kind in ("bench", "bed"))
    selected = []
    for tag, count in (("conflict", 8), ("far", 4)):
        for kind in ("bench", "bed"):
            families = defaultdict(dict)
            for a, b in pools[tag][kind]:
                row = item[a]["row"]
                families[row["paired_family"]][row["action"]] = (a, b)
            family_names = sorted(families)
            if tag == "conflict" and split == "val":
                selections = [(family_names[0], action) for action in ("base", "reach", "left", "right")]
            elif tag == "conflict":
                first = next(name for name in family_names if {"base", "left"} <= families[name].keys())
                suffix = first.rsplit("_family", 1)[0]
                second = next(name for name in family_names if not name.startswith(suffix + "_family")
                              and {"reach", "right"} <= families[name].keys())
                selections = [(first, "base"), (first, "left"), (second, "reach"), (second, "right")]
            else:
                name = next(name for name in family_names if {"base", "reach"} <= families[name].keys())
                selections = [(name, "base"), (name, "reach")]
            for family, action in selections:
                a, b = families[family][action]
                selected.append(dict(tag=tag, kind=kind, family=family, action=action,
                                     look="plain", indices=[a, b],
                                     id=item[a]["row"]["matched_id"],
                                     pose_ids=[item[i]["row"]["id"] for i in (a, b)]))
    return dict(cameras=CAMERA_INDICES[split], pairs=selected,
                indices=[i for pair in selected for i in pair["indices"]])


def lock():
    assert not LOCK.exists()
    prepared = SOURCE / "prepared.json"
    assert read(prepared)["cache_sha256"] == digest(CACHE)
    values = torch.load(CACHE, weights_only=True, map_location="cpu")
    splits = {split: pick(values[split], split) for split in CAMERA_INDICES}
    train, val = [splits[k]["pairs"] for k in CAMERA_INDICES]
    assert not ({p["family"] for p in train} & {p["family"] for p in val})
    for group in splits.values():
        assert len(set(group["indices"])) == 24
    write(LOCK, dict(prepared_sha256=digest(prepared), cache_sha256=digest(CACHE),
                     split=splits, selection_rule_sha256=digest(Path(__file__))))
    for split, group in splits.items():
        print(split, group["cameras"], [(p["id"], p["tag"]) for p in group["pairs"]], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    lock()
