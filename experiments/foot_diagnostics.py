"""Pure diagnostics for revealed scalar records. Rows are not independent postures."""
from collections import defaultdict
from math import isfinite
from statistics import mean

STATES = ("planted", "left", "right", "both")
SIDES = ("left", "right")


def state(heights):
    if len(heights) != 2 or not all(map(isfinite, heights)):
        raise ValueError("Expected two finite heights in mm")
    return int(heights[0] > 8) + 2 * int(heights[1] > 8)


def statistics(rows):
    confusion = [[0] * 4 for _ in STATES]
    for row in rows:
        confusion[row["truth"]][row["after"]] += 1
    correct = sum(row["truth"] == row["after"] for row in rows)
    result = dict(n=len(rows), poses=len({(r["split"], r["case"]) for r in rows}),
                  families=len({(r["split"], r["family"]) for r in rows}),
                  appearances=sorted({r["style"] for r in rows}), confusion=confusion,
                  correct=correct, accuracy=correct / len(rows),
                  changed=sum(r["before"] != r["after"] for r in rows),
                  old_pass_wrong=sum(r["pass"] and r["after"] != r["truth"] for r in rows))
    for i, side in enumerate(SIDES):
        errors = [r["feet"][i] - r["target"][i] for r in rows]
        same = sum((r["feet"][i] > 8) == (r["target"][i] > 8) for r in rows)
        result[side] = dict(correct=same, accuracy=same / len(rows), mae_mm=mean(map(abs, errors)),
                            bias_mm=mean(errors), predicted_mm=mean(r["feet"][i] for r in rows),
                            target_mm=mean(r["target"][i] for r in rows))
    return result


def diagnose(tables, indices):
    rows, groups, pairs = [], defaultdict(list), defaultdict(dict)
    for table in tables:
        for model, splits in table.items():
            for split, items in splits.items():
                for item in items:
                    key, style = item["id"], item["style"]
                    ref = indices[split][key]
                    target = [ref["height_mm"][s] for s in SIDES]
                    final = item["final"]
                    feet = final["foot_heights_mm"]
                    truth, after = state(target), state(feet)
                    if (item["action"] != ref["action"] or
                            final["lift_matches"] != 2 - (truth ^ after).bit_count()):
                        raise ValueError("Foot supervision mismatch")
                    row = {"case": key, "split": split, "family": ref["family"], "style": style,
                           "truth": truth, "target": target, "feet": feet, "after": after,
                           "before": state(item["initial"]["foot_heights_mm"]),
                           "pass": final["collision_free"] and final["seat_supported"]}
                    rows.append(row)
                    prefix = model + "/" + split
                    for bucket in (prefix, prefix + "/action/" + ref["action"],
                                   prefix + "/truth/" + STATES[truth], prefix + "/style/" + style):
                        groups[bucket].append(row)
                    pair = pairs[prefix, key]
                    if style in pair:
                        raise ValueError("Duplicate appearance")
                    pair[style] = row
    styles = defaultdict(list)
    for (prefix, _), pair in pairs.items():
        if set(pair) != {"plain", "varied"}:
            raise ValueError("Missing paired appearance")
        styles[prefix].append((pair["plain"], pair["varied"]))
    differences = {}
    for prefix, matches in styles.items():
        differences[prefix] = dict(
            pairs=len(matches), changed=sum(a["after"] != b["after"] for a, b in matches),
            correct_to_wrong=sum(a["after"] == a["truth"] != b["after"] for a, b in matches),
            wrong_to_correct=sum(a["after"] != a["truth"] == b["after"] for a, b in matches),
            mean_abs_change_mm=[mean(abs(a["feet"][i] - b["feet"][i]) for a, b in matches)
                                for i in range(2)])
    return dict(order=STATES, total=statistics(rows), appearance=differences,
                groups={k: statistics(v) for k, v in groups.items()})
