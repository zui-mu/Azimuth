"""Pure research decisions. No checkpoint mutation or release configuration."""
from math import isfinite

ARMS = ("control", "expanded")
DEVELOPMENT = ("standard", "devel")


def _metric(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("Invalid error metric")
    return value


def choose_checkpoint(source, history, *, historical=False):
    """Stable first-in-history tie break. Never disguise legacy fallback as eligibility."""
    rated = []
    seen = set()
    for row in history:
        step = row["step"]
        if type(step) is not int or step <= 0 or step in seen:
            raise ValueError("Invalid checkpoint step")
        seen.add(step)
        checks = {part: _metric(row[part]["whole_mm"]) <= _metric(source[part]["whole_mm"]) + 1
                  for part in DEVELOPMENT}
        score = _metric(row["devel"]["combined_mm"]) + .25 * row["devel"]["whole_mm"]
        rated.append(dict(step=step, checks=checks, eligible=all(checks.values()), score=score))
    eligible = [r for r in rated if r["eligible"]]
    fallback = bool(historical and rated and not eligible)
    pool = rated if fallback else eligible
    best = min(pool, key=lambda r: r["score"]) if pool else None
    status = "LEGACY_FALLBACK" if fallback else ("ELIGIBLE" if best else "NO_ELIGIBLE_CHECKPOINT")
    return dict(status=status, fallback=fallback, step=best["step"] if best else None, rated=rated)


def aggregate(rows):
    """Historical final-stage statistics, preserving summation order."""
    n = len(rows)
    if not n or len({(r["id"], r["style"]) for r in rows}) != n:
        raise ValueError("Empty or duplicate cases")
    items = [r["final"] for r in rows]
    for item in items:
        if (type(item["lift_matches"]) is not int or not 0 <= item["lift_matches"] <= 2
                or any(type(item[k]) is not bool for k in ("collision_free", "seat_supported"))):
            raise ValueError("Invalid historical flags")
    combined = [r["final"] for r in rows if r["action"].startswith("combined")]
    if not combined:
        raise ValueError("No combined motion")
    return dict(n=n, collision_free=sum(x["collision_free"] for x in items),
                seat_and_collision=sum(x["collision_free"] and x["seat_supported"] for x in items),
                joint_error_mm=sum(_metric(x["joint_error_mm"]) for x in items) / n,
                height_mae_mm=sum(_metric(x["height_mae_mm"]) for x in items) / n,
                lift_accuracy=sum(x["lift_matches"] for x in items) / (2 * n),
                combined_mm=sum(x["joint_error_mm"] for x in combined) / len(combined))


def gates(source, after, *, combined):
    if source["n"] != after["n"]:
        raise ValueError("Mismatched populations")
    return dict(collision=after["collision_free"] >= source["collision_free"],
                seat=after["seat_and_collision"] >= source["seat_and_collision"] - 1,
                whole=after["joint_error_mm"] <= source["joint_error_mm"] + 1.,
                height=after["height_mae_mm"] <= source["height_mae_mm"] + 1.,
                lift=after["lift_accuracy"] >= source["lift_accuracy"] - .05,
                combined=not combined or after["combined_mm"] <= source["combined_mm"] - 1.)


def select_development(cases):
    if set(cases) != {"source", *ARMS} or any(set(c) != set(DEVELOPMENT) for c in cases.values()):
        raise ValueError("Expected only the two development splits")
    for part in DEVELOPMENT:
        def identities(arm):
            return {(r["id"], r["action"], r["style"]) for r in cases[arm][part]}
        if any(identities(a) != identities("source") for a in ARMS):
            raise ValueError("Unpaired candidates")
    stats = {arm: {k: aggregate(v) for k, v in splits.items()} for arm, splits in cases.items()}
    checks = {arm: {p: gates(stats["source"][p], stats[arm][p], combined=p == "devel")
                    for p in DEVELOPMENT} for arm in ARMS}
    passing = [a for a in ARMS if all(all(c.values()) for c in checks[a].values())]
    selected = min(passing, key=lambda a: stats[a]["devel"]["combined_mm"], default="source")
    return dict(selected=selected, gates=checks, statistics=stats)


def recommend(selected, source_blind, selected_blind):
    if selected not in ("source", *ARMS):
        raise ValueError("Unknown candidate")
    def identities(rows):
        return {(r["id"], r["action"], r["style"]) for r in rows}
    if identities(source_blind) != identities(selected_blind):
        raise ValueError("Unpaired blind cases")
    checks = gates(aggregate(source_blind), aggregate(selected_blind), combined=True)
    return dict(selected=selected, blind_gates=checks,
                recommended=selected if all(checks.values()) else "source")
