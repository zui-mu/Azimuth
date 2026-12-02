"""Section 3.1 decision rules over frozen CPU receipts for sealed blind cold Top-1s."""

from collections import Counter
from math import isfinite
from numbers import Real
import re


MAIN_CELL = "11"
CELLS = ("00", "10", "01", MAIN_CELL, "11+W")
OUTPUTS = ("raw", "polish")
COLD_SCOPE = "cold_blind_top1"
BUDGET_S = 240.
ANGLE_AGREEMENT_DEG = .01
ANGLE_EVIDENCE_DEG = 15.
SHAPES = ("neutral", "short_slender")
POSITIVE_CASES = tuple(f"p6c/{shape}" for shape in SHAPES)
REAL_CASES = tuple(f"set_01/{shape}" for shape in SHAPES)
CASES = (*POSITIVE_CASES, *REAL_CASES)
ROUTE_PRIORITY = ("G1", "G1-provisional", "G2-Info", "G2-Energy", "not_triggered", "G3")


def normalize_cell(cell):
    """Map a binary energy pair or its text form to a stable report ID."""
    if isinstance(cell, (tuple, list)):
        if len(cell) == 2 and all(type(bit) is int and bit in (0, 1) for bit in cell):
            return "".join(map(str, cell))
    elif type(cell) is int and cell in (0, 1, 10, 11):
        return f"{cell:02d}"
    elif isinstance(cell, str):
        token = "".join(cell.casefold().split()).removeprefix("cell")
        suffix = "+W" if token.endswith("+w") else ""
        token = token.removesuffix("+w")
        if token in ("0", "1"):
            token = "0" + token
        match = re.fullmatch(r"([01]{2})|\(([01]),([01])\)|([01]),([01])", token)
        if match and (key := "".join(x for x in match.groups() if x) + suffix) in CELLS:
            return key
    raise ValueError(f"Invalid P9A-v3A energy cell: {cell!r}")


def _protocol_digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError("P9A-v3A requires a full SHA-256 protocol digest.")
    return value.lower()


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _control_status(receipts, digest):
    statuses = {}
    for receipt in receipts:
        if _protocol_digest(receipt["protocol_sha256"]) != digest:
            continue
        cell = normalize_cell(receipt["cell"])
        if cell in statuses:
            raise ValueError(f"Multiple negative-control receipts for {cell}/{digest}.")
        cases = receipt.get("cases", {})
        passed = (receipt.get("passed") is True and set(cases) == set(CASES) and
                  all(cases[case].get(mode) is True for case in CASES for mode in ("removed", "replaced")))
        statuses[cell] = "passed" if passed else "failed_or_incomplete"
    return statuses


def _index_rows(rows, digest):
    methods, excluded = {}, Counter()
    for row in rows:
        if row.get("scope") != COLD_SCOPE:
            excluded["not_cold_blind_top1"] += 1
            continue
        if _protocol_digest(row["protocol_sha256"]) != digest:
            excluded["protocol_mismatch"] += 1
            continue
        identity = normalize_cell(row["cell"]), row["output"], digest
        if identity[1] not in OUTPUTS:
            raise ValueError(f"Invalid P9A-v3A output: {identity[1]!r}")
        case = f"{row['source']}/{row['shape']}"
        if case not in CASES:
            raise ValueError(f"Unknown P9A-v3A case: {case}")
        outcomes = methods.setdefault(identity, {})
        if case in outcomes:
            raise ValueError(f"Multiple blind cold Top-1 receipts for {identity}/{case}.")
        charge = row.get("charged_seconds")
        measured = _number(charge) and charge >= 0.
        on_budget = measured and charge <= BUDGET_S
        strict = row.get("strict") == "pass"
        intent = row.get("strict_intent") is True
        joint = strict and intent and row.get("strict_joint") is True
        outcomes[case] = dict(
            charged_seconds=float(charge) if measured else None, on_budget=bool(on_budget),
            strict_physical=strict, independent_intent=intent, strict_joint=joint,
            qualified=bool(joint and on_budget),
        )
    return methods, dict(excluded)


def _lean_routes(lean):
    if lean is None:
        return False, False
    real = lean.get("real", {})
    observations = [real.get(case, {}).get(key) for case in REAL_CASES
                    for key in ("near_side_deg", "triangulated_deg")]
    alignment = lean.get("max_alignment_error_deg")
    low = (_number(alignment) and 0. <= alignment < ANGLE_AGREEMENT_DEG and
           all(_number(value) and value < ANGLE_EVIDENCE_DEG for value in observations))
    strong = any(_number(value) and value >= ANGLE_EVIDENCE_DEG for value in observations)
    return low, strong


def _method_result(identity, cases, controls, lean_flags):
    positive_joint = tuple(case for case in POSITIVE_CASES if cases.get(case, {}).get("qualified"))
    real_joint = tuple(case for case in REAL_CASES if cases.get(case, {}).get("qualified"))
    real_physical = tuple(case for case in REAL_CASES
                          if cases.get(case, {}).get("strict_physical") and cases[case]["on_budget"])
    missing = tuple(case for case in CASES if case not in cases)
    low_lean, strong_lean = lean_flags
    if missing:
        evidence = "not_triggered"
    elif len(positive_joint) < len(POSITIVE_CASES):
        evidence = "G3"
    elif real_joint:
        evidence = "G1"
    elif real_physical and low_lean:
        evidence = "G2-Info"
    elif strong_lean:
        evidence = "G2-Energy"
    else:
        evidence = "not_triggered"
    route = "G1-provisional" if evidence == "G1" and controls != "passed" else evidence
    return dict(
        identity=identity, cell=identity[0], output=identity[1], protocol_sha256=identity[2],
        route=route, evidence_route=evidence, negative_controls=controls,
        positive_joint_count=len(positive_joint), positive_joint_cases=positive_joint,
        real_joint_count=len(real_joint), real_joint_cases=real_joint,
        real_physical_count=len(real_physical), real_physical_cases=real_physical,
        cases={case: cases[case] for case in CASES if case in cases}, missing_cases=missing,
    )


def _best_route(methods, field):
    routes = {method[field] for method in methods.values()}
    return next((route for route in ROUTE_PRIORITY if route in routes), "not_triggered")


def adjudicate(rows, *, protocol_sha256, lean=None, control_receipts=()):
    """Return per-cell and per-method routes for a single locked protocol.

    Cold rows name their scope, frozen strict and intent decisions, and full
    charged_seconds. A G1 evidence route stays provisional until the same cell
    and protocol supplies all eight negative-control results.
    """
    digest = _protocol_digest(protocol_sha256)
    registered, excluded = _index_rows(rows, digest)
    controls = _control_status(control_receipts, digest)
    lean_flags = _lean_routes(lean)
    results, confirmed, provisional = {}, [], []
    for cell in CELLS:
        if cell == "11+W" and not any(identity[0] == cell for identity in registered):
            continue
        status = controls.get(cell, "missing")
        methods = {}
        for output in OUTPUTS:
            identity = cell, output, digest
            if identity not in registered:
                continue
            result = _method_result(identity, registered[identity], status, lean_flags)
            methods[output] = result
            if result["route"] == "G1":
                confirmed.append(identity)
            elif result["route"] == "G1-provisional":
                provisional.append(identity)
        results[cell] = dict(
            cell=cell, is_main=cell == MAIN_CELL, methods=methods, negative_controls=status,
            route=_best_route(methods, "route"), evidence_route=_best_route(methods, "evidence_route"),
        )
    return dict(
        protocol_sha256=digest, budget_s=BUDGET_S, scope=COLD_SCOPE,
        cells=results, main=results[MAIN_CELL], excluded_counts=excluded,
        confirmed_g1_methods=confirmed, provisional_g1_methods=provisional, p9b_frozen=True,
    )

