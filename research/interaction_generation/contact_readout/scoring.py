"""Score contact edges without access to an image backend or solver."""
from collections import Counter

from .protocol import SLOTS

KEYS = SLOTS

DEFINITE={"contact","clearance"}
STATES={"contact","clearance","ambiguous","unknown"}

def canonical(surface,case):
    if surface=="tabletop":
        return "table_top"
    if surface=="seat" and "bench_top" in case["regions"] and "seat" not in case["regions"]:
        return "bench_top"
    return surface

def normalized_rows(doc,case):
    rows=[]
    if not isinstance(doc,dict):
        return rows
    for key,row in doc.items():
        if key not in KEYS or not isinstance(row,dict):
            continue
        state,surface=row.get("state"),row.get("surface")
        if not isinstance(state,str) or state not in STATES or not isinstance(surface,str):
            continue
        rows.append(dict(anchor=key,part=key.removesuffix("_floor"),surface=canonical(surface,case),
                         state=state,load=row.get("load"),cue=row.get("cue"),visibility=row.get("visibility")))
    return rows

def edge_score(predictions,edge,case):
    part,surface,ref_state=edge["part"],canonical(edge["surface"],case),edge["state"]
    part_rows=[r for r in predictions if r["part"]==part]
    matches=[r for r in part_rows if r["surface"]==surface and r["state"]!="unknown"]
    states={r["state"] for r in matches}
    if len(states)>1:
        result="conflicting_predictions"
    elif len(states)==1 and ref_state in states:
        result="exact"
    elif states=={"ambiguous"}:
        result="same_surface_ambiguous"
    elif states and ref_state in DEFINITE and states<=DEFINITE and ref_state not in states:
        result="opposite_definite_state"
    elif states:
        result="same_surface_other_state"
    elif any(r["state"]!="unknown" for r in part_rows):
        result="other_surface"
    elif part_rows:
        result="unknown"
    else:
        result="unavailable"
    load_exact=(result=="exact" and any(r["load"]==edge.get("load","unknown") for r in matches))
    return dict(part=part,surface=surface,reference_state=ref_state,reference_load=edge.get("load","unknown"),
                reference_threshold_mm=edge.get("threshold_mm"),result=result,
                load_exact=load_exact,observed=part_rows)

def summary(rows):
    states=Counter(r["reference_state"] for r in rows)
    exact=Counter(r["reference_state"] for r in rows if r["result"]=="exact")
    return dict(edges=len(rows),exact_edges=sum(exact.values()),load_and_edge_exact=sum(r["load_exact"] for r in rows),
                totals_by_reference_state=dict(states),exact_by_reference_state=dict(exact),
                outcomes=dict(Counter(r["result"] for r in rows)),
                clearance_outcomes=dict(Counter(r["result"] for r in rows if r["reference_state"]=="clearance")))

def evaluate(predictions, references):
    """Score every frozen reference edge, including failed or abstaining reads."""
    if not isinstance(predictions, list) or not isinstance(references, dict):
        raise ValueError("Expected predictions and a separate reference manifest")
    cases = references.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Reference manifest must contain at least one case")
    prediction_ids = [row["id"] for row in predictions]
    case_ids = [row["id"] for row in cases]
    if len(set(case_ids)) != len(case_ids) or prediction_ids != case_ids:
        raise ValueError("Prediction and reference IDs must match in manifest order")

    per_case = []
    for prediction, case in zip(predictions, cases, strict=True):
        if prediction["image_sha256"] != case["image_sha256"]:
            raise ValueError(f"Image identity mismatch for {case['id']}")
        stages = {}
        for stage in ("parsed", "final"):
            rows = normalized_rows(prediction[stage], case)
            edges = {
                label: [edge_score(rows, edge, case) for edge in case[field]]
                for label, field in (("physical", "evaluation_edges"), ("visual", "h_edges"))
            }
            stages[stage] = {
                "states": dict(Counter(row["state"] for row in rows)),
                "edges": edges,
                **{name: summary(values) for name, values in edges.items()},
            }
        per_case.append({
            "id": case["id"], "image_sha256": case["image_sha256"], "status": prediction["status"],
            "errors": prediction["errors"], "stages": stages,
        })
    totals = {}
    for stage in ("parsed", "final"):
        results = [row["stages"][stage] for row in per_case]
        totals[stage] = {
            name: summary([edge for result in results for edge in result["edges"][name]])
            for name in ("physical", "visual")
        }
    expected = references.get("expected_edges")
    if expected is not None:
        actual = {name: score["edges"] for name, score in totals["final"].items()}
        if actual != expected:
            raise ValueError(f"Frozen edge counts differ from manifest: {actual}")
    return {"cases": len(per_case), "totals": totals, "per_case": per_case}
