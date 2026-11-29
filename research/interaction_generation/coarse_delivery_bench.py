"""Replay P0.5 and P1's frozen inputs through the failure-only P1.5 repair."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from . import coarse_delivery, robust_refiner
from .body import load_shape_pose, save_shape_pose
from .p0_benchmark import (AUDIT, EXP2, Inputs, _array_hashes, _canonical_sha, _case,
                           _certificate_matches, _compact, _file_sha, _init_worker, _runtime, _write_json)


P05 = AUDIT / "p0_5-coarse-upper-refiner-20261129T031828Z"
P1 = AUDIT / "p1-camera-cad-reg-20261129T033816Z"
BASE = "6993b48708ba0b17f3cf7cc1bb9419a8d9e75214"
PROBES = ("exp2-1deg", "exp2-2deg", "exp2-5deg-30mm")


def _prior_trials(inputs, kind):
    receipt = inputs.read(P05 / "verification.json")
    path = inputs.bind(P05 / "benchmark/reports.jsonl")
    metrics = inputs.read(P05 / "METRICS.json", receipt["artifacts"]["METRICS.json"])
    if _file_sha(path) != metrics["results_sha256"]:
        raise ValueError("P0.5 trial ledger differs from its official result.")
    expected = {"exp3-historical-c"} if kind == "historical" else set(PROBES)
    for row in map(json.loads, path.read_text(encoding="utf-8-sig").splitlines()):
        if row["cohort"] not in expected:
            continue
        pose = inputs.bind(P05 / "benchmark" / row["pose"], row["pose_sha256"])
        with np.load(pose, allow_pickle=False) as data:
            q, t = data["coarse_q"], data["coarse_t"]
        if _array_hashes(q, t) != row["coarse_arrays_sha256"]:
            raise ValueError(f"Changed coarse body arrays: {row['id']}")
        inputs.bind(row["cad_obj"], row["cad_sha256"])
        trial = {key: row[key] for key in ("id", "case_id", "cohort", "family", "betas", "cad_obj",
                 "cad_sha256", "cad_array_sha256", "regions", "regions_sha256", "contacts",
                 "contacts_sha256", "verifier_options")}
        yield trial | dict(q=q, t=t, source=str(pose), frozen_raw=row["raw"],
                           frozen_final=row["final"], baseline=row["accepted"])


def _camera_trials(inputs, model):
    receipt = inputs.read(P1 / "verification.json")
    ledger = P1 / "paired-replay"
    official = inputs.read(ledger / "summary.json", receipt["artifacts"]["paired-replay/summary.json"])
    protocol = inputs.read(ledger / "protocol.json", official["protocol_sha256"])
    corpus_file = EXP2 / "corpus.json"
    corpus = inputs.read(corpus_file, protocol["inputs"][str(corpus_file)])
    inputs.bind(model, corpus["model_sha256"])
    cases = {r["id"]: _case(inputs, r, r["contacts"]) | {"betas": r["betas"]} for r in corpus["cases"]}
    for cell in official["rows"]:
        c, d = cell["coarse"], cell["delivery"]
        tier, mode, case_id = c["tier"], c["mode"], c["case_id"]
        if c["condition"] != ("initial" if tier == 0 else "registered"):
            continue
        if not c["available"]:
            raise ValueError("The locked P1.5 camera input matrix has missing rows.")
        pose = inputs.bind(ledger / "cases" / case_id / f"tier{tier}" / c["pose"], c["pose_sha256"])
        q, t, betas = load_shape_pose(pose)
        case = cases[case_id]
        if _array_hashes(q, t) != c["arrays"] or not np.array_equal(betas, np.asarray(case["betas"], np.float32)):
            raise ValueError(f"Changed coarse shape: {case_id}")
        src = ledger / cell["delivery_dir"] / d["pose"]
        inputs.bind(src, d["pose_sha256"])
        exact = inputs.read(src.with_name(src.name.replace("-refined", "-certificate")).with_suffix(".json"))
        if _compact(exact["raw"]) != d["raw"] or _compact(exact["final"]) != d["final"]:
            raise ValueError(f"Archived P1 scores and certificates disagree: {case_id}")
        cohort = f"tier{tier}-{mode}"
        yield case | dict(id=f"{cohort}/{case_id}", cohort=cohort, q=q, t=t, source=str(pose),
                          frozen_raw=exact["raw"], frozen_final=exact["final"], baseline=d["accepted"],
                          archived_mpjpe_mm=c["mpjpe_mm"])


def _worker(request):
    model, cases, output = request
    rows, contact_reseeds = [], {}
    for case in cases:
        clock = perf_counter()
        trial = case["id"]
        body, verifier, cad = _runtime(model, case)
        q, t = case["q"], case["t"]
        contacts = case["contacts"]
        baseline = robust_refiner.refine(body, verifier, cad, q.copy(), t.copy(), contacts)
        _certificate_matches(baseline["raw_report"], case["frozen_raw"], trial + " archived coarse")
        _certificate_matches(baseline["report"], case["frozen_final"], trial + " archived P0.5")
        graph_key = _canonical_sha([e for e in contacts if e["role"] == "support"])

        def shared(make):
            if graph_key not in contact_reseeds:
                contact_reseeds[graph_key] = make()
            return contact_reseeds[graph_key]

        final = coarse_delivery.recover(body, verifier, cad, q, t, contacts, baseline,
                                        shared_graph_fallback=shared)
        nq, nt = final["q"], final["t"]
        cert = verifier.evaluate(nq, nt, cad, contacts)
        _certificate_matches(cert, final["report"], trial + " independent P1.5")
        accepted = cert["status"] == "pass"
        angle = coarse_delivery._angular_delta(q, nq)
        foundation = final["foundation"]
        route = foundation["route"] if foundation else None
        fallback = (route in {"contact_seeded_fallback", "contact_graph_reseed"} or
                    final["upper_init"] == "analytic_fallback")
        case_file = output / (trial.replace("/", "__") + ".npz")
        save_shape_pose(case_file, nq, nt, np.asarray(case["betas"], np.float32))
        trace = dict(baseline=baseline["trace"], recovery=final["p15_trace"],
                     raw=baseline["raw_report"], baseline_final=baseline["report"], final=cert)
        detail_path = case_file.with_suffix(".json")
        _write_json(detail_path, trace)
        initial_joints = robust_refiner._decode(body, q, t)[1]
        final_joints = robust_refiner._decode(body, nq, nt)[1]
        outboard = lambda j: np.rad2deg(np.arcsin(np.clip(robust_refiner._arm_frame(j[None])[2][0], -1, 1)))
        row = dict(id=trial, cohort=case["cohort"], case_id=case["case_id"], family=case["family"],
                   source=case["source"], source_array_sha256=_array_hashes(q, t),
                   archived_mpjpe_mm=case.get("archived_mpjpe_mm"), raw=_compact(baseline["raw_report"]),
                   baseline=case["baseline"], baseline_final=_compact(baseline["report"]), exact=_compact(cert),
                   accepted=accepted, preserved=bool(accepted and case["baseline"]),
                   preserving_direct=bool(accepted and not fallback and angle[1:].max() <= 25.),
                   route=final["p15_route"], foundation=route, fallback=fallback,
                   upper_init=final["upper_init"], max_joint_deg=float(angle[1:].max()),
                   root_shift_mm=float(1000*np.linalg.norm(nt-t)),
                   coarse_abduction_deg=outboard(initial_joints), final_abduction_deg=outboard(final_joints),
                   pose=case_file.name, pose_sha256=_file_sha(case_file), evidence=detail_path.name,
                   evidence_sha256=_file_sha(detail_path), wall_s=perf_counter()-clock)
        rows.append(row)
        print("TRIAL", trial, accepted, row["route"], round(row["wall_s"], 1), flush=True)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--smplx", type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--output", type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--kind", choices=("synthetic", "historical"), required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = args.output
    if not output.is_relative_to(AUDIT) or output==AUDIT or not output.relative_to(AUDIT).parts[0].startswith(
            "p1_5-crack-delivery-gap-"):
        raise ValueError("Use a new P1.5 local audit directory.")
    output.mkdir(exist_ok=False, parents=True)
    evidence = output / "cases"
    evidence.mkdir()
    inputs = Inputs()
    cases = list(_prior_trials(inputs, args.kind))
    if args.kind=="synthetic":
        cases.extend(_camera_trials(inputs, args.smplx))
    else:
        inputs.bind(args.smplx, inputs.read(EXP2/"corpus.json")["model_sha256"])
    for source in Path(__file__).parent.glob("*.py"):
        if args.kind=="historical" or source.name!="coarse_surface_hands.py":
            inputs.bind(source)
    total = 84 if args.kind=="synthetic" else 6
    if len(cases)!=total or len({c["id"] for c in cases})!=total:
        raise ValueError("P1.5 benchmark denominator mismatch.")
    protocol = output / "protocol.json"
    _write_json(protocol, dict(locked=True, git_head=subprocess.check_output(
                ["git","rev-parse","HEAD"],text=True).strip(), p1_base=BASE,
                command=[sys.executable,"-B","-m",__spec__.name,*sys.argv[1:]],
                training=0, external_api=0, kinds=args.kind, denominator=total,
                no_reference_in_refinement=True, trials=[r["id"] for r in cases],
                inputs={str(path): sha for path,sha in inputs.hashes.items()}))
    grouped = defaultdict(list)
    for row in cases:
        grouped[row["case_id"]].append(row)
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        pending = [pool.submit(_worker, (args.smplx, group, evidence)) for group in grouped.values()]
        for finished in as_completed(pending):
            rows.extend(finished.result())
    inputs.verify_unchanged()
    if len(rows)!=total:
        raise ValueError("Incomplete benchmark.")
    _write_json(output/"summary.json",dict(denominator=total, inputs_unchanged=True,
        elapsed_s=perf_counter()-start, protocol_sha256=_file_sha(protocol),
        rows=sorted(rows, key=lambda r:r["id"])))


if __name__ == "__main__":
    main()
