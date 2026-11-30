"""Replay two sealed development chair slots with read-only GN instrumentation."""

import argparse
import ast
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import sys
from textwrap import dedent
from unittest.mock import patch

import numpy as np
import torch

from interaction_generation import acceptance, solver
from interaction_generation.fold_diagnostics import _crossing, _footprint, _unit_normal


WEIGHTS = {
    "clearance": (2.,), "contact_normal": (2.,), "contact_tangent": (.65,), "contact_floor": (3.2,),
    "cad_proxy": (2.35,), "ground_proxy": (3.5,), "capsule_proxy": (1.1,), "active_face": (38.,),
    "knee_spacing": (1.6,), "hip_yaw": (.085,), "deep_knee": (.145,), "knee_flexion": (.04,),
    "knee_limit": (.09,),
}
LOSS_LINES = {
    "np.maximum(.014-distance": ("clearance",), "values.extend": ("contact_normal", "contact_tangent"),
    "np.minimum(gap-": ("contact_floor",), "np.minimum(signed": ("cad_proxy",),
    "np.minimum(samples": ("ground_proxy",), "np.maximum(depth": ("capsule_proxy",),
    "np.maximum(.00060-gap": ("active_face",), "natural_residual(": ("natural",),
    "seated_recline_residual(": ("seated_recline",), "knee_separation,0": ("knee_spacing",),
    "np.abs(q[:,[1,2],1])": ("hip_yaw",), "q[:,[4,5],0]-": ("deep_knee",),
    ".80-q[:,[4,5],0]": ("knee_flexion",), "(project-obs[": ("direction",),
    "direction[:,1:2]-": ("lean",), "supportive_posture_residual(": ("support_pose",),
    "]*regularizer": ("rotation_regularizer",), "]*(.15 if": ("root_regularizer",),
    "q[:,knee,0:1]": ("knee_limit",),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    def scalar(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"Unexpected audit object {type(obj).__name__}")

    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=scalar) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def capture_refine(refine, local, config):
    start = refine.__code__.co_firstlineno
    lines = inspect.getsource(refine).splitlines()
    initial = start + next(i for i, line in enumerate(lines) if "for index in range(" in line)
    accepted = start + next(i for i, line in enumerate(lines) if "trace.append" in line and "step_scale=scale" in line)
    states = []

    def observer(frame, event, _argument):
        if event == "call" and frame.f_code is not refine.__code__:
            return None
        if event == "line" and frame.f_lineno in (initial, accepted):
            if frame.f_lineno == initial and states:
                return observer
            variables = frame.f_locals
            iteration = -1 if frame.f_lineno == initial else variables["index"]
            if not states or iteration != states[-1][0]:
                states.append((iteration, variables["x"].copy(), deepcopy(variables["state"]), variables["score"]))
        return observer

    previous = sys.gettrace()
    try:
        sys.settrace(observer)
        result = refine(local, config)
    finally:
        sys.settrace(previous)
    steps = [(row["iteration"], row["cost"]) for row in result[4] if row.get("step_scale", 0) > 0]
    assert [(i, c) for i, _, _, c in states] == [(-1, result[3]), *steps], "Accepted-state capture must match GN trace"
    return result, states


def loss_blocks(local, x, state, *, fixed_samples=None):
    method = type(local).residual
    source = dedent(inspect.getsource(method))
    labels = {i: kinds for i, line in enumerate(source.splitlines(), 1)
              if "values.append" in line or "values.extend" in line
              for match, kinds in LOSS_LINES.items() if match in line}
    selections, values = {}, {}

    def sample(edge, ids):
        part = edge["body_part"]
        selected = ids if fixed_samples is None else fixed_samples[part]
        selections[part] = selected.copy()
        return selected

    def record(array, frame, label):
        part = frame.f_locals["edge"]["body_part"] if label.startswith("contact_") or label == "clearance" else ""
        key = f"{label}:{part}" if part else label
        values.setdefault(key, []).append(np.asarray(array).ravel())

    class Logged(list):
        def append(self, array):
            frame = sys._getframe(1)
            (label,) = labels[frame.f_lineno]
            record(array, frame, label)
            super().append(array)

        def extend(self, arrays):
            frame = sys._getframe(1)
            for array, label in zip(arrays, labels[frame.f_lineno], strict=True):
                record(array, frame, label)
            super().extend(arrays)

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "values":
                node.value = ast.Call(ast.Name("Logged", ast.Load()), [], [])
            if name == "attr":
                node.value = ast.Call(ast.Name("sample", ast.Load()), [ast.Name("edge", ast.Load()), node.value], [])
    globs = dict(method.__globals__, Logged=Logged, sample=sample)
    exec(compile(ast.fix_missing_locations(tree), "<gn-residual-audit>", "exec"), globs)
    r = globs["residual"](local, x[None, :], state)[0]
    blocks = {}
    for key, arrays in values.items():
        a = np.concatenate(arrays)
        label = key.split(":")[0]
        weight = WEIGHTS.get(label, ())
        if label == "root_regularizer":
            weight = (.15 if local.incumbent else .025,)
        if label == "rotation_regularizer":
            w = np.full(local.lower_count, .036 if local.incumbent else .014)
            w[np.all(local.rotation_ids == [0, 1], axis=1)] = .065
            if not local.incumbent:
                w[local.free_rotations] = .105
            weight = (w * (2 if local.polish else 1)).tolist()
        unweighted = a / weight if len(weight) else None
        blocks[key] = dict(n=len(a), cost=float(a @ a), weighted_rms=float(np.sqrt(np.mean(a**2))),
                           weights=list(weight) or None,
                           unweighted_rms=float(np.sqrt(np.mean(unweighted**2))) if unweighted is not None else None,
                           unweighted_values=unweighted.tolist() if unweighted is not None else None)
    np.testing.assert_allclose(sum(b["cost"] for b in blocks.values()), r @ r, atol=1e-14)
    return blocks, selections, float(r @ r)


def support_margin(proof):
    rows = [r for r in proof["contacts"] if r["role"] == "support" and r["status"] == "pass"]
    groups = [f"{i}:{row['body_part']}" for i, row in enumerate(rows) for _ in row["points_m"]]
    points = [p for row in rows for p in row["points_m"]]
    normals = [n for row in rows for n in row["normals"]]
    com = np.array(proof["support"]["estimated_com_m"])
    angles = np.arange(8) * np.pi / 4
    directions = np.c_[np.cos(angles), np.sin(angles), np.zeros(8)]
    if proof["support"]["status"] != "pass":
        return dict(status=proof["support"]["status"], lower_bound_mm=None, feasible_at_nominal=False)
    lo, hi = 0., .256
    for _ in range(12):
        mid = (lo + hi) / 2
        if all(acceptance.support_equilibrium(com + mid*d, points, normals, groups=groups)["status"] == "pass"
               for d in directions):
            lo = mid
        else:
            hi = mid
    return dict(status="pass", feasible_at_nominal=True, vertex_radius_mm=lo*1000,
                lower_bound_mm=lo*np.cos(np.pi/8)*1000, bracket_vertex_radius_mm=[lo*1000, hi*1000])


def face_records(verifier, vertices, proof):
    faces = verifier.body.faces
    pairs = proof["self_intersection"]["new_pairs"]
    records = {}
    for a, b in pairs:
        first, second = vertices[faces[[a, b]]].astype(float)
        evidence, _ = _crossing(first, second)
        areas = []
        for tri, other in ((first, second), (second, first)):
            normal = _unit_normal(other)
            poly = _footprint(tri, other, normal) if normal is not None else []
            area = .5 * np.linalg.norm(np.cross(poly, np.roll(poly, -1, axis=0)).sum(axis=0)) if len(poly)>2 else 0.
            areas.append(float(area*1e6))
        records[(a, b)] = dict(face_ids=[a, b], vertex_ids=faces[[a,b]].tolist(),
                               segment_ids=verifier.face_labels[[a,b]].tolist(),
                               clipped_area_mm2=areas, **evidence)
    incident = sorted({face for pair in records for face in pair})
    tris = vertices[faces[incident]].astype(float)
    unique_area = (.5e6 * np.linalg.norm(np.cross(tris[:,1]-tris[:,0], tris[:,2]-tris[:,0]),axis=1)).sum()
    return records, dict(unique_involved_face_count=len(incident), involved_face_area_upper_mm2=float(unique_area))


def audit_steps(local, states, body, verifier, target):
    target.mkdir(exist_ok=True)
    rows, first_seen = [], {}
    prior = None
    arrays = {}
    for step, (iteration, x, state, cost) in enumerate(states):
        q, t = (a[0].astype(np.float32) for a in local.unpack(x[None,:]))
        proof = verifier.evaluate(q, t, local.cad, local.contact)
        arrays.update({f"q{step:02d}": q, f"t{step:02d}": t})
        with torch.inference_mode():
            vertices, _ = body(torch.from_numpy(q), torch.from_numpy(t))
        records, area = face_records(verifier, vertices.numpy(), proof)
        for key in records:
            first_seen.setdefault(key, iteration)
        blocks, samples, measured = loss_blocks(local, x, state)
        np.testing.assert_allclose(measured, cost, atol=1e-13)
        margin = support_margin(proof)
        row = dict(step=step, iteration=iteration, cost=cost, checks=proof["checks"], status=proof["status"],
                   self_pair_count=len(records), cad_pair_count=proof["cad"]["surface_pair_count"],
                   cad_inside_body=proof["cad"]["inside_body_vertices"],
                   cad_inside_cad=proof["cad"]["inside_cad_vertices"], ground_min_mm=proof["ground_min_mm"],
                   support=proof["support"], margin=margin, loss=blocks, geometry=area,
                   blocking_pairs=[dict(first_iteration=first_seen[k], **v) for k,v in records.items()])
        if prior:
            prev_row, prev_state, prev_samples, prev_records = prior
            fixed, _, fixed_cost = loss_blocks(local, x, prev_state, fixed_samples=prev_samples)
            row.update(fixed_correspondence_cost=fixed_cost, fixed_correspondence_loss=fixed,
                       worsening=dict(new_blocking_self=bool(records.keys()-prev_records),
                                      more_blocking_self=len(records)>len(prev_records),
                                      more_cad_pairs=row["cad_pair_count"]>prev_row["cad_pair_count"],
                                      cad_containment_increase=any(row[k]>prev_row[k] for k in ("cad_inside_body","cad_inside_cad")),
                                      ground_penetration_increase=(row["ground_min_mm"] < -1e-4 and
                                                                  row["ground_min_mm"] < prev_row["ground_min_mm"]-.125),
                                      full_pass_lost=prev_row["status"]=="pass" and row["status"]!="pass",
                                      support_lost=prev_row["checks"]["support"]=="pass" and proof["checks"]["support"]!="pass",
                                      contact_lost=prev_row["checks"]["contacts"]=="pass" and proof["checks"]["contacts"]!="pass",
                                      margin_lower=(margin["lower_bound_mm"] is not None and
                                                    prev_row["margin"]["lower_bound_mm"] is not None and
                                                    margin["lower_bound_mm"] < prev_row["margin"]["lower_bound_mm"]-.125)))
        prior = (row, state, samples, records.keys())
        rows.append(row)
        write(target / f"certificate-{step:02d}.json", proof)
    np.savez(target / "iterates.npz", **arrays)
    write(target / "steps.json", rows)
    return dict(accepted_steps=len(rows)-1, initial=rows[0], terminal=rows[-1],
                worsening_counts=dict(Counter(k for r in rows[1:] for k,v in r["worsening"].items() if v)),
                worsening_any=sum(any(r["worsening"].values()) for r in rows[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive, snapshot = args.archived.resolve(), args.snapshot.resolve()
    old = archive / "diagnostics" / "gn-replay"
    lock = read(old / "replay.lock.json")
    original = archive.parents[2]
    for path, expected in lock["inputs_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Historical input hash mismatch: {path}")
    checked = {}
    for path, expected in lock["code_sha256"].items():
        source = Path(path)
        if source.is_relative_to(original / "research") or source.is_relative_to(original / "code"):
            source = snapshot / source.relative_to(original)
        data = source.read_bytes()
        lf = data.replace(b"\r\n", b"\n")
        candidates = (data, lf, lf.replace(b"\n", b"\r\n"))
        variant = next((b for b in candidates if hashlib.sha256(b).hexdigest() == expected), None)
        if variant is not None and variant != data:
            if not source.is_relative_to(snapshot):
                raise ValueError("Normalization is restricted to the new audit snapshot.")
            source.write_bytes(variant)
        if digest(source) != expected:
            raise ValueError(f"Historical source hash mismatch: {source}")
        checked[path] = str(source)
    sys.path.insert(0, str(archive / "diagnostics"))
    import chair_witness_gn_replay as legacy

    plan = read(archive / "protocol.lock.json")
    witness = archive / "diagnostics" / "physical-witness"
    opt = solver.SolverConfig(max_starts=1, **plan["solver_config"])
    legacy._configure_threads()
    out = args.output.resolve()
    out.mkdir()
    write(out / "input-lock.json", dict(historical=lock, mapped_code=checked, audit_sha256=digest(__file__),
                                        trial_margin_delta_mm=.125, cost_acceptance_delta=1e-9))
    archived = {r["cad_id"]: r for r in read(old / "summary.json")["chairs"]}
    for job in plan["jobs"]:
        chair = job["job"]["cad_id"]
        call, proposal = legacy.free_slot(job)
        capture = {}
        refine = solver._refine

        def observe(local, config):
            result, states = capture_refine(refine, local, config)
            capture.update(local=local, states=states)
            return result

        folder = out / chair
        with patch.object(solver, "_refine", observe):
            result = legacy.run_slot(job, call, proposal, Path(plan["model"]), opt,
                                     witness / chair / "witness.npz", witness / chair / "witness.cert.json", folder)
        previous = archived[chair]
        if result["gn"] != previous["gn"]:
            raise ValueError(f"Historical GN trace changed for {chair}")
        for name in ("pre-GN", "post-GN"):
            for a,b in zip(legacy.load_shape_pose(folder / f"{name}.npz"),
                           legacy.load_shape_pose(old / chair / f"{name}.npz"), strict=True):
                np.testing.assert_array_equal(a,b)
            for key in ("checks", "cad_pairs", "inside_body", "inside_cad", "blocking_self_pairs"):
                assert result["stages"][name][key] == previous["stages"][name][key], (chair,name,key)
        body = legacy.ShapeBodyModel(Path(plan["model"]), np.asarray(job["job"]["betas"],dtype=np.float32))
        verifier = legacy.StaticVerifier(body, allow_joint_folds=True, allow_intrinsic_toes=True,
                                         allow_thigh_contacts=opt.allow_thigh_touch)
        audit = audit_steps(capture["local"], capture["states"], body, verifier, folder)
        write(folder / "summary.json", dict(replay=result, **audit))
        print(chair, audit["accepted_steps"], audit["worsening_counts"], flush=True)


if __name__ == "__main__":
    main()
