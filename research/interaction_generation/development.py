"""Rebuild the authored, independent Node A witnesses and measure all outcomes."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .acceptance import StaticVerifier
from .body import ShapeBodyModel, load_shape_pose, save_shape_pose
from .geometry import OriginalMesh


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _made_cases(model_path):
    from .witness_sit_squat import make_witnesses as sit_squat
    from .witness_table import make_witnesses as table
    return [*sit_squat(model_path), *table(model_path)]


def _variants(family, neutral, q, t, body):
    """One frozen mutation of each matched positive and a separate pose-quality control."""
    shift = {"chair": (.0, .10, .0) if neutral else (.0, -.025, .0),
             "bench": (-.90, .0, .0) if neutral else (.0, -.03, .0),
             "table": (.0, .0, .0) if neutral else (-1.20, .0, .0)}
    negatives = {
        "chair": ("airborne", "contacts") if neutral else ("seat_penetration", "cad"),
        "bench": ("off_bench", "contacts") if neutral else ("bench_penetration", "cad"),
        "table": ("curled_fingers", "cad") if neutral else ("missing_table", "contacts"),
    }
    name, expected = negatives[family]
    q_mut = q.copy()
    if family == "table" and neutral:
        q_mut[25:] = body.hand_mean.numpy()
    yield name, q_mut, t + np.asarray(shift[family], dtype=np.float32), {"status":"fail", expected:"fail"}
    if family == "bench" and not neutral:
        uncomfortable = q.copy()
        uncomfortable[20] = [np.deg2rad(-93), 0, 0]
        yield "wrist_twist", uncomfortable, t, {
            "status":"fail", "geometry":"pass", "contacts":"pass", "support":"pass", "naturalness":"fail"}


def _family(regions):
    for room, region in (("chair", "seat"), ("bench", "bench_top"), ("table", "table_top")):
        if region in regions:
            return room
    raise ValueError(f"Unknown development CAD regions {regions.keys()}")


def _write_cad(directory, family, cad):
    path = directory / f"{family}.obj"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for v in cad.vertices:
            stream.write("v " + " ".join(map(str, v)) + "\n")
        for f in cad.faces:
            stream.write("f " + " ".join(map(str, f + 1)) + "\n")
    return dict(file=path.name, file_sha256=digest(path), mesh_sha256=cad.sha256,
                vertices=len(cad.vertices), triangle_count=len(cad.faces), regions=cad.regions,
                unit="m", frame="furniture", ground_m=0.)


def evaluate_development(model_path, output):
    output.mkdir(parents=True, exist_ok=False)
    model_path = model_path.resolve()
    start = perf_counter()
    sources = _made_cases(model_path)
    assert len(sources) == 6 and len({row[0] for row in sources}) == 6
    verifiers, cad_by_name, cad_receipts, inputs, results = {}, {}, {}, [], []
    for case_id, q, t, beta, v, f, regions, contacts in sources:
        family = _family(regions)
        beta = tuple(map(float, beta))
        neutral = not any(beta)
        if beta not in verifiers:
            verifiers[beta] = StaticVerifier(ShapeBodyModel(model_path, beta))
        checker = verifiers[beta]
        if family not in cad_by_name:
            cad_by_name[family] = OriginalMesh(v, f, regions)
            cad_receipts[family] = _write_cad(output, family, cad_by_name[family])
        cad = cad_by_name[family]
        assert np.array_equal(v, cad.vertices) and np.array_equal(f, cad.faces)
        assert cad.regions == {key:tuple(value) for key,value in regions.items()}
        assert cad.closed, family

        variants = [("positive", q, t, {"status":"pass", "cad":"pass", "geometry":"pass",
                                       "contacts":"pass", "support":"pass", "naturalness":"pass"})]
        variants.extend(_variants(family, neutral, q, t, checker.body))
        for name, posed, translated, expected in variants:
            identifier = case_id if name == "positive" else f"{case_id}__{name}"
            pose_path = output / f"{identifier}.npz"
            save_shape_pose(pose_path, posed, translated, beta)
            restored_q, restored_t, restored_beta = load_shape_pose(pose_path)
            assert np.array_equal(restored_q, np.asarray(posed, dtype=np.float32))
            assert np.array_equal(restored_t, np.asarray(translated, dtype=np.float32))
            assert np.array_equal(restored_beta, np.asarray(beta, dtype=np.float32))
            inputs.append(dict(id=identifier, family=family, betas=beta, fixture=name,
                               contacts=contacts, pose=pose_path.name, pose_sha256=digest(pose_path),
                               expected=expected))
    write_json(output/"inputs.json", dict(model_sha256=digest(model_path), cad=cad_receipts, fixtures=inputs))
    for case in inputs:
        q, t, _ = load_shape_pose(output / case["pose"])
        result = verifiers[tuple(case["betas"])].evaluate(q, t, cad_by_name[case["family"]], case["contacts"])
        actual = dict(status=result["status"], cad=result["cad"]["status"], **result["checks"])
        matched = all(actual[key] == want for key, want in case["expected"].items())
        results.append(dict(id=case["id"], family=case["family"], fixture=case["fixture"],
                            matched=matched, expected=case["expected"], **result))
        print(case["id"], actual, "match", matched, flush=True)
    write_json(output/"results.json", dict(rows=results, elapsed_s=perf_counter()-start,
                                           all_matched=all(r["matched"] for r in results),
                                           denominators=dict(Counter(
                                               r["fixture"] if r["fixture"] in {"positive","wrist_twist"}
                                               else "negative" for r in results))))
    return all(r["matched"] for r in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smplx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    return 0 if evaluate_development(args.smplx, args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
