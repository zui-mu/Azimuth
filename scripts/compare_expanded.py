"""Compare two expanded inference outputs with strict array/checks/CLI rules.

Reports container metadata separately from unpacked array identities; never uses
only overall NPZ file SHA-256 as equivalence. No tolerance loosening.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

REQUIRED_POSE_FIELDS = [
    "global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose",
    "left_hand_pose", "right_hand_pose", "transl", "betas", "expression",
    "model_to_chair", "use_pca", "flat_hand_mean",
]
REQUIRED_MESH_FIELDS = ["vertices", "faces", "joints_m"]
DISCRETE_CHECK_FIELDS = ["method", "collision_free", "seat_supported"]


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(p.read_bytes())


def zip_metadata(path: Path) -> dict:
    if not path.exists():
        return {"exists": False}
    meta = []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            meta.append({
                "filename": info.filename,
                "compress_type": info.compress_type,
                "file_size": info.file_size,
                "compress_size": info.compress_size,
                "CRC": info.CRC,
                "date_time": list(info.date_time),
            })
    return {"exists": True, "container_sha256": sha_file(path), "members": meta}


def compare_array(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    result = {
        "name": name,
        "a_shape": list(a.shape),
        "b_shape": list(b.shape),
        "a_dtype": str(a.dtype),
        "b_dtype": str(b.dtype),
        "shape_equal": a.shape == b.shape,
        "dtype_equal": a.dtype == b.dtype,
        "a_sha256": sha_bytes(np.ascontiguousarray(a).tobytes()),
        "b_sha256": sha_bytes(np.ascontiguousarray(b).tobytes()),
        "finite_a": bool(np.isfinite(a).all()) if np.issubdtype(a.dtype, np.number) else None,
        "finite_b": bool(np.isfinite(b).all()) if np.issubdtype(b.dtype, np.number) else None,
    }
    result["bytes_equal"] = result["a_sha256"] == result["b_sha256"] and result["shape_equal"] and result["dtype_equal"]
    if a.shape == b.shape:
        result["values_equal"] = bool(np.array_equal(a, b))
        if np.issubdtype(a.dtype, np.number) or np.issubdtype(a.dtype, np.bool_):
            if a.size == 0:
                max_abs = 0.0
                max_rel = 0.0
            else:
                af = a.astype(np.float64)
                bf = b.astype(np.float64)
                diff = np.abs(af - bf)
                max_abs = float(np.nanmax(diff))
                denom = np.maximum(np.abs(af), 1e-30)
                max_rel = float(np.nanmax(diff / denom)) if a.size else 0.0
        else:
            max_abs = None
            max_rel = None
    else:
        result["values_equal"] = False
        max_abs = None
        max_rel = None
    result["max_abs_diff"] = max_abs
    result["max_rel_diff"] = max_rel
    result["exact"] = bool(result["shape_equal"] and result["dtype_equal"] and result["bytes_equal"] and result["values_equal"])
    return result


def compare_npz(a_path: Path, b_path: Path, required_fields: list[str]) -> dict:
    result = {
        "a_exists": a_path.exists(),
        "b_exists": b_path.exists(),
        "container": {"a": zip_metadata(a_path), "b": zip_metadata(b_path)},
        "arrays": {},
        "missing_fields": [],
        "extra_fields": [],
        "all_required_present": True,
        "all_exact": True,
    }
    if not (a_path.exists() and b_path.exists()):
        result["all_required_present"] = False
        result["all_exact"] = False
        return result
    with np.load(a_path, allow_pickle=False) as za, np.load(b_path, allow_pickle=False) as zb:
        ka, kb = set(za.files), set(zb.files)
        missing = sorted(ka - kb)
        extra = sorted(kb - ka)
        result["missing_fields"] = missing
        result["extra_fields"] = extra
        result["a_fields"] = sorted(ka)
        result["b_fields"] = sorted(kb)
        for req in required_fields:
            if req not in ka or req not in kb:
                result["all_required_present"] = False
                result.setdefault("missing_required_fields", []).append(req)
        for name in sorted(ka | kb):
            if name in ka and name in kb:
                cmp = compare_array(name, za[name], zb[name])
            else:
                cmp = {"name": name, "exact": False, "missing_on_one_side": True}
            result["arrays"][name] = cmp
            if not cmp.get("exact"):
                result["all_exact"] = False
    if missing or extra:
        result["all_exact"] = False
    return result


def compare_json(a, b, path="") -> dict:
    out = {"path": path, "equal": True, "differences": []}
    if type(a) is not type(b):
        out["equal"] = False
        out["differences"].append({"path": path, "kind": "type", "a_type": type(a).__name__, "b_type": type(b).__name__})
        return out
    if isinstance(a, dict):
        ka, kb = set(a), set(b)
        if ka != kb:
            out["equal"] = False
            out["differences"].append({"path": path, "kind": "keys", "only_a": sorted(ka - kb, key=str), "only_b": sorted(kb - ka, key=str)})
        for k in sorted(ka & kb, key=str):
            sub = compare_json(a[k], b[k], f"{path}.{k}")
            if not sub["equal"]:
                out["equal"] = False
                out["differences"].extend(sub["differences"])
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            out["equal"] = False
            out["differences"].append({"path": path, "kind": "length", "a": len(a), "b": len(b)})
        for i, (x, y) in enumerate(zip(a, b)):
            sub = compare_json(x, y, f"{path}[{i}]")
            if not sub["equal"]:
                out["equal"] = False
                out["differences"].extend(sub["differences"])
        if len(a) != len(b):
            for i in range(min(len(a), len(b)), max(len(a), len(b))):
                out["differences"].append({"path": f"{path}[{i}]", "kind": "missing_item"})
        return out
    if isinstance(a, float) or isinstance(b, float):
        if a == b:
            return out
        out["equal"] = False
        diff = abs(float(a) - float(b)) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        out["differences"].append({"path": path, "kind": "float", "a": a, "b": b, "abs_diff": diff})
        return out
    if a != b:
        out["equal"] = False
        out["differences"].append({"path": path, "kind": "value", "a": a, "b": b})
    return out


def compare_intermediates(a_dir: Path, b_dir: Path) -> dict:
    result = {"provided": False, "all_exact": None, "arrays": {}, "meta": None}
    a_npz, b_npz = a_dir / "intermediates.npz", b_dir / "intermediates.npz"
    a_meta, b_meta = a_dir / "intermediates.json", b_dir / "intermediates.json"
    if not a_meta.exists() or not b_meta.exists():
        return result
    result["provided"] = True
    ja = json.loads(a_meta.read_text(encoding="utf-8"))
    jb = json.loads(b_meta.read_text(encoding="utf-8"))
    meta_cmp = compare_json(ja.get("capture_meta", {}), jb.get("capture_meta", {}), "capture_meta")
    result["meta"] = {"equal": meta_cmp["equal"], "differences": meta_cmp["differences"][:50]}
    if a_npz.exists() and b_npz.exists():
        with np.load(a_npz, allow_pickle=False) as za, np.load(b_npz, allow_pickle=False) as zb:
            keys = sorted(set(za.files) | set(zb.files))
            all_exact = True
            for k in keys:
                if k in za.files and k in zb.files:
                    cmp = compare_array(k, za[k], zb[k])
                else:
                    cmp = {"name": k, "exact": False, "missing_on_one_side": True}
                result["arrays"][k] = cmp
                if not cmp.get("exact"):
                    all_exact = False
            result["all_exact"] = all_exact and meta_cmp["equal"]
    else:
        result["all_exact"] = False
    return result


def compare_run_metadata(a_run: dict | None, b_run: dict | None) -> dict:
    if not a_run or not b_run:
        return {"provided": False}
    def stdout_of(run):
        if isinstance(run.get("stdout_text"), str):
            return run["stdout_text"]
        p = run.get("stdout")
        if isinstance(p, str) and Path(p).exists():
            return Path(p).read_text(encoding="utf-8", errors="replace")
        return None
    a_out, b_out = stdout_of(a_run), stdout_of(b_run)
    result = {
        "provided": True,
        "exit_code": {"a": a_run.get("exit_code"), "b": b_run.get("exit_code"), "equal": a_run.get("exit_code") == b_run.get("exit_code")},
        "stdout_equal": a_out == b_out,
        "a_stdout_present": a_out is not None,
        "b_stdout_present": b_out is not None,
        "case_path_equal": a_run.get("case") == b_run.get("case"),
    }
    result["all_equal"] = bool(result["exit_code"]["equal"] and result["stdout_equal"] and result["a_stdout_present"] and result["b_stdout_present"])
    return result


def compare_case_inputs(a_case: Path | None, b_case: Path | None) -> dict:
    if not a_case or not b_case:
        return {"provided": False}
    def manifest(d: Path):
        cameras = d / "cameras.json"
        data = json.loads(cameras.read_text(encoding="utf-8")) if cameras.exists() else None
        files = []
        if data:
            files.append({"path": "cameras.json", "sha256": sha_file(cameras)})
            for c in data:
                img = c.get("image")
                if isinstance(img, str):
                    p = d / img
                    files.append({"path": img, "sha256": sha_file(p) if p.exists() else None})
        return {"camera_ids": [c.get("id") for c in data] if isinstance(data, list) else None, "camera_order": [c.get("id") for c in data] if isinstance(data, list) else None, "files": files, "cameras_sha256": sha_file(cameras) if cameras.exists() else None}
    ma, mb = manifest(a_case), manifest(b_case)
    out = {"provided": True, "a": ma, "b": mb, "equal": ma == mb}
    return out


def compare_outputs(a_dir: Path, b_dir: Path, a_run: dict | None = None, b_run: dict | None = None,
                    a_case: Path | None = None, b_case: Path | None = None,
                    a_intermediate_dir: Path | None = None, b_intermediate_dir: Path | None = None) -> dict:
    pose = compare_npz(a_dir / "pose.npz", b_dir / "pose.npz", REQUIRED_POSE_FIELDS)
    mesh = compare_npz(a_dir / "mesh.npz", b_dir / "mesh.npz", REQUIRED_MESH_FIELDS)
    checks_a_path, checks_b_path = a_dir / "checks.json", b_dir / "checks.json"
    checks_a = json.loads(checks_a_path.read_text(encoding="utf-8")) if checks_a_path.exists() else None
    checks_b = json.loads(checks_b_path.read_text(encoding="utf-8")) if checks_b_path.exists() else None
    checks_cmp = compare_json(checks_a, checks_b, "checks")
    discrete = {k: {"a": checks_a.get(k) if isinstance(checks_a, dict) else None, "b": checks_b.get(k) if isinstance(checks_b, dict) else None, "equal": (isinstance(checks_a, dict) and isinstance(checks_b, dict) and checks_a.get(k) == checks_b.get(k))} for k in DISCRETE_CHECK_FIELDS}
    result = {
        "pose": pose,
        "mesh": mesh,
        "checks": {"equal": checks_cmp["equal"], "differences": checks_cmp["differences"], "discrete": discrete, "a": checks_a, "b": checks_b},
        "run": compare_run_metadata(a_run, b_run),
        "input": compare_case_inputs(a_case, b_case),
        "intermediate": compare_intermediates(a_intermediate_dir, b_intermediate_dir) if a_intermediate_dir and b_intermediate_dir else {"provided": False},
    }
    result["arrays_exact"] = bool(pose["all_exact"] and mesh["all_exact"])
    result["checks_exact"] = bool(checks_cmp["equal"] and all(v["equal"] for v in discrete.values()))
    result["run_exact"] = result["run"].get("all_equal", True)
    result["input_exact"] = result["input"].get("equal", True)
    result["intermediate_exact"] = result["intermediate"].get("all_exact") if result["intermediate"].get("provided") else None
    result["all_required_exact"] = bool(result["arrays_exact"] and result["checks_exact"] and result["run_exact"] and result["input_exact"] and (result["intermediate_exact"] in (None, True)))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="output directory A")
    parser.add_argument("--b", type=Path, required=True, help="output directory B")
    parser.add_argument("--a-run-result", type=Path)
    parser.add_argument("--b-run-result", type=Path)
    parser.add_argument("--a-case", type=Path)
    parser.add_argument("--b-case", type=Path)
    parser.add_argument("--a-intermediate-dir", type=Path)
    parser.add_argument("--b-intermediate-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--label", default="")
    args = parser.parse_args(argv)
    a_run = json.loads(args.a_run_result.read_text(encoding="utf-8")) if args.a_run_result and args.a_run_result.exists() else None
    b_run = json.loads(args.b_run_result.read_text(encoding="utf-8")) if args.b_run_result and args.b_run_result.exists() else None
    result = compare_outputs(args.a, args.b, a_run, b_run, args.a_case, args.b_case, args.a_intermediate_dir, args.b_intermediate_dir)
    if args.label:
        result["label"] = args.label
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "label": args.label,
        "arrays_exact": result["arrays_exact"],
        "checks_exact": result["checks_exact"],
        "run_exact": result["run_exact"],
        "input_exact": result["input_exact"],
        "intermediate_exact": result["intermediate_exact"],
        "all_required_exact": result["all_required_exact"],
    }, ensure_ascii=False))
    return 0 if result["all_required_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
