"""Dynamic tracer for the R3-B standalone src/azimuth expanded runtime.

Launches the unchanged new CLI in a separate process and records module origins,
project function calls, relevant file opens, torch.load events, key intermediate
values and asset loading counts. Does not modify the new runtime source.
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import hashlib
import json
import os
import runpy
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(path):
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def is_under(path_str, root_str):
    return path_str == root_str or path_str.startswith(root_str + os.sep)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--entry-module", default=None)
    parser.add_argument("--entry-script", type=Path, default=None)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, default=None)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--stage", default="R4-A")
    parser.add_argument("--comparison-profile", default="C6")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    if args.entry_script is not None and args.entry_module is not None:
        raise SystemExit("provide only one of --entry-module or --entry-script")
    if args.entry_script is None and args.entry_module is None:
        args.entry_module = "azimuth.cli.expanded"
    if args.entry_script is not None:
        args.entry_script = args.entry_script.resolve()
        if not args.entry_script.is_file():
            raise SystemExit(f"entry script missing: {args.entry_script}")

    project_root = args.project_root.resolve()
    trace_dir = args.trace_dir.resolve()
    trace_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = trace_dir / "stdout.txt"
    stderr_path = trace_dir / "stderr.txt"
    case_root = args.case.resolve()
    dest_root = args.destination.resolve()
    asset_root = args.asset_root.resolve()
    project_str = norm(project_root)
    case_str = norm(case_root)
    dest_str = norm(dest_root)
    asset_str = norm(asset_root)

    # Clean sys.path: only project src + external site-packages; no historical code or worktree root.
    root_prefix = norm(Path(__file__).resolve().parents[1])
    script_dir = norm(Path(__file__).resolve().parent)
    site_paths = []
    for p in sys.path:
        if not p:
            continue
        ap = norm(p)
        if ap == root_prefix or ap.startswith(root_prefix + os.sep) or ap == script_dir:
            continue
        site_paths.append(p)
    src_root = project_root / "src"
    sys.path[:] = [str(src_root)] + [p for p in site_paths if norm(p) != norm(src_root)]

    # Pre-import torch before enabling profiler/audit hook; numerical behavior verified by B/C equality.
    import torch as _torch_preloaded  # noqa: F401

    state = {
        "logging": True,
        "start": time.perf_counter(),
        "active": {},
        "code_cache": {},
        "calls": defaultdict(lambda: {"count": 0, "seconds": 0.0, "module": "", "file": "", "qualname": "", "lineno": 0, "callers": Counter()}),
        "captures": defaultdict(list),
        "array_store": {},
        "meta": {},
        "object_ids": [],
        "key_events": [],
        "file_events": [],
        "weight_loads": [],
        "import_events": [],
        "external_imports": [],
        "leaks": [],
        "current_key": None,
        "project_stack": [],
    }

    capture_rules = {
        ("src/azimuth/perception/images.py", "frames"): {"ret": "snapshot"},
        ("src/azimuth/perception/images.py", "normalize"): {"ret": "snapshot"},
        ("src/azimuth/perception/images.py", "observations"): {"ret": "snapshot"},
        ("src/azimuth/pipeline/expanded_inference.py", "encode_tokens"): {"ret": "snapshot", "locals": ["visual", "maps", "confidence", "camera", "upper", "lower", "crop_camera"]},
        ("src/azimuth/perception/lower_body.py", "encode_lower"): {"ret": "snapshot"},
        ("src/azimuth/refinement/refiner.py", "Refiner.measure"): {"ret": "snapshot"},
        ("src/azimuth/refinement/refiner.py", "Refiner.optimize"): {"ret": "snapshot"},
        ("src/azimuth/refinement/refiner.py", "Refiner.refine"): {"ret": "snapshot"},
        ("src/azimuth/refinement/observations.py", "image_evidence"): {"ret": "snapshot"},
        ("src/azimuth/refinement/observations.py", "image_scores"): {"ret": "snapshot"},
        ("src/azimuth/verification/rules.py", "clear"): {"ret": "primitive"},
        ("src/azimuth/verification/rules.py", "seat_gap"): {"ret": "primitive"},
        ("src/azimuth/verification/rules.py", "within_motion_budget"): {"ret": "primitive"},
        ("src/azimuth/reconstruction/decoding.py", "decode"): {"ret": "snapshot", "locals": ["normal"]},
        ("src/azimuth/reconstruction/full_body_net.py", "FullBodyNet.forward"): {"ret": "snapshot"},
        ("src/azimuth/reconstruction/model_loading.py", "load_geometry_model"): {"ret": "snapshot"},
        ("src/azimuth/reconstruction/model_loading.py", "load_expanded_checkpoint"): {"ret": "snapshot"},
        ("src/azimuth/pipeline/expanded_selection.py", "source_model"): {"ret": "snapshot"},
        ("src/azimuth/pipeline/expanded_selection.py", "load_model"): {"ret": "snapshot"},
        ("src/azimuth/pipeline/expanded_inference.py", "predict_case"): {"ret": "snapshot", "locals": ["records", "q", "t", "tokens", "checks"]},
        ("src/azimuth/perception/locators.py", "load_locator"): {"ret": "snapshot"},
        ("src/azimuth/perception/locators.py", "load_pose_weights"): {"ret": "snapshot"},
    }

    def summarize_primitive(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return {"type": type(value).__name__, "id": id(value)}

    def snapshot(value, label):
        arrays = state["array_store"]
        def snap(item, name_key):
            if hasattr(item, "detach") and hasattr(item, "cpu") and hasattr(item, "numpy"):
                try:
                    arr = np.ascontiguousarray(item.detach().cpu().numpy()).copy()
                    key = f"{label}.{name_key}"
                    n = 1
                    base_key = key
                    while key in arrays:
                        key = f"{base_key}_{n}"
                        n += 1
                    arrays[key] = arr
                    return {"kind": "array", "array_key": key, "shape": list(arr.shape), "dtype": str(arr.dtype),
                            "sha256": sha_bytes(arr.tobytes()), "nan_count": int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0}
                except Exception as exc:
                    return {"kind": "tensor_error", "error": str(exc)}
            if isinstance(item, np.ndarray):
                arr = np.ascontiguousarray(item).copy()
                key = f"{label}.{name_key}"
                n = 1
                base_key = key
                while key in arrays:
                    key = f"{base_key}_{n}"
                    n += 1
                arrays[key] = arr
                return {"kind": "array", "array_key": key, "shape": list(arr.shape), "dtype": str(arr.dtype),
                        "sha256": sha_bytes(arr.tobytes()), "nan_count": int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0}
            if isinstance(item, dict):
                return {str(k): snap(v, f"{name_key}.{k}") for k, v in sorted(item.items(), key=lambda kv: str(kv[0]))}
            if isinstance(item, (list, tuple)):
                return [snap(v, f"{name_key}.{i}") for i, v in enumerate(item)]
            if isinstance(item, Path):
                return str(item)
            if isinstance(item, (str, int, float, bool)) or item is None:
                return item
            cls = type(item)
            attrs = {}
            for attr in ("camera", "ids", "pixels", "weights", "mean", "scale", "fixed"):
                if hasattr(item, attr):
                    attrs[attr] = snap(getattr(item, attr), f"{name_key}.{attr}")
            info = {"kind": "object", "type": cls.__module__ + "." + cls.__name__, "id": id(item)}
            if attrs:
                info["attrs"] = attrs
            state["object_ids"].append({"label": label, "type": cls.__module__ + "." + cls.__name__, "id": id(item)})
            return info
        return snap(value, "return")

    def record_capture(rel, qualname, idx, frame, dt, arg, rule):
        base_key = f"{rel}::{qualname}"
        label = f"{base_key}.{idx}.ret"
        entry = {"call_index": idx, "seconds": dt, "value": None}
        state["captures"][base_key].append(entry)
        try:
            if rule.get("locals"):
                loc = {}
                for lname in rule["locals"]:
                    if lname in frame.f_locals:
                        local_label = f"{base_key}.{idx}.local.{lname}"
                        result = snapshot(frame.f_locals[lname], local_label)
                        state["meta"][local_label] = result
                        loc[lname] = result
                entry["locals"] = loc
            if rule.get("ret") == "primitive":
                entry["value"] = summarize_primitive(arg)
            else:
                result = snapshot(arg, label)
                state["meta"][label] = result
                entry["value"] = result
        except Exception as exc:
            entry["capture_error"] = str(exc)

    def profile_callback(frame, event, arg):
        if not state["logging"]:
            return
        code = frame.f_code
        info = state["code_cache"].get(code)
        if info is None:
            ap = os.path.abspath(code.co_filename)
            if is_under(norm(ap), project_str) and ap.endswith(".py"):
                rel = os.path.relpath(ap, str(project_root)).replace("\\", "/")
                info = (rel, code.co_qualname, code.co_firstlineno)
            else:
                info = False
            state["code_cache"][code] = info
        if not info:
            return
        rel, qualname, lineno = info
        key = (rel, qualname, lineno)
        fid = id(frame)
        if event == "call":
            t = time.perf_counter()
            rec = state["calls"][key]
            rec["count"] += 1
            rec["module"] = frame.f_globals.get("__name__", "")
            rec["file"] = rel
            rec["qualname"] = qualname
            rec["lineno"] = lineno
            caller = frame.f_back
            parent = None
            while caller is not None:
                cid = id(caller)
                if cid in state["active"]:
                    parent = state["active"][cid][0]
                    break
                caller = caller.f_back
            if parent is not None:
                rec["callers"][parent] += 1
            state["active"][fid] = (key, t, parent)
            state["project_stack"].append((fid, info))
            state["current_key"] = {"file": rel, "qualname": qualname, "line": lineno}
        elif event == "return":
            active = state["active"].pop(fid, None)
            if active is None:
                return
            key0, t0, parent = active
            dt = time.perf_counter() - t0
            state["calls"][key0]["seconds"] += dt
            rule = capture_rules.get((rel, qualname))
            if rule is not None:
                base_key = f"{rel}::{qualname}"
                idx = len(state["captures"][base_key])
                record_capture(rel, qualname, idx, frame, dt, arg, rule)
            for i in range(len(state["project_stack"]) - 1, -1, -1):
                if state["project_stack"][i][0] == fid:
                    state["project_stack"].pop(i)
                    break
            if state["project_stack"]:
                prev = state["project_stack"][-1][1]
                state["current_key"] = {"file": prev[0], "qualname": prev[1], "line": prev[2]}
            else:
                state["current_key"] = None

    torch_mod = sys.modules["torch"]
    orig_load = torch_mod.load

    def wrapped_load(*a, **kw):
        t0 = time.perf_counter()
        path = a[0] if a else kw.get("f")
        caller = state["current_key"]
        rec = {"t": time.perf_counter() - state["start"], "path": os.fspath(path) if isinstance(path, (str, os.PathLike)) else str(path),
               "caller": caller, "args_len": len(a), "kwargs": sorted(kw.keys())}
        result = orig_load(*a, **kw)
        rec["seconds"] = time.perf_counter() - t0
        rec["return_type"] = type(result).__name__
        if isinstance(result, dict):
            rec["return_keys"] = sorted(str(k) for k in result.keys())
        state["weight_loads"].append(rec)
        return result
    torch_mod.load = wrapped_load

    orig_import = builtins.__import__

    def traced_import(name, globals=None, locals=None, fromlist=(), level=0):
        caller_file = None
        if globals and globals.get("__file__"):
            try:
                cf = norm(globals["__file__"])
                if is_under(cf, project_str):
                    caller_file = os.path.relpath(cf, str(project_root)).replace("\\", "/")
            except Exception:
                caller_file = None
        before = set(sys.modules) if caller_file else None
        module = orig_import(name, globals, locals, fromlist, level)
        if caller_file and state["logging"]:
            after = set(sys.modules)
            requested = name if not level else "." * level + (name or "")
            for mname in after - (before or set()):
                mod = sys.modules.get(mname)
                mf = getattr(mod, "__file__", None)
                if not mf or not os.path.isabs(mf):
                    continue
                try:
                    ap = norm(mf)
                except Exception:
                    continue
                if is_under(ap, project_str) and ap.endswith(".py"):
                    state["import_events"].append({"t": time.perf_counter() - state["start"], "module": mname,
                        "file": os.path.relpath(ap, str(project_root)).replace("\\", "/"), "importer_file": caller_file,
                        "level": level, "requested": requested})
                elif ap.endswith(".py") and "site-packages" not in ap:
                    py_prefixes = (norm(sys.prefix), norm(getattr(sys, "base_prefix", sys.prefix)))
                    if not any(is_under(ap, prefix) for prefix in py_prefixes):
                        ext_rec = {"t": time.perf_counter() - state["start"], "module": mname, "file": ap,
                                   "importer_file": caller_file, "requested": requested}
                        state["external_imports"].append(ext_rec)
                        state["leaks"].append({"kind": "external_source_import", **ext_rec})
        return module
    builtins.__import__ = traced_import

    def audit(event, event_args):
        if not state["logging"] or event != "open":
            return
        path_arg = event_args[0] if event_args else None
        if path_arg is None or isinstance(path_arg, int):
            return
        try:
            raw = os.fspath(path_arg)
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            ap = norm(raw)
        except Exception:
            return
        interesting = is_under(ap, project_str) or is_under(ap, case_str) or is_under(ap, dest_str)
        ext = os.path.splitext(ap)[1].lower()
        if not interesting:
            if ext in (".pt", ".npz", ".onnx", ".pkl", ".pth", ".json", ".png", ".blend", ".obj"):
                if "site-packages" not in ap and "conda" not in ap and "python" not in os.path.basename(ap).lower():
                    interesting = True
            elif ext == ".py":
                py_prefixes = (norm(sys.prefix), norm(getattr(sys, "base_prefix", sys.prefix)))
                if not any(is_under(ap, prefix) for prefix in py_prefixes) and "site-packages" not in ap:
                    interesting = True
        if not interesting:
            return
        if ap.endswith((".pyc", ".pyo")) or "__pycache__" in ap or "/site-packages/" in ap or "\\site-packages\\" in ap:
            return
        mode = event_args[1] if len(event_args) > 1 else ""
        flags = event_args[2] if len(event_args) > 2 else 0
        mode_s = mode if isinstance(mode, str) else ""
        reading = any(ch in mode_s for ch in "r+") or (not mode_s and (flags & os.O_WRONLY) == 0)
        if is_under(ap, dest_str):
            category, rel = "output", os.path.relpath(ap, str(dest_root)).replace("\\", "/")
        elif is_under(ap, case_str):
            category, rel = "case", os.path.relpath(ap, str(case_root)).replace("\\", "/")
        elif is_under(ap, project_str):
            rel = os.path.relpath(ap, str(project_root)).replace("\\", "/")
            if rel.startswith("inputs/"):
                category = "case"
            elif ap.endswith(".py"):
                category = "source"
            elif rel.startswith("assets/") or ext in (".pt", ".json", ".npz", ".onnx", ".obj", ".blend"):
                category = "asset"
            else:
                category = "runtime_other"
        else:
            category, rel = "outside", ap
        rec = {"t": time.perf_counter() - state["start"], "event": "open", "path": ap, "relative": rel, "category": category,
               "mode": mode_s, "reading": bool(reading), "caller_function": state["current_key"]}
        state["file_events"].append(rec)
        is_write_output = is_under(ap, dest_str)
        is_data_read = bool(reading) and category not in ("source", "output") and not ap.endswith(".py")
        lower = ap.lower()
        if not is_write_output and is_data_read and any(tok in lower for tok in ("/reference/", "\\reference\\", "pose.npz", "mesh.npz", "label", "scoring", "ground_truth")):
            state["leaks"].append({"kind": "suspicious_reference_or_label_read", **rec})
        if category == "outside" and reading and not is_under(ap, case_str) and not is_under(ap, project_str):
            state["leaks"].append({"kind": "read_outside_runtime_or_case_roots", **rec})

    sys.addaudithook(audit)

    started_wall = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    old_argv = sys.argv[:]
    argv = [str(args.entry_script) if args.entry_script is not None else args.entry_module,
            "--case", str(case_root), "--destination", str(dest_root),
            "--asset-root", str(asset_root), "--project-root", str(project_root)]
    if args.asset_manifest is not None:
        argv += ["--asset-manifest", str(args.asset_manifest.resolve())]
    sys.argv = argv
    exit_code = 0
    exception = None
    sys.setprofile(profile_callback)
    try:
        with open(stdout_path, "w", encoding="utf-8") as out_f, open(stderr_path, "w", encoding="utf-8") as err_f:
            with contextlib.redirect_stdout(out_f), contextlib.redirect_stderr(err_f):
                try:
                    if args.entry_script is not None:
                        runpy.run_path(str(args.entry_script), run_name="__main__")
                    else:
                        runpy.run_module(args.entry_module, run_name="__main__", alter_sys=True)
                except SystemExit as exc:
                    exit_code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                    if exc.code not in (None, 0, 2):
                        exception = f"SystemExit({exc.code!r})"
                except BaseException as exc:
                    exit_code = 1
                    exception = f"{type(exc).__name__}: {exc}"
                    raise
    except BaseException as exc:
        if exception is None:
            exception = f"{type(exc).__name__}: {exc}"
        exit_code = exit_code or 1
    finally:
        wall_seconds = time.perf_counter() - started_wall
        state["logging"] = False
        sys.setprofile(None)
        builtins.__import__ = orig_import
        torch_mod.load = orig_load
        sys.argv = old_argv

    project_modules = {}
    external_loaded = []
    azimuth_origin = None
    if "azimuth" in sys.modules:
        origin = getattr(sys.modules["azimuth"], "__file__", None)
        if origin:
            azimuth_origin = norm(origin)
    for mname, mod in list(sys.modules.items()):
        mf = getattr(mod, "__file__", None)
        if not mf or not os.path.isabs(mf):
            continue
        try:
            ap = norm(mf)
        except Exception:
            continue
        if not ap.endswith(".py"):
            continue
        if is_under(ap, project_str):
            rel = os.path.relpath(ap, str(project_root)).replace("\\", "/")
            project_modules.setdefault(rel, []).append(mname)
        elif mname == "azimuth" or mname.startswith("azimuth."):
            external_loaded.append({"module": mname, "file": ap})
    expected_azimuth_origin = norm(project_root / "src" / "azimuth" / "__init__.py")
    if azimuth_origin != expected_azimuth_origin:
        state["leaks"].append({"kind": "wrong_package_source", "actual": azimuth_origin, "expected": expected_azimuth_origin})
    for item in external_loaded:
        state["leaks"].append({"kind": "external_azimuth_source_loaded", **item})

    outputs = {}
    for name in ("pose.npz", "mesh.npz", "checks.json"):
        p = dest_root / name
        if p.exists():
            outputs[name] = {"path": str(p), "sha256": sha_file(p), "bytes": p.stat().st_size}
    checks = None
    checks_path = dest_root / "checks.json"
    if checks_path.exists():
        try:
            checks = json.loads(checks_path.read_text(encoding="utf-8"))
        except Exception:
            checks = None

    if state["array_store"]:
        np.savez_compressed(trace_dir / "intermediates.npz", **state["array_store"])
    (trace_dir / "intermediates.json").write_text(json.dumps({
        "captures": dict(state["captures"]), "capture_meta": state["meta"], "object_ids": state["object_ids"],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dynamic = {
        "project_modules_loaded": [{"file": rel, "modules": sorted(set(mods))} for rel, mods in sorted(project_modules.items())],
        "import_events": state["import_events"],
        "external_imports": state["external_imports"],
        "external_azimuth_modules": external_loaded,
        "azimuth_origin": azimuth_origin,
        "azimuth_origin_expected": expected_azimuth_origin,
        "azimuth_origin_ok": azimuth_origin == expected_azimuth_origin,
        "sys_path": sys.path,
    }
    (trace_dir / "dynamic_imports.json").write_text(json.dumps(dynamic, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    import csv as _csv
    call_rows = []
    for (rel, qualname, lineno), rec in sorted(state["calls"].items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        callers = [{"file": ck[0], "qualname": ck[1], "line": ck[2], "count": n} for ck, n in rec["callers"].most_common(12)]
        call_rows.append({
            "module": rec["module"], "file": rel, "qualname": qualname, "lineno": lineno,
            "is_class_init": qualname.endswith(".__init__"),
            "call_count": rec["count"], "total_seconds": rec["seconds"],
            "mean_ms": rec["seconds"] * 1000.0 / rec["count"] if rec["count"] else 0.0,
            "callers": json.dumps(callers, ensure_ascii=False),
        })
    with open(trace_dir / "function_calls.csv", "w", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["module", "file", "qualname", "lineno", "is_class_init", "call_count", "total_seconds", "mean_ms", "callers"])
        w.writeheader()
        w.writerows(call_rows)

    with open(trace_dir / "file_access.jsonl", "w", encoding="utf-8") as f:
        for rec in state["file_events"]:
            f.write(json.dumps({**rec, "run_id": args.run_id, "case_id": args.case_id}, ensure_ascii=False) + "\n")

    asset_map = {}
    manifest_path = args.asset_manifest.resolve() if args.asset_manifest is not None else (src_root / "azimuth" / "runtime_assets.json")
    if manifest_path.is_file():
        for entry in json.loads(manifest_path.read_text(encoding="utf-8")).get("assets", []):
            asset_map[entry["path"].replace("\\", "/")] = entry["logical_id"]
    with open(trace_dir / "weight_loads.jsonl", "w", encoding="utf-8") as f:
        for rec in state["weight_loads"]:
            e = dict(rec)
            e["run_id"] = args.run_id
            e["case_id"] = args.case_id
            try:
                relp = Path(rec["path"]).resolve().relative_to(project_root).as_posix()
            except Exception:
                relp = rec["path"]
            e["relative_path"] = relp
            asset_rel = None
            try:
                asset_rel = Path(rec["path"]).resolve().relative_to(asset_root).as_posix()
            except Exception:
                asset_rel = None
            e["asset_relative_path"] = asset_rel
            logical = None
            if asset_rel is not None:
                logical = asset_map.get(asset_rel)
            if logical is None and relp.startswith("assets/"):
                logical = asset_map.get(relp[len("assets/"):])
            e["logical_id"] = logical
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    selected_counts = {}
    for (rel, qualname, lineno), rec in state["calls"].items():
        selected_counts[f"{rel}::{qualname}"] = rec["count"]
    entry_script_rel = None
    entry_script_observed_calls = None
    if args.entry_script is not None:
        try:
            entry_script_rel = args.entry_script.resolve().relative_to(project_root).as_posix()
        except Exception:
            entry_script_rel = str(args.entry_script)
        entry_script_observed_calls = sum(rec["count"] for (rel, qualname, lineno), rec in state["calls"].items() if rel == entry_script_rel)
    execution_paths = {
        "stage": args.stage, "execution_group": args.group, "comparison_profile": args.comparison_profile,
        "trace_tool_contract_version": "R3-B-trace-contract-v1",
        "group": args.group, "case_id": args.case_id, "run_id": args.run_id, "entry_module": args.entry_module,
        "entry_script": entry_script_rel, "entry_script_observed_calls": entry_script_observed_calls,
        "checks": checks, "outputs": outputs, "leaks": state["leaks"], "key_call_counts": selected_counts,
        "weight_load_count": len(state["weight_loads"]), "file_access_count": len(state["file_events"]),
        "project_module_count": len(project_modules), "external_imports": state["external_imports"],
    }
    (trace_dir / "execution_paths.json").write_text(json.dumps(execution_paths, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "schema_version": 1, "stage": args.stage, "trace_tool_contract_version": "R3-B-trace-contract-v1",
        "mode": "dynamic_trace_new_src_runtime",
        "execution_group": args.group, "comparison_profile": args.comparison_profile,
        "group": args.group, "case_id": args.case_id, "run_id": args.run_id,
        "project_root": str(project_root), "entry_module": args.entry_module,
        "entry_script": entry_script_rel, "entry_script_observed_calls": entry_script_observed_calls,
        "case": str(case_root), "destination": str(dest_root), "asset_root": str(asset_root),
        "asset_manifest": str(args.asset_manifest.resolve()) if args.asset_manifest is not None else None,
        "command_argv": argv, "python": sys.executable,
        "started_utc": started_utc, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": wall_seconds, "exit_code": exit_code, "exception": exception,
        "stdout": str(stdout_path), "stderr": str(stderr_path), "outputs": outputs, "checks": checks,
        "azimuth_origin": azimuth_origin, "azimuth_origin_ok": azimuth_origin == expected_azimuth_origin,
        "leaks": state["leaks"],
        "counts": {"project_modules": len(project_modules), "function_rows": len(call_rows),
                   "file_access": len(state["file_events"]), "weight_loads": len(state["weight_loads"]),
                   "captures": len(state["captures"])},
        "trace_files": {
            "dynamic_imports": "dynamic_imports.json", "function_calls": "function_calls.csv",
            "file_access": "file_access.jsonl", "weight_loads": "weight_loads.jsonl",
            "intermediates": "intermediates.json",
            "intermediates_npz": "intermediates.npz" if (trace_dir / "intermediates.npz").exists() else None,
            "execution_paths": "execution_paths.json",
        },
    }
    (trace_dir / "run_result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": args.run_id, "group": args.group, "case_id": args.case_id, "exit_code": exit_code,
                      "seconds": wall_seconds, "counts": summary["counts"], "outputs": outputs}, ensure_ascii=False), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
