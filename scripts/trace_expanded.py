"""Dynamic tracing launcher for the frozen expanded inference entry (group B).

Runs the unchanged entry via runpy in a separate process and records:
- project Python module imports and actual execution (<module> calls)
- project function/method call counts, caller relationships and timings
- project-relevant file opens, weight torch.load calls and leak indicators
- key intermediate values where safely capturable (detached CPU copies)
- observed critical call sequence / decision fields

No source files are modified. The instrumentation is read-only and the caller
compares A/B numerical outputs to prove the tracing did not change behavior.
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import csv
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


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--entry", default="outputs/training/combined_motion_study/predict.py")
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    project_root = args.project_root.resolve()
    entry = args.entry if Path(args.entry).is_absolute() else project_root / args.entry
    trace_dir = args.trace_dir.resolve()
    trace_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = trace_dir / "stdout.txt"
    stderr_path = trace_dir / "stderr.txt"
    case_root = args.case.resolve()
    dest_root = args.destination.resolve()
    project_str = norm(project_root)
    case_str = norm(case_root)
    dest_str = norm(dest_root)

    # Reconstruct sys.path to mimic direct script execution with project code only.
    entry_dir = entry.parent.resolve()
    site_paths = []
    root_prefix = norm(Path(__file__).resolve().parents[1])
    for p in sys.path:
        if not p:
            continue
        ap = norm(p)
        if ap == root_prefix or ap.startswith(root_prefix + os.sep):
            continue
        if ap == norm(Path(__file__).resolve().parent):
            continue
        site_paths.append(p)
    code_dir = project_root / "code"
    sys.path[:] = [str(entry_dir), str(code_dir)] + [p for p in site_paths if norm(p) not in {norm(entry_dir), norm(code_dir)}]
    # Pre-import torch before enabling the call profiler/audit hook. This avoids
    # profiling torch's own import machinery; numerical behavior is verified by A/B.
    import torch as _torch_preloaded  # noqa: F401

    state = {
        "logging": True,
        "start_monotonic": time.perf_counter(),
        "starts": {},
        "active": {},
        "code_cache": {},
        "calls": defaultdict(lambda: {"count": 0, "seconds": 0.0, "callers": Counter(), "module": "", "file": "", "qualname": "", "lineno": 0}),
        "call_order": 0,
        "key_events": [],
        "file_events": [],
        "weight_loads": [],
        "import_events": [],
        "external_imports": [],
        "import_calls": [],
        "captures": defaultdict(list),
        "capture_arrays": {},
        "capture_meta": {},
        "leaks": [],
        "object_ids": [],
        "current_key": None,
    }

    # Selected capture specs by relative file suffix and qualname.
    def split_rel(rel):
        return rel

    capture_rules = {
        ("outputs/training/lower_body_lift_study/lift_study.py", "setup"): {"args": ["project"], "ret": "object_tuple", "locals": ["body", "chair", "upper", "base", "checkpoint"]},
        ("outputs/training/lower_body_lift_study/lift_study.py", "observations"): {"args": ["folder", "records"], "ret": "tensor_tuple_meta"},
        ("outputs/training/lower_body_lift_study/lift_study.py", "camera_vector"): {"args": ["record"], "ret": "tensor"},
        ("outputs/training/full_body_pose_study/full_body.py", "runtime"): {"ret": "object_tuple"},
        ("outputs/training/full_body_pose_study/full_body.py", "decode"): {"args": ["model", "tokens", "normal"], "ret": "tensor_tuple", "locals": ["normal"]},
        ("outputs/training/full_body_pose_study/full_body.py", "FullBodyNet.forward"): {"args": ["tokens"], "ret": "tensor"},
        ("outputs/training/full_body_pose_study/full_body.py", "encode_lower"): {"args": ["pictures", "camera"], "ret": "tensor"},
        ("outputs/training/full_body_geometry_study/geometry_study.py", "load_model"): {"args": ["mode"], "ret": "model_normal"},
        ("outputs/training/combined_motion_study/run_study.py", "source_model"): {"ret": "model_normal"},
        ("outputs/training/combined_motion_study/run_study.py", "load_model"): {"args": ["name"], "ret": "model_normal"},
        ("outputs/training/full_body_refinement_study/refine.py", "Refiner.__init__"): {"ret": "object_tuple", "locals": ["self"]},
        ("outputs/training/full_body_refinement_study/refine.py", "Refiner.tokens"): {"args": ["folder", "records"], "ret": "tensor", "locals": ["visual", "maps", "confidence", "camera", "upper", "lower", "crop_camera", "tokens"]},
        ("outputs/training/full_body_refinement_study/refine.py", "Refiner.measure"): {"ret": "measure"},
        ("outputs/training/full_body_refinement_study/refine.py", "Refiner.optimize"): {"ret": "pose_tuple"},
        ("outputs/training/full_body_refinement_study/refine.py", "Refiner.refine"): {"ret": "refine"},
        ("outputs/training/full_body_refinement_study/refine.py", "Refiner.predict"): {"args": ["folder", "output"], "ret": "checks", "locals": ["records", "q", "t", "tokens", "checks"]},
        ("outputs/training/full_body_refinement_study/refine.py", "clear"): {"ret": "primitive"},
        ("outputs/training/full_body_refinement_study/refine.py", "seat_gap"): {"ret": "primitive"},
        ("outputs/training/full_body_refinement_study/refine.py", "image_evidence"): {"ret": "meta"},
        ("outputs/training/full_body_refinement_study/refine.py", "image_scores"): {"ret": "primitive"},
        ("outputs/training/direct_arm_pose_study/direct_arm_study.py", "frames"): {"args": ["folder", "records"], "ret": "tensor"},
        ("code/azimuth/training/phase45_study.py", "load_locator"): {"args": ["path", "device"], "ret": "object"},
        ("code/azimuth/training/phase45_study.py", "load_pose_weights"): {"args": ["path", "device"], "ret": "object_tuple"},
        ("code/azimuth/body.py", "BodyModel.__init__"): {"args": ["model_path"]},
    }
    key_arg_qualnames = {
        "load_model", "source_model", "setup", "runtime", "load_locator", "load_pose_weights",
        "Refiner.__init__", "Refiner.tokens", "Refiner.measure", "Refiner.optimize", "Refiner.refine",
        "Refiner.predict", "decode", "encode_lower", "FullBodyNet.forward", "frames", "observations",
        "camera_vector", "clear", "seat_gap", "image_evidence", "image_scores",
    }

    def is_under(path_str, root_str):
        return path_str == root_str or path_str.startswith(root_str + os.sep)

    def summarize_arg(v):
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, (list, tuple)) and len(v) <= 8 and all(isinstance(x, (str, int, float, bool, type(None), Path)) for x in v):
            return [str(x) if isinstance(x, Path) else x for x in v]
        return {"type": type(v).__name__, "id": id(v)}

    def snapshot(value, label, rule=None):
        """Snapshot selected value into JSON-meta + arrays in capture_arrays. Never mutates input."""
        arrays = state["capture_arrays"]
        meta = state["capture_meta"]
        def add_array(name, arr):
            arr = np.ascontiguousarray(arr)
            key = f"{label}.{name}"
            # avoid duplicate key collisions by suffix if needed
            base_key = key
            n = 1
            while key in arrays:
                key = f"{base_key}_{n}"
                n += 1
            arrays[key] = arr.copy()
            raw = arr.tobytes()
            return {"kind": "array", "array_key": key, "shape": list(arr.shape), "dtype": str(arr.dtype), "sha256": sha_bytes(raw), "nan_count": int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0}
        def snap(v, path_name):
            tname = type(v).__module__ + "." + type(v).__name__
            if hasattr(v, "detach") and hasattr(v, "cpu") and hasattr(v, "numpy"):
                try:
                    arr = v.detach().cpu().numpy()
                    return add_array(path_name, arr)
                except Exception as exc:
                    return {"kind": "tensor_error", "error": str(exc), "type": tname}
            if isinstance(v, np.ndarray):
                return add_array(path_name, v)
            if isinstance(v, dict):
                out = {}
                for k in sorted(v.keys(), key=lambda x: str(x)):
                    val = v[k]
                    if isinstance(val, (dict, list, tuple)) or hasattr(val, "detach") or isinstance(val, np.ndarray):
                        out[str(k)] = snap(val, f"{path_name}.{k}")
                    else:
                        out[str(k)] = summarize_arg(val)
                return out
            if isinstance(v, (list, tuple)):
                if len(v) > 32 and all(not hasattr(x, "detach") and not isinstance(x, (dict, list, tuple, np.ndarray)) for x in v):
                    return {"kind": "primitive_seq", "len": len(v), "head": [summarize_arg(x) for x in v[:8]], "tail": [summarize_arg(x) for x in v[-4:]]}
                return [snap(x, f"{path_name}.{i}") for i, x in enumerate(v)]
            if isinstance(v, Path):
                return {"kind": "path", "value": str(v)}
            if isinstance(v, (str, int, float, bool)) or v is None:
                return v
            # model/object summary
            oid = id(v)
            cls = type(v).__module__ + "." + type(v).__name__
            info = {"kind": "object", "type": cls, "id": oid}
            if "Refiner" in cls or "Model" in cls or "Net" in cls or "ArmPose" in cls or "Body" in cls:
                attrs = {}
                for attr in ("mode", "model", "normal", "body", "chair", "locator", "mesh"):
                    if hasattr(v, attr):
                        av = getattr(v, attr)
                        if attr == "mode":
                            attrs[attr] = av if isinstance(av, str) else summarize_arg(av)
                        elif attr == "normal" and isinstance(av, dict):
                            attrs[attr] = snap(av, f"{path_name}.attr.normal")
                        else:
                            attrs[attr] = {"type": type(av).__module__ + "." + type(av).__name__, "id": id(av)}
                if attrs:
                    info["attrs"] = attrs
            state["object_ids"].append({"label": label, "type": cls, "id": oid})
            return info
        result = snap(value, "return")
        meta[label] = result
        return result

    # capture local arguments at call time for key functions
    def record_key_event(kind, info, frame, args_values=None):
        now = time.perf_counter() - state["start_monotonic"]
        event = {"t": now, "kind": kind, "file": info[0], "qualname": info[1]}
        if args_values is not None:
            event["args"] = args_values
        state["key_events"].append(event)

    selected_call_args_cache = {}
    def selected_arg_names(rel, qualname):
        k = (rel, qualname)
        if k in selected_call_args_cache:
            return selected_call_args_cache[k]
        rule = capture_rules.get(k)
        names = rule.get("args", []) if rule else []
        selected_call_args_cache[k] = names
        return names

    # profiler callback
    def profile_callback(frame, event, arg):
        if not state["logging"]:
            return
        code = frame.f_code
        info = state["code_cache"].get(code)
        if info is None:
            filename = code.co_filename
            try:
                ap = os.path.abspath(filename)
            except Exception:
                ap = filename
            ap_norm = norm(ap)
            if is_under(ap_norm, project_str) and ap_norm.endswith(".py"):
                rel = os.path.relpath(ap, str(project_root)).replace("\\", "/")
                info = (rel, code.co_qualname, code.co_firstlineno, code.co_name)
            else:
                info = False
            state["code_cache"][code] = info
        if not info:
            return
        rel, qualname, lineno, co_name = info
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
            parent_key = None
            caller = frame.f_back
            while caller is not None:
                cid = id(caller)
                if cid in state["active"]:
                    parent_key = state["active"][cid][0]
                    break
                caller = caller.f_back
            if parent_key is not None:
                rec["callers"][parent_key] += 1
            state["active"][fid] = (key, t, parent_key)
            state["call_order"] += 1
            if qualname in key_arg_qualnames or (rel.endswith("refine.py") and co_name in key_arg_qualnames):
                names = selected_arg_names(rel, qualname)
                args_vals = {}
                if names:
                    for n in names:
                        if n in frame.f_locals:
                            args_vals[n] = summarize_arg(frame.f_locals[n])
                record_key_event("call", info, frame, args_vals)
            elif rel.endswith("lift_study.py") and qualname in ("setup", "observations", "camera_vector"):
                names = selected_arg_names(rel, qualname)
                args_vals = {n: summarize_arg(frame.f_locals[n]) for n in names if n in frame.f_locals}
                record_key_event("call", info, frame, args_vals)
            elif rel.endswith("run_study.py") and qualname in ("load_model", "source_model"):
                names = selected_arg_names(rel, qualname)
                args_vals = {n: summarize_arg(frame.f_locals[n]) for n in names if n in frame.f_locals}
                record_key_event("call", info, frame, args_vals)
        elif event == "return":
            active = state["active"].pop(fid, None)
            if active is None:
                return
            key0, t0, parent_key = active
            dt = time.perf_counter() - t0
            state["calls"][key0]["seconds"] += dt
            rule = capture_rules.get((rel, qualname))
            if rule is not None:
                # capture selected locals / return value at return time
                label_base = f"{rel.split('/')[-1]}::{qualname}"
                existing = len(state["captures"][label_base])
                state["captures"][label_base].append({"call_index": existing, "seconds": dt, "value": None})
                entry_cap = state["captures"][label_base][-1]
                try:
                    # locals snapshot
                    if rule.get("locals"):
                        loc_meta = {}
                        for lname in rule["locals"]:
                            if lname in frame.f_locals:
                                loc_meta[lname] = snapshot(frame.f_locals[lname], f"{label_base}.{existing}.local.{lname}")
                        entry_cap["locals"] = loc_meta
                    ret_kind = rule.get("ret")
                    if ret_kind == "object_tuple" or ret_kind is None:
                        if isinstance(arg, tuple):
                            entry_cap["value"] = snapshot(arg, f"{label_base}.{existing}.ret")
                        elif arg is not None:
                            entry_cap["value"] = snapshot(arg, f"{label_base}.{existing}.ret")
                    elif ret_kind == "primitive":
                        entry_cap["value"] = summarize_arg(arg)
                    elif ret_kind == "checks":
                        entry_cap["value"] = snapshot(arg, f"{label_base}.{existing}.ret")
                    else:
                        entry_cap["value"] = snapshot(arg, f"{label_base}.{existing}.ret")
                except Exception as exc:
                    entry_cap["capture_error"] = str(exc)
                if qualname in key_arg_qualnames or rel.endswith("lift_study.py") and qualname in ("setup", "observations", "camera_vector"):
                    record_key_event("return", info, frame, {"seconds": round(dt, 6)})

    # builtins import hook
    orig_import = builtins.__import__
    torch_patched = {"done": False}

    def patch_torch_if_loaded():
        tor = sys.modules.get("torch")
        if tor is None or not hasattr(tor, "load"):
            return
        if getattr(tor.load, "__r3a_wrapped__", False):
            torch_patched["done"] = True
            return
        orig_load = tor.load
        def wrapped_load(*a, **kw):
            t0 = time.perf_counter()
            path = a[0] if a else kw.get("f")
            caller = state["current_key"]
            if caller is None:
                cf = sys._getframe(1)
                cfilename = os.path.abspath(cf.f_code.co_filename)
                if is_under(norm(cfilename), project_str):
                    caller = {"file": os.path.relpath(cfilename, str(project_root)).replace("\\", "/"), "qualname": cf.f_code.co_qualname, "line": cf.f_lineno}
            rec = {"t": time.perf_counter() - state["start_monotonic"], "path": os.fspath(path) if isinstance(path, (str, os.PathLike)) else str(path), "caller": caller, "args_len": len(a), "kwargs": sorted(kw.keys())}
            # also audit open captures file opens; log torch.load event separately
            result = orig_load(*a, **kw)
            rec["seconds"] = time.perf_counter() - t0
            rec["return_type"] = type(result).__name__
            if isinstance(result, dict):
                rec["return_keys"] = sorted(str(k) for k in result.keys())
            state["weight_loads"].append(rec)
            return result
        wrapped_load.__r3a_wrapped__ = True
        tor.load = wrapped_load
        torch_patched["done"] = True

    patch_torch_if_loaded()

    def traced_import(name, globals=None, locals=None, fromlist=(), level=0):
        caller_file = None
        caller_line = None
        if globals:
            cf = globals.get("__file__")
            if cf:
                try:
                    ap = norm(cf)
                    if is_under(ap, project_str):
                        caller_file = os.path.relpath(ap, str(project_root)).replace("\\", "/")
                except Exception:
                    pass
            caller_line = globals.get("__file__") and 0
        before = set(sys.modules) if caller_file else None
        module = orig_import(name, globals, locals, fromlist, level)
        patch_torch_if_loaded()
        if caller_file and state["logging"]:
            after = set(sys.modules)
            new_mods = after - before if before is not None else set()
            requested = name if not level else "." * level + (name or "")
            state["import_calls"].append({"t": time.perf_counter() - state["start_monotonic"], "caller_file": caller_file, "name": requested, "level": level, "fromlist": list(fromlist or [])})
            for mname in new_mods:
                mod = sys.modules.get(mname)
                mf = getattr(mod, "__file__", None)
                if mf:
                    try:
                        ap = norm(mf)
                    except Exception:
                        continue
                    if is_under(ap, project_str) and ap.endswith(".py"):
                        state["import_events"].append({
                            "t": time.perf_counter() - state["start_monotonic"],
                            "module": mname,
                            "file": os.path.relpath(ap, str(project_root)).replace("\\", "/"),
                            "importer_file": caller_file,
                            "importer_line": caller_line,
                            "level": level,
                            "requested": requested,
                        })
                    elif ap.endswith(".py") and "site-packages" not in ap:
                        py_prefixes = (norm(sys.prefix), norm(getattr(sys, "base_prefix", sys.prefix)))
                        if not any(is_under(ap, prefix) for prefix in py_prefixes):
                            ext_rec = {
                                "t": time.perf_counter() - state["start_monotonic"],
                                "module": mname,
                                "file": ap,
                                "importer_file": caller_file,
                                "importer_line": caller_line,
                                "requested": requested,
                            }
                            state["external_imports"].append(ext_rec)
                            state["leaks"].append({"kind": "external_source_import", **ext_rec})
        return module

    builtins.__import__ = traced_import

    # audit hook for file opens and import events (catches importlib too)
    file_events = state["file_events"]
    def audit(event, event_args):
        if not state["logging"] or event not in ("open", "import"):
            return
        if event == "open":
            path_arg = event_args[0] if event_args else None
            if path_arg is None or isinstance(path_arg, int):
                return
            try:
                raw_path = os.fspath(path_arg)
            except Exception:
                return
            if isinstance(raw_path, bytes):
                raw_path = raw_path.decode("utf-8", errors="replace")
            try:
                ap = norm(raw_path)
            except Exception:
                return
            mode = event_args[1] if len(event_args) > 1 else ""
            flags = event_args[2] if len(event_args) > 2 else 0
            # keep only relevant paths: under project/case/dest, or suspicious external data
            interesting = is_under(ap, project_str) or is_under(ap, case_str) or is_under(ap, dest_str)
            ext = os.path.splitext(ap)[1].lower()
            if not interesting:
                if ext in (".pt", ".npz", ".onnx", ".pkl", ".pth", ".json", ".png", ".blend", ".obj"):
                    # ignore site-packages / conda internal data; flag other external worktree/data-like opens
                    if "site-packages" not in ap and "conda" not in ap and "python" not in os.path.basename(ap).lower():
                        interesting = True
                elif ext == ".py":
                    py_prefixes = (norm(sys.prefix), norm(getattr(sys, "base_prefix", sys.prefix)))
                    under_python = any(is_under(ap, prefix) for prefix in py_prefixes)
                    if not under_python and "site-packages" not in ap:
                        interesting = True
            if not interesting:
                return
            # skip environment/site files under project? project root is isolated staging, so include all
            if ap.endswith((".pyc", ".pyo")) or "__pycache__" in ap or "/site-packages/" in ap or "\\site-packages\\" in ap:
                return
            if is_under(ap, dest_str):
                category = "output"
                rel = os.path.relpath(ap, str(dest_root)).replace("\\", "/")
            elif is_under(ap, case_str):
                category = "case"
                rel = os.path.relpath(ap, str(case_root)).replace("\\", "/")
            elif is_under(ap, project_str):
                rel = os.path.relpath(ap, str(project_root)).replace("\\", "/")
                if rel.startswith("inputs/"):
                    category = "case"
                elif ap.endswith(".py"):
                    category = "source"
                elif "/source/" in "/" + rel or rel.endswith(".py"):
                    category = "source"
                elif rel.startswith(("model/", "outputs/training/")) and (ext in (".pt", ".json", ".npz", ".onnx", ".obj", ".blend") or "/results/" in rel):
                    category = "asset"
                else:
                    category = "runtime_other"
            else:
                category = "outside"
                rel = ap
            mode_s = mode if isinstance(mode, str) else ""
            reading = any(ch in mode_s for ch in "r+") or (not mode_s and (flags & os.O_WRONLY) == 0)
            rec = {
                "t": time.perf_counter() - state["start_monotonic"],
                "event": "open",
                "path": ap,
                "relative": rel,
                "category": category,
                "mode": mode_s,
                "reading": bool(reading),
                "caller_function": state["current_key"],
            }
            file_events.append(rec)
            lower = ap.lower()
            is_write_output = is_under(ap, dest_str)
            is_data_read = reading and category != "source" and not ap.endswith(".py")
            if not is_write_output and is_data_read and any(tok in lower for tok in ("/reference/", "\\reference\\", "pose.npz", "mesh.npz", "label", "scoring", "ground_truth")):
                state["leaks"].append({"kind": "suspicious_reference_or_label_read", **rec})
            if category == "outside" and reading and not is_under(ap, case_str) and not is_under(ap, project_str):
                state["leaks"].append({"kind": "read_outside_runtime_or_case_roots", **rec})
        elif event == "import":
            module_name = event_args[0] if event_args else None
            filename = event_args[1] if len(event_args) > 1 else None
            if isinstance(filename, str):
                try:
                    ap = norm(filename)
                except Exception:
                    return
                if is_under(ap, project_str) and ap.endswith(".py"):
                    # record importlib/dynamic imports missed by builtins wrapper
                    rel = os.path.relpath(ap, str(project_root)).replace("\\", "/")
                    if not any(e.get("file") == rel and e.get("module") == module_name for e in state["import_events"]):
                        # only add if module not already present? finalized later via sys.modules
                        state["import_events"].append({
                            "t": time.perf_counter() - state["start_monotonic"],
                            "module": module_name,
                            "file": rel,
                            "importer_file": None,
                            "importer_line": None,
                            "level": 0,
                            "requested": "audit_import",
                        })

    sys.addaudithook(audit)

    # ensure current_key reflects active project frame for audit/weight callers
    # augment profile callback by tracking current_key at call/return; done via a wrapper state update in profile
    original_profile = profile_callback
    def profile_wrapper(frame, event, arg):
        if not state["logging"]:
            return
        code = frame.f_code
        info = state["code_cache"].get(code)
        if info is None:
            filename = code.co_filename
            try:
                ap = os.path.abspath(filename)
            except Exception:
                ap = filename
            ap_norm = norm(ap)
            if is_under(ap_norm, project_str) and ap_norm.endswith(".py"):
                rel = os.path.relpath(ap, str(project_root)).replace("\\", "/")
                info = (rel, code.co_qualname, code.co_firstlineno, code.co_name)
            else:
                info = False
            state["code_cache"][code] = info
        original_profile(frame, event, arg)
        if info:
            if event == "call":
                state["current_key"] = {"file": info[0], "qualname": info[1], "line": info[2]}
            elif event == "return":
                state["current_key"] = None
                # restore nearest active project caller
                for fid, (key, t, caller) in list(state["active"].items()):
                    pass
    # NOTE: nested active project calls: current_key restoration handled by stack below

    sys.setprofile(profile_wrapper)
    # patch sys.setprofile callback stack current_key more accurately with a tiny wrapper
    # We keep a project frame stack separate by using profile events below.
    state["project_stack"] = []
    def profile_callback2(frame, event, arg):
        if not state["logging"]:
            return
        info = state["code_cache"].get(frame.f_code)
        if info is None:
            filename = frame.f_code.co_filename
            try:
                ap = os.path.abspath(filename)
            except Exception:
                ap = filename
            ap_norm = norm(ap)
            if is_under(ap_norm, project_str) and ap_norm.endswith(".py"):
                rel = os.path.relpath(ap, str(project_root)).replace("\\", "/")
                info = (rel, frame.f_code.co_qualname, frame.f_code.co_firstlineno, frame.f_code.co_name)
            else:
                info = False
            state["code_cache"][frame.f_code] = info
        if info and event == "call":
            state["project_stack"].append((id(frame), info))
            state["current_key"] = {"file": info[0], "qualname": info[1], "line": info[2]}
        profile_callback(frame, event, arg)
        if info and event == "return":
            # pop matching frame from project stack (LIFO normally)
            for i in range(len(state["project_stack"]) - 1, -1, -1):
                if state["project_stack"][i][0] == id(frame):
                    state["project_stack"].pop(i)
                    break
            state["current_key"] = {"file": state["project_stack"][-1][1][0], "qualname": state["project_stack"][-1][1][1], "line": state["project_stack"][-1][1][2]} if state["project_stack"] else None
    sys.setprofile(profile_callback2)

    # execute entry with normal stdout/stderr capture
    started_wall = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    exit_code = 0
    exception = None
    sys.argv = [str(entry), "--case", str(case_root), "--destination", str(dest_root)]
    try:
        with open(stdout_path, "w", encoding="utf-8") as out_f, open(stderr_path, "w", encoding="utf-8") as err_f:
            with contextlib.redirect_stdout(out_f), contextlib.redirect_stderr(err_f):
                try:
                    runpy.run_path(str(entry), run_name="__main__")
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

    # collect final project modules in sys.modules
    project_modules = {}
    for mname, mod in list(sys.modules.items()):
        mf = getattr(mod, "__file__", None)
        if not mf:
            continue
        try:
            ap = norm(mf)
        except Exception:
            continue
        if is_under(ap, project_str) and ap.endswith(".py"):
            rel = os.path.relpath(ap, str(project_root)).replace("\\", "/")
            project_modules.setdefault(rel, []).append(mname)
    # entry itself is executed, not in sys.modules under its path necessarily; add it
    entry_rel = str(entry.resolve().relative_to(project_root.resolve())).replace("\\", "/")
    project_modules.setdefault(entry_rel, []).append("__main__")

    # finalize import events map
    import_by_file = {}
    for e in state["import_events"]:
        rel = e["file"]
        import_by_file.setdefault(rel, e)
    dynamic_modules = []
    for rel in sorted(project_modules):
        ev = import_by_file.get(rel)
        module_names = sorted(set(project_modules[rel]))
        dynamic_modules.append({
            "file": rel,
            "modules": module_names,
            "imported": True,
            "importer_file": ev.get("importer_file") if ev else None,
            "imported_at": ev.get("t") if ev else None,
            "source_classification": ("entry_script" if rel == entry_rel else ("code_azimuth_training" if rel.startswith("code/azimuth/training/") or rel.endswith("assess.py") else ("code_azimuth" if rel.startswith("code/azimuth/") else ("outputs_historical" if rel.startswith("outputs/") else "other")))),
        })

    # outputs and checks
    outputs = {}
    for name in ("pose.npz", "mesh.npz", "checks.json"):
        p = dest_root / name
        if p.exists():
            outputs[name] = {"path": str(p), "sha256": sha_file(p), "size_bytes": p.stat().st_size}
    checks = None
    if (dest_root / "checks.json").exists():
        try:
            checks = json.loads((dest_root / "checks.json").read_text(encoding="utf-8"))
        except Exception:
            checks = None

    # Write artifacts
    if state["capture_arrays"]:
        np.savez_compressed(trace_dir / "intermediates.npz", **state["capture_arrays"])

    calls_list = []
    for key, rec in sorted(state["calls"].items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        rel, qualname, lineno = key
        callers = [{"file": ck[0], "qualname": ck[1], "line": ck[2], "count": n} for ck, n in rec["callers"].most_common(12)]
        calls_list.append({
            "module": rec["module"],
            "file": rec["file"],
            "qualname": rec["qualname"],
            "lineno": rec["lineno"],
            "call_count": rec["count"],
            "total_seconds": rec["seconds"],
            "mean_ms": (rec["seconds"] * 1000.0 / rec["count"]) if rec["count"] else None,
            "is_class_init": qualname.endswith(".__init__") or qualname.split(".")[-1] == "__init__",
            "callers": callers,
        })
    with open(trace_dir / "function_calls.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["module", "file", "qualname", "lineno", "call_count", "total_seconds", "mean_ms", "is_class_init", "callers"])
        w.writeheader()
        for row in calls_list:
            w.writerow({**{k: row[k] for k in ("module", "file", "qualname", "lineno", "call_count", "total_seconds", "mean_ms", "is_class_init")}, "callers": json.dumps(row["callers"], ensure_ascii=False)})

    with open(trace_dir / "file_access.jsonl", "w", encoding="utf-8") as f:
        for rec in state["file_events"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(trace_dir / "weight_loads.jsonl", "w", encoding="utf-8") as f:
        for rec in state["weight_loads"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    import_summary = {
        "project_modules_loaded": dynamic_modules,
        "project_module_count": len(dynamic_modules),
        "import_events": state["import_events"],
        "external_imports": state["external_imports"],
        "import_calls_count": len(state["import_calls"]),
        "import_calls_sample": state["import_calls"][:300],
        "sys_path": sys.path,
        "torch_load_wrapped": torch_patched["done"],
    }
    (trace_dir / "dynamic_imports.json").write_text(json.dumps(import_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (trace_dir / "intermediates.json").write_text(json.dumps({"captures": state["captures"], "capture_meta": state["capture_meta"], "object_ids": state["object_ids"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    execution_paths = {
        "group": args.group,
        "case_id": args.case_id,
        "run_id": args.run_id,
        "entry": entry_rel,
        "key_events": state["key_events"],
        "decision_checks": checks,
        "leaks": state["leaks"],
        "weight_load_count": len(state["weight_loads"]),
        "file_access_count": len(state["file_events"]),
        "observed_method": checks.get("method") if isinstance(checks, dict) else None,
    }
    (trace_dir / "execution_paths.json").write_text(json.dumps(execution_paths, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # timings csv per run (aggregated function calls + selected key events handled in aggregator)
    with open(trace_dir / "runtime_timings.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "case_id", "run_id", "scope", "file", "qualname", "call_count", "total_seconds", "mean_ms"])
        w.writeheader()
        w.writerow({"group": args.group, "case_id": args.case_id, "run_id": args.run_id, "scope": "process", "file": "", "qualname": "total_wall", "call_count": 1, "total_seconds": wall_seconds, "mean_ms": wall_seconds * 1000.0})
        for row in calls_list:
            w.writerow({"group": args.group, "case_id": args.case_id, "run_id": args.run_id, "scope": "function", "file": row["file"], "qualname": row["qualname"], "call_count": row["call_count"], "total_seconds": row["total_seconds"], "mean_ms": row["mean_ms"]})

    summary = {
        "schema_version": 1,
        "stage": "R3-A",
        "mode": "dynamic_trace_original_entry",
        "group": args.group,
        "case_id": args.case_id,
        "run_id": args.run_id,
        "project_root": str(project_root),
        "entry": str(entry),
        "case": str(case_root),
        "destination": str(dest_root),
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": wall_seconds,
        "exit_code": exit_code,
        "exception": exception,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "outputs": outputs,
        "checks": checks,
        "trace_files": {
            "dynamic_imports": "dynamic_imports.json",
            "function_calls": "function_calls.csv",
            "file_access": "file_access.jsonl",
            "weight_loads": "weight_loads.jsonl",
            "execution_paths": "execution_paths.json",
            "intermediates": "intermediates.json",
            "intermediates_npz": "intermediates.npz" if (trace_dir / "intermediates.npz").exists() else None,
            "runtime_timings": "runtime_timings.csv",
        },
        "counts": {
            "project_modules": len(dynamic_modules),
            "function_rows": len(calls_list),
            "file_access": len(state["file_events"]),
            "weight_loads": len(state["weight_loads"]),
            "key_events": len(state["key_events"]),
            "leaks": len(state["leaks"]),
        },
    }
    (trace_dir / "run_result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    sys.__stdout__.write(json.dumps({"run_id": args.run_id, "group": args.group, "case_id": args.case_id, "exit_code": exit_code, "seconds": wall_seconds, "counts": summary["counts"], "outputs": outputs}, ensure_ascii=False) + "\n")
    sys.__stdout__.flush()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
