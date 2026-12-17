"""Static old-symbol extraction and fixed-seed equivalence check for R3-D migrations.

Old historical files are never imported: only the explicitly selected pure
function/class/constant AST nodes are compiled in an isolated namespace with
minimal torch imports. New package implementations are imported explicitly.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def extract_nodes(old_path, names):
    source = old_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected = []
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in names:
            selected.append(node)
            found[node.name] = {"lineno": node.lineno, "end_lineno": node.end_lineno,
                                "source_sha256": sha_bytes(ast.get_source_segment(source, node).encode("utf-8"))}
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            hit = [t for t in targets if t in names]
            if hit:
                selected.append(node)
                for t in hit:
                    found[t] = {"lineno": node.lineno, "end_lineno": node.end_lineno,
                                "source_sha256": sha_bytes(ast.get_source_segment(source, node).encode("utf-8"))}
    missing = sorted(set(names) - set(found))
    if missing:
        raise ValueError(f"missing old symbols in {old_path}: {missing}")
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    return module, found


def load_old(old_path, names, namespace):
    module, found = extract_nodes(old_path, names)
    exec(compile(module, str(old_path), "exec"), namespace)
    return found


def tensor_bytes(t):
    return t.detach().cpu().contiguous().numpy().tobytes()


def tensor_snapshot(t):
    return {"shape": list(t.shape), "dtype": str(t.dtype), "sha256": sha_bytes(tensor_bytes(t)),
            "sum": float(t.detach().sum().item())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"refusing overwrite existing output: {args.out}")
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    import torch
    from torch import nn
    from torch.nn import functional as F
    sys.path.insert(0, str(ROOT))
    from experiments.legacy_repro.support_vertical_study.vertical_loss import HEIGHT_SCALE_M, support_height_loss
    from experiments.legacy_repro.foot_gradient_study.gradient_components import LEGS, SplitLower, lifted_leg_only
    from experiments.legacy_repro.support_margin_study.margin_components import margin_loss, planted_loss

    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        if not ok:
            raise SystemExit(f"migration equivalence failed: {name}: {detail}")

    # vertical_loss
    old_v_path = ROOT / "outputs/training/support_vertical_study/vertical_loss.py"
    ns_v = {"torch": torch, "F": F}
    v_meta = load_old(old_v_path, ["HEIGHT_SCALE_M", "support_height_loss"], ns_v)
    add("vertical_constant", float(ns_v["HEIGHT_SCALE_M"]) == float(HEIGHT_SCALE_M), {"old": float(ns_v["HEIGHT_SCALE_M"]), "new": float(HEIGHT_SCALE_M)})
    for seed, (n, pattern) in enumerate(((2, "mixed"), (3, "drift"), (1, "one_side"))):
        torch.manual_seed(20261216 + seed)
        ref = torch.randn(n, 4, 3)
        pred_old = (ref.clone() + 0.015 * torch.randn(n, 4, 3)).requires_grad_()
        pred_new = pred_old.detach().clone().requires_grad_()
        moving = torch.tensor([bool((i + seed) % 2) for i in range(n)])
        if pattern == "drift":
            pred_old = (ref.clone() + 1.0).requires_grad_()
            pred_new = pred_old.detach().clone().requires_grad_()
        loss_old = ns_v["support_height_loss"](pred_old, ref, moving)
        loss_new = support_height_loss(pred_new, ref, moving)
        loss_old.backward(); loss_new.backward()
        ok = (loss_old.dtype == loss_new.dtype and loss_old.shape == loss_new.shape
              and tensor_bytes(loss_old) == tensor_bytes(loss_new) and tensor_bytes(pred_old.grad) == tensor_bytes(pred_new.grad))
        add(f"vertical_loss_case_{seed}", ok, {"loss_old": tensor_snapshot(loss_old), "loss_new": tensor_snapshot(loss_new), "grad_equal": tensor_bytes(pred_old.grad) == tensor_bytes(pred_new.grad)})
    # exception semantics
    points = torch.zeros(2, 4, 3)
    for label, old_args, new_args in (
        ("wrong_shape", (points[:, :3], points[:, :3], torch.tensor([True, False])), (points[:, :3], points[:, :3], torch.tensor([True, False]))),
        ("wrong_side_count", (points, points, torch.tensor([True])), (points, points, torch.tensor([True]))),
    ):
        old_err = new_err = None
        try:
            ns_v["support_height_loss"](*old_args)
        except Exception as exc:
            old_err = (type(exc).__name__, str(exc))
        try:
            support_height_loss(*new_args)
        except Exception as exc:
            new_err = (type(exc).__name__, str(exc))
        add(f"vertical_exception_{label}", old_err == new_err and old_err is not None, {"old": old_err, "new": new_err})

    # foot_gradient
    old_g_path = ROOT / "outputs/training/foot_gradient_study/gradient_model.py"
    ns_g = {"torch": torch, "nn": nn, "F": F}
    g_meta = load_old(old_g_path, ["LEGS", "SplitLower", "lifted_leg_only"], ns_g)
    add("gradient_LEGS_equal", tuple(map(tuple, ns_g["LEGS"])) == tuple(map(tuple, LEGS)), {"old": ns_g["LEGS"], "new": LEGS})
    torch.manual_seed(20261217)
    indices = torch.tensor([0, 3, 6, 12, 15, 21, 24, 30, 33, 66])
    base = nn.Linear(135, len(indices))
    old_head = ns_g["SplitLower"](base, indices)
    new_head = SplitLower(base, indices)
    features = torch.randn(3, 135)
    out_old = old_head(features)
    out_new = new_head(features)
    torch.testing.assert_close(base(features), out_new, rtol=0., atol=0.)
    ok = tensor_bytes(out_old) == tensor_bytes(out_new) and [g.out_features for g in old_head.adapters] == [g.out_features for g in new_head.adapters] and all(not p.requires_grad for p in base.parameters())
    add("gradient_SplitLower_initial", ok, {"old": tensor_snapshot(out_old), "new": tensor_snapshot(out_new), "adapters": [g.out_features for g in new_head.adapters]})
    # non-zero adapter equivalence with identical synthetic adapter weights
    torch.manual_seed(20261218)
    for adapter_old, adapter_new in zip(old_head.adapters, new_head.adapters, strict=True):
        state = {"weight": torch.randn_like(adapter_old.weight), "bias": torch.randn_like(adapter_old.bias)}
        adapter_old.load_state_dict(state); adapter_new.load_state_dict(state)
    features2 = torch.randn(2, 135)
    o2 = old_head(features2); n2 = new_head(features2)
    add("gradient_SplitLower_nonzero_adapters", tensor_bytes(o2) == tensor_bytes(n2), {"old": tensor_snapshot(o2), "new": tensor_snapshot(n2)})
    for seed, sides in enumerate(([1, -1, 0], [0, 1, 1], [-1, -1, 1])):
        torch.manual_seed(20261219 + seed)
        q = torch.randn(len(sides), 55, 3, requires_grad=True)
        t = torch.randn(len(sides), 3, requires_grad=True)
        qn = q.detach().clone().requires_grad_()
        tn = t.detach().clone().requires_grad_()
        side = torch.tensor(sides)
        mq_old, mt_old = ns_g["lifted_leg_only"](q, t, side)
        mq_new, mt_new = lifted_leg_only(qn, tn, side)
        (mq_old.sum() + mt_old.sum()).backward()
        (mq_new.sum() + mt_new.sum()).backward()
        ok = (tensor_bytes(mq_old) == tensor_bytes(mq_new) and tensor_bytes(mt_old) == tensor_bytes(mt_new)
              and tensor_bytes(q.grad) == tensor_bytes(qn.grad) and t.grad is None and tn.grad is None)
        add(f"gradient_lifted_leg_only_case_{seed}", ok, {"side": sides, "q_grad_equal": tensor_bytes(q.grad) == tensor_bytes(qn.grad)})

    # support_margin
    old_m_path = ROOT / "outputs/training/support_margin_study/margin_model.py"
    ns_m = {"torch": torch, "F": F}
    m_meta = load_old(old_m_path, ["margin_loss", "planted_loss"], ns_m)
    for seed, vals in enumerate(([-.005, .005, .002, .0008, .004], [-.02, .01, .006, -.001, .003])):
        gaps_old = torch.tensor(vals, requires_grad=True)
        gaps_new = gaps_old.detach().clone().requires_grad_()
        lo = ns_m["margin_loss"](gaps_old).sum(); ln = margin_loss(gaps_new).sum()
        lo.backward(); ln.backward()
        ok = tensor_bytes(lo) == tensor_bytes(ln) and tensor_bytes(gaps_old.grad) == tensor_bytes(gaps_new.grad)
        add(f"margin_loss_case_{seed}", ok, {"loss_old": tensor_snapshot(lo), "loss_new": tensor_snapshot(ln), "grad_equal": tensor_bytes(gaps_old.grad) == tensor_bytes(gaps_new.grad)})
    for seed, side_vals in enumerate(([1, -1, 0], [0, 0, 1], [-1, -1, 1])):
        torch.manual_seed(20261220 + seed)
        gaps_old = torch.randn(len(side_vals), 2, requires_grad=True)
        gaps_new = gaps_old.detach().clone().requires_grad_()
        side = torch.tensor(side_vals)
        lo = ns_m["planted_loss"](gaps_old, side)
        ln = planted_loss(gaps_new, side)
        lo.backward(); ln.backward()
        ok = tensor_bytes(lo) == tensor_bytes(ln) and tensor_bytes(gaps_old.grad) == tensor_bytes(gaps_new.grad)
        add(f"planted_loss_case_{seed}", ok, {"side": side_vals, "loss_old": tensor_snapshot(lo), "loss_new": tensor_snapshot(ln), "grad_equal": tensor_bytes(gaps_old.grad) == tensor_bytes(gaps_new.grad)})

    # Old test method presence and new test mapping
    test_map = []
    for exp in rules["migrated_experiments"]:
        for test_rel in exp["tests"]:
            old_test = ROOT / test_rel
            tree = ast.parse(old_test.read_text(encoding="utf-8"))
            methods = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    methods.append({"name": node.name, "lineno": node.lineno})
            expected = exp["migrated_test_methods"]
            present = sorted(m["name"] for m in methods)
            ok = sorted(expected) == present
            add(f"old_test_methods_present_{test_rel}", ok, {"old_file": test_rel, "sha256": sha_file(old_test), "methods": methods, "expected": expected})
            new_test_file = ROOT / rules["target_test_file"]
            new_text = new_test_file.read_text(encoding="utf-8")
            missing_new = [name for name in expected if name not in new_text]
            add(f"new_tests_contain_semantics_{test_rel}", not missing_new, {"new_test_file": rules["target_test_file"], "migrated_methods": expected, "missing": missing_new})
            test_map.append({"old_test_file": test_rel, "old_test_sha256": sha_file(old_test), "methods": methods, "new_test_file": rules["target_test_file"], "new_test_sha256": sha_file(new_test_file)})

    # new package source dependency check (pure AST, no legacy/io)
    new_files = sorted((ROOT / "experiments/legacy_repro").rglob("*.py"))
    forbidden_roots = {"outputs", "research", "code", "training", "sys", "os", "subprocess", "importlib"}
    dep_checks = []
    for p in new_files:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        bad = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in forbidden_roots or a.name.split(".")[0] not in {"torch", "experiments"}:
                        bad.append(a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    if node.module.split(".")[0] in forbidden_roots or node.module.split(".")[0] not in {"torch", "experiments"}:
                        bad.append(node.module)
        dep_checks.append({"file": p.relative_to(ROOT).as_posix(), "sha256": sha_file(p), "bad_imports": bad})
    add("new_package_no_legacy_io_imports", all(not x["bad_imports"] for x in dep_checks), dep_checks)

    result = {
        "schema_version": 1, "stage": "R3-D", "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
        "method": "old historical files parsed with ast; only selected pure function/class/constant AST nodes compiled in isolated namespace with torch/nn/F; never imported; new package imported explicitly; fixed-seed synthetic tensors compare values, dtypes, shapes, raw bytes and gradients",
        "old_sources": {
            "outputs/training/support_vertical_study/vertical_loss.py": {"sha256": sha_file(ROOT / "outputs/training/support_vertical_study/vertical_loss.py"), "symbols": v_meta},
            "outputs/training/foot_gradient_study/gradient_model.py": {"sha256": sha_file(ROOT / "outputs/training/foot_gradient_study/gradient_model.py"), "symbols": g_meta},
            "outputs/training/support_margin_study/margin_model.py": {"sha256": sha_file(ROOT / "outputs/training/support_margin_study/margin_model.py"), "symbols": m_meta},
        },
        "new_sources": dep_checks,
        "test_mapping": test_map,
        "symbol_count": sum(len(exp["symbols"]) for exp in rules["migrated_experiments"]),
        "migrated_test_semantics_count": sum(len(exp["migrated_test_methods"]) for exp in rules["migrated_experiments"]),
        "checks": checks,
        "all_checks_pass": all(c["status"] == "PASS" for c in checks),
        "max_abs_diff": 0.0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checks": len(checks), "sha256": sha_file(args.out)}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
