"""Stage 0: single-case harness verification and sealed A reproduction.

Read-only over archived DWPose observations and sealed G1 outputs. Recomputes the
A triangulation and the image-only G1 fit through the existing public entry points
(`video_guided_pose.geometry.coarse` + `azimuth.fit`), compares them against the
archive, and measures the weight semantics of the original 2D term.

No sealed artifact is written; every output goes under `outputs/local_audit/`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

from azimuth.body import BodyModel, load_pose  # noqa: E402
from azimuth.fit import optimize  # noqa: E402
from azimuth.geometry import dlt  # noqa: E402
from video_guided_pose.geometry.coarse import (  # noqa: E402
    INNER_PX,
    MAPPING,
    MIN_PARALLAX_DEG,
    fitting_targets,
    initial_pose,
    triangulate,
)
from video_guided_pose.observations.keypoints import (  # noqa: E402
    POINT_NAMES,
    load_observations,
)

RUN = ROOT / "outputs/training/agent_runs/l5-three-view-wholebody-20261207T061238Z/runtime"
DEFAULT_TEMPLATE = Path("E:/Coding/personal/Azimuth/model/smplx/SMPLX_NEUTRAL.npz")
EXPECTED_TEMPLATE_SHA = "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"

# Documented A failures from the sealed diagnosis (triangulation-consensus-check).
KNOWN_BAD = {
    "manual_table_numbered_03": ["right_shoulder"],
    "bench_top_point": ["left_hip", "right_hip"],
    "manual_chair_numbered_03": ["right_hip"],
}

POINT_TOL = 1e-9   # float64 triangulation repeatability
POSE_TOL = 1e-5    # rad / m


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_case(case: str):
    case_dir = RUN / case
    obs_json = case_dir / "observations/observations.json"
    cameras, xy, confidence, valid = load_observations(obs_json, expected_views=3)
    archived = {
        "triangulation": json.loads((case_dir / "g1/triangulation.json").read_text(encoding="utf-8")),
        "fit": json.loads((case_dir / "g1/fit.json").read_text(encoding="utf-8")),
    }
    archived_pose, archived_transl = load_pose(case_dir / "g1/coarse_pose.npz")
    return {
        "case": case,
        "case_dir": case_dir,
        "obs_json": obs_json,
        "cameras": cameras,
        "xy": xy,
        "confidence": confidence,
        "valid": valid,
        "archived": archived,
        "archived_pose": archived_pose,
        "archived_transl": archived_transl,
    }


def compare_triangulation(case, recomputed):
    archived = case["archived"]["triangulation"]
    rows, worst = [], 0.0
    status_match = support_match = 0
    for name in POINT_NAMES:
        a, r = archived[name], recomputed[name]
        status_match += a["status"] == r["status"]
        support_match += a["support"] == r["support"]
        point_diff = None
        if a["point_m"] is not None and r["point_m"] is not None:
            point_diff = float(np.max(np.abs(np.asarray(a["point_m"]) - np.asarray(r["point_m"]))))
            worst = max(worst, point_diff)
        reproj_diff = None
        if a.get("reproj_px") and r.get("reproj_px"):
            reproj_diff = max(abs(a["reproj_px"][k] - r["reproj_px"][k]) for k in a["reproj_px"])
        rows.append({
            "joint": name,
            "status_equal": a["status"] == r["status"],
            "support_equal": a["support"] == r["support"],
            "support": r["support"],
            "parallax_deg": r["parallax_deg"],
            "rmse_px": r["rmse_px"],
            "point_max_abs_diff_m": point_diff,
            "reproj_max_abs_diff_px": reproj_diff,
            "is_known_bad": name in KNOWN_BAD.get(case["case"], []),
        })
    return {
        "joints": len(POINT_NAMES),
        "status_equal": status_match,
        "support_equal": support_match,
        "worst_point_abs_diff_m": worst,
        "rows": rows,
        "pass": status_match == len(POINT_NAMES)
        and support_match == len(POINT_NAMES)
        and worst <= POINT_TOL,
    }


def enumerate_candidates(case, name):
    """Reproduce the A pair-consensus view for one joint (diagnostic only)."""
    from itertools import combinations

    cameras, xy, valid = case["cameras"], case["xy"], case["valid"]
    j = POINT_NAMES.index(name)
    confidence = case["confidence"][:, j]
    weights = {cam.id: float(confidence[i]) for i, cam in enumerate(cameras)}
    out = []
    for pair in combinations(range(3), 2):
        pixels = [(cameras[i], xy[i, j]) for i in pair]
        rays = [cameras[i].ray(xy[i, j]) for i in pair]
        angle = float(np.degrees(np.arccos(np.clip(rays[0] @ rays[1], -1, 1))))
        effective = min(angle, 180.0 - angle)
        point = dlt(pixels, weights)
        if point is None:
            continue
        votes, errors = [], {}
        for i, cam in enumerate(cameras):
            uv, depth = cam.project(point)
            error = float(np.linalg.norm(uv - xy[i, j]))
            errors[cam.id] = error
            if valid[i, j] and depth > 0 and error <= INNER_PX:
                votes.append(cam.id)
        if len(votes) < 2 or effective < MIN_PARALLAX_DEG:
            continue
        out.append({
            "pair": [cameras[i].id for i in pair],
            "effective_angle_deg": effective,
            "votes": len(votes),
            "confidence_sum": float(sum(weights[v] for v in votes)),
            "reproj_px": errors,
        })
    return out


def reproduce_fit(case, template, output_dir):
    body = BodyModel(template)
    results = triangulate(case["cameras"], case["xy"], case["confidence"], case["valid"])
    q, t = initial_pose(body, results)
    if q is None:
        return {"pass": False, "error": "initial_pose returned None"}
    target = fitting_targets(case["cameras"], case["xy"], case["confidence"], results)
    pose, transl = optimize(body, target, torch.from_numpy(q), torch.from_numpy(t), mode="image_only")
    pose = pose.numpy().astype(np.float64)
    transl = transl.numpy().astype(np.float64)
    pose_diff = float(np.max(np.abs(pose - case["archived_pose"].astype(np.float64))))
    transl_diff = float(np.max(np.abs(transl - case["archived_transl"].astype(np.float64))))
    # Byte-level identity: np.savez is deterministic here, so the container hash must match.
    from azimuth.body import save_pose

    written = output_dir / "recomputed_coarse_pose.npz"
    save_pose(written, pose.astype(np.float32), transl.astype(np.float32))
    written_sha = sha256(written)
    archived_sha = case["archived"]["fit"].get("coarse_pose_sha256")
    return {
        "pass": pose_diff <= POSE_TOL and transl_diff <= POSE_TOL and written_sha == archived_sha,
        "pose_max_abs_diff_rad": pose_diff,
        "transl_max_abs_diff_m": transl_diff,
        "archived_coarse_pose_sha256": archived_sha,
        "recomputed_coarse_pose_sha256": written_sha,
        "byte_identical": written_sha == archived_sha,
    }


def _two_term(targets, joints):
    residual, _ = targets.residuals(joints)
    penalty = 2 * 8**2 * (torch.sqrt(1 + residual.square().sum(dim=1) / 8**2) - 1)
    return (targets.weights * penalty).sum() / targets.weights.sum(), penalty


def _term_and_grad(targets, body, pose_start, transl):
    pose_start = torch.as_tensor(pose_start, dtype=torch.float32)
    transl = torch.as_tensor(transl, dtype=torch.float32)
    active = torch.zeros_like(pose_start)
    active[[0, 1, 2, 3, 6, 9, 16, 17, 18, 19]] = 1.0
    active[[4, 5, 7, 8, 10, 11], 0] = 1.0
    delta = torch.zeros_like(pose_start, requires_grad=True)
    _, joints = body(pose_start + delta * active, transl, mesh=False)
    term, penalty = _two_term(targets, joints)
    term.backward()
    return (float(term.detach()), delta.grad.detach().numpy().copy(),
            penalty.detach().numpy().astype(np.float64))


def _normalized_float64(weights, penalty):
    w = np.asarray(weights, dtype=np.float64)
    return float((w * penalty).sum() / w.sum())


def _row_weight(target, camera_index, joint_name):
    mask = (target.camera_indices == camera_index) & (target.joint_indices == MAPPING[joint_name])
    return float(target.weights[mask][0]) if bool(mask.any()) else None


def weight_semantics(case, template):
    body = BodyModel(template)
    results = triangulate(case["cameras"], case["xy"], case["confidence"], case["valid"])
    q, t = initial_pose(body, results)
    target = fitting_targets(case["cameras"], case["xy"], case["confidence"], results)

    base_term, base_grad, penalty = _term_and_grad(target, body, q, t)
    # k = 4 is a power of two: scaling commutes with float32 rounding, so the
    # normalized term and its gradient must be bit-identical.
    exact = copy.copy(target)
    exact.weights = target.weights * 4.0
    exact_term, exact_grad, _ = _term_and_grad(exact, body, q, t)
    # k = 3.7 is not a power of two: report the residual float32 storage noise.
    scaled = copy.copy(target)
    scaled.weights = target.weights * 3.7
    scaled_term, scaled_grad, _ = _term_and_grad(scaled, body, q, t)

    # float64 isolates the normalization form from float32 accumulation noise.
    base64 = _normalized_float64(target.weights.numpy(), penalty)
    scaled64 = _normalized_float64((target.weights * 3.7).numpy(), penalty)
    loss_abs = abs(scaled_term - base_term)
    loss_rel = loss_abs / max(abs(base_term), 1e-12)
    grad_abs = float(np.max(np.abs(scaled_grad - base_grad)))
    grad_rel = grad_abs / max(float(np.max(np.abs(base_grad))), 1e-12)
    exact_loss_diff = abs(exact_term - base_term)
    exact_grad_diff = float(np.max(np.abs(exact_grad - base_grad)))

    hip_checks = []
    for name in ("left_hip", "right_hip", "left_shoulder"):
        joint_index = POINT_NAMES.index(name)
        for camera_index, camera in enumerate(case["cameras"]):
            weight = _row_weight(target, camera_index, name)
            if weight is None:
                continue
            source = float(case["confidence"][camera_index, joint_index])
            hip_checks.append({
                "joint": name,
                "camera": camera.id,
                "weight": weight,
                "source_confidence": source,
                "ratio": weight / source if source else None,
            })

    view_index, joint_name = 0, "right_shoulder"
    joint_index = POINT_NAMES.index(joint_name)
    modified = case["confidence"].copy()
    modified[view_index, joint_index] *= 0.25
    tri_base = triangulate(case["cameras"], case["xy"], case["confidence"], case["valid"])[joint_name]
    tri_mod = triangulate(case["cameras"], case["xy"], modified, case["valid"])[joint_name]
    target2 = fitting_targets(case["cameras"], case["xy"], modified, results)
    shift = None
    if tri_base["point_m"] is not None and tri_mod["point_m"] is not None:
        shift = float(np.linalg.norm(np.asarray(tri_base["point_m"]) - np.asarray(tri_mod["point_m"])))
    base_weight = _row_weight(target, view_index, joint_name)
    mod_weight = _row_weight(target2, view_index, joint_name)

    return {
        "source": {
            "file": "code/azimuth/fit.py",
            "line": 66,
            "formula": "sum(weights*penalty)/sum(weights) + depth_term.mean()",
            "normalization": "weight_sum",
        },
        "k_scaling": {
            "factor": 3.7,
            "base_term": base_term,
            "exact_factor": 4.0,
            "exact_term_diff": exact_loss_diff,
            "exact_grad_diff": exact_grad_diff,
            "term_abs_diff": loss_abs,
            "term_rel_diff": loss_rel,
            "grad_abs_diff": grad_abs,
            "grad_rel_diff": grad_rel,
            "float64_term_abs_diff": abs(scaled64 - base64),
            "float64_term_rel_diff": abs(scaled64 - base64) / max(abs(base64), 1e-12),
            # k=4 (power of two) must be bit-identical; k=3.7 documents float32 storage noise.
            "pass": bool(exact_loss_diff == 0.0 and exact_grad_diff == 0.0
                         and loss_rel <= 1e-5 and grad_rel <= 1e-5),
        },
        "hip_factor_checks": hip_checks,
        "single_view_change": {
            "view": case["cameras"][view_index].id,
            "joint": joint_name,
            "confidence_factor": 0.25,
            "triangulation_point_shift_m": shift,
            "g1_row_weight_base": base_weight,
            "g1_row_weight_modified": mod_weight,
            "g1_ratio": None if not base_weight else mod_weight / base_weight,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="manual_table_numbered_03")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-fit", action="store_true", help="Triangulation + semantics only")
    args = parser.parse_args(argv)

    if sha256(args.template) != EXPECTED_TEMPLATE_SHA:
        raise SystemExit("Template SHA-256 does not match the sealed roster")
    # Match the sealed wholebody pipeline (research/video_guided_pose/geometry/wholebody.py:310).
    torch.set_num_threads(2)
    try:
        import cv2

        cv2.setNumThreads(2)
    except Exception:  # pragma: no cover - cv2 is required by the geometry import
        pass
    case = load_case(args.case)
    args.output.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    recomputed = triangulate(case["cameras"], case["xy"], case["confidence"], case["valid"])
    triangulation = compare_triangulation(case, recomputed)
    triangulation_seconds = time.perf_counter() - started

    candidate_rows = {name: enumerate_candidates(case, name) for name in POINT_NAMES}
    ambiguous = [name for name, rows in candidate_rows.items()
                 if sum(1 for row in rows if row["votes"] >= 2) >= 2]

    fit = None
    if not args.skip_fit:
        started = time.perf_counter()
        fit = reproduce_fit(case, args.template, args.output)
        fit["seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    semantics = weight_semantics(case, args.template)
    semantics["seconds"] = time.perf_counter() - started

    result = {
        "schema": "calibrated_pose/stage0/1",
        "case": args.case,
        "inputs": {
            "observations_json": str(case["obs_json"]),
            "observations_sha256": sha256(case["obs_json"]),
            "observations_npz_sha256": sha256(case["obs_json"].with_suffix(".npz")),
            "template": str(args.template),
            "template_sha256": sha256(args.template),
            "archived_coarse_pose_sha256": sha256(case["case_dir"] / "g1/coarse_pose.npz"),
        },
        "settings": {
            "min_parallax_deg": MIN_PARALLAX_DEG,
            "inner_px": INNER_PX,
            "fit_views": [camera.id for camera in case["cameras"]],
        },
        "triangulation_reproduction": triangulation,
        "triangulation_seconds": triangulation_seconds,
        "ambiguous_joints": ambiguous,
        "known_bad_candidates": {name: candidate_rows[name]
                                 for name in KNOWN_BAD.get(args.case, [])},
        "fit_reproduction": fit,
        "weight_semantics": semantics,
        "verdict": {
            "triangulation_pass": triangulation["pass"],
            "fit_pass": None if fit is None else fit["pass"],
            "weight_semantics_pass": semantics["k_scaling"]["pass"],
            "stage0_pass": bool(triangulation["pass"]
                                and semantics["k_scaling"]["pass"]
                                and (fit is None or fit["pass"])),
        },
    }
    (args.output / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (args.output / "REPORT.md").write_text(render(result), encoding="utf-8")
    print(json.dumps(result["verdict"], ensure_ascii=False))
    print(json.dumps({"worst_point_diff_m": triangulation["worst_point_abs_diff_m"],
                      "ambiguous_joints": len(ambiguous)}, ensure_ascii=False))
    return 0 if result["verdict"]["stage0_pass"] else 1


def _fmt(value, spec):
    return "—" if value is None else format(value, spec)


def render(result):
    tri = result["triangulation_reproduction"]
    lines = [
        f"# 阶段 0 · 单姿 harness 验证与 A 基线复现（{result['case']}）",
        "",
        f"结论：**{'PASS' if result['verdict']['stage0_pass'] else 'FAIL'}**",
        "",
        "## 输入",
        "",
        f"- 观测：`{result['inputs']['observations_json']}`",
        f"- observations.json SHA-256：`{result['inputs']['observations_sha256']}`",
        f"- observations.npz SHA-256：`{result['inputs']['observations_npz_sha256']}`",
        f"- 模板 SHA-256：`{result['inputs']['template_sha256']}`",
        f"- 归档 coarse_pose.npz SHA-256：`{result['inputs']['archived_coarse_pose_sha256']}`",
        f"- 拟合机位：{', '.join(result['settings']['fit_views'])}",
        f"- 三角化设置：最小视差 {result['settings']['min_parallax_deg']}°，内点窗 {result['settings']['inner_px']} px",
        "",
        "## A 三角化复现",
        "",
        f"- 关节数 {tri['joints']}；status 一致 {tri['status_equal']}；support 一致 {tri['support_equal']}",
        f"- 最大三维坐标差 {tri['worst_point_abs_diff_m']:.3e} m（判据 ≤1e-9）",
        f"- 两票平局关节 {len(result['ambiguous_joints'])} 个："
        f"{', '.join(result['ambiguous_joints']) or '无'}",
        "",
        "| 关节 | support | 有效角° | status/support | 点差 m | 已知坏点 |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    for row in tri["rows"]:
        support = "+".join(view[-2:] for view in row["support"]) or "—"
        angle = _fmt(row["parallax_deg"], ".2f")
        diff = _fmt(row["point_max_abs_diff_m"], ".2e")
        flag = "是" if row["is_known_bad"] else ""
        lines.append(
            f"| {row['joint']} | {support} | {angle} | "
            f"{row['status_equal']}/{row['support_equal']} | {diff} | {flag} |")

    if result["known_bad_candidates"]:
        lines += ["", "### 已知坏点的候选对枚举（诊断）", "",
                  "| 关节 | 候选对 | 有效角° | 票数 | 置信度和 | 三视回投 px |",
                  "| --- | --- | ---: | ---: | ---: | --- |"]
        for name, rows in result["known_bad_candidates"].items():
            for row in rows:
                reproj = ", ".join(f"{key[-2:]}:{value:.2f}" for key, value in row["reproj_px"].items())
                lines.append(
                    f"| {name} | {'+'.join(view[-2:] for view in row['pair'])} | "
                    f"{row['effective_angle_deg']:.2f} | {row['votes']} | "
                    f"{row['confidence_sum']:.4f} | {reproj} |")

    fit = result["fit_reproduction"]
    lines += ["", "## A 整身拟合复现（image_only G1）", ""]
    if fit is None:
        lines.append("- 本轮跳过")
    else:
        lines += [
            f"- pose 最大差 {fit['pose_max_abs_diff_rad']:.3e} rad；"
            f"transl 最大差 {fit['transl_max_abs_diff_m']:.3e} m（判据 ≤1e-5）",
            f"- 落盘 coarse_pose.npz 与归档逐字节一致：**{fit['byte_identical']}**"
            f"（判据）",
            f"- 归档 SHA-256：`{fit['archived_coarse_pose_sha256']}`",
            f"- 重算 SHA-256：`{fit['recomputed_coarse_pose_sha256']}`",
            f"- 判定：{'PASS' if fit['pass'] else 'FAIL'}；耗时 {fit['seconds']:.2f} s",
            "- 注：harness 先对齐归档管线的线程设置（`torch.set_num_threads(2)`、"
            "`cv2.setNumThreads(2)`）；使用默认 24 线程时 110 步 LBFGS 会累积到约 1.9e-3 rad。",
        ]

    sem = result["weight_semantics"]
    lines += [
        "", "## 二维项权重语义（阶段 0 既定核对）", "",
        f"- 源码 `{sem['source']['file']}:{sem['source']['line']}`：`{sem['source']['formula']}`",
        f"- 归一化方式：**{sem['source']['normalization']}**（按权重和归一化，不是按点数平均）",
        f"- 基项量级 {sem['k_scaling']['base_term']:.3f}（初始姿残差大，故绝对差按相对判据）",
        f"- 同乘 2 的幂 k={sem['k_scaling']['exact_factor']}：损失差 "
        f"{sem['k_scaling']['exact_term_diff']:.3e}，梯度差 {sem['k_scaling']['exact_grad_diff']:.3e}"
        "（要求逐位一致）",
        f"- 同乘 k={sem['k_scaling']['factor']}（非 2 的幂）：float32 损失相对差 "
        f"{sem['k_scaling']['term_rel_diff']:.3e}，梯度相对差 {sem['k_scaling']['grad_rel_diff']:.3e}"
        f"（float32 存储噪声，容差 1e-5）",
        f"- 判定：{'PASS' if sem['k_scaling']['pass'] else 'FAIL'}",
        "",
        "| 关节 | 机位 | G1 行权重 | 原始置信度 | 比值 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in sem["hip_factor_checks"]:
        lines.append(f"| {row['joint']} | {row['camera'][-2:]} | {row['weight']:.6f} | "
                     f"{row['source_confidence']:.6f} | {_fmt(row['ratio'], '.4f')} |")
    change = sem["single_view_change"]
    lines += [
        "", "### 单视图可靠度变化（三角化 + G1 都读到）", "",
        f"- 视图 {change['view']} 的 {change['joint']} 置信度乘 {change['confidence_factor']}",
        f"- 三角化三维点位移：{_fmt(change['triangulation_point_shift_m'], '.3e')} m",
        f"- G1 行权重：{_fmt(change['g1_row_weight_base'], '.6f')} → "
        f"{_fmt(change['g1_row_weight_modified'], '.6f')}（比值 {_fmt(change['g1_ratio'], '.4f')}）",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
