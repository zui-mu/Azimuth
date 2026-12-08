"""Bounded support re-selection guard and the zero-training revote ablation.

The guard sits between Raw_A's pair-consensus triangulation and the full revote
that the sealed ``Calib_Full`` arm performs. For every ``(view, joint)`` slot it
either accepts the revote (corrected pixels, new support) or falls back to
refitting the corrected pixels on Raw_A's original support. No learned weight is
ever allowed to re-select support outside the guard, and no guard threshold is
derived from the development split.

Tier-1 rejects a revote when the new support loses parallax, when the pose is
structurally arm-gapped, when Raw_A had no point, or when the revote itself
fails. Tier-2 adds a single rule for 2-view-to-2-view swaps whose 3-D point
jumps a lot while still carrying low bounded reliability. Tier-2 is a parallel
arm, never a default.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from calibrated_pose.cp2_fidelity import fixed_refit_joint
from video_guided_pose.geometry.coarse import triangulate
from video_guided_pose.observations.keypoints import JOINT_IDS, POINT_NAMES

ARM_LANDMARKS = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow")
MIN_PARALLAX_DROP_DEG = 5.0
STRUCTURAL_ARM_GAP = 2
TIER2_JUMP_MM = 200.0
TIER2_RELIABILITY_MAX = 0.5

TIER1_REASONS = ("raw_unobserved", "revote_failed", "structural_arm_gap",
                 "parallax_collapse")
TIER2_REASONS = ("tier2_unreliable_jump",)

ARMS = (
    {"id": "R0", "pixels": "raw", "triangulation": "A", "reliability": "raw",
     "hip": 0.12, "scope": "train+dev", "note": "frozen baseline"},
    {"id": "B1", "pixels": "raw", "triangulation": "A", "reliability": "raw",
     "hip": 1.0, "scope": "train+dev", "note": "hip unbound only"},
    {"id": "B2", "pixels": "old_full_offset", "triangulation": "fixed_A",
     "reliability": "bounded", "hip": 1.0, "scope": "train+dev",
     "note": "fixed support + bounded reliability + hip unbound"},
    {"id": "B2_fid", "pixels": "fidelity_step150_offset", "triangulation": "fixed_A",
     "reliability": "bounded", "hip": 1.0, "scope": "train_only",
     "note": "fidelity offsets, contour backfill for the 20 training poses only"},
    {"id": "A1", "pixels": "old_full_offset", "triangulation": "guarded_T1",
     "reliability": "bounded", "hip": 0.12, "scope": "train+dev",
     "note": "Tier-1 guard, frozen hip"},
    {"id": "A2-T1", "pixels": "old_full_offset", "triangulation": "guarded_T1",
     "reliability": "bounded", "hip": 1.0, "scope": "train+dev",
     "note": "Tier-1 guard + hip unbound"},
    {"id": "A2-T2", "pixels": "old_full_offset", "triangulation": "guarded_T2",
     "reliability": "bounded", "hip": 1.0, "scope": "train+dev",
     "note": "Tier-1+Tier-2 guard + hip unbound"},
    {"id": "A3", "pixels": "old_full_offset", "triangulation": "guarded_T1",
     "reliability": "bounded", "hip": "fold_selected", "scope": "train+dev",
     "note": "Tier-1 guard + hip chosen inside each training fold"},
)

PROTOCOL_SCHEMA = "calibrated_pose/cp2_revote_guard/1"


# ---------------------------------------------------------------------------
# guard primitives
# ---------------------------------------------------------------------------
def structural_arm_gap(raw_results):
    """True when at least two of the four arm landmarks failed on Raw_A."""
    missing = [name for name in ARM_LANDMARKS
               if raw_results[name]["status"] != "observed"]
    return len(missing) >= STRUCTURAL_ARM_GAP, missing


def decide(name, raw, full, tier, arm_gap, cameras, reliability, joint,
           arm_gap_enabled=True):
    """Return (allowed, reason, features) for one joint's revote."""
    index = {camera.id: i for i, camera in enumerate(cameras)}
    features = {"raw_status": raw["status"], "revote_status": full["status"],
                "raw_support": list(raw["support"]), "revote_support": list(full["support"]),
                "raw_parallax_deg": raw.get("parallax_deg"),
                "revote_parallax_deg": full.get("parallax_deg"),
                "jump_mm": None, "revote_reliability": None}
    if raw["point_m"] is not None and full["point_m"] is not None:
        features["jump_mm"] = float(np.linalg.norm(
            np.asarray(raw["point_m"], dtype=float)
            - np.asarray(full["point_m"], dtype=float)) * 1000.0)
    covered = [index[camera_id] for camera_id in full["support"] if camera_id in index]
    if covered:
        features["revote_reliability"] = float(np.mean(
            [reliability[i, joint] for i in covered]))
    if raw["status"] != "observed":
        return False, "raw_unobserved", features
    if full["status"] != "observed":
        return False, "revote_failed", features
    if arm_gap_enabled and arm_gap:
        return False, "structural_arm_gap", features
    if full["parallax_deg"] < raw["parallax_deg"] - MIN_PARALLAX_DROP_DEG:
        return False, "parallax_collapse", features
    if tier >= 2 and arm_gap_enabled and len(raw["support"]) == 2 and len(full["support"]) == 2:
        jump = features["jump_mm"] or 0.0
        rel = features["revote_reliability"]
        if jump > TIER2_JUMP_MM and (rel is None or rel < TIER2_RELIABILITY_MAX):
            return False, "tier2_unreliable_jump", features
    return True, "allowed", features


def guarded_triangulation(cameras, raw_uv, raw_reliability, raw_valid,
                          corrected_uv, corrected_reliability, corrected_valid,
                          raw_confidence, tier, arm_gap_enabled=True):
    """Raw_A vs full revote, bound by the guard; returns results + decisions.

    An allowed joint keeps the full revote (corrected pixels, new support). A
    rejected joint refits the corrected pixels on Raw_A's support with the raw
    detector confidence, mirroring the fixed-support arm. Raw_A never gains a
    point it did not have.
    """
    cameras = list(cameras)
    raw = triangulate(cameras, raw_uv, raw_reliability, raw_valid)
    full = triangulate(cameras, corrected_uv, corrected_reliability, corrected_valid)
    gap, missing = structural_arm_gap(raw)
    results, decisions = {}, {}
    for joint, name in enumerate(POINT_NAMES):
        allowed, reason, features = decide(
            name, raw[name], full[name], tier, gap, cameras, corrected_reliability,
            joint, arm_gap_enabled=arm_gap_enabled)
        if allowed:
            results[name] = full[name]
        else:
            per_pixel = {camera.id: corrected_uv[i, joint]
                         for i, camera in enumerate(cameras) if corrected_valid[i, joint]}
            per_weight = {camera.id: float(raw_confidence[i, joint])
                          for i, camera in enumerate(cameras) if corrected_valid[i, joint]}
            results[name] = fixed_refit_joint(cameras, per_pixel, per_weight,
                                              raw[name]["support"])
        decisions[name] = {"joint": name, "tier": tier, "allowed": bool(allowed),
                           "reason": reason, "structural_arm_gap": bool(gap),
                           "missing_arm_landmarks": missing, **features}
    return results, decisions


def choose_hip(scores, default=0.12):
    """Pick the hip factor minimising pelvis+relative21 median; ties favour default.

    ``scores`` maps hip -> {"pelvis_median": x, "relative21_median": y}.
    """
    def objective(hip):
        row = scores[hip]
        return row["pelvis_median"] + row["relative21_median"]
    best = min(scores, key=lambda hip: (objective(hip), 0 if hip == default else 1))
    return best


# ---------------------------------------------------------------------------
# preregistration
# ---------------------------------------------------------------------------
def protocol_payload(roster_sha, cp2_protocol_sha, fid_protocol_sha,
                     cp2_weight_sha, fid_weight_sha, folds):
    return {
        "schema": PROTOCOL_SCHEMA,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "branch": "feat/video-guided-smplx-pilot",
        "baseline": "Raw_A (hip=0.12), original confidences, A triangulation",
        "training_updates": 0,
        "roster_sha256": roster_sha,
        "cp2_protocol_sha256": cp2_protocol_sha,
        "fid_protocol_sha256": fid_protocol_sha,
        "cp2_weight_sha256": cp2_weight_sha,
        "fid_weight_sha256": fid_weight_sha,
        "denominators": {"train_oof": 20, "development": 6},
        "folds": folds,
        "arms": list(ARMS),
        "guard": {
            "tier1": {
                "raw_unobserved": "Raw_A has no point for the joint; never add one",
                "revote_failed": "full revote produced no point",
                "structural_arm_gap": "at least two of left/right shoulder and left/right elbow are unobserved on Raw_A; the whole pose keeps Raw_A support",
                "parallax_collapse": "revote parallax < Raw_A parallax - 5.0 deg",
            },
            "tier2": {
                "tier2_unreliable_jump": "2-view-to-2-view swap with 3-D jump > 200 mm and bounded revote reliability < 0.5",
                "policy": "parallel arm only; not a default switch",
            },
            "fallback": "rejected joint refits corrected pixels on Raw_A support with raw detector confidence",
            "revote_weights": "full revote candidate uses bounded reliability in triangulation; fallback uses raw confidence",
        },
        "hip_selection": {
            "A3_objective": "minimise pelvis_median + relative21_median (no-contour G1) on each training fold's in-fold partition",
            "A3_tie": "favour 0.12",
            "A3_development": "hip selected by majority across the five folds; ties favour 0.12; used only for regression reporting",
        },
        "promotion_gates": {
            "completion": "20/20 no-contour and 20/20 contour on the 20 training OOF poses",
            "medians": "pelvis and relative21 medians improve >=5% vs Raw_A 0.12 in BOTH no-contour and contour stages",
            "long_tail": "contour per-pose relative21 max regression <= 20 mm; no-contour <= 25 mm",
            "floor": "absolute55 median not worse than Raw_A in both stages; 3-D bad points <= 54",
            "development": "never used for selection or thresholds; a contour relative21 median regression >5% means report-only, no promotion",
        },
        "prohibitions": ["no training", "no code/ changes", "no frozen baseline change",
                         "no outputs/training/ python files", "no commit/push",
                         "no development-split feature thresholds"],
    }


def write_protocol(out, roster_sha, cp2_protocol_sha, fid_protocol_sha,
                   cp2_weight_sha, fid_weight_sha, folds):
    path = out / "protocol_guard.json"
    if path.exists():
        raise FileExistsError(path)
    payload = protocol_payload(roster_sha, cp2_protocol_sha, fid_protocol_sha,
                               cp2_weight_sha, fid_weight_sha, folds)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    digest = _sha(path)
    (out / "protocol_guard.sha256").write_text(digest + "\n", encoding="utf-8")
    return digest


def read_protocol(out):
    path = out / "protocol_guard.json"
    digest = (out / "protocol_guard.sha256").read_text(encoding="utf-8").split()[0]
    if not path.exists() or _sha(path) != digest:
        raise ValueError("guard protocol hash mismatch")
    if json.loads(path.read_text(encoding="utf-8"))["training_updates"] != 0:
        raise ValueError("guard protocol must declare zero training updates")
    return json.loads(path.read_text(encoding="utf-8")), digest


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# report helpers
# ---------------------------------------------------------------------------
def _median(values):
    return float(statistics.median(values)) if values else None


def _mean(values):
    return float(statistics.mean(values)) if values else None


def summarize_arm(records, baseline, stages=("g1", "contour")):
    """Per-arm metrics with per-pose regression against the baseline arm."""
    out = {"cases": len(records)}
    for stage in stages:
        scored = [r for r in records if r.get(stage)]
        if not scored:
            out[stage] = None
            continue
        changes = [r[stage]["relative21_mm"] - baseline[r["case"]][stage]["relative21_mm"]
                   for r in scored
                   if baseline.get(r["case"], {}).get(stage)]
        worst = max(((r[stage]["relative21_mm"] - baseline[r["case"]][stage]["relative21_mm"],
                      r["case"]) for r in scored
                     if baseline.get(r["case"], {}).get(stage)), default=(None, None))
        max_change = max(changes) if changes else None
        out[stage] = {
            "completed": len(scored),
            "pelvis_median": _median([r[stage]["pelvis_mm"] for r in scored]),
            "pelvis_mean": _mean([r[stage]["pelvis_mm"] for r in scored]),
            "relative21_median": _median([r[stage]["relative21_mm"] for r in scored]),
            "relative21_mean": _mean([r[stage]["relative21_mm"] for r in scored]),
            "absolute55_median": _median([r[stage]["absolute55_mm"] for r in scored]),
            "absolute55_mean": _mean([r[stage]["absolute55_mm"] for r in scored]),
            "improved": sum(change < 0 for change in changes),
            "regressed": sum(change > 0 for change in changes),
            "max_regression_mm": max_change,
            "max_regression_case": worst[1] if (max_change or 0) > 0 else None,
        }
    return out


def _improves(candidate, baseline, field, ratio=0.95):
    if candidate is None or baseline is None:
        return False
    return candidate[field] <= ratio * baseline[field]


def evaluate_gate(arm, baseline, dev_arm, dev_baseline, expected=20):
    """Return per-gate booleans and the overall promotion flag (train only)."""
    g1, co = arm.get("g1"), arm.get("contour")
    raw_g1, raw_co = baseline.get("g1"), baseline.get("contour")
    gate = {}
    gate["completion"] = bool(
        g1 and co and g1["completed"] == expected and co["completed"] == expected)
    gate["medians"] = bool(
        g1 and co and _improves(g1, raw_g1, "pelvis_median")
        and _improves(g1, raw_g1, "relative21_median")
        and _improves(co, raw_co, "pelvis_median")
        and _improves(co, raw_co, "relative21_median"))
    gate["long_tail"] = bool(
        co and co["max_regression_mm"] is not None and co["max_regression_mm"] <= 20.0
        and g1 and g1["max_regression_mm"] is not None and g1["max_regression_mm"] <= 25.0)
    gate["floor"] = bool(
        g1 and co and g1["absolute55_median"] <= raw_g1["absolute55_median"]
        and co["absolute55_median"] <= raw_co["absolute55_median"]
        and arm["bad_points"] <= baseline["bad_points"])
    gate["development_safe"] = bool(
        dev_arm.get("contour") and dev_baseline.get("contour")
        and dev_arm["contour"]["relative21_median"]
        <= 1.05 * dev_baseline["contour"]["relative21_median"])
    gate["promotion"] = all(gate[key] for key in (
        "completion", "medians", "long_tail", "floor", "development_safe"))
    return gate


def _fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def render_report(out, protocol_digest, train_arms, dev_arms, gates,
                  guard_log, focus_cases, structural_gap_cases, arm_scope=None):
    arm_scope = arm_scope or {}

    def table(arms, title):
        lines = [f"### {title}", "",
                 "| 臂 | 阶段 | 完成 | 骨盆中位/均值 | Rel21 中位/均值 | Abs55 中位/均值 | 改善/恶化 | 最大回退（姿） | 坏点 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm_id, row in arms.items():
            for stage, label in (("g1", "无轮廓"), ("contour", "有轮廓")):
                block = row.get(stage)
                if not block:
                    lines.append(f"| {arm_id} | {label} | 0 | — | — | — | — | — | — |")
                    continue
                worst = block.get("max_regression_case")
                worst_text = (f"{_fmt(block['max_regression_mm'])}"
                              f"（{worst}）") if worst else _fmt(block['max_regression_mm'])
                lines.append(
                    f"| {arm_id} | {label} | {block['completed']} | "
                    f"{_fmt(block['pelvis_median'])}/{_fmt(block['pelvis_mean'])} | "
                    f"{_fmt(block['relative21_median'])}/{_fmt(block['relative21_mean'])} | "
                    f"{_fmt(block['absolute55_median'])}/{_fmt(block['absolute55_mean'])} | "
                    f"{block['improved']}/{block['regressed']} | "
                    f"{worst_text} | {row['bad_points']} |")
        return lines

    promoted = [arm for arm, gate in gates.items() if gate["promotion"]]
    candidates = [arm for arm in gates if arm_scope.get(arm, "train+dev") != "train_only"
                  and arm != "R0"]
    lines = ["# 下一轮预注册 · 0 训练回放与消融验证", "",
             f"- 协议：`protocol_guard.json`，SHA-256 `{protocol_digest}`",
             "- 0 训练；未改动 `code/`、冻结基线 `Raw_A (hip=0.12)` 与协议；"
             "开发姿不参与任何选择或阈值。", ""]
    if promoted:
        lines.append(f"**达标候选臂：{', '.join(promoted)}**（不替换冻结基线，等待批准）。")
    else:
        lines.append("**本轮无达标候选臂**；冻结基线 `Raw_A (hip=0.12)` 保持不变。")
    lines.append(f"- 参与晋升判定的臂：{', '.join(candidates)}；"
                 "`R0` 为基准，`B2_fid` 仅补 20 训有轮廓、不作候选。")
    lines += ["", "## 晋升门槛（仅 20 训 OOF；6 开发只回归）", "",
              "| 臂 | 完成率 | 双阶段中位≥5% | 长尾红线 | 保底不退化 | 开发安全闸 | 晋升 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, gate in gates.items():
        if arm == "R0":
            lines.append(f"| {arm} | 基准 | 基准 | 基准 | 基准 | 基准 | 基准 |")
            continue
        mark = lambda key: "是" if gate[key] else "否"
        dev_cell = "—（不适用）" if arm_scope.get(arm) == "train_only" else mark("development_safe")
        lines.append(f"| {arm} | {mark('completion')} | {mark('medians')} | "
                     f"{mark('long_tail')} | {mark('floor')} | "
                     f"{dev_cell} | {mark('promotion')} |")
    lines += [""] + table(train_arms, "20 训 OOF（含 B2_fid 有轮廓补齐）")
    lines += [""] + table(dev_arms, "6 开发姿固定回归")
    lines += ["", "## 护栏拦截明细", ""]
    for split in ("train", "development"):
        entries = [x for x in guard_log if x["split"] == split]
        lines.append(f"### {split}")
        for arm in ("A2-T1", "A2-T2"):
            blocked = [x for x in entries if x["arm"] == arm and not x["allowed"]]
            if not blocked:
                lines.append(f"- {arm}: 无拦截")
                continue
            lines.append(f"- {arm}: 拦截 {len(blocked)} 个")
            for item in blocked:
                lines.append(f"  - {item['case']} / {item['joint']}: {item['reason']} "
                             f"(par {_fmt(item['raw_parallax_deg'],1)}→{_fmt(item['revote_parallax_deg'],1)}°, "
                             f"jump {_fmt(item['jump_mm'],1)} mm, rel {_fmt(item['revote_reliability'],2)})")
        if split == "train":
            lines.append(f"- 结构缺臂（≥2 臂点缺测）姿：{', '.join(structural_gap_cases) or '无'}")
    lines += ["", "## 重点姿前后对照", ""]
    lines += ["| 姿 | 臂 | 无轮廓 骨盆/Rel21 | 有轮廓 骨盆/Rel21 |", "|---|---|---:|---:|"]
    for case in focus_cases:
        for arm in ("R0", "B2", "A2-T1", "A2-T2"):
            g1 = train_arms[arm]["cases_detail"].get(case, {}).get("g1")
            co = train_arms[arm]["cases_detail"].get(case, {}).get("contour")
            lines.append(f"| {case} | {arm} | "
                         f"{_fmt(g1 and g1['pelvis_mm'])}/{_fmt(g1 and g1['relative21_mm'])} | "
                         f"{_fmt(co and co['pelvis_mm'])}/{_fmt(co and co['relative21_mm'])} |")
    lines += ["", "## 边界", "",
              "只覆盖标准合成三图、20 训练折外与 6 固定开发姿；0 训练；"
              "Tier-2 为平行臂，未设为默认。", ""]
    return "\n".join(lines)


def write_tables(out, train_arms, dev_arms):
    with (out / "guard-per-case.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "split", "case", "arm", "hip_used", "g1_pelvis_mm", "g1_relative21_mm",
            "g1_absolute55_mm", "contour_pelvis_mm", "contour_relative21_mm",
            "contour_absolute55_mm", "failure"])
        writer.writeheader()
        for split, arms in (("train", train_arms), ("development", dev_arms)):
            for arm_id, row in arms.items():
                for case, detail in row["cases_detail"].items():
                    g1 = detail.get("g1") or {}
                    co = detail.get("contour") or {}
                    writer.writerow({
                        "split": split, "case": case, "arm": arm_id,
                        "hip_used": detail.get("hip_used"),
                        "g1_pelvis_mm": g1.get("pelvis_mm"),
                        "g1_relative21_mm": g1.get("relative21_mm"),
                        "g1_absolute55_mm": g1.get("absolute55_mm"),
                        "contour_pelvis_mm": co.get("pelvis_mm"),
                        "contour_relative21_mm": co.get("relative21_mm"),
                        "contour_absolute55_mm": co.get("absolute55_mm"),
                        "failure": detail.get("failure")})


# ---------------------------------------------------------------------------
# scheme A: mask-IoU arbitration (contour stage only)
# ---------------------------------------------------------------------------
IOU_WIDTH = 320
TIE_EPSILON = 1e-6
# Body-joint ids that ``FittingInputs.joint_indices`` actually carries. These are
# SMPL-X ids (left_hip=1, right_hip=2), not positions inside POINT_NAMES.
HIP_JOINTS = {"left_hip": JOINT_IDS[POINT_NAMES.index("left_hip")],
              "right_hip": JOINT_IDS[POINT_NAMES.index("right_hip")]}


def mask_iou(fitter, vertices, width=IOU_WIDTH):
    """Mean visible-mask IoU over the case's cameras. Mask + mesh only."""
    metrics = fitter.metrics(np.asarray(vertices, dtype=float), width=width)
    per_view = {camera_id: float(entry["iou"]) for camera_id, entry in metrics.items()}
    return float(np.mean(list(per_view.values()))), per_view


def arbitrate(iou, anchor="R0", tie_epsilon=TIE_EPSILON):
    """argmax over candidate IoU; ties (or a missing anchor gap) fall to anchor."""
    names = list(iou)
    if anchor not in iou:
        raise ValueError("anchor candidate has no IoU")
    best = max(names, key=lambda name: iou[name])
    if abs(iou[anchor] - iou[best]) < tie_epsilon:
        return anchor
    return best


# ---------------------------------------------------------------------------
# scheme B: per-joint view budget on hip weights (single-path, no arbitration)
# ---------------------------------------------------------------------------
def apply_view_budget(targets, joint_ids=None, budget=2.0):
    """Scale a joint's per-slot weights so its non-zero slot count is <= budget.

    ``n_j`` is counted as the slots with positive weight that actually enter
    ``FittingInputs.weights``. Applied after the hip ``1/0.12`` unbind, so it
    never re-introduces the 0.12 double discount.
    """
    joint_ids = HIP_JOINTS if joint_ids is None else joint_ids
    weights = targets.weights
    indices = targets.joint_indices
    before_total = float(weights.sum())
    report = {}
    for name, joint in joint_ids.items():
        mask = (indices == joint) & (weights > 0)
        count = int(mask.sum())
        before = float(weights[mask].sum())
        if count > budget:
            factor = budget / float(count)
            with __import__("torch").no_grad():
                weights[mask] = weights[mask] * factor
        after = float(weights[mask].sum())
        report[name] = {"n_views": count, "factor": (budget / count) if count > budget else 1.0,
                        "weight_before": before, "weight_after": after}
    report["_global"] = {"weight_sum_before": before_total,
                         "weight_sum_after": float(weights.sum())}
    return report


# ---------------------------------------------------------------------------
# frozen protocol v2 (arbitration round)
# ---------------------------------------------------------------------------
PROTOCOL2_SCHEMA = "calibrated_pose/cp2_guard_arbitration/2"
GUARD2_ARMS = (
    {"id": "R0", "role": "reference_anchor", "eligible_for_promotion": False,
     "scope": "train+dev",
     "definition": "Raw_A hip=0.12, A triangulation, sealed contour pose (runtime/baseline.npz)",
     "contour_pose_source": "runtime/baseline.npz + runtime/baseline-mesh.npz"},
    {"id": "A2-T1", "role": "M1_no_contour_definition", "eligible_for_promotion": False,
     "scope": "train+dev",
     "definition": "old Calib_Full offsets, guarded_T1 support, bounded reliability, hip=1.0"},
    {"id": "M1", "role": "main_candidate", "eligible_for_promotion": True,
     "scope": "train+dev", "candidate_pool": ["R0", "A2-T1"],
     "no_contour_stage": "A2-T1 (no mask, no arbitration)",
     "contour_stage": "argmax visible mask IoU (320 px) over the 2-candidate pool; "
                      "|dIoU|<1e-6 or no mask -> R0"},
    {"id": "B_norm", "role": "scheme_B_parallel_control", "eligible_for_promotion": True,
     "scope": "train+dev",
     "definition": "A2-T1 observation, hip=1.0, w'_vj = r_vj*min(1, 2/n_j) for j in H",
     "no_contour_stage": "itself", "contour_stage": "itself (no arbitration)"},
    {"id": "M2", "role": "diagnostic_only", "eligible_for_promotion": False,
     "scope": "train+dev", "candidate_pool": ["R0", "A2-parallax"],
     "guard_variant": "parallax_monotonic_only (structural_arm_gap and tier2 disabled)",
     "no_contour_stage": "A2-parallax", "contour_stage": "argmax IoU over pool; tie -> R0"},
)


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_protocol2(out, roster_sha, cp2_protocol_sha, fid_protocol_sha,
                    cp2_weight_sha, fid_weight_sha, folds, draft_sha=None):
    path = out / "protocol_guard2.json"
    if path.exists():
        raise FileExistsError(path)
    payload = {
        "schema": PROTOCOL2_SCHEMA,
        "status": "FROZEN",
        "frozen_before_replay": True,
        "supersedes_sha256": "de9d073d214eeea823b93eecd91af9a4594ee85cae59c156cae85d365ab60504",
        "derived_from_draft_sha256": draft_sha,
        "branch": "feat/video-guided-smplx-pilot",
        "training_updates": 0,
        "roster_sha256": roster_sha,
        "cp2_protocol_sha256": cp2_protocol_sha,
        "fid_protocol_sha256": fid_protocol_sha,
        "cp2_weight_sha256": cp2_weight_sha,
        "fid_weight_sha256": fid_weight_sha,
        "denominators": {"train_oof": 20, "development": 6},
        "folds": folds,
        "arms": list(GUARD2_ARMS),
        "arbitration": {
            "stage": "contour_only",
            "quantity": "visible_silhouette_mask_iou",
            "width_px": IOU_WIDTH,
            "definition": "mean over case cameras of |render AND mask| / |render OR mask|, "
                          "render is the CAD-occluded visible human mask",
            "tie_epsilon": TIE_EPSILON,
            "tie_anchor": "R0",
            "missing_mask": "fall back to R0, arbitration=no_mask_anchor",
            "no_truth": "IoU uses masks and rendered meshes only",
        },
        "scheme_b": {
            "arm": "B_norm",
            "formula": "w'_vj = r_vj * min(1, 2/n_j) for j in {left_hip, right_hip}",
            "n_j_definition": "slots with positive weight entering FittingInputs.weights",
            "applied_after_hip_unbind": True,
            "report": "per-joint and global weight sums before/after",
        },
        "scheme_c": {"status": "excluded", "note": "solver warm-up audit is orthogonal"},
        "promotion_gates": {
            "applies_to": ["M1", "B_norm"],
            "completion": "20/20 no-contour and 20/20 contour on the 20 training OOF poses",
            "medians": "pelvis and relative21 medians improve >=5% vs R0 in BOTH stages",
            "long_tail": "contour per-pose relative21 max regression <= 20 mm and no-contour <= 25 mm",
            "floor": "absolute55 median not worse than R0 in both stages; no-contour bad points <= 54",
            "development_safety": "contour relative21 median regression >5% vs R0 means report-only",
            "no_truth_in_rule": "any truth read in selection/guard disqualifies",
        },
        "transparency": {
            "selection_distribution": "M1 choices over the 20 training OOF poses and the 6 development poses",
            "flip_detail": "per-pose IoU(R0), IoU(A2-T1), chosen arm, truth Rel21 of both, net change",
            "must_watch": ["manual_table_03", "manual_table_numbered_04", "pose_01",
                           "hist_table_variant_stand_brace_symmetric", "manual_bench_01"],
            "long_tail_focus": ["manual_chair_numbered_06", "manual_chair_numbered_07",
                                "manual_bench_03"],
            "timing_multiplier": "contour wall time M1 vs R0",
        },
        "prohibitions": ["no training", "no code/ changes", "no frozen baseline change",
                         "no outputs/training/ python files", "no commit/push",
                         "no development-split thresholds", "no truth in any rule"],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    digest = _sha(path)
    (out / "protocol_guard2.sha256").write_text(digest + "\n", encoding="utf-8")
    return digest


def read_protocol2(out):
    path = out / "protocol_guard2.json"
    digest = (out / "protocol_guard2.sha256").read_text(encoding="utf-8").split()[0]
    if not path.exists() or _sha(path) != digest:
        raise ValueError("arbitration protocol hash mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "FROZEN" or payload.get("training_updates") != 0:
        raise ValueError("arbitration protocol is not a frozen zero-training protocol")
    return payload, digest


# ---------------------------------------------------------------------------
# arbitration report
# ---------------------------------------------------------------------------
def render_arbitration_report(protocol_digest, train_arms, dev_arms, gates,
                              flips, bench_extra, spotcheck):
    def table(arms, title, scope):
        lines = [f"### {title}", "",
                 "| 臂 | 阶段 | 完成 | 骨盆中位/均值 | Rel21 中位/均值 | Abs55 中位/均值 | 改善/恶化 | 最大回退（姿） | 坏点 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm_id, row in arms.items():
            for stage, label in (("g1", "无轮廓"), ("contour", "有轮廓")):
                block = row.get(stage)
                if not block:
                    lines.append(f"| {arm_id} | {label} | 0 | — | — | — | — | — | — |")
                    continue
                worstcase = block.get("max_regression_case")
                worst = (f"{_fmt(block['max_regression_mm'])}（{worstcase}）"
                         if worstcase else _fmt(block["max_regression_mm"]))
                lines.append(
                    f"| {arm_id} | {label} | {block['completed']} | "
                    f"{_fmt(block['pelvis_median'])}/{_fmt(block['pelvis_mean'])} | "
                    f"{_fmt(block['relative21_median'])}/{_fmt(block['relative21_mean'])} | "
                    f"{_fmt(block['absolute55_median'])}/{_fmt(block['absolute55_mean'])} | "
                    f"{block['improved']}/{block['regressed']} | {worst} | {row['bad_points']} |")
        return lines

    promoted = [arm for arm, gate in gates.items() if gate.get("promotion")]
    lines = ["# 方案甲 · 有轮廓 mask-IoU 仲裁（0 训练）", "",
             f"- 协议：`protocol_guard2.json`，SHA-256 `{protocol_digest}`（FROZEN，早于全部回放）",
             "- 0 训练；`code/` 未改动；冻结基线 `Raw_A (hip=0.12)` 不变；开发姿不参与选择或阈值。", ""]
    if promoted:
        lines.append(f"**达标可晋升臂：{', '.join(promoted)}**（不替换基线，等待批准）。")
    else:
        lines.append("**本轮无达标可晋升臂**；冻结基线保持不变。")
    lines += ["", "## 晋升门槛（仅 20 训 OOF；6 开发只回归）", "",
              "| 臂 | 完成率 | 双阶段中位≥5% | 长尾红线 | 保底不退化 | 开发安全闸 | 晋升 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm_id, gate in gates.items():
        if arm_id == "R0":
            lines.append(f"| {arm_id} | 基准 | 基准 | 基准 | 基准 | 基准 | 基准 |")
            continue
        if arm_id == "M2":
            lines.append(f"| {arm_id} | 诊断 | 诊断 | 诊断 | 诊断 | 诊断 | 不参与 |")
            continue
        if arm_id == "A2-T1":
            lines.append(f"| {arm_id} | 参考 | 参考 | 参考 | 参考 | 参考 | 不参与 |")
            continue
        dev_cell = "是" if gate.get("development_safe") else "否"
        mark = lambda key: "是" if gate.get(key) else "否"
        lines.append(f"| {arm_id} | {mark('completion')} | {mark('medians')} | "
                     f"{mark('long_tail')} | {mark('floor')} | {dev_cell} | {mark('promotion')} |")
    lines += [""] + table(train_arms, "20 训 OOF", "train")
    lines += [""] + table(dev_arms, "6 开发姿固定回归", "dev")
    lines += ["", "## M1 翻转审计", "",
              "| 分区 | 选中 R0 | 选中校准臂 | 平局/无 mask |", "|---|---:|---:|---:|"]
    for split, stats in flips["selection_distribution"].items():
        lines.append(f"| {split} | {stats['R0']} | {stats['A2-T1']} | {stats['tie_or_nomask']} |")
    lines += ["", "### 关键姿逐姿明细", "",
              "| 姿 | 分区 | IoU(R0) | IoU(候选) | M1 选中 | R0 Rel21 | 候选 Rel21 | 净变化 | 标记 |",
              "|---|---|---:|---:|---|---:|---:|---:|---|"]
    for row in flips["detail"]:
        lines.append(
            f"| {row['case']} | {row['split']} | {_fmt(row['iou_anchor'], 4)} | "
            f"{_fmt(row['iou_candidate'], 4)} | {row['chosen']} | "
            f"{_fmt(row['rel21_anchor'])} | {_fmt(row['rel21_candidate'])} | "
            f"{_fmt(row['net_vs_anchor'])} | {row['flag']} |")
    lines += ["", "## 平行臂关键姿", "",
              "| 姿 | 臂 | 无轮廓 骨盆/Rel21 | 有轮廓 骨盆/Rel21 | IoU |",
              "|---|---|---:|---:|---:|"]
    for item in bench_extra:
        lines.append(f"| {item['case']} | {item['arm']} | "
                     f"{_fmt(item['g1_pelvis'])}/{_fmt(item['g1_rel21'])} | "
                     f"{_fmt(item['co_pelvis'])}/{_fmt(item['co_rel21'])} | "
                     f"{_fmt(item['iou'], 4)} |")
    lines += ["", "## 封存网格抽查", ""]
    for item in spotcheck:
        lines.append(f"- {item['case']}: 位姿最大差 {item['pose_max_abs']:.3e}，"
                     f"顶点最大差 {item['vertex_max_abs_m']:.3e} m，"
                     f"IoU 封存 {_fmt(item['iou_sealed'], 6)} vs 重拟合 {_fmt(item['iou_refit'], 6)}")
    lines += ["", "## 边界", "",
              "只覆盖标准合成三图、20 训练折外与 6 固定开发姿；0 训练；M2 为诊断臂不参与晋升。", ""]
    return "\n".join(lines)


def write_arbitration_tables(out, train_arms, dev_arms):
    with (out / "arbitration-per-case.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "split", "case", "arm", "hip_used", "iou",
            "g1_pelvis_mm", "g1_relative21_mm", "g1_absolute55_mm",
            "contour_pelvis_mm", "contour_relative21_mm", "contour_absolute55_mm", "failure"])
        writer.writeheader()
        for split, arms in (("train", train_arms), ("development", dev_arms)):
            for arm_id, row in arms.items():
                for case, detail in row["cases_detail"].items():
                    g1 = detail.get("g1") or {}
                    co = detail.get("contour") or {}
                    writer.writerow({
                        "split": split, "case": case, "arm": arm_id,
                        "hip_used": detail.get("hip_used"), "iou": detail.get("iou"),
                        "g1_pelvis_mm": g1.get("pelvis_mm"),
                        "g1_relative21_mm": g1.get("relative21_mm"),
                        "g1_absolute55_mm": g1.get("absolute55_mm"),
                        "contour_pelvis_mm": co.get("pelvis_mm"),
                        "contour_relative21_mm": co.get("relative21_mm"),
                        "contour_absolute55_mm": co.get("absolute55_mm"),
                        "failure": detail.get("failure")})


def now_utc():
    return datetime.now(timezone.utc)
