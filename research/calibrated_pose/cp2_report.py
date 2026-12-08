"""Summarize preregistered checkpoint-2 arms and layer transitions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from calibrated_pose.cp2_run import ROOT, load_roster, read_protocol, sha

CP1 = ROOT / "outputs/local_audit/l6-cp1-correction-20261207T143205Z/results.jsonl"


def median(values):
    return float(np.median(values)) if values else None


def mean(values):
    return float(np.mean(values)) if values else None


def summarize(rows, baseline=None):
    pixels, pixel_medians, hips, hip_medians, errors3d, pelvis_g1, root_g1, joints55_g1 = [], [], [], [], [], [], [], []
    pelvis_contour, root_contour, joints55_contour = [], [], []
    restored = missing = over = failed = 0
    for row in rows:
        layer2d = row["observation_2d"]
        # Per-pose means provide equal weight to each registered pose.
        pixels.append(layer2d["mean_px"])
        pixel_medians.append(layer2d.get("median_px", layer2d["mean_px"]))
        hips.append(layer2d["hip_mean_px"])
        hip_medians.append(layer2d.get("hip_median_px", layer2d["hip_mean_px"]))
        obs = row["triangulation"]
        restored += obs["restored"]
        missing += obs["missing"]
        over += obs["error_gt_100mm"]
        original = None if baseline is None else baseline[row["case"]]
        common = None if original is None else {item["joint"] for item in original["triangulation"]["rows"]
                                                 if item["restored"]}
        errors3d.extend(item["error_mm"] for item in obs["rows"]
                        if item["restored"] and (common is None or item["joint"] in common))
        if row["g1"] is None:
            failed += 1
        else:
            pelvis_g1.append(row["g1"]["pelvis_mm"])
            root_g1.append(row["g1"]["joints21_root_relative_mm"])
            joints55_g1.append(row["g1"]["mpjpe55_mm"])
        if row["contour"] is not None:
            pelvis_contour.append(row["contour"]["pelvis_mm"])
            root_contour.append(row["contour"]["joints21_root_relative_mm"])
            joints55_contour.append(row["contour"]["mpjpe55_mm"])
    return {"cases": len(rows), "2d_mean_px": mean(pixels), "2d_median_px": median(pixel_medians),
            "hip_2d_mean_px": mean(hips), "hip_2d_median_px": median(hip_medians),
            "restored": restored, "total_points": restored + missing, "missing": missing,
            "3d_common_count": len(errors3d),
            "3d_common_median_mm": median(errors3d),
            "3d_common_p90_mm": float(np.percentile(errors3d, 90)) if errors3d else None,
            "3d_gt_100mm": over, "3d_missing_or_gt100mm": missing + over,
            "g1_completed": len(pelvis_g1), "g1_failed": failed,
            "g1_pelvis_median_mm": median(pelvis_g1),
            "g1_pelvis_mean_mm": mean(pelvis_g1),
            "g1_relative21_median_mm": median(root_g1),
            "g1_relative21_mean_mm": mean(root_g1),
            "g1_absolute55_median_mm": median(joints55_g1),
            "g1_absolute55_mean_mm": mean(joints55_g1),
            "contour_completed": len(pelvis_contour),
            "contour_pelvis_median_mm": median(pelvis_contour),
            "contour_pelvis_mean_mm": mean(pelvis_contour),
            "contour_relative21_median_mm": median(root_contour),
            "contour_relative21_mean_mm": mean(root_contour),
            "contour_absolute55_median_mm": median(joints55_contour),
            "contour_absolute55_mean_mm": mean(joints55_contour)}


def raw_rows(out):
    from calibrated_pose.cp2_run import case_data
    rows = []
    sealed = {row["case"]: row for row in
              (json.loads(line) for line in CP1.read_text(encoding="utf-8").splitlines())}
    for case in load_roster():
        name = case["pose_id"]
        with np.load(out / "training_labels" / f"{name}.npz") as labels:
            error = labels["pixel_error"]
        row = sealed[name]["arms"]["A"]
        rows.append({"case": name, "split": case["split"], "arm": "Raw_A",
                     "observation_2d": {"mean_px": float(np.nanmean(error)),
                                        "median_px": float(np.nanmedian(error)),
                                        "hip_mean_px": float(np.nanmean(error[:, 6:8])),
                                        "hip_median_px": float(np.nanmedian(error[:, 6:8]))},
                     "triangulation": row["observation"], "g1": row.get("g1"),
                     "contour": row.get("contour"),
                     "failure": row.get("status") if row.get("status") == "g1_failed" else None})
    return rows


def report(out):
    protocol = read_protocol(out)
    selected = json.loads((out / "selection.json").read_text(encoding="utf-8"))["selected_step"]
    raw = raw_rows(out)
    raw_lookup = {row["case"]: row for row in raw}
    trials = [json.loads(line) for line in (out / "score_results.jsonl").read_text().splitlines()]
    buckets, curves, regressions = {}, {}, []
    case_records = []
    for split in ("train", "validation"):
        base = [row for row in raw if row["split"] == split]
        base_lookup = {row["case"]: row for row in base}
        arm_rows = {"Raw_A": base}
        for arm in ("Simple_Offset", "Calib_Offset_Only", "Calib_Weight_Only", "Calib_Full"):
            target_scope = "oof_selected" if split == "train" else "development"
            arm_rows[arm] = [row for row in trials if row["split"] == split
                             and row["arm"] == arm and row["scope"] == target_scope]
        if any(len(value) != len(base) for value in arm_rows.values()):
            raise ValueError(f"incomplete denominator in {split}")
        buckets[split] = {arm: summarize(rows, base_lookup) for arm, rows in arm_rows.items()}
        for arm in arm_rows:
            for row in arm_rows[arm]:
                case_records.append({"split": split, "case": row["case"], "arm": arm,
                    "2d_mean_px": row["observation_2d"]["mean_px"],
                    "hip_2d_mean_px": row["observation_2d"]["hip_mean_px"],
                    "3d_restored": row["triangulation"]["restored"],
                    "3d_missing_or_gt100mm": row["triangulation"]["missing_or_gt_100mm"],
                    "g1_pelvis_mm": None if row["g1"] is None else row["g1"]["pelvis_mm"],
                    "g1_root_relative21_mm": None if row["g1"] is None else row["g1"]["joints21_root_relative_mm"],
                    "contour_pelvis_mm": None if row["contour"] is None else row["contour"]["pelvis_mm"],
                    "contour_root_relative21_mm": None if row["contour"] is None else row["contour"]["joints21_root_relative_mm"],
                    "failure": row["failure"]})
            if arm == "Raw_A":
                continue
            for row in arm_rows[arm]:
                a = base_lookup[row["case"]]["g1"]
                b = row["g1"]
                if a and b:
                    regressions.append({"case": row["case"], "split": split, "arm": arm,
                                        "relative21_change_mm": b["joints21_root_relative_mm"]
                                        - a["joints21_root_relative_mm"]})
    for scope in ("oof_curve", "in_fold"):
        curves[scope] = {}
        for step in (0, 50, 150, 300):
            rows = [row for row in trials if row["arm"] == "Calib_Full"
                    and row["checkpoint"] == step and
                    (row["scope"] == scope if scope == "oof_curve" else row["scope"].startswith("in_fold_"))]
            curves[scope][step] = summarize(rows) if rows else None
    hip_trigger = min(buckets["train"][arm]["hip_2d_mean_px"]
                      for arm in ("Simple_Offset", "Calib_Full")) <= (
                      0.9 * buckets["train"]["Raw_A"]["hip_2d_mean_px"])
    summary = {"protocol_sha256": sha(out / "protocol_cp2.json"),
               "selected_step": selected, "parameter_count": 963,
               "buckets": buckets, "curves": curves,
               "hip_ablation_trigger": bool(hip_trigger),
               "worst_g1_regressions": sorted(regressions,
                    key=lambda row: -row["relative21_change_mm"])[:12],
               "trial_receipts": len(trials)}
    hip_path = out / "hip-ablation.json"
    if hip_path.exists():
        hip = json.loads(hip_path.read_text(encoding="utf-8"))
        if hip.get("triggered"):
            summary["hip_ablation"] = {
                split: {
                    arm: {
                        "0.12": summarize([r for r in trials if r["split"] == split
                            and r["arm"] == arm and r["scope"] == (
                                "oof_selected" if split == "train" else "development")]),
                        "1.0": summarize([r for r in hip["receipts"] if r["split"] == split
                            and r["arm"] == arm + "_Hip1"]),
                    } for arm in ("Simple_Offset", "Calib_Full")}
                for split in ("train", "validation")}
    (out / "scorecard.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out / "per_case.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(case_records[0]))
        writer.writeheader()
        writer.writerows(case_records)
    lines = ["# 检查点 2 · 共享二维观测校准", "",
             f"协议 SHA-256：`{summary['protocol_sha256']}`；参数量 963；OOF 选第 {selected} 步。", "",
             "选权曲线按全部有效观测槽等权；下列报告表按每个登记底姿等权。两种口径分开保存。", "",
             "## 四层成绩（每姿等权，毫米 / 像素）", "",
             "| 分区 | 方案 | 2D中位/均值 | 髋2D中位/均值 | 3D恢复/总数 | 3D共同数/中位/P90 | >100或缺测 | 无轮廓完成 | 骨盆中位/均值 | 相对21中位/均值 | 绝对55中位/均值 | 有轮廓完成 | 骨盆中位/均值 | 相对21中位/均值 | 绝对55中位/均值 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "—" if value is None else f"{value:.2f}"
    for split, arms in buckets.items():
        for arm, row in arms.items():
            lines.append(f"| {split} | {arm} | {fmt(row['2d_median_px'])}/{fmt(row['2d_mean_px'])} | {fmt(row['hip_2d_median_px'])}/{fmt(row['hip_2d_mean_px'])} | "
                         f"{row['restored']}/{row['total_points']} | {row['3d_common_count']}/{fmt(row['3d_common_median_mm'])}/{fmt(row['3d_common_p90_mm'])} | "
                         f"{row['3d_missing_or_gt100mm']} | {row['g1_completed']}/{row['cases']} | "
                         f"{fmt(row['g1_pelvis_median_mm'])}/{fmt(row['g1_pelvis_mean_mm'])} | {fmt(row['g1_relative21_median_mm'])}/{fmt(row['g1_relative21_mean_mm'])} | "
                         f"{fmt(row['g1_absolute55_median_mm'])}/{fmt(row['g1_absolute55_mean_mm'])} | "
                         f"{row['contour_completed']}/{row['cases']} | {fmt(row['contour_pelvis_median_mm'])}/{fmt(row['contour_pelvis_mean_mm'])} | "
                         f"{fmt(row['contour_relative21_median_mm'])}/{fmt(row['contour_relative21_mean_mm'])} | "
                         f"{fmt(row['contour_absolute55_median_mm'])}/{fmt(row['contour_absolute55_mean_mm'])} |")
    lines += ["", "## 训练折内与折外曲线", "",
              "| 范围 | 步 | 2D均值 | 3D恢复 | G1完成 | G1相对21中位 | 轮廓完成 | 轮廓相对21中位 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope, steps in curves.items():
        for step, row in steps.items():
            if not row:
                continue
            lines.append(f"| {scope} | {step} | {fmt(row['2d_mean_px'])} | {row['restored']}/{row['total_points']} | "
                         f"{row['g1_completed']}/{row['cases']} | {fmt(row['g1_relative21_median_mm'])} | "
                         f"{row['contour_completed']}/{row['cases']} | {fmt(row['contour_relative21_median_mm'])} |")
    lines += ["", f"髋部 0.12→1.0 专项复评触发：{hip_trigger}。"]
    if "hip_ablation" in summary:
        lines += ["", "## 髋部系数专项复评（固定权重与输入）", "",
                  "| 分区 | 方案 | 系数 | G1完成 | 骨盆中位 mm | 相对21中位 mm |",
                  "|---|---|---:|---:|---:|---:|"]
        for split, arms in summary["hip_ablation"].items():
            for arm, weights in arms.items():
                for factor, row in weights.items():
                    lines.append(f"| {split} | {arm} | {factor} | {row['g1_completed']}/{row['cases']} | "
                                 f"{fmt(row['g1_pelvis_median_mm'])} | {fmt(row['g1_relative21_median_mm'])} |")
    lines += ["", "## 最差 G1 回退", ""]
    for row in summary["worst_g1_regressions"][:8]:
        lines.append(f"- {row['case']} / {row['arm']}: 相对21 +{row['relative21_change_mm']:.2f} mm")
    (out / "SCORECARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.output.resolve())["hip_ablation_trigger"]))


if __name__ == "__main__":
    main()
