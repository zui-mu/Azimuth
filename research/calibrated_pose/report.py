"""Aggregate the 26-pose A/B ledger into the checkpoint-1 scorecard."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from PIL import Image  # noqa: E402

from azimuth.body import BodyModel  # noqa: E402
from azimuth.silhouette import SilhouetteFitter  # noqa: E402
from calibrated_pose.contract import ObservationContract  # noqa: E402
from video_guided_pose.assets.roundtrip import forward  # noqa: E402
from video_guided_pose.dataset.l5_contract import surface_regions  # noqa: E402
from video_guided_pose.geometry.coarse import initial_pose, triangulate  # noqa: E402
from video_guided_pose.observations.keypoints import load_observations  # noqa: E402

RUN = ROOT / "outputs/training/agent_runs/l5-three-view-wholebody-20261207T061238Z/runtime"
TEMPLATE = Path("E:/Coding/personal/Azimuth/model/characters/smplx_neutral/SMPLX_NEUTRAL.npz")
ROSTER = ROOT / "outputs/local_audit/l5-launch-acceptance-20261206T174212Z/roster/dataset.json"


def read_ledger(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def med(values):
    values = [value for value in values if value is not None]
    return float(statistics.median(values)) if values else None


def mean(values):
    values = [value for value in values if value is not None]
    return float(sum(values) / len(values)) if values else None


def split_stats(rows, split, key_arm, key_phase):
    pelvis, joints21, root_rel, joints55 = [], [], [], []
    for row in rows:
        if split and row["split"] != split:
            continue
        arm = row["arms"].get(key_arm, {})
        phase = arm.get(key_phase)
        if not phase:
            continue
        pelvis.append(phase["pelvis_mm"])
        joints21.append(phase["joints21_mm"])
        root_rel.append(phase["joints21_root_relative_mm"])
        joints55.append(phase["mpjpe55_mm"])
    return {"n": len(joints21), "pelvis_median": med(pelvis), "pelvis_mean": mean(pelvis),
            "joints21_median": med(joints21), "joints21_mean": mean(joints21),
            "joints21_root_rel_median": med(root_rel), "joints21_root_rel_mean": mean(root_rel),
            "primary_root_relative21_median_mm": med(root_rel),
            "primary_root_relative21_mean_mm": mean(root_rel),
            "mpjpe55_median_mm": med(joints55), "mpjpe55_mean_mm": mean(joints55)}


def observation_totals(rows, split, arm):
    restored = missing = over = 0
    common_errors = []
    for row in rows:
        if split and row["split"] != split:
            continue
        obs = row["arms"][arm]["observation"]
        restored += obs["restored"]
        missing += obs["missing"]
        over += obs["error_gt_100mm"]
        other = "B" if arm == "A" else "A"
        shared = {item["joint"] for item in row["arms"][other]["observation"]["rows"]
                  if item["restored"]}
        common_errors.extend(item["error_mm"] for item in obs["rows"]
                             if item["restored"] and item["joint"] in shared)
    return {"total": restored + missing, "restored": restored, "missing": missing,
            "common_restored": len(common_errors),
            "common_error_median_mm": med(common_errors),
            "common_error_p90_mm": float(np.percentile(common_errors, 90)) if common_errors else None,
            "error_gt_100mm": over,
            "missing_or_gt_100mm": missing + over}


def known_bad_table(rows):
    out = []
    for row in rows:
        for joint in row.get("known_bad", []):
            def pick(arm):
                for item in row["arms"][arm]["observation"]["rows"]:
                    if item["joint"] == joint:
                        return item
                return None
            a, b = pick("A"), pick("B")
            a_err = None if not a or not a["restored"] else a["error_mm"]
            b_err = None if not b or not b["restored"] else b["error_mm"]
            change = None
            if a_err and b_err:
                change = (b_err - a_err) / a_err * 100.0
            out.append({"case": row["case"], "joint": joint, "a_mm": a_err, "b_mm": b_err,
                        "change_pct": change, "a_support": a.get("support") if a else None,
                        "b_support": b.get("support") if b else None})
    return out


def new_severe(rows):
    out = []
    for row in rows:
        a_rows = {item["joint"]: item for item in row["arms"]["A"]["observation"]["rows"]}
        b_rows = {item["joint"]: item for item in row["arms"]["B"]["observation"]["rows"]}
        for joint, a in a_rows.items():
            b = b_rows[joint]
            if a["restored"] and b["restored"] and a["error_mm"] <= 50.0 and b["error_mm"] > 100.0:
                out.append({"case": row["case"], "joint": joint, "a_mm": a["error_mm"],
                            "b_mm": b["error_mm"], "a_support": a.get("support"),
                            "b_support": b.get("support")})
    return out


def stage3_pelvis(case):
    """Pelvis error at initial pose, image-only G1 and contour G1 for one case."""
    row = next(r for r in json.loads(ROSTER.read_text(encoding="utf-8"))["public_cases"]
               if r["pose_id"] == case)
    case_dir = RUN / case
    cameras, xy, confidence, valid = load_observations(case_dir / "observations/observations.json",
                                                      expected_views=3)
    contract = ObservationContract.identity(cameras, xy, confidence, valid)
    truth = dict(np.load(Path(row["case_dir"]) / "scoring/truth_geometry.npz"))
    body = BodyModel(TEMPLATE)
    results = triangulate(cameras, xy, contract.final_reliability, contract.effective_valid())
    q, t = initial_pose(body, results)
    stages = {}
    if q is not None:
        geom = forward(body, q, t, np.eye(4))
        stages["initial"] = float(np.linalg.norm(geom["joints"][0] - truth["joints"][0]) * 1000.0)
    return stages


def review_image(case, out_dir, arms):
    row = next(r for r in json.loads(ROSTER.read_text(encoding="utf-8"))["public_cases"]
               if r["pose_id"] == case)
    case_dir = RUN / case
    runtime = json.loads((case_dir / "runtime.json").read_text(encoding="utf-8"))
    cameras, _, _, _ = load_observations(case_dir / "observations/observations.json",
                                        expected_views=3)
    masks = {}
    for camera in cameras:
        entry = runtime.get("quality", {}).get(camera.id)
        path = case_dir / "masks" / f"{camera.id}.png"
        if entry and entry.get("included") and path.exists():
            masks[camera.id] = np.asarray(Image.open(path).convert("L")) > 0
    if not masks:
        return None
    body = BodyModel(TEMPLATE)
    cad = surface_regions(Path(runtime["inputs"]["cad"]), Path(runtime["inputs"]["surfaces"]))[:2]
    fitter = SilhouetteFitter([c for c in cameras if c.id in masks], masks, body.faces, cad_mesh=cad)
    truth = dict(np.load(Path(row["case_dir"]) / "scoring/truth_geometry.npz"))
    panels = []
    camera = [c for c in cameras if c.id in masks][0]
    truth_mask = fitter.render_masks(truth["vertices"], width=320).get(camera.id)
    panels.append(("truth", truth_mask))
    for label, arm in arms:
        q, t = np.asarray(arm[0], dtype=np.float32), np.asarray(arm[1], dtype=np.float32)
        geom = forward(body, q, t, np.eye(4))
        mask = fitter.render_masks(geom["vertices"], width=320).get(camera.id)
        panels.append((label, mask))
    if any(mask is None for _, mask in panels):
        return None
    height, width = panels[0][1].shape
    canvas = np.zeros((height, width * len(panels) + 8 * (len(panels) - 1), 3), dtype=np.uint8)
    colors = [(255, 255, 255), (90, 200, 255), (255, 170, 90)]
    for index, (_, mask) in enumerate(panels):
        x = index * (width + 8)
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[mask.astype(bool)] = colors[index % len(colors)]
        canvas[:, x:x + width] = rgb
    path = Path(out_dir) / f"review-{case}.png"
    Image.fromarray(canvas).save(path)
    return path.name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = read_ledger(args.ledger)
    rows.sort(key=lambda row: (row["split"], row["case"]))
    args.output.mkdir(parents=True, exist_ok=True)

    summary = {
        "cases": len(rows),
        "splits": {split: sum(1 for row in rows if row["split"] == split)
                   for split in sorted({row["split"] for row in rows})},
        "a_reproduction": {
            "g1_byte_identical": sum(1 for row in rows if row["arms"]["A"].get("g1_byte_identical")),
            "contour_byte_identical": sum(1 for row in rows
                                          if row["arms"]["A"].get("contour_byte_identical")),
            "cases_with_contour": sum(1 for row in rows if "contour" in row["arms"]["A"]),
        },
        "observation": {split: {arm: observation_totals(rows, split, arm)
                                for arm in ("A", "B")}
                        for split in ("train", "validation", None)},
        "g1": {split: {arm: split_stats(rows, split, arm, "g1") for arm in ("A", "B")}
               for split in ("train", "validation", None)},
        "contour": {split: {arm: split_stats(rows, split, arm, "contour") for arm in ("A", "B")}
                    for split in ("train", "validation", None)},
        "known_bad": known_bad_table(rows),
        "new_severe": new_severe(rows),
        "stage3_pelvis": stage3_pelvis("manual_table_numbered_03"),
    }
    # Add the G1 and contour pelvis errors for the three-stage view.
    target = next(row for row in rows if row["case"] == "manual_table_numbered_03")
    summary["stage3_pelvis"]["g1_A"] = target["arms"]["A"]["g1"]["pelvis_mm"]
    summary["stage3_pelvis"]["contour_A"] = target["arms"]["A"]["contour"]["pelvis_mm"]
    summary["stage3_pelvis"]["g1_B"] = target["arms"]["B"]["g1"]["pelvis_mm"]
    summary["stage3_pelvis"]["contour_B"] = target["arms"]["B"]["contour"]["pelvis_mm"]

    # The sealed protocol uses absolute 21; keep its historical decision separate
    # from this root-relative metric correction instead of rewriting the protocol.
    obs_a = summary["observation"][None]["A"]["missing_or_gt_100mm"]
    obs_b = summary["observation"][None]["B"]["missing_or_gt_100mm"]
    restored_ok = summary["observation"][None]["B"]["restored"] >= summary["observation"][None]["A"]["restored"]
    historical_g1_ok = True
    g1_ok = True
    for split in ("train", "validation"):
        data = summary["g1"][split]
        if data["A"]["joints21_median"] is None or data["B"]["joints21_median"] is None or data["B"]["joints21_median"] > data["A"]["joints21_median"]:
            historical_g1_ok = False
        a, b = data["A"]["joints21_root_rel_median"], data["B"]["joints21_root_rel_median"]
        if a is None or b is None or b > a:
            g1_ok = False
    historical_mean_ok = summary["g1"][None]["B"]["joints21_mean"] < summary["g1"][None]["A"]["joints21_mean"]
    overall_a = summary["g1"][None]["A"]["joints21_root_rel_mean"]
    overall_b = summary["g1"][None]["B"]["joints21_root_rel_mean"]
    mean_ok = overall_a is not None and overall_b is not None and overall_b < overall_a
    complete = summary["g1"][None]["B"]["n"] == len(rows)
    improved = [row for row in summary["known_bad"]
                if row["change_pct"] is not None and row["change_pct"] <= -20.0]
    regressed = [row for row in summary["known_bad"]
                 if row["change_pct"] is not None and row["change_pct"] >= 10.0]
    known_ok = len(improved) >= 3 and not regressed
    no_new_severe = len(summary["new_severe"]) == 0
    criteria = {
        "observation_total": {"pass": obs_b < obs_a, "A": obs_a, "B": obs_b},
        "coverage": {"pass": restored_ok,
                     "A": summary["observation"][None]["A"]["restored"],
                     "B": summary["observation"][None]["B"]["restored"]},
        "whole_body_median_and_mean": {"pass": bool(g1_ok and mean_ok),
                                       "A_mean": overall_a, "B_mean": overall_b},
        "known_failures": {"pass": known_ok, "improved": len(improved), "regressed": len(regressed)},
        "no_new_severe": {"pass": no_new_severe, "count": len(summary["new_severe"])},
        "complete_g1": {"pass": complete, "registered": len(rows),
                        "completed": summary["g1"][None]["B"]["n"]},
    }
    adopt = all(item["pass"] for item in criteria.values())
    historical = bool(obs_b < obs_a and restored_ok and historical_g1_ok and historical_mean_ok
                      and known_ok and no_new_severe)
    summary["judgement"] = {"criteria": criteria, "decision": "B" if adopt else "A",
                            "metric_status": "corrected_after_sealed_protocol",
                            "historical_absolute21_decision": "B" if historical else "A"}

    # Per-case paired table.
    per_case = []
    for row in rows:
        entry = {"case": row["case"], "split": row["split"],
                 "obs_A": row["arms"]["A"]["observation"]["missing_or_gt_100mm"],
                 "obs_B": row["arms"]["B"]["observation"]["missing_or_gt_100mm"]}
        for arm in ("A", "B"):
            for phase in ("g1", "contour"):
                block = row["arms"][arm].get(phase)
                entry[f"{phase}_{arm}_pelvis"] = block["pelvis_mm"] if block else None
                entry[f"{phase}_{arm}_joints21"] = block["joints21_mm"] if block else None
                entry[f"{phase}_{arm}_root_relative21"] = block["joints21_root_relative_mm"] if block else None
                entry[f"{phase}_{arm}_mpjpe55"] = block["mpjpe55_mm"] if block else None
        per_case.append(entry)
    summary["per_case"] = per_case
    improved_cases = sum(1 for item in per_case
                          if item["g1_B_root_relative21"] is not None and item["g1_A_root_relative21"] is not None
                          and item["g1_B_root_relative21"] < item["g1_A_root_relative21"])
    worsened = [{"case": item["case"], "A": item["g1_A_root_relative21"], "B": item["g1_B_root_relative21"]}
                for item in per_case
                 if item["g1_B_root_relative21"] is not None and item["g1_A_root_relative21"] is not None
                 and item["g1_B_root_relative21"] > item["g1_A_root_relative21"]]
    worsened.sort(key=lambda item: item["B"] - item["A"], reverse=True)
    summary["paired"] = {"g1_cases_improved": improved_cases, "g1_cases_total": len(per_case),
                         "g1_worst_regressions": worsened[:5]}

    # Review images for known-bad and newly severe cases.
    names = {row["case"] for row in summary["known_bad"]} | {row["case"] for row in summary["new_severe"]}
    images = []
    for case in sorted(names):
        row = next(item for item in rows if item["case"] == case)
        name = review_image(case, args.output, [("A", row["arms"]["A"]["contour_pose"]),
                                               ("B", row["arms"]["B"]["contour_pose"])])
        if name:
            images.append({"case": case, "image": name})
    summary["review_images"] = images

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                              encoding="utf-8")
    (args.output / "SCORECARD.md").write_text(render(summary, rows), encoding="utf-8")
    print(json.dumps(summary["judgement"], default=float))
    return 0


def _fmt(value, spec="{:.1f}"):
    return "—" if value is None else spec.format(value)


def render(summary, rows):
    lines = ["# 检查点 1 · 26 姿 A/B 成绩单", ""]
    lines += [f"- 案例数 {summary['cases']}（训练 {summary['splits'].get('train', 0)}，"
              f"开发 {summary['splits'].get('validation', 0)}）",
              f"- A 复现：无轮廓 G1 逐字节 {summary['a_reproduction']['g1_byte_identical']}/"
              f"{summary['cases']}，有轮廓 {summary['a_reproduction']['contour_byte_identical']}/"
              f"{summary['a_reproduction']['cases_with_contour']}", ""]
    lines += ["## 三维观测层", "",
              "| 划分 | 臂 | 总点 | 恢复 | 缺测 | 共同恢复 | 共同误差中位/P90 mm | >100 mm | 缺测或>100 mm |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split, label in (("train", "训练"), ("validation", "开发"), (None, "合计")):
        for arm in ("A", "B"):
            obs = summary["observation"][split][arm]
            lines.append(f"| {label} | {arm} | {obs['total']} | {obs['restored']} | {obs['missing']} | "
                         f"{obs['common_restored']} | {_fmt(obs['common_error_median_mm'])}/"
                         f"{_fmt(obs['common_error_p90_mm'])} | {obs['error_gt_100mm']} | "
                         f"{obs['missing_or_gt_100mm']} |")
    lines += ["", "## 整身骨架 · 无轮廓 G1", "",
              "| 划分 | 臂 | 完成/登记 | 骨盆绝对中位/均值 mm | 相对21中位/均值 mm | 绝对21中位/均值 mm | 绝对55中位/均值 mm |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for split, label in (("train", "训练"), ("validation", "开发"), (None, "合计")):
        for arm in ("A", "B"):
            row = summary["g1"][split][arm]
            lines.append(f"| {label} | {arm} | {row['n']} | {_fmt(row['pelvis_median'])}/{_fmt(row['pelvis_mean'])} | "
                         f"{_fmt(row['joints21_root_rel_median'])}/{_fmt(row['joints21_root_rel_mean'])} | "
                         f"{_fmt(row['joints21_median'])}/{_fmt(row['joints21_mean'])} | "
                         f"{_fmt(row['mpjpe55_median_mm'])}/{_fmt(row['mpjpe55_mean_mm'])} |")
    lines += ["", "## 整身骨架 · 有轮廓 G1", "",
              "| 划分 | 臂 | 完成/登记 | 骨盆绝对中位/均值 mm | 相对21中位/均值 mm | 绝对21中位/均值 mm | 绝对55中位/均值 mm |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for split, label in (("train", "训练"), ("validation", "开发"), (None, "合计")):
        for arm in ("A", "B"):
            row = summary["contour"][split][arm]
            lines.append(f"| {label} | {arm} | {row['n']} | {_fmt(row['pelvis_median'])}/{_fmt(row['pelvis_mean'])} | "
                         f"{_fmt(row['joints21_root_rel_median'])}/{_fmt(row['joints21_root_rel_mean'])} | "
                         f"{_fmt(row['joints21_median'])}/{_fmt(row['joints21_mean'])} | "
                         f"{_fmt(row['mpjpe55_median_mm'])}/{_fmt(row['mpjpe55_mean_mm'])} |")
    lines += ["", "## 四个已知坏点（三维观测误差）", "",
              "| 案例 | 关节 | A mm | A support | B mm | B support | 变化 |",
              "| --- | --- | ---: | --- | ---: | --- | ---: |"]
    for row in summary["known_bad"]:
        lines.append(f"| {row['case']} | {row['joint']} | {_fmt(row['a_mm'])} | "
                     f"{'+'.join(v[-2:] for v in (row['a_support'] or []))} | {_fmt(row['b_mm'])} | "
                     f"{'+'.join(v[-2:] for v in (row['b_support'] or []))} | "
                     f"{_fmt(row['change_pct'], '{:+.1f}%')} |")
    lines += ["", "### B 新增严重恶化（A≤50 mm 且 B>100 mm）", ""]
    if summary["new_severe"]:
        lines += ["| 案例 | 关节 | A mm | B mm |", "| --- | --- | ---: | ---: |"]
        for row in summary["new_severe"]:
            lines.append(f"| {row['case']} | {row['joint']} | {_fmt(row['a_mm'])} | {_fmt(row['b_mm'])} |")
    else:
        lines.append("无。")
    stage = summary["stage3_pelvis"]
    lines += ["", "## manual_table_numbered_03 骨盆三阶段（绝对值）", "",
              "| 阶段 | A mm | B mm |", "| --- | ---: | ---: |",
              f"| 初始化 | {_fmt(stage.get('initial'))} | — |",
              f"| 无轮廓 G1 | {_fmt(stage.get('g1_A'))} | {_fmt(stage.get('g1_B'))} |",
              f"| 有轮廓 G1 | {_fmt(stage.get('contour_A'))} | {_fmt(stage.get('contour_B'))} |"]
    lines += ["", "## 26 姿逐例配对表", "",
              "| 案例 | 划分 | 观测A/B | G1骨盆A/B | G1相对21 A/B | 轮廓骨盆A/B | 轮廓相对21 A/B |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for item in summary["per_case"]:
        lines.append(
            f"| {item['case']} | {item['split']} | {item['obs_A']}/{item['obs_B']} | "
            f"{_fmt(item['g1_A_pelvis'])}/{_fmt(item['g1_B_pelvis'])} | "
            f"{_fmt(item['g1_A_root_relative21'])}/{_fmt(item['g1_B_root_relative21'])} | "
            f"{_fmt(item['contour_A_pelvis'])}/{_fmt(item['contour_B_pelvis'])} | "
            f"{_fmt(item['contour_A_root_relative21'])}/{_fmt(item['contour_B_root_relative21'])} |")
    paired = summary["paired"]
    lines += ["", f"无轮廓 G1 的相对 21 关节误差：B 改善 {paired['g1_cases_improved']}/"
              f"{paired['g1_cases_total']} 例。最大回退："]
    for item in paired["g1_worst_regressions"]:
        lines.append(f"- {item['case']}: {item['A']:.1f} → {item['B']:.1f} mm")
    lines += ["", "## 口径更正后的判定（原协议 SHA 不变）", "",
              f"封存协议按绝对 21 计算的历史决定：{summary['judgement']['historical_absolute21_decision']}。",
              "以下将整身条款改按相对 21 复核，属于口径更正，不冒充原协议原文。", ""]
    for name, item in summary["judgement"]["criteria"].items():
        lines.append(f"- `{name}`：{'PASS' if item['pass'] else 'FAIL'} — "
                     + ", ".join(f"{k}={v}" for k, v in item.items() if k != "pass"))
    lines += ["", f"**待用户拍板的建议：{summary['judgement']['decision']}。**", ""]
    if summary["review_images"]:
        lines += ["## 同机位复查图", ""]
        for item in summary["review_images"]:
            lines.append(f"- `{item['image']}`（{item['case']}）")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
