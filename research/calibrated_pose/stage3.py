"""Stage 3: aggregate the feature contract over the 26 registered poses."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from calibrated_pose.contract import ObservationContract  # noqa: E402
from calibrated_pose.features import (  # noqa: E402
    cad_depth_feature, contract_frames, depth_sigma_mm, leave_one_view_out,
)
from video_guided_pose.dataset.l5_contract import surface_regions  # noqa: E402
from video_guided_pose.geometry.coarse import triangulate  # noqa: E402
from video_guided_pose.observations.keypoints import (  # noqa: E402
    POINT_NAMES,
    load_observations,
)

RUN = ROOT / "outputs/training/agent_runs/l5-three-view-wholebody-20261207T061238Z/runtime"
ROSTER = ROOT / "outputs/local_audit/l5-launch-acceptance-20261206T174212Z/roster/dataset.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    roster = json.loads(ROSTER.read_text(encoding="utf-8"))["public_cases"]
    frames_total = too_short = sign_unreliable = missing = vertical = 0
    loo = {"observed": 0, "degenerate_predictor": 0,
           "insufficient_predictors": 0, "unobserved_target": 0}
    cad_counts = {"total": 0, "valid": 0, "behind": 0, "confidently_behind": 0}
    residuals, epipolar = [], []
    per_case = []
    table03_loo = []
    cad_cache = {}
    for row in roster:
        case_dir = RUN / row["pose_id"]
        cameras, xy, confidence, valid = load_observations(
            case_dir / "observations/observations.json", expected_views=3)
        contract = ObservationContract.identity(cameras, xy, confidence, valid)
        runtime = json.loads((case_dir / "runtime.json").read_text(encoding="utf-8"))
        cad_path = runtime["inputs"]["cad"]
        if cad_path not in cad_cache:
            cad_cache[cad_path] = surface_regions(Path(cad_path), Path(runtime["inputs"]["surfaces"]))[:2]
        vertices, faces = cad_cache[cad_path]
        coarse = triangulate(cameras, xy, contract.final_reliability, contract.effective_valid())
        stats = contract_frames(contract)
        frames_total += stats["views_total"]
        too_short += stats["axis_too_short"]
        sign_unreliable += stats["sign_unreliable"]
        missing += stats["missing_landmark"]
        vertical += stats["vertical_usable"]
        for view_index in range(len(contract.cameras)):
            for name in POINT_NAMES:
                result = leave_one_view_out(contract, view_index, name)
                if row["pose_id"] == "manual_table_numbered_03" and name == "right_shoulder":
                    table03_loo.append(result)
                loo[result["status"]] = loo.get(result["status"], 0) + 1
                if result["epipolar_px"] is not None:
                    epipolar.append(result["epipolar_px"])
                if result["status"] == "observed":
                    residuals.append(result["residual_px"])
                joint_index = POINT_NAMES.index(name)
                point = coarse[name]["point_m"]
                support = [camera for camera in cameras if camera.id in coarse[name]["support"]]
                sigma = depth_sigma_mm(support, point, cameras[view_index])
                cad_counts["total"] += 1
                if not contract.effective_valid()[view_index, joint_index]:
                    continue
                depth = cad_depth_feature(cameras[view_index], xy[view_index, joint_index],
                                          point, vertices, faces, sigma)
                if depth["valid"]:
                    cad_counts["valid"] += 1
                    cad_counts["behind"] += depth["delta_mm"] > 0
                    cad_counts["confidently_behind"] += depth["confidently_behind"]
        per_case.append({"case": row["pose_id"], "split": row["split"], **{
            key: stats[key] for key in ("views_total", "axis_too_short", "sign_unreliable",
                                        "missing_landmark", "vertical_usable")}})

    summary = {
        "cases": len(roster),
        "frames_total": frames_total,
        "axis_too_short": too_short,
        "sign_unreliable": sign_unreliable,
        "missing_landmark": missing,
        "vertical_usable": vertical,
        "ratios": {
            "axis_too_short": too_short / frames_total if frames_total else None,
            "sign_unreliable_given_vertical": sign_unreliable / vertical if vertical else None,
            "vertical_usable": vertical / frames_total if frames_total else None,
        },
        "leave_one_out": {
            **loo,
            "residual_px_median": float(statistics.median(residuals)) if residuals else None,
            "residual_px_p90": float(np.percentile(residuals, 90)) if residuals else None,
            "epipolar_px_median": float(statistics.median(epipolar)) if epipolar else None,
        },
        "table03_right_shoulder_loo": table03_loo,
        "cad_depth": {**cad_counts,
                      "valid_fraction": cad_counts["valid"] / cad_counts["total"] if cad_counts["total"] else None,
                      "behind_given_valid": cad_counts["behind"] / cad_counts["valid"] if cad_counts["valid"] else None,
                      "confidently_behind_given_valid": cad_counts["confidently_behind"] / cad_counts["valid"] if cad_counts["valid"] else None},
        "per_case": per_case,
    }
    (args.output / "stage3-features.json").write_text(json.dumps(summary, indent=2, default=float),
                                                      encoding="utf-8")
    ratios = summary["ratios"]
    loo_stats = summary["leave_one_out"]
    lines = [
        "# 阶段 3 · 特征契约与 26 姿统计", "",
        f"- 三视角窗口总数 {frames_total}",
        f"- 纵轴过短：{too_short}（{ratios['axis_too_short']:.3%}）",
        f"- 纵轴可用：{vertical}（{ratios['vertical_usable']:.3%}）",
        f"- 横轴符号不可靠：{sign_unreliable}（占纵轴可用 {ratios['sign_unreliable_given_vertical']:.3%}）",
        f"- 关键点缺失导致无坐标系：{missing}",
        "", "## 留一视图特征", "",
        f"- observed {loo_stats['observed']}，degenerate_predictor {loo_stats['degenerate_predictor']}，"
        f"insufficient_predictors {loo_stats['insufficient_predictors']}，unobserved_target {loo_stats['unobserved_target']}",
        f"- 残差中位 {loo_stats['residual_px_median']} px，P90 {loo_stats['residual_px_p90']} px",
        f"- 对极距离中位 {loo_stats['epipolar_px_median']} px",
        "", "## CAD 深度遮挡", "",
        f"- 有效 {cad_counts['valid']}/{cad_counts['total']}，位于 CAD 后方 {cad_counts['behind']}，"
        f"超过双倍深度不确定度 {cad_counts['confidently_behind']}",
        "", "## manual_table_numbered_03 右肩留一视图", "",
    ]
    for item in table03_loo:
        lines.append(f"- {item['view']}: {item['status']}; predicting_pair={item['predicting_pair']}; "
                     f"angle={item['effective_angle_deg']} deg; sigma={item['sigma3d_mm']} mm; "
                     f"residual={item['residual_px']} px; raw_diagnostic_residual={item['raw_residual_px']} px; "
                     f"epipolar={item['epipolar_px']} px")
    (args.output / "STAGE3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["ratios"], default=float))
    print(json.dumps(loo_stats, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
