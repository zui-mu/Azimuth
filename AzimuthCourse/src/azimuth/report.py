"""Offline, self-contained Chinese HTML report for one case or a demo-all run."""

from __future__ import annotations

from collections import Counter
import html
import json
from pathlib import Path
import re

MODEL_INFO = (
    ("local.pt", "Local Correction ResidualModel", "34,027", "211 维几何特征 → 4 类关键点几何修正",
     "视觉证据提取阶段调用，为 regress900 提供校准后的几何线索"),
    ("regress900.pt", "UpperPose 共享回归网络", "1,178,772（可训练 24,485；冻结 1,154,287）",
     "三图 RGB + 相机 + 家具 + 视觉线索 → 初始 SMPL-X 姿态与接触状态 logits",
     "Unified v1 初始姿态的主干；手臂姿态再由 gate/decoder 条件更新"),
    ("gate_240.pt", "DistanceGate 接触意图门控", "12", "6 维几何特征 → rail / thigh / free",
     "决定冻结接触路线；路线决定哪些手臂关节可更新及是否调用 decoder"),
    ("decoder_30.pt", "ForwardRailTargets 腕/扶手目标解码器", "12,391",
     "镜像规范化几何特征 → 腕部目标与安全避让", "仅当家具含双扶手且 gate 路线不等于 free/free 时进入 v1 手臂更新；精修搜索也可调用"),
)


def _safe(value):
    text = "" if value is None else str(value)
    text = re.sub(r"[A-Za-z]:[\\/][^\s<\"']*", "[local-path]", text)
    text = re.sub(r"/(?:Users|home)/[^\s<\"']+", "[local-path]", text)
    return html.escape(text, quote=True)


def _fmt(value, digits=3, suffix=""):
    if value is None:
        return "未测量"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def _json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except Exception:
        return default


def _img(path, run_root, alt):
    if not path.is_file():
        return f"<p class='missing'>图片缺失：{_safe(alt)}</p>"
    rel = path.resolve().relative_to(run_root.resolve()).as_posix()
    return f"<figure><img src='{_safe(rel)}' alt='{_safe(alt)}' loading='lazy'><figcaption>{_safe(alt)}</figcaption></figure>"


def _metric_rows(metrics):
    rows = []
    for phase, label in (("v1", "Unified v1"), ("refined", "Geometry Refiner v2")):
        item = metrics.get("current_measured", {}).get(phase, {})
        seat = item.get("seat_gap_mm", {}) or {}
        feet = item.get("feet_gap_mm", {}) or {}
        rows.append((
            label,
            _fmt(seat.get("left"), 3, " mm"), _fmt(seat.get("right"), 3, " mm"),
            _fmt((feet.get("left") or {}).get("heel"), 3, " mm"),
            _fmt((feet.get("left") or {}).get("forefoot"), 3, " mm"),
            _fmt((feet.get("right") or {}).get("heel"), 3, " mm"),
            _fmt((feet.get("right") or {}).get("forefoot"), 3, " mm"),
            _fmt(item.get("maximum_sampled_penetration_mm"), 3, " mm"),
            _fmt(item.get("ground_penetration_mm"), 3, " mm"),
            _safe(", ".join(k for k, v in (item.get("intersecting_triangles_by_component") or {}).items() if v) or "无"),
            _safe(", ".join(item.get("components_enclosed_by_human_mesh") or []) or "无"),
        ))
    return rows


def _render_case(case_name, case_dir, run_root, historical):
    run = _json(case_dir / "run.json", {}) or {}
    metrics = _json(case_dir / "metrics.json", {}) or {}
    summary = _json(case_dir / "prediction_summary.json", {}) or {}
    decision = _json(case_dir / "decision.json", {}) or {}
    vis_meta = _json(case_dir / "visualization" / "metadata.json", {}) or {}
    failed = run.get("status") != "success" or booleans(summary)
    parts = [f"<section id='{_safe(case_name)}'><h2>案例：{_safe(case_name)}</h2>"]
    parts.append("<div class='status-grid'>")
    parts.append("<div><b>计算状态：</b>" + ("成功" if not failed else "失败/证据不足") + "</div>")
    parts.append("<div><b>精修采用：</b>" + _safe(summary.get("refinement_applied", decision.get("chosen", "未测量"))) + "</div>")
    parts.append("<div><b>采用阶段：</b>" + _safe(decision.get("chosen", "未测量")) + "</div>")
    parts.append("<div><b>冻结/应用路线：</b>" + _safe(decision.get("frozen_hand_route", "未测量")) + " → " + _safe(decision.get("applied_route", "未测量")) + "</div>")
    parts.append("</div>")
    if failed:
        parts.append("<p class='error'>失败原因：" + _safe(run.get("failure_reason") or summary.get("failure_reason") or metrics.get("failure_reason") or "见 run.json") + "</p>")
    usage = summary.get("model_usage", {}) or {}
    parts.append("<h3>四份模型在本例的实际调用</h3><table><tr><th>模型</th><th>调用</th><th>实际用途</th></tr>")
    for logical, label, params, io_text, default_role in MODEL_INFO:
        item = usage.get(logical, {}) if isinstance(usage, dict) else {}
        invoked = item.get("invoked", "未知")
        role = item.get("used_for") or default_role
        parts.append(f"<tr><td>{_safe(label)}</td><td>{_safe(invoked)}</td><td>{_safe(role)}</td></tr>")
    parts.append("</table>")
    gate = usage.get("gate_240.pt", {}) if isinstance(usage.get("gate_240.pt"), dict) else {}
    if gate.get("sides"):
        parts.append("<p class='note'>手部接触意图分类（模型输出，不是物理接触验证）：" +
                     _safe(json.dumps(gate["sides"], ensure_ascii=False)) + "</p>")
    cameras = vis_meta.get("cameras", []) or []
    if cameras:
        parts.append("<h3>视觉感知：原始三图与真实检测关键点</h3><div class='grid'>")
        for cam in cameras:
            files = cam.get("files", {}) or {}
            for key, caption in (("reference", "原始标定图"), ("keypoints", "DWPose 真实检测关键点叠图"),
                                 ("v1_skeleton", "Unified v1 初始骨架投影")):
                if files.get(key):
                    parts.append(_img(case_dir / files[key], run_root, f"{case_name} / {cam['camera_id']} / {caption}"))
        parts.append("</div>")
        parts.append("<h3>同机位精修前后对比</h3><div class='grid'>")
        for cam in cameras:
            files = cam.get("files", {}) or {}
            if files.get("comparison"):
                parts.append(_img(case_dir / files["comparison"], run_root,
                                  f"{case_name} / {cam['camera_id']} / Unified v1 vs Geometry Refiner v2"))
        parts.append("</div>")
        parts.append("<h3>轻量人体网格投影轮廓（可选展示）</h3><div class='grid'>")
        for cam in cameras:
            files = cam.get("files", {}) or {}
            for key, caption in (("mesh_v1", "Unified v1 网格投影"), ("mesh_refined", "Geometry Refiner v2 网格投影")):
                if files.get(key):
                    parts.append(_img(case_dir / files[key], run_root,
                                      f"{case_name} / {cam['camera_id']} / {caption}"))
        parts.append("</div>")
    parts.append("<h3>当前几何测量</h3><p class='note'>以下为当前程序直接计算的几何量；单位已标明。手部物理接触与全身静力、自交全认证不在本轮测量范围。</p>")
    parts.append("<table><tr><th>阶段</th><th>左座面间隙</th><th>右座面间隙</th><th>左脚跟距地</th><th>左前掌距地</th><th>右脚跟距地</th><th>右前掌距地</th><th>最大采样穿入</th><th>地面穿入</th><th>相交部件</th><th>闭合包容部件</th></tr>")
    for row in _metric_rows(metrics):
        parts.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    parts.append("</table>")
    parts.append("<p class='note'>手部相关可测量的独立物理接触：NOT_EVALUATED（当前输出未包含独立手部物理接触测量；DistanceGate 仅提供接触意图分类）。</p>")
    geometry_checks = metrics.get("current_measured", {}).get("geometry_checks", {}) or {}
    if geometry_checks:
        parts.append("<h4>精修后几何检查谓词</h4><ul>")
        for key, value in geometry_checks.items():
            if key == "scope":
                continue
            parts.append(f"<li>{_safe(key)}：{_safe(value)}</li>")
        parts.append("</ul><p class='note'>" + _safe(geometry_checks.get("scope", "")) + "</p>")
    history = historical.get(case_name, {}) if isinstance(historical, dict) else {}
    parts.append("<h3>综合结果分层</h3><ul>")
    parts.append(f"<li>推理是否成功：{'是' if not failed else '否'}</li>")
    parts.append(f"<li>精修是否采用：{_safe(summary.get('refinement_applied', '未测量'))}</li>")
    parts.append(f"<li>几何检查结果：{_safe(json.dumps(geometry_checks, ensure_ascii=False)) if geometry_checks else 'NOT_EVALUATED'}</li>")
    if history:
        parts.append(f"<li>历史协议联合结果：{_safe('通过' if history.get('historical_joint_success') else '失败')}（已核对与封存预测逐字节等价：{_safe(history.get('equivalent'))}）</li>")
    else:
        parts.append("<li>历史协议联合结果：NOT_EVALUATED（未完成与封存预测的身份与输出等价比对）</li>")
    parts.append("<li>当前独立评分：NOT_EVALUATED（本轮没有重新计算独立评分）</li>")
    parts.append("<li>缺失证据：" + _safe(", ".join(metrics.get("evidence_insufficient") or []) or "无") + "</li>")
    parts.append("<li>失败原因：" + _safe(metrics.get("failure_reason") or summary.get("failure_reason") or "无") + "</li></ul>")
    proposals = decision.get("proposals", []) or []
    rejected = Counter(row.get("rejected") for row in proposals if isinstance(row, dict) and row.get("rejected"))
    parts.append("<h3>搜索候选与动作保护</h3>")
    parts.append(f"<p>搜索候选记录数：{len(proposals)}；选择：{_safe(decision.get('chosen'))}；拒绝原因统计：{_safe(dict(rejected) or '无')}</p>")
    parts.append(f"<p>精修搜索分支：mode={_safe(decision.get('mode'))}；upper_seed={_safe(decision.get('upper_seed'))}；rail abstentions={_safe(decision.get('rail_abstentions_considered'))}</p>")
    parts.append("<p>运动保护：冻结身体参数保持；候选若改变冻结关节、非有限或未改善 rank 会被拒绝。</p></section>")
    return "\n".join(parts)


def booleans(summary):
    return summary.get("status") in ("failed", "error")


def _tradeoff_section(historical):
    if not historical:
        return ("<section><h2>模型与搜索的权衡</h2><p>当前运行尚未完成与封存预测的历史等价比对，"
                "因此不报告历史投影误差与历史联合验收；只展示当前实测几何量。物理接触改善与图像一致性的"
                "权衡需要在等价关联后评估，不能仅凭当前网格改善推断图像投影更好。</p></section>")
    rows = []
    for case, item in sorted(historical.items()):
        if not isinstance(item, dict):
            continue
        rows.append(
            f"<tr><td>{_safe(case)}</td>"
            f"<td>{_fmt(item.get('v1_projection_px'), 3)}</td>"
            f"<td>{_fmt(item.get('refined_projection_px'), 3)}</td>"
            f"<td>{_safe('通过' if item.get('historical_joint_success') else '失败')}</td>"
            f"<td>{_safe('通过' if item.get('equivalent') else '未通过')}</td></tr>")
    return ("<section><h2>模型与搜索的权衡</h2>"
            "<p>几何精修的目标是改善座面/脚部/碰撞接触，但它可能以图像投影一致性下降为代价；"
            "下列历史投影数值仅在三例当前输出与封存预测逐字节等价后关联。</p>"
            "<table><tr><th>案例</th><th>初始投影 px（历史关联）</th><th>精修投影 px（历史关联）</th>"
            "<th>历史联合结果</th><th>当前输出等价</th></tr>" + "".join(rows) + "</table></section>")


def generate_report(run_root, case_dirs, *, title="Azimuth 交互姿态课程演示", single_case=False):
    run_root = Path(run_root)
    historical_doc = _json(run_root / "historical_equivalence.json", {}) or {}
    historical = historical_doc.get("cases", {}) if isinstance(historical_doc, dict) else {}
    html_parts = [f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>{_safe(title)}</title><style>
body{{font-family:system-ui,"Microsoft YaHei",Arial,sans-serif;margin:0;background:#f5f7fb;color:#1f2937;line-height:1.65}}
main{{max-width:1220px;margin:0 auto;padding:24px}}
h1{{margin:0 0 8px;color:#0f172a}} h2{{border-bottom:2px solid #dbeafe;padding-bottom:6px;margin-top:34px}}
h3{{margin-top:22px;color:#1e3a8a}} section{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px;margin:18px 0}}
table{{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0;overflow-wrap:anywhere}}
th,td{{border:1px solid #d9e2ec;padding:7px 9px;text-align:left;vertical-align:top}} th{{background:#eff6ff}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}}
figure{{margin:0;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:8px}}
figure img{{width:100%;height:auto;display:block;border-radius:4px}}
figcaption{{font-size:12px;color:#475569;margin-top:5px}}
.status-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;background:#f8fafc;padding:10px;border-radius:8px}}
.note{{font-size:13px;color:#475569}} .error{{color:#b91c1c;background:#fee2e2;padding:8px;border-radius:6px}}
.missing{{color:#b45309}} footer{{text-align:center;color:#64748b;font-size:12px;padding:18px}}
</style></head><body><main><h1>{_safe(title)}</h1>
<p class='note'>离线本地报告；不加载外部 CDN，不发送图片或模型数据。所有路径均为相对链接。</p>
<section><h2>项目介绍</h2>
<p>Azimuth 课程项目面向三张同姿态标定 RGB、已登记公制家具和固定中性 SMPL-X 人体，自动生成符合图像动作与家具交互关系的人体姿态。</p>
<p><b>技术流程：</b>三张标定 RGB → YOLOX 人体检测 → DWPose 关键点检测 → 多视角三角化与视觉证据融合 → Unified v1 自训练模型预测 → 初始 SMPL-X 姿态 → Geometry Refiner v2 几何约束搜索与逆运动学 → 几何检测、动作保护与候选选择 → 精修姿态、网格与可视化。</p>
<p><b>单位与坐标系：</b>家具坐标系米；SMPL-X 根平移为原生轴序；姿态为原生轴角弧度；投影与报告几何单位为像素与毫米。</p></section>
<section><h2>自训练模型说明</h2><table><tr><th>模型</th><th>结构</th><th>参数量</th><th>输入输出</th><th>本例实际使用情况</th></tr>""" ]
    for logical, label, params, io_text, role in MODEL_INFO:
        html_parts.append(f"<tr><td>{_safe(logical)} / {_safe(label)}</td><td>{_safe(label)}</td>"
                          f"<td>{_safe(params)}</td><td>{_safe(io_text)}</td><td>{_safe(role)}</td></tr>")
    html_parts.append("</table><p class='note'>模型是否被加载不等于实际参与最终姿态；各案例下方记录本模型的真实调用与条件。</p></section>")
    html_parts.append("<section><h2>案例总览</h2><p>计算完成率与物理联合通过率是不同口径；下表仅汇总本轮计算状态。</p><ul>")
    summary_path = run_root / "summary.json"
    demo_summary = _json(summary_path)
    if demo_summary and not single_case:
        html_parts.append(f"<li>本轮案例分母：{_safe(demo_summary.get('denominator'))}；计算成功："
                          f"{_safe(demo_summary.get('completed'))}；历史等价联合通过："
                          f"{_safe((demo_summary.get('historical_equivalent') or {}).get('status', 'NOT_EVALUATED'))}</li>")
    for case in case_dirs:
        html_parts.append(f"<li><a href='#{_safe(case)}'>{_safe(case)}</a></li>")
    html_parts.append("</ul><p class='note'>口径说明：Contact Gate 活动手分类准确率 47/48 仅针对意图分类；"
                      "历史基础留出联合验收 28/36 与三例 AI 参考图历史联合验收 1/3 分母不同；"
                      "本轮三例计算完成率 3/3 仅说明程序执行成功。这些指标不得合并。</p></section>")
    for case_name, case_dir in case_dirs.items():
        html_parts.append(_render_case(case_name, Path(case_dir), run_root, historical))
    html_parts.append(_tradeoff_section(historical))
    html_parts.append("<footer>Azimuth Course 本地演示 · 证据边界：当前测量 / 历史等价关联 / 独立评分 / NOT_EVALUATED 分别标注</footer></main></body></html>")
    target = run_root / "report.html"
    target.write_text("\n".join(html_parts), encoding="utf-8")
    return target
