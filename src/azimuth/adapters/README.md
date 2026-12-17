# `adapters` 目标模块

> 状态：R3-C / R4-B（模块 SPEC：[SPEC.md](SPEC.md)）。`assets.py` 提供旧 13 项/compact 10 项显式只读资产解析；R4-B 新增 `blender_human.py` 无头 Blender 人体姿态写出与独立进程回读适配（外部 `scripts/blender_human_worker.py` 是唯一使用 `bpy` 的进程，`human` 包不导入 `bpy`）。

## 职责

显式只读运行时资产解析（`RuntimeAssets`）；无头 Blender 绑定人体姿态写出/独立重开回读与身份校验（`blender_human`）；其余 Blender/视频/外部系统适配留后续阶段。

## 不负责

不拥有 SMPL-X 模板/前向（`human`）、不实现核心算法、不读评分标签、不把 Blender 作为正式运行时必需依赖。

## 数据与接口

- `assets.py`：`RuntimeAssets`、`parse_runtime_manifest`、旧 13 项/compact 10 项身份与 fail-closed 路径/哈希校验。
- `blender_human.py`：`validate_bound_manifest`、`verify_manifest_assets`、`edited_pose`、`forward_expected`、`expected_geometry`、`export_posed_body`、`verify_posed_body`；通过独立子进程调用 `scripts/blender_human_worker.py`；负控含身份/schema/模板/CAD 错误与故障注入。E1 历史基准与 R4-B 新 `posed_body.blend` 回读证据在 R4-B 本地审计 `blender_roundtrip/`。

## 依赖边界

- 允许：`core`、`camera`、`furniture`、`human`、标准库、NumPy、Torch；`bpy` 仅允许在外部 worker 进程脚本中。
- 禁止：`perception`、`reconstruction`、`interaction`、`refinement`、`verification`、`generation`、`training`、`experiments`、`outputs`、评分标签；`blender_human.py` 不直接 import `bpy`。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)。
