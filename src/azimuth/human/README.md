# `human` 目标模块

> 状态：R4-B（模块 SPEC：[SPEC.md](SPEC.md)）。R4-B 在保留 `BodyModel`/`load_pose`/`save_pose` 与全部 buffers/state_dict/数值路径的前提下，将人体实现拆分为 `model`（模板/身份/校验）、`skeleton`（55 关节/父子/索引域）、`pose`/`serialization`（原生姿态/13 字段 NPZ/69 维 packed）、`kinematics`/`skinning`（FK/blendshape/LBS）、`regions`/`landmarks`；expanded 实际路径经 `pipeline._runtime` 传入模板 SHA 并调用公共实现，A/B/C 八例最终/中间阶段精确等价。E1 历史姿态独立前向复验与新的 Blender 等价人体写出/独立进程回读通过；`flat_hand_mean=True` 文档勘误已完成。

## 职责

SMPL-X 中性模板加载与身份、55 关节骨架与索引域、原生姿态与序列化、前向运动学/姿态修形/蒙皮、人体区域与已核实代表点；不负责姿态求解/训练/Blender `bpy`/验收阈值。

## 不负责

姿态优化/求解（reconstruction/refinement）、Blender 写出进程（adapters + external worker）、接触语义/物理阈值（interaction/verification）、训练/实验评分。

## 数据定义与契约

由 [SMPL-X 契约](../../../docs/contracts/smplx.md) 与 [SPEC.md](SPEC.md) 唯一权威定义：`pose[55,3]`、`translation[3]`/NPZ `transl[1,3]`、`flat_hand_mean=True` 手部 literal axis-angle、`packed[69]` 需显式 `fixed_pose`、索引域与区域定义。

## 依赖边界

- 允许依赖：`core`、标准库、NumPy、PyTorch、NumPy NPZ；只读显式模板路径。
- 禁止：`camera`、`perception`、`reconstruction`、`interaction`、`refinement`、`verification`、`generation`、`training`、`experiments`、`adapters`、`pipeline`、`cli`、`outputs`、`bpy`。

## R4-B 归属与回归

公共接口见 `model.py`/`skeleton.py`/`pose.py`/`serialization.py`/`kinematics.py`/`skinning.py`/`body.py`/`regions.py`/`landmarks.py`；Blender 读写适配在 `adapters/blender_human.py` + `scripts/blender_human_worker.py`（`human` 不导入 `bpy`）。新增契约测试 `tests/contracts/test_human_r4b.py` 7 项；独立等价/梯度/序列化/骨架不变量/负控/Blender 回读与 expanded 回归证据在 R4-B 本地审计目录。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)。
