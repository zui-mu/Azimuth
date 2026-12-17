# `core` 目标模块

> 状态：R4-A（模块 SPEC：[SPEC.md](SPEC.md)）。R4-A 新增 `coordinates.py`（坐标帧/单位/冻结 native→furniture 映射）、`rotations.py`（轴角/四元数/矩阵转换、组合与误差）、`transforms.py`（`RigidTransform`/换基/齐次矩阵）；`math.py` 保留 `MODEL_TO_CHAIR`/`axis_angle_to_matrix` 兼容导出与 `box_signed_distance`。R3-C expanded 数值路径保持精确（Torch 可微操作顺序不变）。

## 职责

跨领域稳定基础：单位与坐标系类型、旋转表示转换、刚体变换、射线/AABB/SDF 等通用几何原语与数据类型；不承载业务策略。

## 不负责

不实现相机标定、三角化、SMPL-X 前向、家具语义、接触意图、物理阈值、验收判定、训练或实验评分；不读文件资产。

## 数据定义与契约

SI 单位（米、弧度）、坐标帧/图像帧区分、冻结 `MODEL_TO_CHAIR`、旋转/刚体变换语义由 [坐标契约](../../../docs/contracts/coordinates.md) 与 [SPEC.md](SPEC.md) 定义。

## 依赖边界

- 允许依赖：标准库、NumPy、PyTorch；不依赖其他业务模块。
- 禁止依赖：`camera`、`furniture`、`human`、`perception`、`reconstruction`、`interaction`、`refinement`、`verification`、`generation`、`adapters`、`pipeline`、`cli`、`training`、`research`、`experiments`、`outputs`。

## 现有来源与 R4-A 归属

- 背景来源：`code/azimuth/geometry.py`/`body.py` 的坐标/旋转原语与 `research/unified_v1/_core` 重复实现（只读参考）。
- R4-A 新公共实现：`azimuth.core.{coordinates,rotations,transforms}`；实际调用方 `human.body`、`camera.{calibration,model}` 与测试/独立几何审计；历史/冻结源保持只读。

## 晋升前回归要求

与旧实现数值等价/容差依据、dtype/退化输入夹具、旋转可微梯度与矩阵往返；见 [tests/contracts/test_core_camera_r4a.py](../../../tests/contracts/test_core_camera_r4a.py) 与 R4-A 本地审计 `rotation_equivalence.json`/`coordinate_contract.json`。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)。
