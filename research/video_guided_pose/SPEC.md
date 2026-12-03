---
id: azimuth/research/video_guided_pose
parent: azimuth/research
status: prototype
owns: [research/video_guided_pose/SPEC.md, research/video_guided_pose/__init__.py, research/video_guided_pose/__main__.py, research/video_guided_pose/asset_contract.py]
---

# Video-guided pose 研究入口

## 职责（Responsibility）

E1 提供指定人体和家具的本地资产契约。证明一份非零姿态可写出、回读并继续编辑。模块归属见 [研究运行时](../SPEC.md)。

## 对外公开入口（Public Surface）

- `python -m video_guided_pose asset-roundtrip` 写出资产并执行新进程验收。
- `python -m video_guided_pose asset-verify` 对已写出的副本单独执行验收。
- [E1 资产规范](assets/SPEC.md) 定义首例格式、依赖与量测。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许使用 [Azimuth 人体契约](../../code/azimuth/SPEC.md)、NumPy、PyTorch 和本机 Blender。
- 输入由调用者显式提供。许可模板与实验产物保留在本地。
- E1 的两个入口独立于正式默认、视频和推理管线。

## 数据契约与不变量（Data Contract & Invariants）

- 版本、格式、SHA-256、根变换归属和列向量矩阵约定随资产清单交付。
- 家具系 `+X` 向右，`+Y` 向前，`+Z` 向上。长度为米，地面 `z=0`。
- 原生 SMPL-X 角度为弧度，平移保留原生轴序。几何验收报告使用毫米。

## 关键取舍与已知边界（Decisions & Known Limits）

- E1 覆盖一件真实家具和指定原生绑定人体。视频观测、模型预测与交互物理解算留给后续里程碑。
