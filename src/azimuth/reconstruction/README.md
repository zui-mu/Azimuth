# `reconstruction` 目标模块

> 状态：R3-C（模块 SPEC：[SPEC.md](SPEC.md)）。R3-C 直接以 frozen expanded checkpoint 的 `input_features=2384`/`state`/`normal` 严格构造 `FullBodyNet`（`strict=True`、无缺失/多余键、10 参数张量恢复一致、normal 字节一致），取消 geometry_weights 模型加载；每 run 仅 1 次 expanded `torch.load`、FullBodyNet 构造/forward 各 1 次；C4/C5/C6 8/8 精确等价。历史 R3-B 已抽取 `FullBodyNet`（`full_body_net.py`、原层名/state_dict/初始化）、`model_loading.py`（geometry 与 expanded checkpoint 依赖/哈希绑定/加载）、`pose_codec.py::unpack_pose` 与 `decoding.py::decode`（raw*scale+mean + fixed pose）；保持网络层/参数名、加载顺序、归一化、dtype 与计算顺序；不迁移训练循环。

## 职责

从合法观测恢复人体：多视图三角化、观测校准（M1 与轮廓仲裁）、粗姿拟合 G1、一步回归/预测运行时、姿态求解；维护观测到姿态/网格的稳定接口。

## 不负责

不读取参考姿态、评分标签或历史评分模型；不做最终物理验收（verification），不做接触语义定义（interaction），不定义外部适配（adapters），不训练/评估调度。

## 数据定义与契约

观测契约由 docs/contracts/observation.md 引用；SMPL-X 姿态/网格由 docs/contracts/smplx.md 定义；三角化重投影/多视图输入由本模块接口约束并记录。

## 输入与输出

- 输入：合法观测（perception）、相机（camera）、家具/人体接口、模板与显式模型资产。
- 输出：预测/重建的原生 SMPL-X 姿态与平移、网格/关节、观测与不确定性记录。

## 依赖边界

- 允许依赖：core、camera、furniture、human、perception。
- 禁止依赖：interaction、refinement、verification、generation、training、experiments、outputs、评分标签；不得把 frozen 研究包私有实现作为运行依赖（迁移后改走公共接口）。

## 现有来源与迁移

- 当前来源：code/azimuth/geometry.py 的 reconstruct_joint 部分、reconstruct.py、fit.py；research/unified_v1/runtime.py 与 _core 的 triangulation/local_calibration/pose_net；pilot 的 G1 与 M1 校准部分。
- 迁移阶段：R4 定义稳定三角化/前向/观测校准接口并逐例比对；R5 拆分 wholebody_eval 调度。

## 晋升前回归要求

冻结三图/多视图输入的姿态与网格等价；低视差/缺测/错误观测拒绝夹具；无监督标签运行测试。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)，全量所有权表见 `outputs/local_audit/architecture-r2-20261216T030536Z/module_ownership.csv`（本地审计）。总架构索引见 [模块地图](../../../docs/architecture/module_map.md)。
