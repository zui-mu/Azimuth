# `refinement` 目标模块

> 状态：R3-C（模块 SPEC：[SPEC.md](SPEC.md)）。R3-C 未改 Refiner 算法/候选顺序/优化迭代/预算或阈值；在精简上游加载后 8/8 真实例仍为 unchanged 6/image_geometry_fit 2、collision_free 8/8、seat_supported 7/8，分支与中间值精确一致。历史 R3-B 已抽取 `Refiner` 运行时（`refiner.py`：measure/LBFGS optimize/refine 候选顺序、11 变量、26 iter、strong_wolfe、评分与预算调用）、`mesh.py`（原 `_BodySubset`/`MeshTraining` 运行构造与 surface，不继承/导入历史训练模块，不迁移训练损失）、`geometry.py`（`sole_heights`/优化目标/MARGIN_M）、`observations.py`（`Observations`/`image_evidence`/`image_scores`）；verification 谓词由 pipeline 以显式契约注入，不静态导入 verification。

## 职责

几何及物理引导精修：基于已知 CAD、观测/约束与可微代理损失的候选动作/姿态搜索、受限优化、保护栏与回退记录；输出候选及前后差异，不自行宣布最终合格。

## 不负责

不定义最终验收阈值或合格判决（verification）；不训练模型（training）；不修改生成/验收目标以提高合格率；不读取参考姿态或评分标签（运行态）。

## 数据定义与契约

可微代理损失与严格验收的隔离由 docs/contracts/verification.md 约束；输入姿态/网格引用 docs/contracts/smplx.md，家具表面引用 docs/contracts/furniture.md。

## 输入与输出

- 输入：已有姿态/网格（reconstruction/generation）、观测与家具/人体接口、显式搜索预算与保护约束。
- 输出：精修候选姿态/平移/网格、搜索轨迹、回退原因、变化量；可附代理损失值（仅建议）。

## 依赖边界

- 允许依赖：core、camera、furniture、human、interaction。
- 禁止依赖：verification 的判决、training、experiments、outputs、评分标签；不得导入 generation 的验收条件（可共享 interaction/core）。

## 现有来源与迁移

- 当前来源：outputs/training/full_body_refinement_study/refine.py（拆分）；research/geometry_refiner（冻结）；research/furniture_placement/generator.py 的优化部分；pilot calibrated_pose B1/B2；interaction_generation solver 的物理精修部分。
- 迁移阶段：R4 抽取精修公共接口；R5 拆分 expanded/refiner/pilot 编排；冻结研究实现保持到等价验证后。

## 晋升前回归要求

与冻结 Refiner v2 逐例等价或批准差异；不新增碰撞/不恶化地面/支撑回归；精修失败回退证据；代理损失与精验分立。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)，全量所有权表见 `outputs/local_audit/architecture-r2-20261216T030536Z/module_ownership.csv`（本地审计）。总架构索引见 [模块地图](../../../docs/architecture/module_map.md)。
