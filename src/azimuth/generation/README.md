# `generation` 目标模块

> 状态：target（R2 规划说明；当前尚未把运行时代码移入本目录，不创建包导入入口）。

## 职责

动作/姿态候选生成与多样性管理：种子与预算、几何条件生成、初始化策略、去重/镜像商类、表达与编辑输出；生成候选必须由独立 verification 判定。

## 不负责

不定义验收阈值或合格判决（verification），不修改验收条件提高合格率；不读取隐藏参考/留出真值进行生成（显式诊断模式单列）；不训练模型（training）。

## 数据定义与契约

候选身份/种子/预算/去重与镜像类字段由 docs/contracts/interaction.md 与 docs/contracts/experiment.md 约束；姿态/网格引用 docs/contracts/smplx.md。

## 输入与输出

- 输入：交互规格/候选关系（interaction）、家具/人体接口、可复现 seed/预算、已有姿态条件（显式）。
- 输出：候选姿态/平移/网格、候选签名、失败原因、逐例验收请求（交给 verification）。

## 依赖边界

- 允许依赖：core、furniture、human、interaction；可调用 refinement 的公共精修接口，但不得修改验收。
- 禁止依赖：verification 的通过声明、training、experiments、outputs、参考姿态/评分标签；不得直接读取历史评分结果。

## 现有来源与迁移

- 当前来源：research/furniture_placement/generator.py、finite.py、evaluate.py（研究层）；research/interaction_generation 的生成/批量提议历史；future motion generation 尚未实现。
- 迁移阶段：R5 拆分并稳定 generation 公共接口；R1 生成器及优化算法继续留在 research 层，不晋升。

## 晋升前回归要求

同 seed 同输入逐位复现；候选必须通过独立 verifier 才进入注册表；失败例保留原因；与旧生成器等价或明确批准差异；无泛化/发布结论。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)，全量所有权表见 `outputs/local_audit/architecture-r2-20261216T030536Z/module_ownership.csv`（本地审计）。总架构索引见 [模块地图](../../../docs/architecture/module_map.md)。
