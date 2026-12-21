# `interaction` 交互声明

[模块规范](SPEC.md)中的 `intent.bind` 接收任务原文、外部摘要和绑定资产身份。下文的候选生成与镜像等价属于规划范围。

## 职责

明确交互语义、接触候选关系与承重类型：交互类别/规格、身体部位到家具有限表面的目标关系、接触候选生成（support/touch/proximity/unknown）、承重与载荷假设、镜像等价与去重语义。

## 不负责

不定义家具表面几何本身（furniture），不生成/优化最终姿态（refinement/generation），不做最终验收（verification），不把评分真值当运行时输入。

## 数据定义与契约

接触/承重/轻触/悬空/空间邻近/未知语义与差异表由 docs/contracts/interaction.md 定义；可使用 furniture 的表面 ID 与 human 的区域 ID 作为引用。

## 输入与输出

- 输入：家具有限表面/区域、人体区域接口、观测派生的接触证据、交互规格。
- 输出：交互规格与接触目标/候选集合、角色/承重标注、镜像类别；供 refinement/generation 使用的语义目标。

## 依赖边界

- 允许依赖：core、furniture、human。
- 禁止依赖：verification、training、experiments、outputs、评分标签；不得读取或修改验收阈值；不得调用 verification 的最终判决。

## 现有来源与迁移

- 当前来源：research/furniture_placement/signature.py、regions.py、thresholds.py 的语义部分；research/interaction_generation/sketch、contract、acceptance 的语义部分；exp expanded 的 seat/contact 规则；refiner 的支撑/接触目标。
- 迁移阶段：R4 统一交互/接触契约与候选接口；R5 拆分生成器与验证器。

## 晋升前回归要求

四类 placement 语义与 R1-B 有限面规则回归；正例/拒绝例；接触集合与镜像商类等价；不修改验收条件。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)，全量所有权表见 `outputs/local_audit/architecture-r2-20261216T030536Z/module_ownership.csv`（本地审计）。总架构索引见 [模块地图](../../../docs/architecture/module_map.md)。
