---
id: azimuth/research/geometry_refiner
parent: azimuth/research
status: candidate
owns: [research/geometry_refiner]
---

# Geometry Refiner v2

## 职责（Responsibility）

用已知 CAD 与冻结三图线索，对 Unified v1 输出执行可选第二步。
修整目标是同时维持原动作证据、座脚支撑、手的接触状态和完整网格净空。
候选比较产生一套最终姿态和网格，并记录为何采用修整或复用原网格。

## 对外公开入口（Public Surface）

- [包导出](./__init__.py) 提供 `GeometryRefiner` 与 `Limits`。
- `GeometryRefiner(model).refine(result, asset, evidence)` 接收冻结预测、CAD 和同一组三图的无批次维线索。
- `python -B -m geometry_refiner` 接受 `--views`、`--furniture`、`--output`、`--trace`，
  可用三次 `--camera-id` 和已有 `--cache`。写出两套参数、关节和网格 NPZ 以及决策 JSON。
- 运行 CLI 时 Python 可搜索仓库 `research` 和 `code`。输入与输出坐标见 [根规范](../../SPEC.md)。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- [父规范](../SPEC.md) 拥有与 Unified v1 的依赖。完整碰撞依赖 [核心几何入口](../../code/azimuth/SPEC.md)。
- 候选试算只使用 CAD、原姿态、冻结观测及几何，评分标注和参考网格在分区评分侧。
- 发布包中的接触几何是有来源哈希的包内实现。历史运行文件仅用于证据回放。
- 精修的五个公开数值结果拥有各自存储。裸输出的 `raw/trace/evidence` 保留 v1 阶段语义。走过的搜索分支、通过条件及回退结果随精修 trace 保存。

## 数据契约与不变量（Data Contract & Invariants）

- 输出沿用 `pose`、`translation`、`packed`、`vertices`、`joints` 的语义及模板拓扑，
  并附 `refiner_trace`。姿态与平移为 SMPL-X 原生，度量与网格使用家具系的米，报告用毫米和度。
- CLI trace 的 `receipt` 记录推理来源、线索身份、资产版本、坐标、NPZ 前缀阶段以及整个 NPZ 的 SHA-256。
- 固定体型 `beta=0`、比例 1.0、根部 XY、头与躯干及 30 个手指旋转。冻结判为悬空手的手臂保持原关节。
- 足部按足跟、前掌区分支撑与抬脚。普通修整保护抬脚和脚的 XY，复合穿入的根 Z 校正限 2 mm。
- 原合成评分的支撑脚双站间隙为 −0.1 至 8 mm，抬脚最低站至少 15 mm；原座面间隙为 −0.1 至 5 mm。
- 小幅／大幅模式相对裸输出限关节变化 15°／55°、单腕位移 15／125 mm、根 Z 位移 2／100 mm。
- 精确网格审查防止新增家具碰撞、地面穿入恶化、座面或已成立接触退化以及新增自交。
- 候选检查、完整评分和仅用于分析的根部／图像对齐分开记录。对齐误差不改变输出或验收阈值。

## 关键取舍与已知边界（Decisions & Known Limits）

- 固定腕的肘滚转先处理可以保住动作的擦碰。必要时由腕 XY、腕朝向及肘滚转协同搜索。
- 兼容当前 Unified v1 对象的 `decoder` 与 `regress.backbone` 布局，只调用冻结的上肢与腿部几何解算。
- v2 在 293 组已审阅复算中为 28/36 基础留出、168/176 归档联合和 1/3 历史 AI 完整联合。
- 两例放腿停在接触和保真权衡。下一步逐手复核目标范围、朝向、肘位与整手净空，再核验绝对投影。
- 允许的精修幅度是搜索上界，证据不足时可保留裸输出。历史第二阶段放行与前置记录见 [实验记录](../../docs/ARCHITECTURE_HISTORY.md)。
