# ADR-001 架构基线：目标目录、单向依赖与 R2 边界

## 状态

Accepted — R2 架构整理基线（未提交、未切换正式默认入口）。

## 背景

Azimuth 同时存在正式默认 `expanded`、冻结研究组件 Unified v1/Geometry Refiner v2、下一代重建 pilot、视频机位、单图接触研究与纯几何摆放研究。R0 盘点显示：main 有 541 个跟踪 Python（403 个位于 `outputs/`），pilot 有 654 个跟踪 Python（同样 403 个位于 `outputs/`）；正式入口依赖历史实验目录与训练模块；多个分支各自拥有能力副本；存在双向包依赖与混合职责；本机绝对路径和历史 outputs 源码债务影响可移植性与可审计性。

## 决策

1. 以 `main@fd32eb4e20484639a27c9b8503bcc7808ff3c718` 为架构整理基线，创建独立分支 `refactor/architecture-foundation` 与独立工作树；不修改其他工作树、不切换用户当前工作树、不合并研究分支、不删除分支或创建历史归档标签。
2. 采纳长期目标目录：`src/azimuth/{core,camera,furniture,human,perception,reconstruction,interaction,refinement,verification,generation,adapters,pipeline,cli}` 加 `training/`、`research/`、`experiments/`、`tests/`、`configs/`、`scripts/`、`assets/`、`models/`、`data/`、`outputs/`、`cache/`、`docs/`、`legacy/`。
3. 目标依赖为单向无环：`core` 无业务依赖；`perception` 不依赖重建且不读参考/评分；`reconstruction` 依赖合法观测与几何接口；`verification` 独立于生成/精修/训练；正式运行时禁止反向依赖 training、experiments、历史 outputs 或评分标签；外部依赖只经 `adapters`。
4. R2 只建立目录骨架、职责说明、契约、迁移清单、架构守卫和 R0–R1 可恢复快照；不迁移运行时源码、不改变算法/物理判定、不启动训练/生成实验、不修改正式默认 `expanded` 或冻结模型/资产。
5. 建立唯一权威文档体系：坐标/相机/SMPL-X/家具/观测/交互/验证/实验契约各自由单一文档拥有；历史实验叙述迁到 `docs/experiments/` 并保留原数字/证据/限制/复跑命令；根 `README/SPEC/architecture/AGENTS` 各自保留清晰职责与旧锚点兼容。
6. 采用静态架构守卫（`scripts/check_architecture.py`）与单测夹具：校验目标图无环、职责/归属、文档链接/锚点、新正式源码禁止引用、无新增 outputs Python、精确保护 403 历史 outputs Python 与受保护文件、登记历史例外/债务。历史违规依赖单独登记，不假装消失。

## 后果

- 正面：后续 R3–R7 有稳定目标目录、明确归属、可执行迁移矩阵与自动守卫；冻结组件与正式入口在 R2 保持原状；历史证据可恢复。
- 代价：R2 新工作树基于 main，不包含 R1 未提交源码；R2 未动态复核所有历史运行；R3 前必须保留静态闭包和本地资产缺失清单以指导首次迁移。
- 风险控制：任何受保护历史文件/例外基线变更都需要显式授权并同步更新基线；默认入口、权重、选择结果变更仍需单独授权。

## 相关文档

- [模块地图](../architecture/module_map.md)
- [依赖规则](../architecture/dependencies.md)
- [当前 vs 目标](../architecture/current_vs_target.md)
- [分支治理](../architecture/branch_strategy.md)
- [晋升政策](../architecture/promotion_policy.md)
- [迁移路线](../migration/overview.md)
- [全局契约](../../SPEC.md)
