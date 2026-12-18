# Azimuth 架构与决策

本页是当前程序结构与目标架构概览的总入口；局部职责、契约与迁移细节由各专门文档拥有，不在此重复定义。

## 当前程序结构（架构基础里程碑后）

- R3-B 已在 `src/azimuth/` 抽取独立可运行的 `expanded` 推理路径（core/camera/furniture/human/perception/reconstruction/refinement/verification/adapters/pipeline/cli），并通过 `legacy/expanded/predict.py` 保留薄兼容包装；R3-C 完成逐项冗余加载消融与严格等价验证：最终 C5/C6 每 run 仅 3 次 `torch.load`（expanded、upper_encoder、lower_encoder），`FullBodyNet` 构造 1/forward 1，`UpperBodyNet` 构造 2/forward 2，`ArmPoseFusion` 构造/forward 0；C1–C6 各 8/8 示例最终结果与语义中间阶段 `max_abs_diff=0`；新建 `azimuth.expanded.compact` v1 10 项独立资产布局与 copy-only 安全复跑入口（`scripts/run_expanded_r3c.py`），原 13 项旧清单字节/SHA 不变并显式兼容。R3-D 完成 403 个历史 outputs Python 的 AST 静态分类与机器登记（`configs/architecture/outputs_python_registry.json`，分类≠全部迁移；仅 3 个源文件 5 符号与 3 个测试文件 7 项语义迁入 `experiments/legacy_repro/` 与 `tests/regression/`）；通用安全层移至 `scripts/replay_safety.py`（无阶段前缀放行，活跃未封存审计根/封存历史拒绝、写保护与便携八例清单）；A 新 CLI、B legacy 包装实际执行均使用 compact 10 项并各 8/8 精确一致（C 旧 13 项兼容路径亦 8/8），隔离环境不含历史 outputs/training、旧 code/azimuth、研究/训练/实验源码或黄金答案。几何与 expanded checkpoint 的 state 参数值不同，而 `normal.fixed/mean/scale` 原始字节及 SHA-256 完全一致（勘误旧记录）。原 `outputs/training/combined_motion_study/predict.py` 字节不变且仍是正式默认入口；R3 历史阶段当时未切换默认、未进入 R4（后续阶段见下条与 [当前状态](docs/overview/current_status.md)）。新路径不导入历史 outputs/training、旧 `code/azimuth` 或研究源码；逐模块 SPEC 位于 `src/azimuth/*/SPEC.md`。审计证据位于本地审计目录（忽略路径）；详见 [运行时证据](docs/architecture/runtime_evidence_r3a.md)、[R3 计划](docs/migration/r3_runtime_extraction.md)、[R3-D 分类与迁移](docs/migration/r3d_history_classification.md) 与 [安全复跑登记](docs/migration/r3c_safe_replay.md)。
- 正式默认入口 `expanded` 仍位于历史 `outputs/training/combined_motion_study/predict.py`（历史完整默认实现，字节不变）；新独立等价入口为 `PYTHONPATH=src python -B -m azimuth.cli.expanded`（候选迁移入口，不是当前默认）；`legacy/expanded/predict.py` 仅薄包装新 CLI 并校验新包来源（不是旧默认副本）。R3-B 动态复核历史入口实际导入 37 个项目 Python（13 个 outputs + 24 个 `code/azimuth`，其中 1 入口、14 非入口函数/类执行文件、20 仅模块初始化；2 个 class-init-only 文件）——这是对 R3-A 报告面积拆分的勘误；R3-C 8 个固定输入结果保持 unchanged 6、image_geometry_fit 2、collision_free 8/8、seat_supported 7/8（座面未通过但碰撞通过案例保持退出码 0），R3-D A/B/C 重新隔离运行保持相同结果。
- 历史兼容/独立实验复现/正式公共能力边界：403 个历史 outputs Python 原位只读登记（历史兼容/归档/待核验，不等于全部迁移）；`experiments/legacy_repro/` 仅承载可独立验证的历史实验纯符号与对应测试，不得被正式源码导入；`src/azimuth/` 仅承载正式 expanded 公共运行时，不加入历史实验损失/训练模型。
- R4-B.2 开发规则与版本收口：正式纳入 [开发、验证与成果管理规则](docs/guides/development_rules.md)（根 `AGENTS.md` 开读要求、交接模板第 9 节）；按变更类型分开纯重构/正确性修复/算法改进/测试评分/数据资产/发布默认；同义重复、共享原语、竞争策略、串联阶段、独立验证、冻结历史分别治理。架构分支与 R1 工作树建立逐文件进场快照并恢复验证；架构基线、R1 修复/文档成果和规则文档分别审视，经门禁后本地提交并普通推送授权分支，再于独立克隆从远端提交恢复验收。R4-B.2.1 完成完整双精度梯度补验（36/36，最大绝对误差约 3.072e-10）、三分支冻结组件源码绑定补验、视频历史配对测试（54/54、零跳过）与旧结论适用范围勘误；R4-B.3 完成公开确定性合成梯度夹具、夹具清单/原始 shape/dtype/有限性/左右手与平移/pickle 负控、真实计算链与有限差分实际扰动诊断、文档同步、干净检出复验和架构基础 Draft PR 准备；R4-B.4–R4-B.6.2 完成独立审查、定点修复与最终复核，架构基础 PR #2 已合并并建立 milestone/architecture-foundation；开发规则于 2026-12-18 从 1.0 增量更新为 1.1。**未进入 R4-C，未切换默认入口**；实时进度、合并状态与后续边界见 [当前状态](docs/overview/current_status.md) 与 [路线图](docs/overview/roadmap.md)。599 未分配三角面归人体区域/自交覆盖，37 区域对与头部覆盖归独立物理验证，家具 CAD 有限表面归 R4-C，交互/承重/虚拟邻近/静力归后续专项。
- 冻结研究组件：`research/unified_v1/`（自包含三图推理，`_core` 含冻结几何/人体/读图副本）与 `research/geometry_refiner/`（V2 可选 CAD 精修），清单/权重/源哈希受保护。
- 现有代码目录：`code/azimuth/`（旧重建 CLI、核心人体/几何/训练/评估工具）、`code/blender/`（Blender JSON/NPZ 脚本）、`code/tests/`（main 基线测试）、`code/verify_specs.py`；`model/`（椅子 CAD 与资产规范）；`research/`（冻结与历史研究包按分支）；`outputs/`（历史运行证据与 403 个跟踪 Python 兼容债务）。
- 当前问题（仅登记，R2/R3-A/R3-B/R3-C 不修）：`video_guided_pose` 与 `calibrated_pose` 双向包依赖；`wholebody_eval` 同时推理/策略/评分；G1/M1 部分重复；Unified/Refiner 冻结几何与公共几何重复；历史跨工作树绝对路径与 `sys.path` 注入；R3-C 已消融/移除 expanded 的 geometry 第 1 次及剩余权重加载、stage4/upper_landmark 丢弃初始化并证明严格等价（历史源码/旧清单兼容保留，未删历史实现）。详见 [依赖规则](docs/architecture/dependencies.md) 与 [当前 vs 目标](docs/architecture/current_vs_target.md)。

## 目标架构概览

目标长期目录为 `src/azimuth/{core,camera,furniture,human,perception,reconstruction,interaction,refinement,verification,generation,adapters,pipeline,cli}` 加 `training/`、`research/`、`experiments/`、`tests/`、`configs/`、`scripts/`、`assets/`、`models/`、`data/`、`outputs/`、`cache/`、`docs/`、`legacy/`。R3-B 已使 `src/azimuth` 成为可由显式 `PYTHONPATH=src` 导入的独立运行时包，并将 expanded 推理闭包抽取到对应模块；`code/azimuth` 仍是旧实现与训练/研究依赖，未删除或迁移整体。

目标依赖单向无环：`core` 无业务依赖；`camera` 投影/标定、`reconstruction` 三角化/观测校准/姿态重建；`human` SMPL-X 前向、`furniture` 原始/渲染/碰撞代理与有限表面；`interaction` 交互语义/接触候选/承重；`refinement` 可微精修候选、`verification` 独立严格验收；`generation` 候选生成/多样性；`adapters` 隔离 Blender/视频/外部模型；`pipeline`/`cli` 只编排/解析参数；训练与实验可复用正式计算接口，但正式运行时不得反向依赖 training/experiments/历史 outputs/评分标签。完整图与边界见 [目标依赖图](docs/architecture/dependencies.md)、[模块地图](docs/architecture/module_map.md)、[当前 vs 目标](docs/architecture/current_vs_target.md)、[数据流](docs/architecture/data_flow.md)。

## 关键取舍与治理

- 坐标、相机、SMPL-X、家具、观测、交互、验证、实验契约各有唯一权威文档（`docs/contracts/`）；历史实验叙述与证据迁入 `docs/experiments/` 并保留原数字/限制/复跑命令与标题对照；术语/历史代号见 [术语表](docs/glossary.md)。
- 分支治理与成熟度：`main` 为正式默认/长期维护；`fix/*`、`refactor/*`、`feat/*`、`exp/*` 职责与准入见 [分支治理](docs/architecture/branch_strategy.md)；当前各研究路线成熟度与保留建议见 [能力矩阵](docs/architecture/capability_matrix.md)；模块晋升证据等级与条件见 [晋升政策](docs/architecture/promotion_policy.md)（R1-C 工程通过不等于算法晋升）。
- 迁移路线按 R0–R7 分期；R2 建立目标/契约/清单/守卫，R3-A 完成动态取证、最小隔离环境与黄金回归，R3-B 完成独立 `src/azimuth` 运行抽取、legacy 包装、严格最终/中间等价、分支/负例与隔离验证，R3-C 完成逐项冗余加载消融（7→3 次 `torch.load`）、10 项 compact 资产独立部署、安全复跑、语义中间比较、模块 SPEC、守卫与测试，R3-D 完成 403 历史 Python 登记/分类治理、首批 5 符号与 7 项测试迁移、通用安全层/便携清单、A/B/C 隔离回归和 R3 总验收，R4-A 完成公共坐标/相机统一，R4-A.1 完成相机定点修复，R4-B 完成人体公共接口与 Blender 左肘回读，R4-B.1 完成人体接口/资产身份定点修复与手指末端验收，R4-B.2（历史阶段）完成开发规则落地、版本收口、远端备份与恢复验收；R4-B.2.1 完成梯度/冻结组件补验与历史 PASS 勘误；R4-B.3 完成测试资产可移植化、干净检出和架构基础 Draft PR 准备；R4-B.4 完成 Draft PR #2 独立审查（发现 P1 相机图像输入边界，以及 P2 梯度/文档/隔离范围问题）；R4-B.5 完成相机输入边界阻断修复、梯度断言、文档与测试隔离证据范围纠正；R4-B.6 完成 Draft PR #2 独立增量复核并发现相机-图像联合身份/expanded 集合边界缺口，R4-B.6.1 完成可信 loader 联合快照/视图集合、expanded 前置验证、重标定流程与文档/测试收口，R4-B.6.2 最终独立复核 PASS；PR #2 已合并并建立 milestone/architecture-foundation，实时进度见 [当前状态](docs/overview/current_status.md)；后续 R4-C/R4-D/R4-E/R4-F/R5/R6/R7 与 A2 方向见 [路线图](docs/overview/roadmap.md)；详细规划见 [迁移总览](docs/migration/overview.md)、[R3](docs/migration/r3_runtime_extraction.md)、[R3-D](docs/migration/r3d_history_classification.md)、[R4](docs/migration/r4_core_interfaces.md)、[R5](docs/migration/r5_pipeline_separation.md)、[R6](docs/migration/r6_asset_registry.md)、[R7](docs/migration/r7_acceptance.md)。
- 全局边界与不变量（正式默认仍为 `expanded`；默认切换需授权；R1 历史数字/冻结模型/既有工作树保护；本地许可资产与 outputs 不提交）由 [根 SPEC](SPEC.md) 与 [工作规范](AGENTS.md) 约束。

## ADR 索引

| ADR | 主题 |
| --- | --- |
| [ADR-001](docs/decisions/ADR-001-architecture-baseline.md) | 目标目录、单向依赖、文档契约、R2 边界 |
| [ADR-002](docs/decisions/ADR-002-coordinates-and-camera.md) | R4-A 公共坐标、刚体变换、旋转与相机接口统一 |
| [ADR-003](docs/decisions/ADR-003-human-smplx-interface.md) | R4-B 统一 SMPL-X 人体公共接口与 Blender 可编辑回读 |
| [历史 ADR 01–10](docs/decisions/legacy_adr_01_10.md) | 旧架构编号决策（固定家具/相机/模板、YOLOX+DWPose、家具坐标残差、冻结统一回归、镜像门控、有限扶手、两步精修、保持 expanded 默认、放腿手复查、冻结包输入身份）及证据/下一阶段记录 |

## 模块规范与文档索引

- 模块与架构：[模块地图](docs/architecture/module_map.md) · [依赖规则](docs/architecture/dependencies.md) · [数据流](docs/architecture/data_flow.md) · [当前 vs 目标](docs/architecture/current_vs_target.md) · [分支治理](docs/architecture/branch_strategy.md) · [能力矩阵](docs/architecture/capability_matrix.md) · [晋升政策](docs/architecture/promotion_policy.md)
- 契约：[坐标](docs/contracts/coordinates.md) · [相机](docs/contracts/camera.md) · [SMPL-X](docs/contracts/smplx.md) · [家具](docs/contracts/furniture.md) · [观测](docs/contracts/observation.md) · [交互](docs/contracts/interaction.md) · [验证](docs/contracts/verification.md) · [实验](docs/contracts/experiment.md)
- 指南：[安装](docs/guides/installation.md) · [资产准备](docs/guides/asset_preparation.md) · [推理](docs/guides/inference.md) · [R3-C 安全复跑](docs/migration/r3c_safe_replay.md) · [R3-D 分类与迁移](docs/migration/r3d_history_classification.md) · [测试](docs/guides/testing.md) · [训练](docs/guides/training.md) · [故障排查](docs/guides/troubleshooting.md)
- 代码旁 Spec：根 [SPEC](SPEC.md) · [code/SPEC](code/SPEC.md) · [独立运行时](src/azimuth/SPEC.md) · [核心重建](code/azimuth/SPEC.md) · [训练](code/azimuth/training/SPEC.md) · [Blender](code/blender/SPEC.md) · [测试](code/tests/SPEC.md) · [model](model/SPEC.md) · [research](research/SPEC.md) · [Unified v1](research/unified_v1/SPEC.md) · [Geometry Refiner](research/geometry_refiner/SPEC.md)
