# Azimuth 架构与决策

本页是当前程序结构与目标架构概览的总入口；局部职责、契约与迁移细节由各专门文档拥有，不在此重复定义。

## 当前程序结构（架构基础里程碑后）

- R3-B 已在 `src/azimuth/` 抽取独立可运行的 `expanded` 推理路径（core/camera/furniture/human/perception/reconstruction/refinement/verification/adapters/pipeline/cli），并通过 `legacy/expanded/predict.py` 保留薄兼容包装；R3-C 完成逐项冗余加载消融与严格等价验证：最终 C5/C6 每 run 仅 3 次 `torch.load`（expanded、upper_encoder、lower_encoder），`FullBodyNet` 构造 1/forward 1，`UpperBodyNet` 构造 2/forward 2，`ArmPoseFusion` 构造/forward 0；C1–C6 各 8/8 示例最终结果与语义中间阶段 `max_abs_diff=0`；新建 `azimuth.expanded.compact` v1 10 项独立资产布局与 copy-only 安全复跑入口（`scripts/run_expanded_r3c.py`），原 13 项旧清单字节/SHA 不变并显式兼容。R3-D 完成 403 个历史 outputs Python 的 AST 静态分类与机器登记（`configs/architecture/outputs_python_registry.json`，分类≠全部迁移；仅 3 个源文件 5 符号与 3 个测试文件 7 项语义迁入 `experiments/legacy_repro/` 与 `tests/regression/`）；通用安全层移至 `scripts/replay_safety.py`（无阶段前缀放行，活跃未封存审计根/封存历史拒绝、写保护与便携八例清单）；A 新 CLI、B legacy 包装实际执行均使用 compact 10 项并各 8/8 精确一致（C 旧 13 项兼容路径亦 8/8），隔离环境不含历史 outputs/training、旧 code/azimuth、研究/训练/实验源码或黄金答案。几何与 expanded checkpoint 的 state 参数值不同，而 `normal.fixed/mean/scale` 原始字节及 SHA-256 完全一致（勘误旧记录）。原 `outputs/training/combined_motion_study/predict.py` 字节不变且仍是正式默认入口；R3 历史阶段当时未切换默认、未进入 R4（后续阶段见下条与 [当前状态](docs/overview/current_status.md)）。新路径不导入历史 outputs/training、旧 `code/azimuth` 或研究源码；逐模块 SPEC 位于 `src/azimuth/*/SPEC.md`。审计证据位于本地审计目录（忽略路径）；详见 [运行时证据](docs/architecture/runtime_evidence_r3a.md)、[R3 计划](docs/migration/r3_runtime_extraction.md)、[R3-D 分类与迁移](docs/migration/r3d_history_classification.md) 与 [安全复跑登记](docs/migration/r3c_safe_replay.md)。
- 正式默认入口 `expanded` 仍位于历史 `outputs/training/combined_motion_study/predict.py`（历史完整默认实现，字节不变）；新独立等价入口为 `PYTHONPATH=src python -B -m azimuth.cli.expanded`（候选迁移入口，不是当前默认）；`legacy/expanded/predict.py` 仅薄包装新 CLI 并校验新包来源（不是旧默认副本）。R3-B 动态复核历史入口实际导入 37 个项目 Python（13 个 outputs + 24 个 `code/azimuth`，其中 1 入口、14 非入口函数/类执行文件、20 仅模块初始化；2 个 class-init-only 文件）——这是对 R3-A 报告面积拆分的勘误；R3-C 8 个固定输入结果保持 unchanged 6、image_geometry_fit 2、collision_free 8/8、seat_supported 7/8（座面未通过但碰撞通过案例保持退出码 0），R3-D A/B/C 重新隔离运行保持相同结果。
- 历史兼容/独立实验复现/正式公共能力边界：403 个历史 outputs Python 原位只读登记（历史兼容/归档/待核验，不等于全部迁移）；`experiments/legacy_repro/` 仅承载可独立验证的历史实验纯符号与对应测试，不得被正式源码导入；`src/azimuth/` 仅承载正式 expanded 公共运行时，不加入历史实验损失/训练模型。
- R4-B.2 开发规则与版本收口：正式纳入 [开发、验证与成果管理规则](docs/guides/development_rules.md)（根 `AGENTS.md` 开读要求、交接模板第 9 节）；按变更类型分开纯重构/正确性修复/算法改进/测试评分/数据资产/发布默认；同义重复、共享原语、竞争策略、串联阶段、独立验证、冻结历史分别治理。架构分支与 R1 工作树建立逐文件进场快照并恢复验证；架构基线、R1 修复/文档成果和规则文档分别审视，经门禁后本地提交并普通推送授权分支，再于独立克隆从远端提交恢复验收。R4-B.2.1 完成完整双精度梯度补验（36/36，最大绝对误差约 3.072e-10）、三分支冻结组件源码绑定补验、视频历史配对测试（54/54、零跳过）与旧结论适用范围勘误；R4-B.3 完成公开确定性合成梯度夹具、夹具清单/原始 shape/dtype/有限性/左右手与平移/pickle 负控、真实计算链与有限差分实际扰动诊断、文档同步、干净检出复验和架构基础 Draft PR 准备；R4-B.4–R4-B.6.2 完成独立审查、定点修复与最终复核，架构基础 PR #2 已合并并建立 milestone/architecture-foundation；开发规则于 2026-12-18 从 1.0 增量更新为 1.1。**未进入 R4-C，未切换默认入口**；实时进度、合并状态与后续边界见 [当前状态](docs/overview/current_status.md) 与 [路线图](docs/overview/roadmap.md)。599 未分配三角面归人体区域/自交覆盖，37 区域对与头部覆盖归独立物理验证，家具 CAD 有限表面归 R4-C，交互/承重/虚拟邻近/静力归后续专项。
- Asset-2A/2B/3/3.1（项目内分支 `refactor/project-asset-resolver` 的开发工作树；按职责分组提交并普通推送，创建 Draft PR 等待独立复核；未合并、未切换正式默认入口）：`src/azimuth/adapters/assets.py` 提供 `ProjectContext`/`AssetRef`/`AssetManifest`/`AssetResolver` 及组合资产 `AssetBundle`/`BundleMember`/`ResolvedBundle`；单一权威登记表 `configs/assets/project_assets_v1.json` 为 `schema_version=3`、`registry_version=Asset-3-v1`，登记 74 项单文件规范资产与 13 项组合资产（296 条成员关系），保留 legacy-13/compact-10/model catalogue/Unified v1 显式别名、旧 23 项身份与 `legacy_relative_paths` 历史路径；逻辑别名/历史路径不再要求第二份物理文件，bundle 始终读取规范资产。长期物理资产根落地为项目内 `assets/`（受版本控制 `.gitignore` 的 `/assets/*` 白名单规则管理，不依赖本机个人 exclude）：Asset-3.1 依据审核发现将 11 项受保护历史默认入口运行/legacy 资产经不复制、不建链接的同卷可逆移动恢复到原历史权威 `outputs/training/` 路径（registry 标记 `historical_default_entry_path_required`，与 legacy-13 共享同一实体，无重复副本）；Multi-HMR 245 文件迁入 `assets/models/pretrained/multi_hmr/v1/` 并移除两个旧外部 junction，已登记的 4 项家具/5 项姿态/character 非模板文件迁入 `assets/{furniture,poses,humans}/`，`legacy_hard_chair` 同哈希别名文件实际删除且 bundle 引用 Git 跟踪权威 `chair_cad`/`chair_cad_mesh`；`RuntimeAssets` 通过显式 legacy 逻辑 ID→`assets/` 兼容映射保持 legacy-13/compact-10/原 CLI/legacy 包装输出不变。冻结组件固定布局（`model/characters/smplx_neutral/SMPLX_NEUTRAL.npz`、`research/unified_v1/assets/`、冻结回归环境、`model/chair.json/obj` Git 件事物、受限 V02_05 及其内部 junction）作为明确例外保留，不改冻结源码/manifest。Asset-3A 实际删除 5 项已批准缓存（5,705 路径/926 个独立物理实体实际释放 4,159,977,336 B；路径分配合计 4,293,408,392 B，其中 4,779 个 conda cache 路径与已安装环境共享 nlink=2 硬链接不重复计入释放）；Asset-3C 实际删除 408 个历史隔离执行环境重复公共资产文件与 5 个外部手工姿态重复 Blender（413 文件/独立实体，4,431,153,216 B）；额外删除 8 个历史隔离运行环境 ONNX 路径（4 个身份受影响：2 个独立实体释放 351,150,080 B，另 6 个共享硬链接路径释放 0）；legacy chair 2 个同哈希别名 7,067 B；总删除 6,128 路径/1,343 个独立物理实体实际释放 8,942,287,699 B（8.328 GiB），未重复累计 4,785 个共享硬链接路径；Asset-3.1 已恢复原始历史默认入口（不需修改受保护源码字节）、修复默认清单/路径来源（`legacy_manifest_path`/`canonical_alias`/`registry_asset`/`bundle_member`）、业务 asset.json/catalogue 统一读取适配（33 条迁移引用、封存沙发跳过）、受版本控制 `.gitignore` 资产规则与测试；未删除唯一原件、Git/冻结/历史报告/封存/SDF/未核验 `.blend1`/归档证据。第 16 节长期治理规则与 `check_architecture.py` 增量资产守卫已加入（完整全库内容审计独立授权执行）；Asset-3.1 六类入口各 8/8 固定输入 128/128 数组与历史基线一致（原始默认入口、新 CLI 默认清单、显式 legacy-13、显式 compact-10、registry、legacy 包装）；详见 [ADR-004](docs/decisions/ADR-004-project-asset-registry.md)、[ADR-005](docs/decisions/ADR-005-asset-bundles-boundaries-migration.md)、[ADR-006](docs/decisions/ADR-006-asset-3-unified-storage-governance.md)；本地审计证据位于 `outputs/local_audit/asset-2a-resolver-20261220T013443Z/`、`asset-2b-20261220T022900Z/`、`asset-3-20261220T061634Z/`（忽略路径）。Asset-3.1 完成后停在 Draft PR：R4-C 未开始。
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
| [ADR-004](docs/decisions/ADR-004-project-asset-registry.md) | Asset-2A 项目内统一资产登记、公共解析器与运行资产锁定 |
| [ADR-005](docs/decisions/ADR-005-asset-bundles-boundaries-migration.md) | Asset-2B 解析边界修复、组合资产、访问策略与迁回边界 |
| [ADR-006](docs/decisions/ADR-006-asset-3-unified-storage-governance.md) | Asset-3 统一物理资产库、依赖解除、实际去重与长期治理 |
| [历史 ADR 01–10](docs/decisions/legacy_adr_01_10.md) | 旧架构编号决策（固定家具/相机/模板、YOLOX+DWPose、家具坐标残差、冻结统一回归、镜像门控、有限扶手、两步精修、保持 expanded 默认、放腿手复查、冻结包输入身份）及证据/下一阶段记录 |

## 模块规范与文档索引

- 模块与架构：[模块地图](docs/architecture/module_map.md) · [依赖规则](docs/architecture/dependencies.md) · [数据流](docs/architecture/data_flow.md) · [当前 vs 目标](docs/architecture/current_vs_target.md) · [分支治理](docs/architecture/branch_strategy.md) · [能力矩阵](docs/architecture/capability_matrix.md) · [晋升政策](docs/architecture/promotion_policy.md)
- 契约：[坐标](docs/contracts/coordinates.md) · [相机](docs/contracts/camera.md) · [SMPL-X](docs/contracts/smplx.md) · [家具](docs/contracts/furniture.md) · [观测](docs/contracts/observation.md) · [交互](docs/contracts/interaction.md) · [验证](docs/contracts/verification.md) · [实验](docs/contracts/experiment.md)
- 指南：[安装](docs/guides/installation.md) · [资产准备](docs/guides/asset_preparation.md) · [推理](docs/guides/inference.md) · [R3-C 安全复跑](docs/migration/r3c_safe_replay.md) · [R3-D 分类与迁移](docs/migration/r3d_history_classification.md) · [测试](docs/guides/testing.md) · [训练](docs/guides/training.md) · [故障排查](docs/guides/troubleshooting.md)
- 代码旁 Spec：根 [SPEC](SPEC.md) · [code/SPEC](code/SPEC.md) · [独立运行时](src/azimuth/SPEC.md) · [核心重建](code/azimuth/SPEC.md) · [训练](code/azimuth/training/SPEC.md) · [Blender](code/blender/SPEC.md) · [测试](code/tests/SPEC.md) · [model](model/SPEC.md) · [research](research/SPEC.md) · [Unified v1](research/unified_v1/SPEC.md) · [Geometry Refiner](research/geometry_refiner/SPEC.md)

[ADR-006](docs/decisions/ADR-006-asset-3-unified-storage-governance.md) 将统一任务准入延伸至历史引用和组合成员，完整业务元数据枚举限定为资产审计。

## R4-C 家具边界

R4-C.1 的区域查询按有限距离选面，数值等距时保留闭边投影证据。见 [ADR-007 家具几何与历史兼容](docs/decisions/ADR-007-furniture-geometry.md)。

由 pipeline 从 adapters.assets 获取已授权、经内容验证的成员，将身份与路径传入 furniture。家具层仅依赖 core 与基础库，提供家具系米制几何，不裁决交互、静力或物理通过。expanded 在人体初始化前校验硬椅，保留原碰撞盒和座面算法。

R4-D.1 与 R4-D.2 使用[分层观测身份与独立三角化策略](docs/decisions/ADR-008-observation.md)。诊断入口读取已绑定图像的检测结果，沿用 camera 投影和 human 关节身份，不接入正式 expanded。

R4-D.2 由 pipeline 离线编译来源并编排独立研究重建。reconstruction 复用 camera、human 和公共观测，使用 pipeline 提供的 furniture 原网格。adapters 解析只读资产。CP2 校准与轮廓选支仅适用于显式研究路径，旧入口、物理验证与模型选择保持原状。

R4-D.3 在固定列消费者统一校验 Pilot Body12，在三个研究命令统一预检项目内新运行目标。通用三角化继续接受不同合法点集。见 [ADR-008](docs/decisions/ADR-008-observation.md)。

## R4-E.1 独立物理验证

R4-D 已由 PR #6 合入。环境验证从指定模板和候选原姿独立前向，保留历史盒策略与原 CAD 的不同判据和数值精度。新证书不替换默认输出。见 [ADR-009](docs/decisions/ADR-009-environment-verification.md) 和[验证契约](docs/contracts/verification.md)。

## R4-E.2 独立人体检查

研究入口 `azimuth.pipeline.verify_pose` 增加可选的 `body/1`。与环境检查共享同一次候选前向。human 生成区域，verification 负责双策略自交证据、限位和分域聚合。接触和静力继续未检。依据见 [ADR-009](docs/decisions/ADR-009-environment-verification.md) 与[验证契约](docs/contracts/verification.md)。

## R4-E.2.1 与 R4-E.3 独立交互验证

见 [ADR-009](docs/decisions/ADR-009-environment-verification.md)。人体自交在根姿归零后测量，历史 SAT、接触与力矩仍使用家具系。pipeline 独立绑定候选、模板、家具及交互声明。interaction 校验任务，human 给出固定采样，verification 使用 furniture 有限面并独立复核力和力矩。算法不提供验收结果。新策略仅在显式调用时产生版本 3 证书。

### R4-E.4 声明与判定边界

`core.intent_record` 共享不可变数据与唯一的声明格式校验。验证器在消费端复核原文、摘要及资源身份。接触与各层证书采用相同的判定优先级，有限面法向逐壳复核。完整任务授权仍关闭。

## 候选重放与独立评分

[ADR-010](docs/decisions/ADR-010-prediction-seal.md) 在 pipeline 封存候选，在 experiments 独立重评。历史等价回归额外验证原研究输入锁、评分依据及完整分母，普通评分不授予历史等价。训练、选权和正式发布仍有各自授权边界。两个 Control 历史文件仅用于研究，详见[预测契约](docs/contracts/prediction.md)。

Expanded 的数据与梯度归 training，候选选择和留出复核归 experiments，正式晋升单独授权。见[训练与选择契约](docs/contracts/expanded_training.md)。
研究选权在实验层复用项目路径解析和 replay_safety 的未封存审计根校验。内存训练候选封装独立于正式权重格式，回放完成、历史等价与发布授权分别核验。
