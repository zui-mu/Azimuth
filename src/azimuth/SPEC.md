---
id: azimuth/src-runtime
parent: azimuth
status: candidate
owns: [src/azimuth/README.md, src/azimuth/runtime_assets.json, legacy/expanded/predict.py]
---

# `src/azimuth` 独立运行时（R3-C 运行时 / R4-A 公共坐标与相机统一）

## 职责（Responsibility）

提供独立可运行的 `expanded` 推理研究迁移运行时：`core`（数学/常量）、`camera`（标定校验/投影/裁剪/相机特征）、`furniture`（椅子 JSON）、`human`（SMPL-X 模板/前向/区域/姿态编解码）、`perception`（RGB/图像观测/UpperBodyNet/编码器/lower 编码）、`reconstruction`（FullBodyNet/严格 checkpoint 构造/decode）、`refinement`（冻结 Refiner/MeshTraining/代理损失/观测）、`verification`（独立碰撞/规则/checks）、`adapters`（显式旧/新资产清单解析与 Asset-2A 项目内统一资产注册/解析）、`pipeline`（决策绑定/运行编排/输出与运行资产锁定）、`cli`（独立入口），以及薄兼容包装 `legacy/expanded/predict.py`。R3-C 在每个模块 SPEC 登记实际职责与接口；父级 SPEC 仅导航模块关系与公共契约，不复制实现说明。

模块 SPEC 导航：[core](core/SPEC.md)、[camera](camera/SPEC.md)、[furniture](furniture/SPEC.md)、[human](human/SPEC.md)、[perception](perception/SPEC.md)、[reconstruction](reconstruction/SPEC.md)、[refinement](refinement/SPEC.md)、[verification](verification/SPEC.md)、[adapters](adapters/SPEC.md)、[pipeline](pipeline/SPEC.md)、[cli](cli/SPEC.md)。计划/验收记录见 [R3 计划](../../docs/migration/r3_runtime_extraction.md)。

## 对外公开入口（Public Surface）

- 独立入口：`PYTHONPATH=src python -B -m azimuth.cli.expanded --case <case-dir> --destination <new-output-dir> --asset-root <read-only-asset-root> --asset-manifest <manifest-path> --project-root <project-root>`；`--asset-root` 也可由 `AZIMUTH_ASSET_ROOT` 提供；`--asset-manifest` 显式区分旧 13 项清单或 R3-C compact 10 项清单，无自动搜索/回退。Asset-2A/2B 增加 `--asset-registry configs/assets/project_assets_v1.json --project-root <absolute-project-root>` 模式（可选 `--asset-registry-sha256`、`--source-root`、`--asset-lock`、`--run-id`；禁止与 `--asset-manifest` 混用，相对目标按项目根解释），实际经 `AssetResolver` 校验必要依赖/实际源码/项目内目标与锁路径，消费角色与组合资产（`character.smplx_neutral`、`furniture.legacy_hard_chair`）并生成 schema 2 `run_assets.lock.json`；旧模式 stdout/exit/输出保持，详见 [ADR-004](../../docs/decisions/ADR-004-project-asset-registry.md)、[ADR-005](../../docs/decisions/ADR-005-asset-bundles-boundaries-migration.md)。
- 兼容包装：`python -B legacy/expanded/predict.py --case ... --destination ... [--asset-root ...] [--asset-manifest ...]`，保持原参数语义并验证新包来源。
- 当前正式默认入口仍是历史 `outputs/training/combined_motion_study/predict.py`（历史默认完整实现，字节不变）；新独立入口 `PYTHONPATH=src python -B -m azimuth.cli.expanded` 是候选迁移入口、非默认；`legacy/expanded/predict.py` 仅薄包装新 CLI 并校验新包来源（非旧默认副本）。R4-A 完成公共 `core.{coordinates,rotations,transforms}` 与 `camera.{model,calibration,rays,crop,io,projection}` 统一并实际接入（`human.body` 使用公共坐标/旋转，camera 读取/投影/裁剪/特征复用公共实现），A/B/C 八例隔离回归最终与语义中间阶段精确一致；R4-B/R4-B.1/R4-B.2 完成人体/Blender/资产身份/手指回读修复及开发规则/版本收口；R4-B.3 完成测试资产可移植化与 Draft PR，R4-B.4 完成独立审查，R4-B.5 完成相机输入边界阻断修复、梯度断言与文档/隔离范围纠正，R4-B.6 完成独立增量复核，R4-B.6.1 完成相机与图像联合身份绑定、expanded 集合验证、合法重标定流程与文档/测试收口，R4-B.6.2 完成最终独立复核 PASS 并随 PR #2 合并（实时当前进度与合并里程碑见 [当前状态](../../docs/overview/current_status.md)）；未切换默认、未进入 R4-C。见 [根 SPEC](../../SPEC.md)、[推理指南](../../docs/guides/inference.md)、[R3-D 记录](../../docs/migration/r3d_history_classification.md) 与 [R4 计划](../../docs/migration/r4_core_interfaces.md)。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

严格遵循 [依赖规则](../../docs/architecture/dependencies.md) 与 `configs/architecture/modules.json`：`core` 无业务出边；`camera` 仅依赖 `core`（标准库/NumPy/PyTorch/Pillow）；`furniture`/`human` 仅依赖 `core`（`human.body` 现使用 `core.coordinates`/`core.rotations`）；`perception` 依赖 `core`/`camera`；`reconstruction` 当前只依赖自身/核心原语；`refinement` 不静态导入 `verification`（判决谓词由 pipeline 显式契约注入）；`verification` 不依赖 `refinement`；`pipeline` 编排公开接口；`cli` 仅调用 `pipeline`。禁止导入历史 `outputs/training`、旧 `code/azimuth`/`azimuth.training`、`research`/`experiments`、评分标签或参考输出；禁止硬编码本机/审计绝对路径、`sys.path` 注入、mtime 选权重、静默回退其他工作树。

## 数据契约与不变量（Data Contract & Invariants）

- 坐标/轴序/单位沿用 [坐标](../../docs/contracts/coordinates.md)、[SMPL-X](../../docs/contracts/smplx.md)、[相机](../../docs/contracts/camera.md)、[家具](../../docs/contracts/furniture.md)、[验证](../../docs/contracts/verification.md) 契约：家具系米、SMPL-X 原生 `[55,3]`/平移 `[3]`、像素/毫米报告约定不变。
- 数值不变量：CPU float32、`torch.set_num_threads(4)`、`torch.set_num_interop_threads(1)`；保持原归一化、层名/state_dict、优化顺序、候选顺序、精修/验证阈值；最终 `pose.npz` 13 字段、`mesh.npz` 3 字段、`checks.json` 全字段及 stdout/exit 与冻结 C0/历史输出满足 `max_abs_diff=0`；NPZ 容器元数据与解包数组身份分开记录。
- 资产：旧 R3-A/B 13 项 manifest/SHA-256（`d164d601…14aec`）与包内 `runtime_assets.json` 字节不变；R3-C compact `azimuth.expanded.compact` v1 manifest（`configs/architecture/expanded_runtime_compact_v1.json`，SHA-256 `53fda25c…9241`）定义 10 项新逻辑 ID/相对路径，供显式独立资产包使用。两套清单共用同一计算逻辑，无自动搜索/回退；compact 布局不含 `outputs/training`、研究名或本机路径，不含已消融的 geometry/upper_landmark/stage4 模型文件。Asset-2A/2B/3/3.1 统一注册表 `configs/assets/project_assets_v1.json`（schema 3 / `Asset-3-v1`，74 项单文件规范资产 + 13 项组合资产 + 296 条成员关系，保留 legacy/compact/catalogue/Unified 别名与 `legacy_relative_paths`）由 `AssetResolver` 构造时仅校验结构/冲突、正式运行前只校验必要依赖内容，支持任务访问策略、真实验证状态、组合成员完整性与 bundle digest；长期物理资产位于项目根内 `assets/`（Multi-HMR、character 非模板、4 家具、5 姿态已迁移；`legacy_hard_chair` 同哈希别名已删除），11 项受保护原始历史默认入口运行/legacy 资产经不复制/不建链接的同卷可逆移动恢复在历史 `outputs/training/` 权威路径并由统一注册表共享（`historical_default_entry_path_required`）；`RuntimeAssets` 以显式 legacy 逻辑 ID→规范路径映射保持默认/旧清单输出并按实际路径记录来源（`legacy_manifest_path`/`canonical_alias`）；`AssetResolver` 区分 `registry_asset`/`bundle_member` 且 `resolve_asset_json_members()`/`resolve_catalogue()` 兼容解析历史业务成员/provenance 并跳过封存证据。冻结布局例外（`model/characters/smplx_neutral/SMPLX_NEUTRAL.npz`、`research/unified_v1/assets/`、冻结回归环境、Git 跟踪 `model/chair.json/obj`、受限 V02_05）保持只读；受版本控制 `.gitignore` 管理 `/assets/*`。`ProjectRoot`/`SourceRoot`（实际加载源码核对）/`AssetRoot`/`RunRoot`、项目内目标/锁预检与运行锁见 [ADR-004](../../docs/decisions/ADR-004-project-asset-registry.md)、[ADR-005](../../docs/decisions/ADR-005-asset-bundles-boundaries-migration.md)、[ADR-006](../../docs/decisions/ADR-006-asset-3-unified-storage-governance.md)。Asset-3 已完成授权缓存/隔离副本实际清理与长期治理守卫；R4-C 未开始，默认入口与既有冻结资产不变。
- R3-C 最终运行时加载计数：每 run `torch.load` 恰 3 次（expanded、upper_encoder、lower_encoder）；`FullBodyNet` 构造 1/forward 1；`UpperBodyNet` 构造 2/forward 2；`ArmPoseFusion` 构造/forward 均 0；不保留实验开关/编号判断/重复重建实现；只接受已核验冻结 `expanded` 选择并保留 geometry decision/training 血缘绑定与历史 geometry 权重 SHA-256 记录。

## 关键取舍与已知边界（Decisions & Known Limits）

R3-C 通过 C1–C6 逐项消融证明了丢弃初始化/冗余加载移除的严格等价，采用精简 C5/C6 逻辑与 compact 资产布局，同时保留显式旧 13 项清单兼容能力；R3-D 完成历史 403 个 outputs Python 分类登记、3 个历史实验 5 个纯符号与 7 项测试语义迁入 `experiments/legacy_repro/`（不进入本正式运行时）、通用安全层/便携清单与 A/B/C 独立回归；R4-A 完成公共坐标/单位/刚体变换/基础旋转与相机模型/标定/投影/反投影/射线/裁剪统一并实际接入本运行时，保留历史兼容行为与冻结默认入口，独立 `synth_001` 80 条 Blender 参考及合成夹具验证通过；R4-B/R4-B.1 实际接入公共人体与 Blender 适配/资产身份修复；R4-B.2 正式纳入开发规则并完成版本收口；R4-B.3–R4-B.6.1 完成测试资产可移植化、独立审查、相机输入边界与联合身份修复并停在 R4-B.6.1，未进入 R4-C。R5 编排分离、R6 全项目资产注册表及后续路线见 [当前状态](../../docs/overview/current_status.md) 与 [路线图](../../docs/overview/roadmap.md)。`vertical_clearance`/`unresolved` 无真实案例，仅由合成夹具覆盖；所有历史权重/模板/阈值/正式入口/历史审计保持只读，未提交、未训练、未外部生图、未切换默认。详见 [R3 计划](../../docs/migration/r3_runtime_extraction.md)、[R3-D 分类与迁移](../../docs/migration/r3d_history_classification.md) 与 [ADR-002](../../docs/decisions/ADR-002-coordinates-and-camera.md)、[R4 计划](../../docs/migration/r4_core_interfaces.md)。

### R4-C 家具边界

由 pipeline 从 adapters.assets 获取已授权、经内容验证的成员，将身份与路径传入 furniture。家具层仅依赖 core 与基础库，提供家具系米制几何，不裁决交互、静力或物理通过。expanded 在人体初始化前校验硬椅，保留原碰撞盒和座面算法。

### R4-D.1

标定观测依次经过 perception、reconstruction，由 pipeline 编排。见[观测契约](../../docs/contracts/observation.md)。独立评分只读封存结果。

### R4-D.2

研究重建与 expanded 分开。离线来源编译和实际推理分别运行，以输入清单及独立摘要交接。

### R4-D.3

公共观测和固定列消费分层，研究写入使用显式 ProjectRoot。

### R4-E.1

新增独立研究验证入口。pipeline 解析项目输入和新目标，verification 依赖 core、human、furniture 重算并判定环境子集。正式入口不消费新证书。见 [ADR-009](../../docs/decisions/ADR-009-environment-verification.md)。

### R4-E.2

人体区域属于 human，验证策略与证书属于 verification，pipeline 使用 adapters 完成权限与输入绑定。独立验证可显式追加人体检查，仍不认证承重和静力。

### R4-E.3

[交互输入](interaction/SPEC.md)通过 [pipeline](pipeline/SPEC.md) 绑定任务。[验证](verification/SPEC.md)只消费数据，重新计算有限表面接触和单位体重静力。研究命令显式选择，正式入口不变。

### R4-E.4 声明与判定边界

`core` 持有声明的纯数据契约。interaction 与 verification 分别校验同一份原文，pipeline 编排绑定，不增加业务层反向依赖。

### 研究重放边界

pipeline 提供独立候选与[原生预测包](../../docs/contracts/prediction.md)，adapters 负责权限与版本，实验评分不进入 src 依赖图。
