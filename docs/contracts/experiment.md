# 实验、资产版本与复现契约

本页定义模型版本、资产版本、实验协议、分母、输出目录与可追溯要求。坐标/接触/验收语义引用各自契约文档；本页只定义实验/版本管理。变更分类、证据最低要求、影响范围审计与交接模板遵循 [开发、验证与成果管理规则](../guides/development_rules.md)。

## 版本与身份定义

- **模型版本**：唯一模型 ID + 权重 SHA-256 + 网络结构/输入输出/归一化契约 + 训练数据版本/分区 + 对应源码 SHA + 验证结果/已知限制；发布/候选/历史/失败模型分开，禁止按文件最近修改时间自动选择权重。
- **资产版本**：逻辑资产 ID（家具、字符/人体模板、姿态资产）+ 来源/许可/版本 + 文件清单 + SHA-256；原始资产与派生资产分开；同一动作的 `.blend`/`.npz`/证书绑定；区分人工姿态、合成姿态、预测姿态；底姿记录父姿态/来源。
- **实验版本与分母**：每个实验有 `experiment_id`、UTC 时间戳、协议/预注册、配置、seed、输入/权重/阈值哈希、数据集分区（train/val/test/独立评估）、案例分母（姿势数、外观/视角数、独立底姿数）、指标实现版本、逐例结果与复跑命令。**禁止通过目录实际文件数推断独立底姿数量**；已见样例与已揭晓独立集必须分开登记；不重新揭晓独立评估数据。
- **输出目录规范**（目标；现有 `outputs/training/agent_runs/` 及其历史契约保留）：
  `outputs/experiments/<experiment_id>/{protocol.json,manifest.json,environment.json,inputs/,predictions/,checkpoints/,evaluation/,visualizations/,logs/,metrics.csv,verification.json,report.md,run.md}`；正式交付/诊断/本地审计/归档分别归 `outputs/deliveries/`、`outputs/diagnostics/`、`outputs/local_audit/`、`outputs/archive/`。
- `outputs/` 运行结果默认不入 Git；新提交不得添加 `outputs/` 文件；既有 403 个历史 outputs Python 与旧实验源码/报告作为兼容债务登记，禁止新增 outputs Python（静态守卫）。

## 协议与复现

- 预注册先写入再运行：夹具、阈值、分母、预算、seed、输入与配置哈希、验收门槛在读取结果前冻结；不得在看到结果后更改分母/阈值/权重选择规则。
- 固定随机种子与线程配置；每个可交付结果记录命令、环境（Python/核心库版本、设备）、耗时、日志、checkpoint 与输入/权重哈希；动作/接触变化保留同视角本地复查图及失败例。
- 独立评分：评分侧先锁定评分配置/权重与分母，再读取/揭晓独立标签；推理路径不读取评分标签、参考姿态、参考网格；训练与外部生图需明确授权。
- 实验对照：同输入、同评分、同阈值、同分母；基线、候选、失败、回退、未验证项分别报告；多个实现/协议的通过率不可互换（见 [验证契约](verification.md)）。

## 资产、权重与数据管理

- 项目文件与资产必须位于 Azimuth 项目根内部，禁止项目外新增存储及 symlink/junction/硬链接共享。统一资产接口（[ADR-004](../decisions/ADR-004-project-asset-registry.md)、[ADR-005](../decisions/ADR-005-asset-bundles-boundaries-migration.md)、[ADR-006](../decisions/ADR-006-asset-3-unified-storage-governance.md)）显式区分 `ProjectRoot`（调用方指定并以 `.git/`、`AGENTS.md`、`SPEC.md`、`architecture.md` 验证的项目根）、`SourceRoot`（项目内当前工作树，正式运行须与 `verify_loaded_source_root` 实际加载源码一致）、`AssetRoot`（项目根内权威资产位置；长期物理库位于项目根内 `assets/`，本地 Git ignore）与 `RunRoot`（项目内新运行输出）。不依赖当前工作目录猜测；registry 模式 CLI 要求显式绝对项目根，相对目标按项目根解释；环境变量若使用须验证最终位置。`configs/assets/project_assets_v1.json`（`schema_version=3`、`Asset-3-v1`）登记 74 项单文件资产、13 项组合资产与 296 条成员关系，保留旧逻辑 ID/别名、legacy-13/compact-10/model catalogue/Unified 别名与 `legacy_relative_paths` 历史路径（只作来源/映射，不强制物理副本）；条目必须具有稳定 `logical_id`、`version`、类型、项目相对 `relative_path`、完整 64 位 SHA-256、字节数及来源/许可/可见性/生命周期/兼容性/消费角色；bundle 成员以 `asset_id` 或内联路径/哈希/字节绑定，组合资产分别计算成员身份与 bundle digest，禁止用目录名或占位符充当内容哈希。`AssetResolver` 构造只校验结构/冲突；正式推理前通过 `validate_roles`/`validate_bundle_roles` 只校验本任务依赖，独立授权 `audit_integrity` 做全库内容审计；任务策略在读取前按类型/可见性/许可/生命周期准入；未实际校验内容不得报告为已验证；封存沙发仅受限身份且不访问私有内容。缺失、篡改、成员变更、路径/链接/越界、角色多版本或类型冲突均 fail-closed，无自动搜索、mtime 选择或静默回退。Asset-3 曾将 11 项运行/legacy 资产迁入 `assets/models/trained/`；Asset-3.1 经审核确认受保护原始默认入口 `outputs/training/combined_motion_study/predict.py` 直接读取历史权威路径，遂以不复制、不建链接的同卷可逆布局把这 11 项恢复至 `outputs/training/...` 并由统一注册表共享（`compatibility: historical_default_entry_path_required`，不得再有重复副本）；其他长期规范资产仍在项目根 `assets/`（受版本控制 `.gitignore` `/assets/*` 规则管理）。冻结组件固定布局例外保持 `model/characters/smplx_neutral/SMPLX_NEUTRAL.npz`、`research/unified_v1/assets/` 等，未改冻结源码/manifest。业务 asset.json/catalogue 历史 model 相对引用由 `AssetResolver.resolve_asset_json_members()`/`resolve_catalogue()` 统一读取适配，保留 provenance 并跳过封存证据。
- 每次使用统一资产解析的新运行在项目内生成 `run_assets.lock.json`：记录运行 ID、UTC、状态、受信任根身份、注册表版本/摘要、声明资产状态（`declared_assets`）、实际已验证资产（`verified_assets`，只含真正内容校验通过的依赖）、实际消费资产（角色、请求别名、规范逻辑 ID/版本、实际 SHA-256、相对/实际解析路径、匹配方式与验证状态）、实际消费组合资产（`consumed_bundles` 及成员）、输入相机/视图身份、配置与兼容模式、源码 bundle 与 Git 版本/未提交差异身份、输出文件身份及成功/失败/缺失项；锁定记录必须来自实际解析/消费记录，不以配置文件声明代替。锁路径推理前预检；失败锁不覆盖成功、不创建非法输出目录、写入异常不静默丢失。冻结研究组件（Unified v1、Geometry Refiner v2、YOLOX/DWPose）只登记身份与验证内容，不改冻结清单/源码；Asset-3 已完成缓存与历史隔离副本实际清理、legacy 路径兼容映射和统一存储；Asset-3.1 完成历史默认入口/默认清单/路径来源/元数据兼容修复与 `.gitignore` 规则传播，不新增删除；后续删除仍需遵循开发规则第 16 节单独授权与保护证据。历史映射区分原路径存在、迁移映射可复跑与未验证复跑，不修改历史报告/日志/原始证据。
- 统一长期物理资产根为项目内 `assets/{humans,furniture,poses,models/{pretrained,trained},datasets}`（本地 Git ignore）；`outputs/` 保留历史实验/训练证据，`data/` 保留数据/受限运行模型例外，`research/unified_v1/assets` 等冻结布局按单独例外登记。
- 许可资产（SMPL-X 模板等）不入 Git；第三方 ONNX、大权重与历史产物由本地保存；只跟踪 Unified v1 清单绑定的 4 份项目自训轻量 `.pt`；单文件 >50 MiB、密钥、私人身份数据不得提交；忽略规则与哈希清单用于校验。
- 现有 `model/` 与目标 `assets/`/`models/` 的迁移关系：`model/chair.json`/`chair.obj` 迁为 `assets/furniture/chair_001/`（含 `asset.json`、原网格、`surfaces.json`、预览），`model/smplx/SMPLX_NEUTRAL.npz` 归 `assets/characters/smplx_neutral_001/` 且由许可与清单管理；本地权重迁入 `models/` 的 pretrained/released/candidates 并建 manifest；迁移前旧路径保持可读/兼容，映射与哈希在 R6 验证；不得把本机路径写进文档/源码。
- 资产归档：保留原始资产、版本与来源；派生结果（网格/场景/证书）与原始资产分开；不删除历史训练结果/权重/证据；归档只读；缺失文件登记并给复验方法，不伪造完整。

## 实验登记与历史证据

- 既有实验与报告：历史 README 叙述已迁至 [实验文档索引](../experiments/README.md) 并保留原数字/证据/局限/复跑命令；R0 盘点登记 395 条历史实验条目（见 R0 审计清单）与房产/权重清单；本页不重复记录逐实验数字。
- 历史冻结：`research/unified_v1` 与 `research/geometry_refiner` 包清单/权重/源码哈希受保护；`research/unified_v1/manifest.json` 绑定四份项目训练权重与外部模板/ONNX；修改冻结文件需更新清单与逐例等价证据。
- 失败/回退：候选被拒绝必须有原因分类；回退源（如 Refiner 回退裸 v1）与最终选择均应记录；实验不得通过隐藏失败例改善均值。

## 运行与校验命令边界

- 现有正式 CLI（仅 `python -m azimuth` 旧重建 CLI 与各研究 `python -B -m unified_v1`、`python -B -m geometry_refiner`、摆放研究 `python -B -m furniture_placement`）与未来统一 `azimuth` CLI 必须分开列出；`azimuth generate`、`azimuth reconstruct` 等尚未实现，只出现在规划文档。
- 提交门禁按所在分支的 `AGENTS.md` 与 [开发、验证与成果管理规则](../guides/development_rules.md) 执行：`python -B code/verify_specs.py`；`scripts/check_architecture.py`；相关契约/回归测试；`research/` 下 `python -B -m unified_v1 --verify-only`；Refiner v2 冻结回归；架构守卫；`git diff --check`；受保护文件与历史证据核对；R4-B.2 已对 R1 进场快照及原工作树完成独立保存与恢复验收，历史保护和本地内部登记边界见本轮审计。

资产访问按当前任务检查登记成员及所属组合。缓存与免哈希模式不改变权限，完整 asset.json、catalogue 和未登记的 model 旧成员仅限 asset_audit。封存证据仅保留身份。

## 研究重放

[预测结果契约](prediction.md)规定独立运行、封存、分母、评分授权与留存。Control 仅新增两项原址研究登记，不计入正式默认依赖。

历史重评按[封存与重评契约](prediction.md)使用独占评价目录。历史等价回归须同时核验完整分母与逐项精确匹配。普通评分与物理认证各自独立。

Expanded 的数据与梯度归 training，候选选择和留出复核归 experiments，正式晋升单独授权。见[训练与选择契约](expanded_training.md)。
