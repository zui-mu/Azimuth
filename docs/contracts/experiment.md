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

- 目标目录：`assets/{characters,furniture,poses,registry}`，`models/{pretrained,released,candidates,manifests}`，`data/{raw,processed,annotations,datasets,splits,registry}`，`cache/`。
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
