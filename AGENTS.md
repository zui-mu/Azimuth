# Azimuth 工作约定

## Spec-First 与文档权威

- 开工先读 [开发、验证与成果管理规则](docs/guides/development_rules.md)（v1.1；问题严重程度、测试等级、最小充分验证、纯迁移验收边界、历史证据复用与审计停止见第 10–15 节），按变更类型确定证据，并按真实影响确定问题/测试等级与最小充分验证；测试等级不得绕过下方强制门禁。交接时逐项说明适用检查、缺失证据与恢复方式。
- 先读 [根 SPEC](SPEC.md)、[架构与决策](architecture.md) 与 [项目目标](docs/overview/project_goals.md)。涉及模块边界、字段、坐标、物理阈值或不变量时，先读模块及其父级 SPEC 与对应唯一权威契约（[坐标](docs/contracts/coordinates.md)、[相机](docs/contracts/camera.md)、[SMPL-X](docs/contracts/smplx.md)、[家具](docs/contracts/furniture.md)、[观测](docs/contracts/observation.md)、[交互](docs/contracts/interaction.md)、[验证](docs/contracts/verification.md)、[实验](docs/contracts/experiment.md)），再改代码。边界或决策变化时，同一变更更新对应 SPEC、契约、`architecture.md` 与 ADR。
- 目标目录、模块职责、依赖方向、迁移阶段与晋升条件见 [模块地图](docs/architecture/module_map.md)、[依赖规则](docs/architecture/dependencies.md)、[迁移总览](docs/migration/overview.md)、[晋升政策](docs/architecture/promotion_policy.md)。
- 正式默认入口仍是 `expanded`。默认入口、选择结果、配置、权重或 `outcome.json`/`decision.json` 的变更需单独授权。研究入口独立运行，历史 `outputs/training/agent_runs/`、冻结模型资产与 R0–R1 审计证据作为只读证据；不要修改其他工作树或用户未提交的工作。
- 研究推理只读取标定 RGB、相机、家具和冻结图像线索。人工标点、参考姿态/参考网格与评分标签仅进入评分。保持原碰撞、接触及自交阈值。家具系坐标用米；SMPL-X 根平移以原生轴序表示。报告分别说明米、毫米、像素、弧度与角度。
- 训练和外部生图需要明确授权。每次研究回放保存配置、输入及权重哈希、分母、时间、逐例分数和可复跑命令。动作或接触变化附同视角本地复查图，同时记录失败例。禁止将工程接线成功直接当作算法能力验证成功。

## 本地资产与验证

- 只跟踪 Unified v1 清单中四份项目训练的轻量 `.pt`。第三方 ONNX、获许可的 SMPL-X 模板、实验产物、权重和缓存由本地保存并按 [资产准备指南](docs/guides/asset_preparation.md) 与 [实验契约](docs/contracts/experiment.md) 登记。同步位置与清单校验见 [Unified v1 使用说明](research/unified_v1/README.md)。
- `outputs/`、本地缓存、许可模板和大模型文件均按忽略规则管理。新提交不添加 `outputs/` 文件，不得包含超过 50 MiB 的文件、密钥或包含私人身份的数据；已有追踪的旧实验源码及报告属于兼容性依赖（403 个 outputs Python 由基线守卫精确保护，不新增）。历史实验叙述与原始数字/证据见 [实验文档索引](docs/experiments/README.md)。
- 使用 Python 3.12 的 Azimuth 环境。安装版依赖可直接通过解释器导入。额外依赖目录仅在本机设置 `AZIMUTH_DEPS`；解释器可用 `AZIMUTH_PYTHON` 指定。解释器、第三方依赖和最小复跑命令见 [运行说明](README.md#里程碑研究入口) 与 [安装指南](docs/guides/installation.md)。新工作树缺少忽略资产时记录缺失项/重试命令，不复制其他工作树全部产物冒充独立运行。

## 提交和推送门禁

1. 执行 `python -B code/verify_specs.py`，核对 YAML、所有权路径、父子链与本地文档链接。
2. 执行 `python -B scripts/check_architecture.py`（以及 `tests/contracts/test_architecture.py` 单测），核对目标依赖图、禁止依赖、文档链接/锚点、新增 outputs Python、403 outputs Python 路径/blob/内容精确基线、受保护文件/例外完整性与硬编码路径；不得通过忽略 outputs 或删基线条目通过。架构守卫失败先修复，历史债务按基线登记并单独授权更新。
3. 从 `research/` 执行 `python -B -m unified_v1 --verify-only`。运行 [Refiner v2 冒烟](research/geometry_refiner/README.md)，对照封存版本的姿态、网格和姿势保护字段；缺资产时记录具体缺失与重试命令，不伪造通过。
4. 核对工作区、暂存区和待发布范围的 `git diff`，确认 `expanded` 入口、配置、`outcome.json`、`decision.json` 与权重无变化；受保护文件与基线哈希一致。忽略资产采用文件哈希基线核对。
5. 逐项检查暂存文件路径、Git blob 体积和 SHA-256。扫描密钥、敏感标识及运行垃圾，检查所有大文件和忽略文件例外。工作区原有改动需保持原范围；R1 32 个未提交文件不得丢失/覆盖。
6. 门禁通过后按任务授权提交及普通推送。禁用强推、自动合并和丢弃用户改动的重置。Draft PR 按用户授权准备。任何阶段推进、提交、推送、合并、切换正式默认入口或修改既有冻结基线，都必须有用户本轮的明确授权；未获授权时停在当前授权阶段边界，保留工作现场与历史审计只读。长期边界规则保持有效；实时当前进度只维护在 [docs/overview/current_status.md](docs/overview/current_status.md)，其他文档描述稳定职责、契约与历史事实并通过链接引用；历史阶段记录与审计证据保持可追溯。

## Azimuth 自动训练

以下规则适用于用户明确要求启动、继续或监控训练的任务。本机若有 `TRAINING_PROMPTS.md`，可用作记录模板；目标训练目录与隔离规则见 [训练指南](docs/guides/training.md)。

- 从当前 checkout 核对工作区改动、训练入口、Python 环境、设备、数据、基线 checkpoint 和现有评估协议。保留已有工作，记录本次实际使用的代码版本及未提交改动。实验入口以当前源码及对应报告为准。
- 一轮训练依次完成预检、短跑、正式训练、评估和报告。用户授权整轮执行时，短跑通过后自行推进各阶段。短跑确认数据加载、有效训练步、日志、checkpoint 保存和评估链路。
- 采用用户给定的预算和实验范围。整轮任务未另行指定时，使用本机现有资源，串行执行，最多 6 小时、2 组候选配置，给评估和报告留时间。在正式训练前记录基线、验证集、指标和现有验收门槛。缺少门槛时按固定协议报告相对变化，达标状态记为待定。
- 每轮使用独立目录 `outputs/training/agent_runs/<run_id>/`。在 `run.md` 持续记录阶段、启动时间、预算截止时间、命令、配置、seed、日志、进程标识和 checkpoint 路径。重入时先核对进程和已有产物。若进程在跑，接手监控。若已完成，复用证据并推进评估。
- 训练中结合日志、进程状态和产物核实进度。有有效 checkpoint 且当前入口支持恢复时，可在预算内对可恢复故障重试一次，并记录原因和实际恢复方式。
- 对三图 one-shot SMPL-X 研究，使用相同的验证案例、指标实现和评估设置比较基线与候选。碰撞、接触和动作质量按现有协议汇报，注明案例数、seed、输入来源与家具划分。几何用于评估，交付直接预测结果。
- 达到本轮目标、预算用完或无法继续时，在 `report.md` 汇总指标、命令、耗时、日志、checkpoint、达标状态与缺失证据。正式权重的替换由用户单独授权。
- 正式运行时不得新增 `outputs/` Python 文件；历史实验源码迁移遵循 R3–R7 计划与架构守卫。
