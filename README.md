# Azimuth

## 项目目标

输入一件家具的公制三维模型与一个指定人体，批量生成自然、符合动作意图、物理合格且可编辑的人体-家具交互姿态。目标同时要求动作意图可描述、几何与物理可独立验收、输出可编辑可复算，并保留输入/资产/权重/阈值/seed/分母/逐例证据的可追溯性。详见 [项目目标](docs/overview/project_goals.md) 与 [全局契约](SPEC.md)。

## 当前真实能力与局限

- **正式默认入口仍是 `expanded`**：三张标定 RGB 推理，沿用历史 `outputs/training/combined_motion_study/` 的选择/权重与本地资产；历史报告覆盖有限已知硬椅、中性体型和标定合成/历史 AI 输入，不代表任意家具/体型/真实照片已放行。
- **R3 独立运行时与 R3-D 收口**：`src/azimuth/` 独立 expanded 运行时（不导入历史 outputs/training、旧 `code/azimuth` 或研究源码）已完成逐项冗余消融：每 run `torch.load` 从 7 降至 3（expanded、upper_encoder、lower_encoder），`FullBodyNet` 构造 1/forward 1，`UpperBodyNet` 构造 2/forward 2，`ArmPoseFusion` 0/0；显式支持旧 13 项清单（字节/SHA 不变、兼容）与 `azimuth.expanded.compact` v1 的 10 项独立运行资产布局；`legacy/expanded/predict.py` 为薄兼容包装；原 `outputs/training/combined_motion_study/predict.py` 字节不变并继续作为正式默认入口。C0–C6 及第二迁移路径 8 个固定输入的最终结果与语义中间阶段严格等价（`max_abs_diff=0`）。R3-D 已完成 403 个历史 outputs Python 的 AST 静态分类/机器登记（分类≠全部迁移：仅 3 个源文件 5 个纯符号与 3 个历史测试文件 7 项测试语义迁入 `experiments/legacy_repro/` 与 `tests/regression/`，其余原位只读登记，52 个待运行核验）；复跑安全层通用化到 `scripts/replay_safety.py`（无阶段前缀放行，封存历史拒绝、写入保护、便携八例清单）；A 新 CLI 与 B legacy 包装实际执行各以 compact 10 项完成 8/8 精确一致，C 旧 13 项兼容路径亦 8/8；最小隔离环境仅含新源码、10 项 compact 资产与最小输入。R3-D 历史阶段当时停在 R3-D；其后 R4-A 至 R4-B.6.2、PR #2 合并与架构里程碑状态见 [当前状态](docs/overview/current_status.md)。详见 [R3 计划](docs/migration/r3_runtime_extraction.md)、[R3-D 分类与迁移](docs/migration/r3d_history_classification.md)、[安全复跑登记](docs/migration/r3c_safe_replay.md) 与 [推理指南](docs/guides/inference.md)。
- **R4-B/R4-B.1 人体接口与 Blender 回读**：`human` 统一模板/骨架/姿态序列化/前向蒙皮/区域与代表点接口并实际接入 expanded；纠正 `flat_hand_mean=True` 手部契约；新增 `adapters.blender_human` 与独立 Blender worker，E1 历史三状态复验及新非零姿态 `posed_body.blend` 独立回读通过；R4-B.1 修复索引/骨架/有限性入口、资产身份/路径与来源清单并补手指动态回读；expanded A/B/C 八例精确等价。**R4-B.2（历史阶段）**正式纳入 [开发、验证与成果管理规则](docs/guides/development_rules.md)，完成架构成果版本收口与远端备份恢复验收，历史阶段停在 R4-B.2、未进入 R4-C、未切默认；当前工程状态以 [当前状态](docs/overview/current_status.md) 为准。详见 [ADR-003](docs/decisions/ADR-003-human-smplx-interface.md)、[SMPL-X 契约](docs/contracts/smplx.md) 与 [R4 计划](docs/migration/r4_core_interfaces.md)。
- **架构基础里程碑（历史完成）**：PR #2 已合并（merge commit `a619cbb1276b01277ab6a21be04ab15002daa22d`，Git tree `303f141be2f8e6bdf4aa56d7166ab6a6aa2b4eb5`）；带注释标签 `milestone/architecture-foundation` 已建立；R4-B.6.2 独立复核 PASS。开发规则已从 1.0 增量更新为 1.1（[开发、验证与成果管理规则](docs/guides/development_rules.md)）。当前进度、默认入口与 R4-C–R7/真实视频路线边界见 [当前状态](docs/overview/current_status.md)。
- **Unified v1** 与 **Geometry Refiner v2** 是冻结研究组件，不是正式默认；**video-guided-smplx-pilot** 是下一代重建能力主要来源（部分能力已独立验收，部分尚未核验）；**furniture-video-frames** 是上游机位与素材处理能力；**interaction-generation** 是单图接触/锚点研究；**furniture_placement** 是纯几何摆放研究线，R1 修复工程验收通过但当前生成算法无晋升证据。
- 摆放历史结论保持原值：原始 6/8 均为初值直接通过；原优化器救回 0；R1-A 自交复核 2/8；R1-B 有限面接触 0/8；R1-C 三组优化 24 次、9,600 步合格 0/24；599 个未分配三角面、未注册区域/头部、虚拟邻近面语义与静力验收留待 R4。
- 当前 `main` 已合并架构基础（`a619cbb1276b01277ab6a21be04ab15002daa22d`），不包含其他研究分支能力；正式入口仍依赖历史 outputs/training 源码与 403 个 outputs Python 兼容债务（R3-D 已全部分类登记并保护，未迁移全部文件）。详见 [当前状态](docs/overview/current_status.md)、[R3-D 分类与迁移](docs/migration/r3d_history_classification.md)、[能力矩阵](docs/architecture/capability_matrix.md) 与 [分支策略](docs/architecture/branch_strategy.md)。

## 环境安装

使用 Python 3.12 的 Azimuth 环境；已验证研究说明使用 PyTorch 2.15.0 CPU、NumPy 2.3.5、Pillow 13.0.0、OpenCV 5.0.0，Blender 按实际入口使用。基础依赖见 `code/requirements.txt`。可在本机设置 `AZIMUTH_PYTHON`（解释器）、`AZIMUTH_DEPS`（环境外依赖目录）与 `AZIMUTH_BLENDER`（Blender 路径）；不要在源码/文档写入本机绝对路径。完整说明见 [安装指南](docs/guides/installation.md) 与 [故障排查](docs/guides/troubleshooting.md)。

## 必要资产

- 仓库跟踪椅子 CAD（`model/chair.json`、`model/chair.obj`）与统一清单绑定的四份项目自训轻量 `.pt`；中性 SMPL-X 模板（`model/smplx/SMPLX_NEUTRAL.npz`）、第三方 ONNX 与历史实验权重/数据由本地授权资产库提供并按清单校验哈希，不入 Git。
- 资产准备/版本/迁移映射与许可规则见 [资产准备指南](docs/guides/asset_preparation.md) 与 [实验契约](docs/contracts/experiment.md)；新工作树缺少本地忽略资产时记录缺失项与重试命令，不复制其他工作树全部运行产物冒充独立运行。

## 最短可执行入口

当前正式/研究入口（未来统一 `azimuth` CLI 尚未实现）：

- 正式默认 `expanded`：历史 `outputs/training/combined_motion_study/predict.py`（见下方 [里程碑研究入口](#里程碑研究入口)；R3-B/R3-C/R3-D 独立等价运行时位于 `src/azimuth/`，默认切换需单独授权）。
- 独立研究迁移入口（非默认）：`PYTHONPATH=src python -B -m azimuth.cli.expanded --case <case-dir> --destination <new-output-dir> --asset-root <read-only-asset-root> --asset-manifest <manifest-path> --project-root <project-root>`；`legacy/expanded/predict.py` 是薄包装（实际执行新 CLI 并校验新包来源，非历史默认副本），支持原 `--case`/`--destination` 语义并通过 `AZIMUTH_ASSET_ROOT` 指定资产根。R3-D 已实际隔离验证 A（新 CLI）、B（legacy 包装）、C（旧 13 项兼容路径）各 8 例。安全运行固定 8 例与严格等价检查：`python -B scripts/run_expanded_r3c.py ... --run-root <new-dir>`（通用安全层 `scripts/replay_safety.py`，完整 PowerShell 命令见 [安全复跑登记](docs/migration/r3c_safe_replay.md)）；便携清单/最小隔离/严格比较命令见 [R3-D 记录](docs/migration/r3d_history_classification.md)、[推理指南](docs/guides/inference.md) 与 [测试指南](docs/guides/testing.md)。
- Unified v1（冻结研究）：在 `research/` 目录 `python -B -m unified_v1 --verify-only` 或三图推理 CLI（见 [Unified v1 说明](research/unified_v1/README.md)）。
- Geometry Refiner v2（冻结研究）：在 `research/` 目录 `python -B -m geometry_refiner --help` / 精修 CLI（见 [Refiner 说明](research/geometry_refiner/README.md)）。
- 规范/架构静态校验：`python -B code/verify_specs.py`、`python -B scripts/check_architecture.py`；测试与冻结回归命令见 [测试指南](docs/guides/testing.md)。
- 未来规划命令 `azimuth assets validate`、`azimuth reconstruct`、`azimuth refine`、`azimuth verify`、`azimuth generate` 等**尚未实现**，不得作为现有入口调用；见 [推理指南](docs/guides/inference.md)。

## 测试与文档导航

- 文档中心：[项目目标](docs/overview/project_goals.md) · [路线图](docs/overview/roadmap.md) · [当前状态](docs/overview/current_status.md) · [术语表](docs/glossary.md)
- 架构：[模块地图](docs/architecture/module_map.md) · [依赖规则](docs/architecture/dependencies.md) · [数据流](docs/architecture/data_flow.md) · [当前 vs 目标](docs/architecture/current_vs_target.md) · [分支治理](docs/architecture/branch_strategy.md) · [能力矩阵](docs/architecture/capability_matrix.md) · [晋升政策](docs/architecture/promotion_policy.md)
- 唯一权威契约：[坐标](docs/contracts/coordinates.md) · [相机](docs/contracts/camera.md) · [SMPL-X](docs/contracts/smplx.md) · [家具](docs/contracts/furniture.md) · [观测](docs/contracts/observation.md) · [交互](docs/contracts/interaction.md) · [验证](docs/contracts/verification.md) · [实验](docs/contracts/experiment.md)
- 指南：[开发、验证与成果管理规则](docs/guides/development_rules.md)（v1.2） · [安装](docs/guides/installation.md) · [资产](docs/guides/asset_preparation.md) · [推理](docs/guides/inference.md) · [测试](docs/guides/testing.md) · [训练](docs/guides/training.md) · [故障排查](docs/guides/troubleshooting.md)
- 决策与迁移：[ADR-001](docs/decisions/ADR-001-architecture-baseline.md) · [ADR-002](docs/decisions/ADR-002-coordinates-and-camera.md) · [ADR-003](docs/decisions/ADR-003-human-smplx-interface.md) · [历史 ADR](docs/decisions/legacy_adr_01_10.md) · [R3–R7 迁移](docs/migration/overview.md) · [R3 运行时抽取](docs/migration/r3_runtime_extraction.md) · [R3-D 分类与迁移](docs/migration/r3d_history_classification.md) · [R3-C 安全复跑](docs/migration/r3c_safe_replay.md) · [R4-A 完成记录](docs/migration/r4_core_interfaces.md)
- 历史实验（原 README 叙述原样保留与标题对照）：[实验文档索引](docs/experiments/README.md) · [摆放 R1 历史](docs/experiments/placement_r1_history.md) · [R0–R1 审计说明](docs/experiments/r0_r1_evidence.md)

## 里程碑研究入口

[根 SPEC](SPEC.md) · [架构与决策](architecture.md) · [文档地图](docs/guides/installation.md) · [Unified v1](research/unified_v1/README.md) · [Geometry Refiner v2](research/geometry_refiner/README.md)

项目默认仍是 `expanded`。历史归档联合通过从 138/176 到 168/176，36 组已评估基础留出从 21/36 到 28/36，历史 AI 从 0/3 到 1/3；新家具和新 AI 三图独立盲测仍待研究放行。详细历史证据与复跑命令保留在 [历史核心重建实验](docs/experiments/legacy_core_reconstruction.md) 与 [里程碑实验](docs/experiments/legacy_milestones.md)。

以下 PowerShell 命令从仓库根目录执行（解释器/额外依赖按本机配置）：

```powershell
$root = (Get-Location).Path
$python = if ($env:AZIMUTH_PYTHON) { $env:AZIMUTH_PYTHON } else { 'python' }
$env:PYTHONPATH = (@("$root/code", $env:AZIMUTH_DEPS) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
& $python -B code/verify_specs.py
& $python -B scripts/check_architecture.py
Push-Location research
try {
    & $python -B -m unified_v1 --verify-only
    & $python -B -m geometry_refiner --help
} finally {
    Pop-Location
}
```

仓库只跟踪四份已列入 Unified v1 清单的项目自训轻权重（合计约 5.51 MiB）；推理所需第三方 ONNX 与获许可的中性 SMPL-X 从本地只读资产库同步后再校验清单。每次验收保存命令、输入和权重哈希、逐例成绩、分母与同视角复查图。

资产读取须遵守[统一任务准入与历史路径保护](docs/guides/asset_preparation.md)。运行时按登记成员读取，完整业务元数据枚举仅供资产审计。

### 标定观测离线回放

在工作树根目录使用 Python 3.12 的 Azimuth 环境。以下 PowerShell 变量分别指定受信任的归档目录、独立登记的 runtime.json 摘要、统一资产项目根、只读 CP2 目录和 Stage 2 外部 CAD 目录。L5 使用已登记 CAD，可省略最后一个参数。编译和回放应分开，接收外部任务时从可信记录获取 sourcePin，不能从待验任务自签。

```powershell
$env:PYTHONPATH = "$PWD/src"
$run = 'outputs/runs/' + [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$job = Join-Path $project "$run-source/job.json"
$sourcePin = python -B -m azimuth.pipeline.observation_source $archive $job --runtime-sha256 $archivePin --project-root $project
if ($LASTEXITCODE) { throw "source compilation failed" }
python -B -m azimuth.pipeline.observation_replay $job "$run-points/points.json" --project-root $project --profile pilot_g1 --source-sha256 $sourcePin
python -B -m azimuth.pipeline.reconstruct_observations $job "$run-fit" --source-sha256 $sourcePin --project-root $project --policy m1 --weights $cp2 --historical-cad $cad
```

`--policy raw_a` 可省略权重。`--image-only` 关闭轮廓，仅允许 raw_a。`--no-reuse` 用于等价复验。三个命令均须指定绝对项目根。相对输出按项目根解释，JSON 的父目录使用独立的新目录或空目录。拟合目录必须新建。研究入口从已封存的检测与可见掩码开始，详见[观测契约](docs/contracts/observation.md)。

研究使用的三候选封存、重载与独立评分见[预测契约](docs/contracts/prediction.md)。正式默认选择与历史 CLI 不变。
