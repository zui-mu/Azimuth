# 推理与复跑指南

本指南列出当前实际入口与未来规划入口（两者严格分开）。坐标/单位/姿态契约见 [坐标契约](../contracts/coordinates.md)、[SMPL-X 契约](../contracts/smplx.md)、[相机契约](../contracts/camera.md)。

## 当前正式默认（expanded）

- 入口：历史 `outputs/training/combined_motion_study/predict.py`（正式默认；历史完整默认实现，字节不变）。新独立等价候选入口为 `PYTHONPATH=src python -B -m azimuth.cli.expanded`（非默认）；`legacy/expanded/predict.py` 仅薄包装新 CLI 并校验新包来源（不是旧默认副本，R3-D 已实际执行 wrapper 验证）。R3-B 抽取独立运行时，R3-C 完成逐项冗余加载消融（每 run `torch.load` 7→3：expanded、upper_encoder、lower_encoder）、10 项 compact 独立资产布局与安全复跑，R3-D 完成历史源码分类/迁移与 A/B/C 隔离回归，但默认入口未切换，需单独授权；R3-D 历史阶段当时停在 R3-D、未进入 R4，其后阶段与当前状态见 [当前状态](../overview/current_status.md)。
- 调用语义：需要三图案例目录（`cameras.json`、`images/`）与项目内新输出目录；读取历史 `results/outcome.json`（校验 `decision_sha256` 对应 `decision.json`，取 `recommended` 权重）并调用精修/推理链；输出 `pose.npz`、`mesh.npz`、`checks.json`，退出码以 `collision_free` 为判据（`0`/`2`）。Asset-3.1 审核确认迁移后原始默认入口一度因历史运行资产离开原权威路径而缺失 `outcome.json` 等 11 项依赖；已通过不复制/不建链接的同卷可逆布局恢复原 `outputs/training/...` 权威路径并由统一注册表共享（受保护源码字节不变），八例黄金回放实际复跑结果见 Asset-3.1 审计。候选新 CLI 的默认/显式清单、registry 模式与 legacy 包装各自独立验证，不互相替代。
- 环境：正式默认入口在项目根目录使用原 PyTorch 环境，并将 `code` 加入 `PYTHONPATH`（Asset-3.1 恢复历史权威运行资产路径后原命令可执行）；独立新运行时则只将 `src` 作为 `azimuth` 包来源（见下节），两者以独立进程运行。线程设置保持冻结入口的 `torch.set_num_threads(4)` 与 `torch.set_num_interop_threads(1)`。
- R3-C/R3-D 完成状态：优化路径 `FullBodyNet` 构造 1/forward 1、`UpperBodyNet` 构造 2/forward 2、`ArmPoseFusion` 0/0；不加载 geometry_weights/upper_landmark_weights/stage4。显式支持旧 13 项清单（字节/SHA 不变、兼容）与 compact 10 项清单（`azimuth.expanded.compact` v1）；C0–C6 及第二迁移路径 8 个固定输入最终与语义中间阶段严格等价（`max_abs_diff=0`：unchanged 6、image_geometry_fit 2、collision_free 8/8、seat_supported 7/8）；R3-D 以便携八例清单在全新隔离目录实际运行 A（新 CLI compact）、B（legacy 包装实际执行 compact）、C（旧 13 项兼容）各 8/8，最终与语义中间阶段精确一致、compact 三次 `torch.load`，隔离环境不含历史 outputs/training 目录、旧 code/azimuth、研究/训练/实验源码、参考姿态/标签/黄金或其他工作树源码。通用安全层 `scripts/replay_safety.py` 拒绝已有输出、封存历史审计目录及内部子目录、受保护根、路径穿越、符号链接/Windows junction；比较器不覆盖已有 CSV/JSON；推理产物封存后才由独立比较器读取冻结基线。旧 R3-B 一次性批量脚本（`run_campaign_r3b.py`/`rerun_ce_traces.py`/`prepare_new_envs.py`）因硬编码目标与 `shutil.rmtree` 风险禁止再次运行，风险与替代命令见 [R3-C/R3-D 安全复跑登记](../migration/r3c_safe_replay.md) 与 [R3-D 历史源码分类与迁移](../migration/r3d_history_classification.md)。

## R3-C/R3-D 独立运行时与安全复跑命令（研究迁移入口，非正式默认）

以下命令从仓库根目录或最小隔离目录执行；`<...>` 为显式本机路径/标识，不写入源码或文档：

```powershell
$python = if ($env:AZIMUTH_PYTHON) { $env:AZIMUTH_PYTHON } else { 'python' }

# 新 src/azimuth 独立运行（只在导入路径放 src；不包含历史 code；显式 manifest）
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
& $python -B -m azimuth.cli.expanded --case <case-dir> --destination <new-output-dir> `
  --asset-root <read-only-asset-root> --asset-manifest <manifest-path> --project-root <project-root>

# legacy 薄兼容包装（保持 --case/--destination 原语义；资产根/manifest 显式）
$env:AZIMUTH_ASSET_ROOT = <read-only-asset-root>
& $python -B legacy/expanded/predict.py --case <case-dir> --destination <new-output-dir> `
  --asset-manifest <manifest-path>

# 构建 R3-C compact 10 项独立资产包（活跃未封存审计根内全新目录，copy-only，无删除/链接）
& $python -B scripts/prepare_expanded_compact_assets.py --source-asset-root <read-only-old-root> `
  --source-asset-manifest <old-13-manifest.json> `
  --compact-manifest configs/architecture/expanded_runtime_compact_v1.json --output-dir <new-package>/expanded_runtime `
  --audit-root <active-unsealed-audit-root>

# 一条命令安全运行固定 8 例 + 封存后严格最终等价检查（全新 run-root；拒绝已有/封存历史/穿越）
& $python -B scripts/run_expanded_r3c.py --source-root <repo-root> --asset-root <read-only-asset-root> `
  --asset-manifest <manifest-path> --fixed-cases configs/architecture/expanded_portable_cases.json --input-root <portable-input-root> `
  --run-root <new-run-root> --baseline-root <read-only-baseline> `
  --audit-root <active-unsealed-audit-root> --entry cli [--trace]
# 实际执行 legacy 包装：--entry legacy（可选 --trace，追踪确认包装入口调用）；
# 旧 13 项兼容回归：--asset-manifest configs/architecture/expanded_runtime_assets.json 指向只读旧资产根

# 新 src 独立中间追踪（legacy 入口使用 --entry-script <env>/legacy/expanded/predict.py；--asset-manifest 透传）
& $python -B scripts/trace_expanded_src.py --project-root <env-root> `
  --entry-module azimuth.cli.expanded --case <case-dir> --destination <new-output-dir> `
  --asset-root <env-asset-root> --asset-manifest <manifest-path> --trace-dir <new-trace-dir> --group C6 --case-id <id> --run-id <id>

# R3-C/R3-D 语义中间比较（全新输出目录、不覆盖已有记录；默认公开便携清单；缺必选字段/空 intermediate_exact 直接失败）
& $python -B scripts/compare_expanded_r3c.py --old-group-dir <C0-group-dir> --new-group-dir <group-dir> `
  --group C6 --fixed-cases configs/architecture/expanded_portable_cases.json `
  --output-dir <new-comparison-output> --audit-root <active-unsealed-audit-root>
```

- 独立最小环境只复制新 `src/azimuth` 运行时代码、显式 manifest、10 项 compact 资产与 8 个最小输入（仅 `cameras.json` + 3 张图像；便携输入包目录不得含参考/标签/额外文件；B 另复制并实际执行薄包装）；不含历史 `code/azimuth`、outputs/training 目录结构/源码/实验、research、训练图集、参考姿态/网格、评分标签、其他工作树源码或黄金输出。推理产物封存（`sealed_outputs_receipt.json`）后比较程序才独立读取冻结基准。
- 旧 13 项 manifest 字节/SHA-256 不变并显式兼容；compact 10 项（`human/ furniture/ weights/ metadata/`）不含三个已消融的旧模型（`geometry_weights`、`pose_mesh_contact_stage4`、`upper_landmark_weights`）；`RuntimeAssets` 校验显式 manifest 身份/逻辑 ID/相对路径/SHA-256，不自动搜索/回退/mtime 选权重。
- R3-C/R3-D 安全回放入口拒绝已存在输出目录、所有封存历史审计目录（R0–R3-C 及未来完成阶段）及其内部子目录、受保护路径、`..` 穿越、符号链接/Windows junction，不自动删除，失败保留现场；比较器独占创建输出不覆盖已有 CSV/JSON；历史 R3-B 审计目录内 `run_campaign_r3b.py`/`rerun_ce_traces.py`/`prepare_new_envs.py` 禁止运行，风险与替代命令见 [R3-C/R3-D 安全复跑登记](../migration/r3c_safe_replay.md)。

## R3-A 复跑、取证与比较工具

以下工具只读历史/资产，显式指定只读资产根与新运行目录；不修改正式源码、不扫描修改时间、不回退其他工作树。工具与清单均使用仓库相对路径：

- 准备最小隔离运行环境：`python -B scripts/prepare_expanded_replay.py --asset-root <read-only-asset-root> --run-dir <new-isolated-dir> [--case <logical-id>=<case-dir>]`；工具校验 `configs/architecture/expanded_runtime_assets.json` 与 `configs/architecture/expanded_runtime_sources.json`，复制 49 个登记源码、13 项资产和最小输入，拒绝缺失/哈希/decision 绑定错误。
- 原入口正常跑（A 组）或最小隔离环境跑（C 组）：`python -B scripts/replay_expanded.py --project-root <env-root> --case <case-dir> --destination <new-output-dir> --out-dir <audit-run-meta> --group <A|C> --case-id <id> --run-id <id>`；保持 `python -B outputs/training/combined_motion_study/predict.py --case ... --destination ...` 语义，项目 `code` 由脚本加入 `PYTHONPATH`，旧入口内部设置 4/1 线程。
- 动态追踪（B 组）：`python -B scripts/trace_expanded.py --project-root <env-root> --case <case-dir> --destination <new-output-dir> --trace-dir <audit-trace-dir> --group B --case-id <id> --run-id <id>`；用 Python audit hook/import wrapper/`sys.setprofile`/`torch.load` wrapper 记录真实导入、函数调用、文件访问、权重加载和关键中间数组，不修改源码。追踪的 Python 层能力边界及 C 扩展未知访问见 [运行时证据](../architecture/runtime_evidence_r3a.md)。
- 严格比较（可复用于 R3-B/C/R4/R5）：`python -B scripts/compare_expanded.py --a <out-a> --b <out-b> [--a-case <case-a> --b-case <case-b>] [--a-intermediate-dir <trace-a> --b-intermediate-dir <trace-b>] [--out <comparison.json>]`；要求 NPZ 每个必需数组 dtype/shape/有限值/逐值/逐字节与 `checks.json`/CLI 退出码/stdout 精确相等，NPZ 容器元数据与解包数组身份分开报告；不得只比容器 SHA 或事后放宽阈值。
- 固定黄金与开发回归输入：1 个历史黄金输入（`paired_blind_01_combined_same` varied）加 6 个 `paired_devel_01_{base,combined_opposite,left}` 的 plain/varied 输入，再加 1 个公开开发归档碰撞通过但座面未通过的补充输入；共 8 个输入、5 个独立 case 动作谱系、3 对同底姿外观变体。原始参考姿态/网格和评分标签不进入推理；历史黄金输出的 `pose.npz`/`mesh.npz`/`checks.json` 与本次 A/B/C 输出逐数组一致。
- 缺分支说明：公开开发归档只有 `image_geometry_fit`/`unchanged`；`vertical_clearance`/`unresolved` 通过 `tests/contracts/test_expanded_runtime.py` 的独立合成夹具验证，不伪造真实输入。结果与资产清单位于 R3-A 本地审计目录（忽略路径，不作为 Git 链接）。

## 冻结研究组件

### Unified v1

- 在 `research/` 目录执行：`python -B -m unified_v1 --verify-only` 校验本地模型清单与许可模板；三图推理：`python -B -m unified_v1 --views <三图目录> --furniture <chair.json> --output <新 .npz>`（可选 `--camera-id` 三次、`--cache`/`--write-cache`、`--cache-key`、`--smplx`）。
- 输入目录沿用 `cameras.json`、`registration.json`、`images/`；视图顺序/相机 ID/图像身份/零斜切/完整 CAD 校验；输出 `pose[55,3]`、`translation[3]`、`packed[69]`、`vertices`、`joints` 与 `faces`（家具系米；姿态/平移原生轴序）。
- 它是冻结研究组件，**不是正式默认**。

### Geometry Refiner v2

- 在 `research/` 目录执行：`python -B -m geometry_refiner --views <目录> --furniture <chair.json> --output <新 .npz> --trace <新 .json>`；也可用 `python -B -m geometry_refiner --help`。
- 输出 `v1_`/`refined_` 两组 5 项数组 + 共用 `faces`，trace 含决策/回退；输入输出必须新路径；依赖 Unified v1 公开对象布局与 `code/azimuth` 精确碰撞检查。
- 本地冒烟需要外部 ONNX/许可模板（本地忽略），准备方式见 [Unified v1 说明](../../research/unified_v1/README.md) 与 [Refiner 说明](../../research/geometry_refiner/README.md)。

### 家具摆放研究（R1 修复版本在独立工作树）

- 在 `research/` 执行 `python -B -m furniture_placement --report <新目录>`（v2 默认 `geometry_only`；需 `--assets` 与可选 `--regions` 显式资产目录）；R1-C 生成器/优化器仍为研究层，不具晋升证据；详细边界见 [交互契约](../contracts/interaction.md)。

## 未来统一 CLI（尚未实现）

规划命令形式为 `azimuth assets validate`、`azimuth camera plan`、`azimuth render`、`azimuth reconstruct`、`azimuth refine`、`azimuth verify`、`azimuth export`、`azimuth generate`、`azimuth batch` 等。这些命令**尚未实现**，当前不存在对应 `azimuth` 入口文件；目标职责与权限见 [cli 说明](../../src/azimuth/cli/README.md) 与 [迁移 R5](../migration/r5_pipeline_separation.md)。未来命令不得直接读取历史 outputs/training 源码或评分标签。

## 输出与检查

- 每次推理/复跑保存输入、配置、资产/权重哈希、运行时间、逐例输出与失败/回退原因；新输出使用项目内新目录/未存在路径，禁止覆盖既有封存结果。
- 当前不宣称任意新家具、真实照片、外部 AI 图或任意体型已通过放行；真实能力边界见 [当前状态](../overview/current_status.md)。
