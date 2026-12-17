# 资产准备指南

本指南说明如何准备/登记本地资产而不提交大文件与许可内容。资产身份与版本定义见 [实验契约](../contracts/experiment.md)，家具表面/坐标见 [家具契约](../contracts/furniture.md)，人体模板见 [SMPL-X 契约](../contracts/smplx.md)。

## 逻辑资产与本地资产

- **家具**：当前 `model/chair.json`（米制座面/碰撞盒/地面）与 `model/chair.obj` 在 Git 中跟踪，是 `chair_001` 基准；R6 迁到 `assets/furniture/chair_001/`（`asset.json`、原网格、`authoring.blend`、`surfaces.json`、`preview.png`），原始与派生分离。不得改变原 `chair.json` 指纹去放区域标注（Placement 使用独立区域文件）。
- **人物/人体**：许可 SMPL-X 模板（中性、`beta=0`、比例 1.0，当前清单 SHA-256 以 Unified manifest 记录）放在本机忽略位置 `model/smplx/SMPLX_NEUTRAL.npz`（目标 `assets/characters/smplx_neutral_001/`）；按官方许可获取，不入 Git。目标资产包含 `asset.json`、模板、`rig.blend`、`joint_limits.json`。
- **姿态资产**：人工姿态、合成姿态、预测姿态分开；每个动作的 `.blend`/`.npz`/证书绑定；记录底姿来源/父姿态与镜像/谱系；不得把参考姿态当运行输入。
- **模型权重**：目标 `models/pretrained/`（第三方 ONNX 等）、`models/released/`、`models/candidates/`、`models/manifests/`；每份记录模型 ID、结构/参数量、训练数据版本、输入输出与归一化契约、源码 SHA、权重 SHA-256、验证结果/已知限制；禁止按修改时间自动选权重；实验不得覆盖正式模型。当前只跟踪 Unified v1 清单绑定的 4 份项目自训轻量 `.pt`（合计约 5.51 MiB），第三方 ONNX 与许可模板本地保存并校验哈希。
- **数据与缓存**：`data/{raw,processed,annotations,datasets,splits,registry}` 保存清单/定义，原始大文件/标注按许可和忽略规则管理；固定 train/val/独立评估分区，底层底姿谱系 ID 与已揭晓独立集单独记录；`cache/` 只存可重生成缓存，不作为权威结果，迁移/变化时用摘要拒绝旧缓存复用。

## 当前必需本地资产清单（以本地审计为准）

- expanded 运行时（R3-A 冻结）登记 **13 项**资产，清单位于 `configs/architecture/expanded_runtime_assets.json`：中性 SMPL-X 模板 `model/smplx/SMPLX_NEUTRAL.npz`、`model/chair.json`、upper locator 权重、pose-mesh stage4 权重、upper encoder、lower encoder、combined motion 的 `outcome.json`/`decision.json`/`expanded/weights.pt`/`training.json`、full-body geometry 的 `decision.json`/`geometry/weights.pt`/`training.json`。只有 `model/chair.json` 受 Git 跟踪；其余 12 项为本地忽略资产。R2 的 SMPLX `tracked_in_git=true` 记录已修正为不受 Git 跟踪。
- 本地未跟踪资产位置与 SHA-256 只以清单逻辑 ID/哈希表达；本机绝对路径、许可资产位置和实际临时环境仅在 R3-A 本地审计目录保存。expanded 权重 SHA-256 为 `5e0cf5686109dabb471f5e70a7d69217e2a484779686976137530186b1f43898`，geometry 权重为 `cea3bce88378780b13f03897a2c5ccadee70c75747f559fbb52f28e87fb29f31`；decision/outcome 与 training manifest 哈希绑定必须在准备时通过。
- R3-B/R3-C 新运行时资产规则：`src/azimuth/runtime_assets.json` 为包内冻结旧清单（与 R3-A/R3-B `configs/architecture/expanded_runtime_assets.json` 字节一致，13 项逻辑 ID/相对路径/SHA-256，SHA-256 `d164d601…14aec`，R3-C 不改动并继续显式兼容）；R3-C 新增 `configs/architecture/expanded_runtime_compact_v1.json`（`schema_version=1`、`manifest_id=azimuth.expanded.compact`、`manifest_version=R3-C-v1`、stage R3-C、10 项独立逻辑 ID/受保护相对路径 `human/ furniture/ weights/ metadata/`，SHA-256 `53fda25c…9241`）。10 项资产均为旧文件字节相同副本：中性模板 `human.neutral_template`、椅子 `furniture.chair`、encoder/expanded 权重 `weights.{upper_encoder,lower_encoder,expanded}`、metadata 5 项（expanded outcome/decision/training 与 geometry decision/training）；历史 geometry 权重的 SHA-256（`cea3bce8…b29f31`）与 training 血缘保留于 metadata 记录，但 compact 运行时不再包含/加载 `geometry_weights`、`pose_mesh_contact_stage4`、`upper_landmark_weights` 三个文件。
- `azimuth.adapters.assets.RuntimeAssets` 显式接收 `--asset-root`（或 `AZIMUTH_ASSET_ROOT`）+ 显式 `--asset-manifest`，按 manifest 精确 SHA-256 区分旧/新清单，校验逻辑 ID、相对路径不越界及全部声明文件哈希，fail-closed；禁止自动搜索、mtime 选择、历史路径回退、软/硬链接伪装。旧/新清单共用同一计算逻辑（`pipeline`）；compact 清单不含 `outputs/training` 目录层级、研究名或本机绝对路径。R3-C 本地审计目录只生成许可 compact 资产包（`manifest.json` + 10 文件），源码仓库只新增清单定义、工具与配置，不加入许可资产/大权重。
- R3-C/R3-D 安全工具：通用安全层位于 `scripts/replay_safety.py`（无阶段前缀白名单，只允许活跃未封存协议审计根承载新输出，封存历史及内部子目录拒绝，拒绝已有目标/穿越/符号链接/Windows junction/输出与输入资产基线源码危险覆盖），`scripts/r3c_safety.py` 仅兼容转发；`scripts/expanded_portable_cases.py` 校验/构建仅含逻辑 ID、相对 `cases/<id>` 路径与相机/图像哈希的便携八例输入包（无参考/标签/历史目录结构，拒绝额外文件/篡改/逃逸）。`scripts/prepare_expanded_compact_assets.py` 从显式旧只读资产根/旧 manifest/compact 定义 copy-only 生成全新 compact 包（拒绝已有/受保护/封存历史目录，自动生成 `prepare_receipt.json`，不复制移除的 3 个模型，不修改旧资产/旧清单）；`scripts/run_expanded_r3c.py` 为新运行目录隔离复跑固定 8 例与封存后严格比较入口（支持 `--entry cli|legacy` 实际执行 legacy 包装与 `--audit-root` 活跃审计根）；`scripts/compare_expanded_r3c.py` 拒绝覆盖已有比较记录。历史 R3-B 审计目录的一次性批量脚本因硬编码目标与 `shutil.rmtree` 风险禁止运行，风险登记/替代命令见 [R3-C/R3-D 安全复跑](../migration/r3c_safe_replay.md) 与 [R3-D 记录](../migration/r3d_history_classification.md)。R3-B 原准备工具 `scripts/prepare_expanded_src_replay.py` 保留为 R3-B 历史复现工具，新流程使用上述安全入口。最小隔离环境（R3-C C6、R3-D A/B）只含新 `src/azimuth`、compact 10 项资产包、8 个最小输入（`cameras.json` + 三张 RGB；B 另含 legacy 薄包装）与显式声明的第三方依赖；不含历史 outputs/training 目录、旧 `code/azimuth`、研究/训练/实验源码、参考姿态/标签/黄金输出或其他工作树源码。
- R3-A 原入口准备/校验工具 `scripts/prepare_expanded_replay.py` 保留为冻结比较基线工具：显式接收只读资产根目录和独立的新运行目录；只复制登记的 49 个 Git 跟踪运行时源文件（静态闭包复核；动态实际导入 37 个）、13 项资产，以及显式登记的案例 `cameras.json` + 三张图像。禁止扫描修改时间、静默回退其他工作树、复制完整 `outputs/`/`data/`/`model/` 目录、改写原资产或将许可资产加入 Git。资产缺失、哈希错误、decision/outcome 或权重选择身份不匹配均在复制前明确拒绝。
- 最小隔离环境无需历史目录中其他实验成果或训练图集/参考姿态/评分标签；已在 R3-A 用 8 个固定案例完成完整推理并与原入口逐数组、逐 `checks.json`、逐 CLI 输出等价验证。图/证据摘要见 [运行时证据](../architecture/runtime_evidence_r3a.md)。
- Unified v1/Geometry Refiner v2 需要包内 4 份 `.pt`（跟踪）、外部 YOLOX-L/DWPose-L ONNX（本地忽略）与中性模板（本地忽略）；用 `python -B -m unified_v1 --verify-only` 校验。
- Placement R1 需要 `chair.json`、`chair_regions.json`、`joint_limits.json`、`smplx/SMPLX_NEUTRAL.npz`（放在其显式 `--assets` 目录）及显式区域文件（`--regions` 可绑定历史 LF 区域标注）。
- 缺失时记录具体缺失文件、受影响范围与重试命令（见 [故障排查](troubleshooting.md)），不得伪造动态依赖已验证或复制其他工作树全部运行产物。

## R6 迁移映射（规划）

| 当前 | 目标 | 迁移原则 |
| --- | --- | --- |
| `model/chair.json`、`chair.obj` | `assets/furniture/chair_001/` + registry | 旧路径保持可读直到 R6 验收；几何/哈希不变；记录原 CAD 面索引 |
| `model/smplx/SMPLX_NEUTRAL.npz` | `assets/characters/smplx_neutral_001/` | 许可模板不入 Git；清单/哈希绑定；保持版本/拓扑身份 |
| `outputs/training/**` 本地权重/选择文件 | `models/{released,candidates,pretrained}/` + manifests | 显式模型 ID/哈希/源码/训练数据；旧路径兼容包装 |
| 历史实验产物 | `outputs/experiments/<experiment_id>/` 或 archive | 不改写/删除历史证据；按协议/清单可追溯 |

所有资产登记只使用逻辑 ID、版本与 SHA-256；本机绝对路径、许可资产位置与敏感信息只进入本地审计产物，不进入 Git 文档。
