# 目标依赖规则与当前技术债

本页定义允许/禁止的方向、目标依赖图（无环）与当前已确认问题。机器可读目标图位于 `configs/architecture/modules.json`，检查程序为 `scripts/check_architecture.py`。

## 目标依赖图（有向，调用方 → 依赖方）

```mermaid
flowchart TD
    CORE[core]
    CAM[camera]
    FUR[furniture]
    HUM[human]
    PER[perception]
    REC[reconstruction]
    INT[interaction]
    REF[refinement]
    VER[verification]
    GEN[generation]
    ADP[adapters]
    PIPE[pipeline]
    CLI[cli]

    CAM --> CORE
    FUR --> CORE
    HUM --> CORE
    PER --> CORE
    PER --> CAM
    REC --> CORE
    REC --> CAM
    REC --> FUR
    REC --> HUM
    REC --> PER
    INT --> CORE
    INT --> FUR
    INT --> HUM
    REF --> CORE
    REF --> CAM
    REF --> FUR
    REF --> HUM
    REF --> INT
    VER --> CORE
    VER --> FUR
    VER --> HUM
    GEN --> CORE
    GEN --> FUR
    GEN --> HUM
    GEN --> INT
    GEN --> REF
    ADP --> CORE
    ADP --> CAM
    ADP --> FUR
    ADP --> HUM
    PIPE --> CORE
    PIPE --> CAM
    PIPE --> FUR
    PIPE --> HUM
    PIPE --> PER
    PIPE --> REC
    PIPE --> INT
    PIPE --> REF
    PIPE --> VER
    PIPE --> GEN
    PIPE --> ADP
    CLI --> PIPE
```

## 依赖规则

- `core` 不依赖其他业务模块。
- `camera`、`human`、`furniture` 不直接依赖训练、评分或实验运行器。
- `perception` 从图片获得观测；**不读取参考姿态和评分标签**。
- `reconstruction` 只依赖合法观测与稳定几何接口（`core`/`camera`/`furniture`/`human`/`perception`）。
- `interaction` 明确交互语义、候选关系及承重类型，不定义最终验收。
- `refinement` 可使用几何计算和约束，但不能自行宣布最终合格。
- `verification` 独立于生成器、训练器与优化器的成功声明；`generation` 不能通过修改验收条件提高合格率。
- `pipeline` 负责顺序、状态和错误处理；`cli` 负责参数解析与公开调用。
- 训练（`training/`）与实验（`experiments/`）可以复用正式计算接口；正式运行时禁止反向依赖 training、experiments、历史 outputs 或评分标签。
- Blender 与外部模型通过 `adapters` 适配接口接入。

## 当前已确认问题、解决策略与迁移顺序

| 问题 | 证据 | 归属/解决策略 | 回归要求 | 迁移顺序 |
| --- | --- | --- | --- | --- |
| `video_guided_pose` 与 `calibrated_pose` 双向包依赖 | `research/video_guided_pose/geometry/wholebody.py` 导入 `calibrated_pose.contract/m1_runtime`；`research/calibrated_pose/*` 导入 `video_guided_pose.geometry.coarse/observations/assets/dataset` | 提取共享观测/几何契约到 `camera`/`perception`/`reconstruction`/`core`；拆掉包级互相引用，改单向依赖 | 冻结输入上的 A1/M1/B1/B2 回放；导入方向测试 | R4 先建公共观测/三角化接口，R5 拆包 |
| `wholebody_eval` 同时承担推理、模型策略和实验评分 | pilot `research/video_guided_pose/training/wholebody_eval.py` 含 infer CLI、m1/b1_b2/full 策略和批量评分 | 拆分：推理流程进 pipeline/reconstruction，策略配置进显式选择层，评分进 experiments；推理路径不读评分标签 | 无评分标签可推理；同输入回放等价；评分独立脚本 | R5 |
| G1 与 M1 部分阶段重复计算 | pilot G1 写出观测/初姿；M1 solve 根据相同观测重算 Raw A；候选 A2 另做有意校准三角化/拟合 | 先保留复现能力，在 R4 统一观测/三角化接口后再测可合并重复；A2 的有意重算明确诊断模式 | 观测与姿态逐例等价；重复计算收益可量化 | R4 接口、R5 合并 |
| 正式 expanded 的历史目录与训练模块依赖 | R2 静态闭包 41 文件；R3-A AST 复核 49（含包初始化与相对导入），动态 B2 8 例实际导入 37 文件（15 outputs + 22 `code/azimuth`；1 入口 + 16 实际函数/类调用 + 20 仅模块初始化）；R2 41 中 35 个动态导入、6 个固定运行未导入；`assess.py` 评分仅顶层导入未执行 | R3-B 抽取运行闭包到 `src/azimuth` 的 pipeline/reconstruction/refinement/perception 等；训练代码留在 `training/`；保留 legacy 包装；详见 [运行时证据](runtime_evidence_r3a.md) | 同输入 pose/mesh/checks/exit-code 等价；运行时闭包中不得有 outputs/training Python；不改变默认选择 | R3-B（R3-A 已取证） |
| Unified v1 与 Geometry Refiner v2 包内冻结几何与公共几何重复 | `research/unified_v1/_core/{body,collision,geometry,case,triangulation,...}` 与 `code/azimuth` 重复；Refiner 使用包内 `contact_geometry.py` 与核心 `collision` | 先冻结签名/数值比对，再逐项把冻结实现通过适配器接到公共 core/camera/human/furniture/verification 接口；等价后替换依赖 | 55 清单、275 例等价；Refiner 11 数组/5 决策字段；冻结源哈希保护 | R4 |
| 历史跨工作树绝对路径与 `sys.path` 注入 | main 历史 outputs 脚本硬编码本机项目根路径等 23 个文件；pilot agent_runs 跨工作树路径 | 新正式源码禁止绝对路径与跨工作树引用；历史债务登记保护；迁移时改显式配置/资产根变量；不全局忽略 outputs 使检查失效 | 架构守卫失败夹具；正式源码与文档无本机路径；旧脚本用哈希保护 | R3–R5 |

详细历史例外与受保护基线登记在本地审计 `legacy_exceptions.json` 与 `configs/architecture/legacy_baseline.json`；`scripts/check_architecture.py` 将目标依赖图与历史债务分开核验。

## R3-A 实际运行时依赖与守卫增强

R3-A 通过真实 expanded 推理动态取证（8 例 B/B2，独立进程 C）确认 37 个本项目源文件实际导入；权重加载每 run 7 次 `torch.load`（geometry 权重 2 次、expanded 1 次、upper/lower encoder 与 locator/stage4 各 1 次），`outcome/decision/expanded training.json` JSON 与 SMPLX/chair 读取为数据/校验依赖。详细流程、重复初始化与疑似冗余见 [运行时证据](runtime_evidence_r3a.md) 与 [R3 计划](../migration/r3_runtime_extraction.md)。

- 守卫新增严格正式源码检查（`src/azimuth/**`）：解析绝对/相对导入与 `importlib.import_module`/`__import__` 动态导入，按 `configs/architecture/modules.json` 允许边检查并拒绝非字面量动态导入；识别项目包的 `__init__.py` 初始化依赖。R3-B 已实际抽取 `src/azimuth` 独立运行时包，严格导入检查通过；同时增加 packaged runtime manifest、legacy 包装静态检查与真实子进程导入来源探针（在临时工作目录、仅 `PYTHONPATH=src` 导入全部新包模块，断言 `azimuth.__file__` 与所有模块来源均位于 `src/azimuth`）。
- 运行时资产身份守卫检查 `configs/architecture/expanded_runtime_assets.json` 与 `configs/architecture/expanded_runtime_sources.json`：清单哈希、逻辑 ID/路径唯一性、SHA-256 格式、Git tracked 预期（`model/chair.json` 跟踪，SMPLX 等本地资产不跟踪）、跟踪资产内容哈希、运行源码 Git blob/哈希与包初始化文件存在性；本地忽略资产缺失不使静态守卫假通过，实际运行由 `scripts/prepare_expanded_replay.py` 显式校验并拒绝。
- 历史 403 个 outputs Python 基线与历史例外债务保护保留；目标图/包初始化/严格正式源码与历史债务分开报告，不通过总数限制代替逐文件身份校验，也不降低守卫强度。

## R3-B 抽取后的实际依赖（实测）

- 新 `src/azimuth` 静态模块边：`core` 无出边；`camera`、`human` 仅自依赖/`core`；`perception` 依赖 `core`/`camera`；`reconstruction` 依赖 `core`/`reconstruction`；`refinement` 依赖 `camera`/`human`（通过显式注入 verification 契约调用 `clear/foot_heights/seat_gap/within_motion_budget/build_checks`，不静态导入 `verification`）；`verification` 依赖 `core`/`human`；`pipeline` 编排 `adapters/camera/furniture/human/perception/reconstruction/refinement/verification`；`cli` 仅调用 `pipeline`。静态依赖违规 0，目标图无环。
- C/E 组 8 例动态追踪实际加载 39 个项目源文件，全部位于 `src/azimuth/`；`azimuth.__file__` 均指向 `src/azimuth/__init__.py`；历史 outputs Python、旧 `code/azimuth`、research 源码、其他工作树源码加载均为 0；外部源码导入 0，参考姿态/评分标签读取 0，越界访问/leak 0。旧入口与新运行时的 13 项资产加载/模型前向计数逐一相等（含 geometry 两次 `torch.load`、两个 FullBodyNet 构造与一次正式 forward、三个 UpperBodyNet 构造与两次 forward、ArmPoseFusion 初始化与 0 次 forward；每 run `torch.load` 总计 7 次）。
- 新运行时读取资产只通过 `azimuth.adapters.assets.RuntimeAssets` 的显式逻辑 ID + manifest 相对路径 + SHA-256 校验，不依赖 audit 固定路径、其他工作树或当前工作目录；本页的历史技术债（未迁移研究路线与历史 outputs 默认入口）仍登记，不通过扩大允许依赖或忽略 legacy_baseline 绕过。

## R3-C 精简后的实际依赖（实测）

- 静态模块边保持 R3-B 无环契约（静态违规 0）：`core` 无出边；`camera`/`furniture`/`human` 仅核心/标准库依赖；`perception` 依赖 `core`/`camera`；`reconstruction` 为冻结网络+严格 checkpoint loader（只依赖自身/核心原语）；`refinement` 不静态导入 `verification`（判决谓词经 pipeline 显式契约注入）；`verification` 不依赖 `refinement`；`pipeline` 编排 `adapters/camera/furniture/human/perception/reconstruction/refinement/verification`；`cli` 仅调用 pipeline。`arm_pose.py`/`load_pose_weights` 定义保留但不被优化 expanded 路径加载/构造。
- C5/C6 动态依赖：最终路径每 run `torch.load` 3 次（expanded/upper_encoder/lower_encoder），`FullBodyNet` 构造 1/forward 1、`UpperBodyNet` 构造 2/forward 2、`ArmPoseFusion` 构造/forward 0；不再加载 `geometry_weights`/`upper_landmark_weights`/`pose_mesh_contact_stage4`（C5 旧 13 项清单仅由显式解析器做身份哈希验证，compact C6 连这 3 个文件也不存在/不打开）；旧 13 项清单与 compact 10 项清单共用同一 pipeline/加载/精修/验证逻辑，无实验开关/重复重建程序。
- 资产解析显式区分两套 manifest：旧 R3-A/B 13 项（`d164d601…14aec` 字节/SHA 不变、显式兼容）与 R3-C `azimuth.expanded.compact` v1 10 项（`configs/architecture/expanded_runtime_compact_v1.json`，SHA-256 `53fda25c…9241`，`human/ furniture/ weights/ metadata/` 相对布局，新逻辑 ID、无 `outputs/training` 路径/研究名/本机路径）；`RuntimeAssets` 显式 `--asset-manifest` fail-closed 检查 manifest 身份/逻辑 ID/相对路径/哈希，禁止自动搜索、mtime 选择或历史路径回退。`scripts/check_architecture.py` 新增 `check_r3c_runtime_assets`：核对 compact 清单身份/schema/10 项路径/source id/旧新 ID 不混用、旧清单未改、适配器与安全工具常量/禁止删除链接原语静态守卫。
- 安全复跑与 R3-D 通用层：R3-C 引入 `scripts/run_expanded_r3c.py`、`prepare_expanded_compact_assets.py`、`r3c_safety.py`、`compare_expanded_r3c.py`；R3-D 将通用拒绝/校验能力整理为 `scripts/replay_safety.py`（无阶段前缀放行，仅活跃未封存协议审计根可承载新输出，封存历史及内部子目录拒绝；路径穿越/链接/Windows junction/危险根覆盖拒绝；`r3c_safety.py` 兼容转发），并新增 `expanded_portable_cases.py`/便携清单（固定八例身份/顺序/相对路径/哈希、无参考/标签/历史目录布局）与比较写保护/独占输出。`run_expanded_r3c.py` 支持实际执行 `legacy/expanded/predict.py` 包装（`--entry legacy`，非仅复制）及显式 `--audit-root`/封存后读取基线；`trace_expanded_src.py` 支持 `--entry-script` 与显式 `--asset-manifest` 透传；中间比较按语义阶段对齐（不依赖已移除函数调用序号，仅预注册冗余阶段可 `REMOVED_BY_DESIGN`，下游必选字段缺失失败）。R3-D A/B/C 各 8/8 精确通过，隔离环境只含新源码/薄包装、compact 资产与最小输入，无历史/研究/训练/实验源码或黄金泄漏。
- R3-D 历史登记与迁移边界：403 个历史 outputs Python 全量登记在 `configs/architecture/outputs_python_registry.json`（规则 `outputs_python_rules.json`），分类≠迁移；仅 3 个源文件 5 个纯符号与 3 个测试文件 7 项语义迁入 `experiments/legacy_repro/`/`tests/regression/`。正式源码仍禁止反向依赖 outputs/research/training/experiments；`experiments/legacy_repro/` 仅依赖 torch/自身包、无旧源码/IO/sys.path/本机路径，不得被 `src/azimuth/` 导入；守卫新增 403 登记身份/目标目录/迁移归属与测试/legacy_repro 纯性/便携清单/通用安全层/比较写入保护检查。
- R4-A 实际依赖（实测）：`core` 仍无业务出边（仅 NumPy/PyTorch/标准库）；`camera` 仅依赖 `core`、标准库/NumPy/PyTorch/Pillow，不依赖 human/reconstruction/refinement/verification/training/research/experiments/outputs/Blender；`human.body` 使用 `core.coordinates`/`core.rotations`；`perception.images` 使用 `camera.crop/io`；`refinement.observations` 使用 `camera.projection`；`pipeline.expanded_inference` 使用 `camera.io`。静态严格模块图无违规、目标图无环；`scripts/check_architecture.py` 新增 `check_r4a_core_camera` 核对 core/camera purity、实际接入标记与 R3-D 工具元数据/便携校验一致性。
- R4-B 实际依赖（实测）：`human` 仅依赖 `core`、标准库/NumPy/Torch，不导入 camera/perception/reconstruction/refinement/verification/adapters/training/experiments/outputs 或 `bpy`；`adapters.blender_human` 仅调用 `human`/`core` 公共接口并经 subprocess 调外部 `scripts/blender_human_worker.py`（`bpy` 仅存在该 worker）；`pipeline.expanded_inference._runtime` 将 `RuntimeAssets.digest(neutral_template)` 传给 `BodyModel`；`reconstruction.pose_codec` 委托 `human.pose.unpack_pose`。`scripts/check_architecture.py` 新增 `check_r4b_human` 核对文件、purity/接入/Blender 边界与 human 文档契约。

## 目标图无环性与边界说明

- 目标图允许依赖边均从上游计算层指向基础层；`verification` 不依赖 `refinement`/`generation`，`perception` 不依赖 `reconstruction`，`core` 无出边，因此无环。
- `adapters` 仅向外设/格式适配；`core`/`human`/`furniture` 不 import `bpy` 或外部服务。
- 为保持业务合理，新增跨模块依赖必须先更新 `configs/architecture/modules.json` 和本页，并保证目标图仍无环；禁止以临时 `sys.path` 或私有导入绕开。

## R4-C 家具边界

由 pipeline 从 adapters.assets 获取已授权、经内容验证的成员，将身份与路径传入 furniture。家具层仅依赖 core 与基础库，提供家具系米制几何，不裁决交互、静力或物理通过。expanded 在人体初始化前校验硬椅，保留原碰撞盒和座面算法。
