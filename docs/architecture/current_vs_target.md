# 当前架构 vs 目标架构

本页按原计划要求给出四部分：A 当前 main 实际运行架构；B 各研究分支实际实现架构；C 未来目标架构；D 当前到未来的迁移关系。

## A. 当前 main 实际运行架构

```mermaid
flowchart TD
    EXP["expanded 正式默认<br/>outputs/training/combined_motion_study/predict.py"] --> RUN["run_study.py"]
    RUN --> REF["full_body_refinement_study/refine.py"]
    RUN --> ASSESS["full_body_refinement_study/assess.py (import)"]
    RUN --> GEOM["full_body_geometry_study/geometry_study.py"]
    REF --> GEOM
    REF --> CORE["code/azimuth/{body,case,collision,geometry}.py"]
    GEOM --> FB["full_body_pose_study/full_body.py"]
    FB --> DA["direct_arm_pose_study/direct_arm_study.py"]
    DA --> SPA["lower_body_scene_appearance_study/scene_pose_study.py"]
    SPA --> RES["lower_body_resolution_study/resolution_study.py"]
    RES --> APP["lower_body_appearance_study/appearance_study.py"]
    APP --> LIFT["lower_body_lift_study/lift_study.py"]
    RES --> FH["lower_body_material_contact_study/floor_head.py"]
    DA --> TRAIN["code/azimuth/training/* (pose_net, pose_train, mesh_training, phase45_study, ...)"]
    FB --> TRAIN
    GEOM --> TRAIN
    REF --> TRAIN
    U1["research/unified_v1 (frozen)"] --> U1C["_core 冻结几何/人体/读图"]
    VR["research/geometry_refiner (frozen)"] --> U1
    VR --> CORE
```

要点：历史正式默认 `expanded` 闭包静态复核为 49 个 Python（15 个历史 outputs + 34 个 `code/azimuth`，其中 22 个在 `training/` 子包）；R3-A/R3-B 动态 B2 8 例实际导入 37 个项目文件（R3-B 勘误：13 个 outputs + 24 个 `code/azimuth`）；训练、评分、评估与推理代码在历史闭包中高度交织，`run_study` 顶层还导入评分模块。上述图是 R3-A/R3-B 抽取前的历史默认入口拓扑；R3-B 已抽取独立新运行时拓扑见本节末尾，默认入口尚未切换。

## A2. R3-C/R3-D/R4-A/R4-A.1/R4-B/R4-B.1/R4-B.2/R4-B.4/R4-B.5 独立新运行时（候选迁移入口，非默认；当前阶段状态以 [当前状态](../overview/current_status.md) 为准）

```mermaid
flowchart TD
    CLI["src/azimuth/cli/expanded.py"] --> PIPE["pipeline/expanded_inference + expanded_selection + output"]
    PIPE --> ADP["adapters/assets (旧13项/compact10项显式清单)"]
    PIPE --> PER["perception (images/upper_body_net/lower_body; arm_pose 定义保留但不初始化)"]
    PIPE --> REC["reconstruction (FullBodyNet 直接由 expanded checkpoint 构造/pose_codec/decoding/model_loading)"]
    PIPE --> REF["refinement (refiner/mesh/geometry/observations)"]
    PIPE --> VER["verification (mesh/rules) 经显式注入契约"]
    PIPE --> HUM["human (BodyModel/regions; 使用 core coordinates/rotations)"]
    PIPE --> FUR["furniture (chair)"]
    PIPE --> CAM["camera (model/calibration/rays/crop + io/projection 兼容包装)"]
    PIPE --> CORE["core (coordinates/rotations/transforms/math/constants)"]
```

- R3-C 在 R3-B 独立新路径上完成 C1–C6 逐项消融：最终路径每 run `torch.load`=3（expanded/upper_encoder/lower_encoder），`FullBodyNet` 构造 1/forward 1、`UpperBodyNet` 构造 2/forward 2、`ArmPoseFusion` 构造/forward 0；旧 13 项 manifest 字节/SHA 不变并显式兼容，新 compact 10 项 `azimuth.expanded.compact` v1 使用独立逻辑 ID/相对布局 `human/ furniture/ weights/ metadata/`，最小隔离环境只含新源码+10 项资产+最小输入。新路径完全脱离历史 `outputs/training` 目录结构、旧 `code/azimuth`、`research` 与评分标签；`legacy/expanded/predict.py` 为薄兼容包装；原默认入口 `outputs/training/combined_motion_study/predict.py` 字节不变且仍为正式默认。R3-D 已完成 403 个历史 outputs Python 九类逐文件登记（`configs/architecture/outputs_python_registry.json`；分类≠全部迁移，仅 3 源文件 5 符号/3 测试文件 7 项语义迁入 `experiments/legacy_repro/` 与 `tests/regression/`）、通用安全层 `scripts/replay_safety.py`/便携八例清单/比较写保护，并以 A 新 CLI、B legacy 包装实际执行（compact 10 项）及 C 旧 13 项兼容各 8/8 精确回归（`max_abs_diff=0`，compact 每 run 3 次 `torch.load`）；R4-A/R4-A.1 完成公共坐标/相机统一与定点修复；R4-B/R4-B.1 完成 public human（model/skeleton/pose/serialization/kinematics/skinning/regions/landmarks）、Blender 回读适配及索引/资产身份/手指动态回读修复；R4-B.2 正式纳入 [开发、验证与成果管理规则](../guides/development_rules.md) 并完成版本收口、远端备份与恢复验收；模块 SPEC 位于 `src/azimuth/*/SPEC.md`，R4-B.2 为历史阶段停止点，当前工程状态以 [当前状态](../overview/current_status.md) 为准，R4-C 未进入。

## B. 各研究分支实际实现架构

```mermaid
flowchart LR
    PILOT["feat/video-guided-smplx-pilot"] --> VGP["research/video_guided_pose<br/>E1-E4/G1/M1/B1/B2/A1/L4/L5"]
    PILOT --> CP["research/calibrated_pose"]
    VGP <--> CP
    VGP --> U1["research/unified_v1 副本"]
    VGP --> GR["research/geometry_refiner 副本"]
    PILOT --> CORE["code/azimuth"]
    FRAMES["feat/furniture-video-frames"] --> CAMV["camera/视频/空镜研究<br/>(基于 video_guided_pose)"]
    TABLE["exp/table-anchor-v1-1-metric"] --> IG["research/interaction_generation<br/>anchor_v11_* / contact_readout"]
    TABLE --> CORE
    PL03["research/03_placement_generator"] --> PLG["research/furniture_placement<br/>generator/signature"]
    PL04["research/04_placement_baseline_eval"] --> PLG
    FIX["fix/placement-self-intersection (R1)"] --> PLG
    PLG --> CORE
    EVAL["eval/p4-intent-scoring"] --> CORE
    ML["mainline/mv-recon-refiner"] --> CORE
    WIP["wip/unreviewed-training-and-notes"] --> CORE
```

当前问题：`video_guided_pose` 与 `calibrated_pose` 双向包依赖；`wholebody_eval` 混合推理/模型策略/评分；G1 与 M1 部分重复计算；研究分支的 outputs 历史脚本中存在绝对路径与 `sys.path` 注入；`main` 不包含这些研究分支能力。详细分支证据与 SHA 见 [分支能力矩阵](capability_matrix.md)。

## C. 未来目标架构

```mermaid
flowchart TD
    ADAPTERS["adapters<br/>Blender/视频/外部模型"] --> CAMERA[camera]
    ADAPTERS --> HUMAN[human]
    ADAPTERS --> FURNITURE[furniture]
    CAMERA --> CORE[core]
    FURNITURE --> CORE
    HUMAN --> CORE
    PERCEPTION[perception] --> CAMERA
    PERCEPTION --> CORE
    RECON[reconstruction] --> PERCEPTION
    RECON --> CAMERA
    RECON --> FURNITURE
    RECON --> HUMAN
    INTERACTION[interaction] --> FURNITURE
    INTERACTION --> HUMAN
    INTERACTION --> CORE
    REFINEMENT[refinement] --> INTERACTION
    REFINEMENT --> FURNITURE
    REFINEMENT --> HUMAN
    REFINEMENT --> CAMERA
    REFINEMENT --> CORE
    GENERATION[generation] --> INTERACTION
    GENERATION --> REFINEMENT
    GENERATION --> FURNITURE
    GENERATION --> HUMAN
    GENERATION --> CORE
    VERIFICATION[verification] --> FURNITURE
    VERIFICATION --> HUMAN
    VERIFICATION --> CORE
    PIPELINE[pipeline] --> CAMERA
    PIPELINE --> PERCEPTION
    PIPELINE --> RECON
    PIPELINE --> INTERACTION
    PIPELINE --> REFINEMENT
    PIPELINE --> GENERATION
    PIPELINE --> VERIFICATION
    PIPELINE --> ADAPTERS
    CLI[cli] --> PIPELINE
    TRAINING["training/"] -. "可复用公开计算接口" .-> PIPELINE
    EXPERIMENTS["experiments/"] -. "评分/对照/实验调度" .-> VERIFICATION
    EXPERIMENTS -.-> TRAINING
```

目标边界：`core` 无业务依赖；正式运行时单向依赖；`verification` 独立；`adapters` 隔离外部依赖；训练/实验可复用正式接口但正式运行时不得反向依赖它们。目标图无环，由 `scripts/check_architecture.py` 校验。

## D. 当前到未来的迁移关系

| 当前实体（main / 分支） | 目标归属 | 迁移阶段 | 主要前置与回归 |
| --- | --- | --- | --- |
| `outputs/training/combined_motion_study/predict.py` | `pipeline` + `legacy` 兼容包装 | R3 | 同输入 pose/mesh/checks/退出码等价；冻结选择/权重哈希 |
| `run_study.py` | 拆分 pipeline/training/experiments | R3 | 保留 outcome/decision；拆分评分；离线运行测试 |
| `full_body_refinement_study/refine.py`、`assess.py` | `refinement` / `verification` 接口 + `experiments` 评分 | R3–R5 | 严格验收与代理损失分离；历史评分数字保留 |
| `full_body_geometry_study/geometry_study.py`、`full_body_pose_study/full_body.py`、`direct_arm_pose_study/direct_arm_study.py`、lower_body 链 | `reconstruction`/`perception`/`refinement` 运行时 + `training/` | R3–R5 | 模型/编码器哈希与 token/姿态等价；训练不进入正式闭包 |
| `code/azimuth/{body,case,geometry,collision}.py` | 拆分 `human`/`camera`/`reconstruction`/`core`/`verification` | R4 | 冻结几何/人体/前向数值等价；Blender 回读 |
| `research/unified_v1`、`research/geometry_refiner` | 冻结研究组件；逐项等价后进公共模块 | R4 | manifest 55 项、275 例等价；Refiner 11 数组/决策字段 |
| pilot `video_guided_pose`/`calibrated_pose`/`interaction_generation` | 拆分 adapters/camera/human/perception/reconstruction/refinement/interaction/experiments | R4-D–R5 | 解除循环依赖；评分隔离；历史验收回放 |
| `research/furniture_placement` R1 | `verification`/`furniture`/`interaction` 候选；生成器留 research | R4 | R1-A/B/C 历史数字保持；有限面/自交等价；不晋升生成算法 |
| `model/` 资产与权重/数据 | `assets/`/`models/`/`data/` 资产注册表 | R6 | 逻辑 ID、清单、SHA-256、迁移映射；路径兼容 |
| 历史 `outputs/` Python 403 个 | R3-D 九类逐文件登记（3 源文件 5 符号/3 测试文件 7 语义已迁入 `experiments/legacy_repro/` 与 `tests/regression/`）；其余原位登记保留，52 个待运行核验；不新增 outputs Python | R3–R6 | 精确路径+blob+内容基线守卫；分类登记无重复/遗漏；禁止批量 import/discover；历史兼容/实验复现/正式公共能力边界隔离 |
| 文档、规范与脚本 | `docs/`、`configs/`、`scripts/`、`tests/` | R2 已建立；R3+ 更新引用 | verify_specs、架构守卫、链接/锚点 |

完整逐文件矩阵（6,328 R0 记录 + 32 R1 增量）在本地审计 `file_migration_matrix.csv`；本文仅列结构映射与阶段。
