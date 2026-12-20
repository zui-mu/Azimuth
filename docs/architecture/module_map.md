# 目标目录与模块职责

本页给出长期目标目录和模块边界。详细输入/输出/数据契约/晋升回归要求位于各模块 README 与机器可读注册表 `configs/architecture/modules.json`；本页不重复抄写字段定义。

## 目标目录结构

```text
Azimuth/
├── src/azimuth/{core,camera,furniture,human,perception,reconstruction,interaction,refinement,verification,generation,adapters,pipeline,cli}/
├── training/
├── research/
├── experiments/
├── tests/
├── configs/
├── scripts/
├── assets/{characters,furniture,poses,registry}/
├── models/{pretrained,released,candidates,manifests}/
├── data/{raw,processed,annotations,datasets,splits,registry}/
├── outputs/{experiments,deliveries,diagnostics,local_audit,archive}/
├── cache/
├── docs/
└── legacy/
```

R2 建立目录骨架与规范 README；R3-B 已将 `src/azimuth/` 抽取为可由显式 `PYTHONPATH=src` 导入的独立 expanded 推理运行时包（含各模块 `__init__.py`、函数/类与包内 `runtime_assets.json`），且通过真实导入来源检查确认 `azimuth` 来自 `src/azimuth`；R3-C 完成逐项冗余加载消融与严格等价、10 项 compact 独立资产布局及安全复跑，并为 core/camera/furniture/human/perception/reconstruction/refinement/verification/adapters/pipeline/cli 各模块补齐独立 `SPEC.md`（父级导航见 [src/azimuth SPEC](../../src/azimuth/SPEC.md)）；R3-D 完成 403 个历史 outputs Python 的静态分类/机器登记（规则与登记在 `configs/architecture/outputs_python_rules.json`、`outputs_python_registry.json`）、首批独立实验纯符号/测试迁入 `experiments/legacy_repro/` 与 `tests/regression/`，并把通用复跑安全/便携八例清单/写保护整理到 `scripts/`；R4-A 统一 `core/{coordinates,rotations,transforms}`（帧/单位、刚体变换、旋转）与 `camera/{model,calibration,rays,crop,projection,io}`（相机模型/标定/投影/反投影/射线/裁剪）并实际接入 `human.body`、perception、refinement、pipeline expanded 路径。旧 `code/azimuth` 与 `research/` 保留为历史/冻结依赖，暂不整体迁入；新源码不得导入历史 outputs/research/training/experiments，`experiments/legacy_repro/` 也不得被正式运行时导入。R4-A 模块实际文件：core（coordinates/rotations/transforms/math/constants）、camera（model/calibration/projection/rays/crop/io）、furniture（chair）、human（body/regions）、perception（images/upper_body_net/arm_pose 定义保留不初始化/locators/lower_body）、reconstruction（full_body_net/pose_codec/decoding/model_loading 严格 expanded loader）、refinement（mesh/geometry/observations/refiner）、verification（mesh/rules）、adapters（assets 旧13项/compact10项显式清单）、pipeline（expanded_selection/expanded_inference/output）、cli（expanded）；薄包装位于 `legacy/expanded/predict.py`，历史默认入口 `outputs/training/combined_motion_study/predict.py` 字节不变。详见 [R3 计划](../migration/r3_runtime_extraction.md)、[R3-D 分类与迁移](../migration/r3d_history_classification.md)、[R4 计划](../migration/r4_core_interfaces.md)、[R3-C 安全复跑](../migration/r3c_safe_replay.md) 与 [独立运行时规范](../../src/azimuth/SPEC.md)。

R4-B 将 `human` 拆分为 `model/skeleton/pose/serialization/kinematics/skinning/body/regions/landmarks` 并统一模板身份/姿态/前向/区域接口，新增 `adapters/blender_human.py` 与 `scripts/blender_human_worker.py` 独立 Blender 进程写出/回读；`body.py` 保留兼容入口和 buffers/state_dict；`flat_hand_mean=True` 契约已在 R4-B 纠正。详见 [ADR-003](../decisions/ADR-003-human-smplx-interface.md)、[SMPL-X 契约](../contracts/smplx.md) 与 [R4 计划](../migration/r4_core_interfaces.md)。

## 模块职责速查

| 模块 | 目标目录 | 核心职责 | 明确不负责 | 详细说明 |
| --- | --- | --- | --- | --- |
| core | `src/azimuth/core/` | 帧/单位/冻结映射、旋转与刚体变换、跨领域稳定数学/dtype、几何原语 | 业务规则、阈值、验收、I/O、模型资产 | [core](../../src/azimuth/core/README.md) |
| camera | `src/azimuth/camera/` | 针孔相机模型、标定严格/兼容校验、像素/归一化投影、反投影/射线、配准、裁剪缩放 | 三角化/姿态求解、检测、Blender 渲染、训练/评分 | [camera](../../src/azimuth/camera/README.md) |
| furniture | `src/azimuth/furniture/` | 家具 CAD、碰撞代理、有限表面定义与查询 | 交互意图、候选生成、验收、评分 | [furniture](../../src/azimuth/furniture/README.md) |
| human | `src/azimuth/human/` | SMPL-X 模板、关节/顶点编号、前向、区域 | 姿态优化/求解、Blender 读写、训练 | [human](../../src/azimuth/human/README.md) |
| perception | `src/azimuth/perception/` | 图像检测、掩膜、可见度/置信度、观测有效性 | 三角化/校准/重建、接触语义、验收 | [perception](../../src/azimuth/perception/README.md) |
| reconstruction | `src/azimuth/reconstruction/` | 三角化、观测校准(M1)、粗姿(G1)、姿态重建 | 物理验收、接触语义、训练/评分调度 | [reconstruction](../../src/azimuth/reconstruction/README.md) |
| interaction | `src/azimuth/interaction/` | 交互规格、接触候选/承重语义、镜像去重 | 表面几何定义、最终验收、阈值修改 | [interaction](../../src/azimuth/interaction/README.md) |
| refinement | `src/azimuth/refinement/` | 几何/物理引导精修候选与可微代理 | 最终合格声明、验收阈值、训练 | [refinement](../../src/azimuth/refinement/README.md) |
| verification | `src/azimuth/verification/` | 独立严格验收、逐项证据与判决 | 信任生成器/优化器声明、修改输入/阈值 | [verification](../../src/azimuth/verification/README.md) |
| generation | `src/azimuth/generation/` | 候选生成、种子/预算、多样性/去重 | 定义/修改验收条件、读参考真值 | [generation](../../src/azimuth/generation/README.md) |
| adapters | `src/azimuth/adapters/` | Blender/视频/外部服务与格式适配 | 核心人体/几何/验收、训练/评分 | [adapters](../../src/azimuth/adapters/README.md) |
| pipeline | `src/azimuth/pipeline/` | 阶段顺序、状态、错误处理、重试/恢复 | 算法/阈值/验收实现、训练/实验调度 | [pipeline](../../src/azimuth/pipeline/README.md) |
| cli | `src/azimuth/cli/` | 参数解析、配置解析、公开调用、退出码 | 算法实现、实验调度、直接读历史源码 | [cli](../../src/azimuth/cli/README.md) |

## 关键边界问题

- **相机投影与三角化**：相机模型、投影/反投影与标定校验属于 `camera`；多视图三角化、观测校准与姿态求解属于 `reconstruction`。见 [相机契约](../contracts/camera.md)。
- **SMPL-X 前向与姿态求解**：模板/关节/蒙皮/前向属于 `human`；姿态优化/求解属于 `reconstruction`（初始化）与 `refinement`（精修）。见 [SMPL-X 契约](../contracts/smplx.md)。
- **家具表面定义与交互意图**：家具原始/渲染/碰撞代理、有限表面法向/边界/原 CAD 面索引属于 `furniture`；交互类别、接触目标、承重/轻触/邻近语义属于 `interaction`。见 [家具契约](../contracts/furniture.md) 与 [交互契约](../contracts/interaction.md)。
- **接触候选生成与接触验收**：观测证据由 `perception` 提供；接触目标/候选关系由 `interaction` 定义并把语义交给 `refinement/generation` 生成候选；最终验收只由 `verification` 独立判定。生成器不得修改验收阈值。
- **可微损失与冻结物理判定隔离**：`refinement` 的可微代理损失仅用于提出候选；`verification` 使用冻结的几何/接触/自交/限位/地面/支撑规则与版本化阈值，独立从姿态重算网格并给判决。见 [验证契约](../contracts/verification.md)。
- **模型前向、模型训练、检查点选择**：模型运行前向放在消费该模型的正式模块（`perception`/`reconstruction`/`human`/`refinement`），训练循环、优化器、数据迭代与候选检查点写入 `training/`；检查点选择必须写入显式/不可变选择收据（由 `experiments` 审查），推理只读显式权重清单，禁止按文件修改时间自动挑选。
- **Blender 读写与核心人体模型**：`human` 拥有 SMPL-X 核心模型/前向/区域；`adapters` 负责 Blender 骨架/蒙皮读写、warm-start 与资产回读，只通过稳定 JSON/NPZ/CLI 交换，不让 `bpy` 进入核心模块。见 [适配器说明](../../src/azimuth/adapters/README.md)。
- **数据加载、实验调度与业务推理**：`data/` 与 `configs/` 定义数据/配置清单；`experiments` 负责训练/评估调度和评分，R3-D 的 `experiments/legacy_repro/` 仅承载可独立验证的历史实验纯符号及测试，不参与正式运行时；`pipeline` 编排业务阶段，不导入 training/experiments；推理不得依赖评分标签或历史 outputs 源码。见 [实验契约](../contracts/experiment.md) 与 [R3-D 分类与迁移](../migration/r3d_history_classification.md)。
- **pipeline 与 cli 权限**：两者可以编排/调用公开接口、管理状态与错误；不允许实现算法、定义阈值/验收规则，也不能绕过公开接口直接调用私有实现或读取历史 outputs/training 源码。cli 只解析参数和公开调用。

## 禁止无所不包的模块

不建立 `utils`、`common`、`core` 作为业务大杂烩。`core` 仅拥有真正跨领域、稳定、不依赖业务算法的基础数学、单位和数据类型；任何业务策略、资产语义、接触规则或验收阈值必须回到其拥有模块。

## R4-C 家具边界

由 pipeline 从 adapters.assets 获取已授权、经内容验证的成员，将身份与路径传入 furniture。家具层仅依赖 core 与基础库，提供家具系米制几何，不裁决交互、静力或物理通过。expanded 在人体初始化前校验硬椅，保留原碰撞盒和座面算法。
