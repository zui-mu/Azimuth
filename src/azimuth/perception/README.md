# `perception` 目标模块

> 状态：R3-C / R4-B.5 / R4-B.6.1（模块 SPEC：[SPEC.md](SPEC.md)）。R4-B.6.1：`frames`/`observations` 只接受 loader 签发 `CalibratedViewSet`（未提供时从 records 新建通用联合快照），校验 record 全标定/图片/路径/额外字段与集合身份，拒绝记录修改、旧新/跨案例混用、裸 tuple/list 与伪造内容；复用已验证 RGB 内容不重复读 PNG，保留通用多视角张量/裁剪语义。R4-B.5：`frames`/`observations` 统一通过 `camera.calibration` 校验记录与图像路径/内容；接受不可变绑定并复用已验证 RGB 内容。R3-C 已通过 C2/C3/C5/C6 消融：optimized expanded 运行时不再加载 `upper_landmark_weights` 或 `pose_mesh_contact_stage4`，`ArmPoseFusion` 构造/forward 均为 0；`arm_pose.py`/`load_pose_weights` 仅保留历史兼容定义，优化路径仅 2 次 UpperBodyNet 构造/forward 与 upper_encoder/lower_encoder 各 1 次加载；全部 8 例 tokens/特征精确等价。历史 R3-B 已抽取 expanded 运行闭包：`images.py`（`frames`/`image_tensor`/`observations`/`normalize`）、`upper_body_net.py`（`UpperBodyNet`/`_conv`/`_pixel_centres`/`decode_pixels`/`expectation_pixels`）、`arm_pose.py`（保留 ArmPoseFusion 初始化、0 次 forward 的历史行为，不消融）、`locators.py`（upper locator/stage4 加载）与 `lower_body.py`（10 输出 lower locator 与 `encode_lower`）；不含训练循环、数据集或评分逻辑。

## 职责

从 RGB/图像获得观测：检测器、关键点、掩膜/轮廓与可见性/置信度门控、图像与相机身份绑定、观测有效性；输出合法观测，不读评分标签。

## 不负责

不做三角化、观测校准或姿态求解（reconstruction），不定义接触语义（interaction），不定义验收规则（verification），不做训练/评分调度。

## 数据定义与契约

图像、相机、观测绑定、可见度/有效掩码与运行输入隔离由 docs/contracts/observation.md 定义。

## 输入与输出

- 输入：标定 RGB 图像、相机参数、外部检测器权重（通过模型清单显式加载）。
- 输出：带图像/相机来源身份的二维观测、置信度、有效掩码、轮廓/掩膜证据。

## 依赖边界

- 允许依赖：core、camera；经显式接口使用外部检测模型（权重由 adapters/models 清单管理）。
- 禁止依赖：reconstruction、interaction、refinement、verification、generation、training、experiments、outputs、评分标签/参考姿态；不得反向导入 training。

## 现有来源与迁移

- 当前来源：code/azimuth/detect.py、silhouette.py；research/unified_v1 前端（DW/YOLOX）与 evidence_contract 的线索读取；pilot observations；interaction_generation anchor_perception/anchor_v11 的检测部分。
- 迁移阶段：R4 定义观测契约并迁移检测；R5 拆分 wholebody_eval 中策略与评分。

## 晋升前回归要求

检测/掩膜在冻结输入上的逐例对比；缺失/遮挡/低置信度情形；确认推理不读取参考姿态与评分标签。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)，全量所有权表见 `outputs/local_audit/architecture-r2-20261216T030536Z/module_ownership.csv`（本地审计）。总架构索引见 [模块地图](../../../docs/architecture/module_map.md)。
