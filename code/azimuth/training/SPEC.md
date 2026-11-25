---
id: azimuth/code/azimuth/training
parent: azimuth/code/azimuth
status: prototype
owns: [code/azimuth/training]
---

# 训练与测评工具

## 职责（Responsibility）

维护姿态与视觉证据模型、训练数据读取、网格约束和对照评分。可复用实现留在此模块；运行日志、权重和结果保存在独立运行目录。

## 对外公开入口（Public Surface）

- [训练入口](train_views.py) 与 [姿态训练](pose_train.py) 支持显式数据与输出路径。
- 本机历史统一全身试验依赖 `unified_study.py` 与 `unified_assessment.py`，保留其对应运行的冻结版本。
- [自动训练](../../../AGENTS.md) 定义完整运行与交接。本机有 `TRAINING_PROMPTS.md` 时可参照提示模板。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 使用 [父模块](../SPEC.md) 的人体与坐标契约，依赖显式批准的训练、开发或评估分区。
- 划分按动作家族、家具和输入来源记录。复跑使用只读的封存权重与受保护分区授权。
- 最终评估只在固定门槛触发后读取相应划分。训练、推理和几何候选选择只使用各自允许的观测与参考。
- 研究包产物晋升或更换正式权重由根项目单独审批。

## 数据契约与不变量（Data Contract & Invariants）

- 冻结运行记录输入与代码哈希、相机、评估口径、目标和通过阈值。
- 短跑验证数据加载、参数更新、日志、检查点重载和同协议评分。
- 权重用同一批分区输入评价，按家族与家具切片报告，给出新增通过和回退案例。
- 真值干预和输入图驱动结果分开报告。人体动作、接触和完整网格碰撞各自使用原评分。

## 关键取舍与已知边界（Decisions & Known Limits）

- 历史小模型和 A/B 训练结果保留为可解释的对照证据。正式候选使用自己的冻结模型与输入协议。
- 三视图接触重建需要外观、机位和家具的独立复验。研究线路的通过率不能脱离分区、输入类型和输出方式解释。
