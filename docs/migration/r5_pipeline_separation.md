# R5 流程分离与入口计划

目标：拆分训练、推理、评分与流程编排；建立清晰 `pipeline`/`cli` 与 `training/`/`experiments/` 边界；推理可脱离训练源码与评分标签运行；保留历史入口兼容。R2 不执行本计划。

## R5 主要拆分

1. **expanded/pipeline 抽取**（接 R3）：将 `run_study.py` 的编排/评估/选择拆分——运行时选择/加载进 `pipeline`、训练进 `training/`、历史评估/汇总进 `experiments/`；`predict.py` 旧路径作为兼容包装委托新 pipeline；`refine.py` 严格检查规则接口与 `verification` 对齐，代理优化留在 `refinement`；运行时导入不得包含 `assess.py` 等评分模块。
2. **pilot wholebody_eval**：把 `research/video_guided_pose/training/wholebody_eval.py` 的推理入口、模型策略选择（m1 / b1_b2 / full）和批量评分拆开：推理/策略显式配置归 pipeline/reconstruction/refinement 研究入口，评分归 `experiments/`；删除推理路径对评分标签/参考的读取；历史 A1 验收证据只作只读证据，不作为 R2 新实测结论。
3. **G1/M1/B1/B2 与观测校准接口**：G1（粗姿）、M1（观测校准/轮廓仲裁）共用稳定观测/三角化接口；B1/B2 作为显式可选后处理阶段；G1/M1 的重复计算在等价/收益测量后按 R4 接口合并或保留诊断；不改变历史协议。
4. **训练程序**：历史 `outputs/training` 训练脚本与 `code/azimuth/training` 训练循环迁入 `training/`；训练数据/配置/检查点选择走显式清单与选择收据；正式运行时不得导入 training；实验调度与评分在 `experiments/`，可调用 public 接口但不得被正式运行时依赖。
5. **统一 CLI（规划，未实现）**：在 `src/azimuth/cli/` 建立参数解析、配置加载与公开调用；现有命令（`python -m azimuth`、研究 `unified_v1`/`geometry_refiner`/`furniture_placement`、Blender 脚本）保留兼容入口。未来 `azimuth assets validate/camera plan/render/reconstruct/refine/verify/export/generate/batch` **尚未实现**，文档必须明确标注，不伪造已有 API；默认策略与实验策略通过显式配置区分，不允许环境变量隐式切换。

## 模块职责边界

- `pipeline`：顺序、状态、错误处理、重试/断点恢复；不实现算法/阈值/验收，不读历史 outputs/training 源码或训练/实验模块；只调用各公开接口并聚合状态。
- `cli`：参数/配置/退出码/日志；不实现算法；不直接解析资产内部业务字段（通过对应模块）。
- `training/`：训练循环、数据迭代、优化器、检查点候选写入与明确选择的训练流程/收据；可复用正式计算接口。
- `experiments/`：实验定义、配置、调度、独立评分、对照/报告；可读真值与冻结预测；不得被正式运行时导入。
- `generation`/`refinement`：只提候选；`verification` 独立判决；`generation` 不得修改验收阈值。

## R5 验收

- 推理在移除评分标签/训练数据（或只在只读输入目录）后可运行；正式运行时导入图无 `training`/`experiments`/`outputs` 源码依赖（注册的历史债务按基线迁移清零或明确剩余）。
- 拆分前后同输入回放等价（expanded 的 pose/mesh/checks/退出码；历史研究按冻结输入/收据比较）；评分/分母/失败例保持；不重揭晓独立集。
- CLI/配置错误码、参数校验、新输出目录不覆盖测试；旧入口兼容调用测试；`python -B code/verify_specs.py`、架构守卫、冻结回归全部通过。
- 不启动训练/外部生成/物理优化；正式默认切换需单独授权。

## 第一批拆分文件（与 R3 衔接）

`outputs/training/combined_motion_study/{predict,run_study}.py`、`full_body_refinement_study/{refine,assess}.py`、`full_body_pose_study/full_body.py`、`full_body_geometry_study/geometry_study.py`、`direct_arm_pose_study/{direct_arm_study,arm_ik}.py`、lower_body 研究链 runtime 模块；以及 `research/video_guided_pose/training/wholebody_eval.py`（pilot 分支）。具体逐路径目标见本地审计迁移矩阵。

## 预测与评分交接

[独立重放](../contracts/prediction.md) 复用原计算模块与原生档案，历史 assess 对照和 R4-E 评分在 experiments 运行。后续训练损失、检查点选择、晋升、研究链编排及统一 CLI 分阶段处理。原历史入口继续只读。
