# 训练与实验管理指南

本指南约束训练、实验调度与评分边界；当前轮不启动训练。目标目录职责见 [训练目录](../../training/README.md)、[实验目录](../../experiments/README.md)；数据/权重版本与复跑见 [实验契约](../contracts/experiment.md)。

## 隔离规则

- 训练与外部生图需要明确授权；训练程序放 `training/`，可复用正式公开计算接口，但正式运行时**禁止反向依赖** `training/`、`experiments/`、历史 `outputs/` 或评分标签。
- 模型前向与训练分离：模型运行前向属于消费模块（如 `perception`/`reconstruction`/`human`/`refinement`），训练循环/优化器/数据迭代/候选检查点保存属于 `training/`；检查点选择必须写入显式不可变选择收据并由独立评估审查；推理不能按文件修改时间选权重，实验不能覆盖正式模型/选择。
- 推理程序独立于训练源码，并能移走评分标签/训练数据后运行；评分程序只读封存预测结果；实验结果统计与推理完全分离；禁止临时修改 `sys.path` 引入其他实验目录。
- 现有 `outputs/training/` 历史脚本是兼容债务，不再新增 Python；训练脚本迁移到 `training/` 前先保留原命令/协议/哈希与复跑能力。

## 每轮实验最低记录

1. 预注册：协议、夹具、输入/配置/权重哈希、seed、分区（train/val/独立评估）、分母、验收门槛、预算；在读取结果前写入。
2. 独立评估：独立分母、不得重揭晓已封存独立集；对照基线与候选使用同一指标/阈值/分母；失败/回退/未检项单独记录。
3. 结果目录：`outputs/experiments/<experiment_id>/` 保存 `protocol.json`、`manifest.json`、`environment.json`、`inputs/`、`predictions/`、`checkpoints/`、`evaluation/`、`visualizations/`、`logs/`、`metrics.csv`、`verification.json`、`report.md`、`run.md`（现有 `outputs/training/agent_runs/` 历史契约保留）。
4. 回放：保存可复跑命令、解释器/依赖版本、设备、耗时、日志、checkpoint 与输入/权重/阈值哈希、逐例分数与失败例；动作/接触变化附同视角复查图。
5. 提交前：不得新增 `outputs/` Git 文件；不得提交超过 50 MiB 文件/密钥/私人身份数据；受保护冻结资产与基线哈希核对。

## 历史训练路线边界（不删除、不合并、不重跑）

- expanded/组合动作扩充历史训练与选择文件保持原记录与数字；正式默认仍是 `expanded`，权重替换需单独授权。
- 历史 L4/L5、N1/N2、pilot 训练与单图锚点训练保留为历史证据；当前不具备泛化/发布结论，具体见 [能力矩阵](../architecture/capability_matrix.md) 与 [实验文档索引](../experiments/README.md)。
- 本轮 R2 不启动训练、不执行外部生图/视频生成/物理优化实验，不新增 `outputs/training/` Python 文件。
