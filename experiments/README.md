# `experiments/` 目录规范

## 职责

实验定义、配置、复现入口与独立评分/对照；可读取真值与冻结结果，不得被运行时导入。

## 归属与限制

- 本目录由 R2 目录规范定义；R3-D 建立首批历史实验复现子包 [`legacy_repro/`](legacy_repro/README.md)，只保存从历史 outputs 独立迁移、无副作用且可静态核验的纯符号与测试（当前 `support_vertical_study`/`foot_gradient_study`/`support_margin_study`，5 个符号，对应 7 项原测试语义），不迁移训练循环/模型加载/历史路径 IO，不依赖 `outputs/`、`research/`、旧 `code/azimuth` 或其他工作树。
- 正式运行时 `src/azimuth/` 不得导入本目录；历史 403 个 outputs Python 仅分类登记/原位保留（分类≠全部迁移），完整登记见 `configs/architecture/outputs_python_registry.json`，规则与后续迁移批次见 `configs/architecture/outputs_python_rules.json` 与 [R3-D 记录](../docs/migration/r3d_history_classification.md)。
- 相关契约与指南：[docs/migration/overview.md](../docs/migration/overview.md)、[模块地图](../docs/architecture/module_map.md)、[依赖规则](../docs/architecture/dependencies.md)、[迁移路线](../docs/migration/overview.md)。
- 本目录不允许存放本机绝对路径、密钥或未登记的大文件；许可资产、权重与缓存按 [资产准备指南](../docs/guides/asset_preparation.md) 管理。

## 候选重放

[运行方式与信任边界](../docs/contracts/prediction.md)涵盖 freeze_candidates、predict_candidates 与 score_candidates 三个独立进程。

Expanded 的数据与梯度归 training，候选选择和留出复核归 experiments，正式晋升单独授权。见[训练与选择契约](../docs/contracts/expanded_training.md)。

在仓库根将 src 加入 PYTHONPATH。先在物理项目根的 outputs/local_audit 下创建独立审计根，在其中写入 `protocol_selection.json`，例如根目录名为 `review-01` 时用 `{"schema":"azimuth.selection.v1","audit_id":"review-01"}`。执行 `python -B -m experiments.replay_selection PROJECT_ROOT AUDIT_ROOT/run-01`，两参数使用绝对路径，结果子目录由入口独占创建。复跑改用新的直接子目录。

仅在 complete.json 与 selection.json、foot_states.json、recommendation.json 摘要一致时视为成功回放。核验历史等价还须在独立审计中对照历史决定。动作状态矩阵行是真值，列为预测，顺序为双落、仅左抬、仅右抬、双抬。
