# `legacy/` 目录规范

## 职责

历史兼容入口与包装器；只做转发/版本适配，不添加新算法逻辑；迁移完成后按批准归档。

## 归属与限制

- 本目录由 R2 目录规范定义；R3-B 已新增 `legacy/expanded/predict.py` 薄兼容包装（只把 `--case`/`--destination` 转发到新 `azimuth.cli.expanded`，并验证导入的 `azimuth` 来自 `src/azimuth`，不携带算法/历史源码逻辑）；原 `outputs/training/combined_motion_study/predict.py` 等历史入口保持字节不变；R3-B 历史阶段当时停在该处、未整体迁移，当前阶段状态见 [当前状态](../docs/overview/current_status.md)。
- 包装调用示例：设置 `AZIMUTH_ASSET_ROOT=<read-only-asset-root>` 后执行 `python -B legacy/expanded/predict.py --case <case-dir> --destination <new-output-dir>`；详见 [推理指南](../docs/guides/inference.md) 与 [R3 计划](../docs/migration/r3_runtime_extraction.md)。
- 相关契约与指南：[docs/migration/r3_runtime_extraction.md](../docs/migration/r3_runtime_extraction.md)、[模块地图](../docs/architecture/module_map.md)、[依赖规则](../docs/architecture/dependencies.md)、[迁移路线](../docs/migration/overview.md)。
- 本目录不允许存放本机绝对路径、密钥或未登记的大文件；许可资产、权重与缓存按 [资产准备指南](../docs/guides/asset_preparation.md) 管理。
