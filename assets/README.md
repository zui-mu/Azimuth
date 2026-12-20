# `assets/` 目录规范

## 职责

统一长期物理资产库的版本控制入口说明与长期资产治理策略（项目根内 `assets/`，本地许可模板、第三方 ONNX、正式权重、家具工程、姿态数据、私有/原始实验资产不入 Git）。统一逻辑登记表为 `configs/assets/project_assets_v1.json`（schema 3 / `Asset-3-v1`）；长期资产目录布局、冻结布局例外（`model/characters/smplx_neutral/` 模板、`research/unified_v1/assets/`、`research/geometry_refiner/`、受限 V02_05）以及受保护历史默认入口所需的 11 项运行/兼容资产的权威路径见 [资产准备指南](../docs/guides/asset_preparation.md) 与 [ADR-006](../docs/decisions/ADR-006-asset-3-unified-storage-governance.md)。Asset-3.1 中这 11 项通过不复制数据的可逆布局调整保留在历史 `outputs/training/` 路径，统一注册表共享同一实体，不创建链接或副本。

## 归属与限制

- `.gitignore` 随仓库传播长期资产排除规则（仅允许 README/schema/小型公开夹具等明确受保护条目）；不得依赖本机个人 Git exclude 才能保证许可/大文件不入 Git。
- 禁止在本目录存放本机绝对路径、密钥或未登记的大文件；新增长期资产前先查注册表与内容 SHA-256，并按 [开发规则](../docs/guides/development_rules.md) 第 16 节（1.2）执行唯一性、迁移、快照/删除与增量守卫要求。
- 业务 `asset.json` 与本地 `model/.catalogue/assets.json` 保留历史 model 相对引用/真实 provenance；当前资产成员通过 `AssetResolver` 统一解析/兼容适配器读取，不修改原始认证证书或受保护历史 manifest/报告。
- 相关契约与指南：[资产准备指南](../docs/guides/asset_preparation.md)、[实验契约](../docs/contracts/experiment.md)、[模块地图](../docs/architecture/module_map.md)、[依赖规则](../docs/architecture/dependencies.md)、[迁移路线](../docs/migration/overview.md)。
