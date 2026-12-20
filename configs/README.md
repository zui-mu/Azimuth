# `configs/` 目录规范

## 职责

静态配置、架构模块表、阈值/管线配置；禁止密钥与本机绝对路径；当前架构配置位于 configs/architecture/，Asset-3/3.1 统一资产注册表位于 `configs/assets/project_assets_v1.json`（`schema_version=3`、`Asset-3-v1`，72 项单文件资产 + 13 项组合资产 + 296 条成员关系，含 `legacy_relative_paths` 历史路径与 11 项 `historical_default_entry_path_required` 历史权威路径例外；仅项目相对路径与内容身份，不声明受信任根）；长期物理资产位于项目根内 `assets/`（受版本控制 `.gitignore` `/assets/*` 白名单规则管理，不依赖本机 exclude），历史默认入口共享的 11 项保留在 `outputs/training/` 权威路径且无副本/链接。

## 归属与限制

- 本目录由 R2 目录规范定义；实际内容迁移属于 R3+，本轮不移动现有运行时代码。
- 相关契约与指南：[docs/guides/installation.md](../docs/guides/installation.md)、[模块地图](../docs/architecture/module_map.md)、[依赖规则](../docs/architecture/dependencies.md)、[迁移路线](../docs/migration/overview.md)。
- 本目录不允许存放本机绝对路径、密钥或未登记的大文件；许可资产、权重与缓存按 [资产准备指南](../docs/guides/asset_preparation.md) 管理。
