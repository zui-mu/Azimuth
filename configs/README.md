# `configs/` 目录规范

## 职责

静态配置、架构模块表、阈值/管线配置；禁止密钥与本机绝对路径；当前架构配置位于 configs/architecture/。

## 归属与限制

- 本目录由 R2 目录规范定义；实际内容迁移属于 R3+，本轮不移动现有运行时代码。
- 相关契约与指南：[docs/guides/installation.md](../docs/guides/installation.md)、[模块地图](../docs/architecture/module_map.md)、[依赖规则](../docs/architecture/dependencies.md)、[迁移路线](../docs/migration/overview.md)。
- 本目录不允许存放本机绝对路径、密钥或未登记的大文件；许可资产、权重与缓存按 [资产准备指南](../docs/guides/asset_preparation.md) 管理。
