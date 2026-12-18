# `research/` 目录规范

## 职责

尚未晋升的研究实现与冻结研究组件；可依赖公开接口与显式资产，正式运行时不得依赖研究私有实现。

## 归属与限制

- 本目录由 R2 目录规范定义；实际内容迁移属于 R3+，本轮不移动现有运行时代码。
- 相关契约与指南：[docs/architecture/module_map.md](../docs/architecture/module_map.md)、[模块地图](../docs/architecture/module_map.md)、[依赖规则](../docs/architecture/dependencies.md)、[迁移路线](../docs/migration/overview.md)。
- 本目录不允许存放本机绝对路径、密钥或未登记的大文件；许可资产、权重与缓存按 [资产准备指南](../docs/guides/asset_preparation.md) 管理。
