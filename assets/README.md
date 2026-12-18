# `assets/` 目录规范

## 职责

原始模型资产与资产注册表：characters、furniture、poses；许可资产不入 Git；与现有 model/ 迁移关系见文档。

## 归属与限制

- 本目录由 R2 目录规范定义；实际内容迁移属于 R3+，本轮不移动现有运行时代码。
- 相关契约与指南：[docs/guides/asset_preparation.md](../docs/guides/asset_preparation.md)、[模块地图](../docs/architecture/module_map.md)、[依赖规则](../docs/architecture/dependencies.md)、[迁移路线](../docs/migration/overview.md)。
- 本目录不允许存放本机绝对路径、密钥或未登记的大文件；许可资产、权重与缓存按 [资产准备指南](../docs/guides/asset_preparation.md) 管理。
