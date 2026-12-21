# 架构决策记录索引

| 文档 | 主题 |
| --- | --- |
| [ADR-001 架构基线](ADR-001-architecture-baseline.md) | 目标目录、单向依赖、文档契约、R2 边界 |
| [ADR-007 家具几何](ADR-007-furniture-geometry.md) | 有限区域身份、查询与历史兼容 |
| [ADR-008 观测](ADR-008-observation.md) | 原始与校准观测、三角化身份 |
| [ADR-009 独立环境验证](ADR-009-environment-verification.md) | 姿态重算、版本化判据与限定覆盖证书 |
| [ADR-010 独立候选](ADR-010-prediction-seal.md) | 预测、精修证据与独立评分 |
| [历史 ADR 01–10](legacy_adr_01_10.md) | 从旧根 architecture.md 原样迁移的编号决策与证据记录 |

新决策使用 `ADR-NNN-*.md` 命名，并在 [architecture.md](../../architecture.md) 索引；决策与模块契约冲突时先更新拥有该决定的 SPEC/契约再改实现。
