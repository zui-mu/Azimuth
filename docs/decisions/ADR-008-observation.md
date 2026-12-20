# ADR-008 标定观测与三角化身份

R4-D.1 采纳。相同检测点在不同支持策略下能产生不同家具系坐标。由 perception 保留不可变原始证据，reconstruction 绑定人体语义和有效权重，pipeline 编排与记录身份。相机继续使用 R4-A，原生关节继续使用 R4-B。

三个阈值配置共享配对共识内核。Unified v1 保持独立，禁止共用三维缓存。只接入显式历史观测回放，expanded 和历史消费者保持原状。正式拟合接入与重复计算治理留待 R4-D.2。见[观测契约](../contracts/observation.md)。
