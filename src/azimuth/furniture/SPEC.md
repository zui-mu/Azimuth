---
id: azimuth/furniture
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/furniture/, src/azimuth/furniture/README.md, src/azimuth/furniture/SPEC.md]
---

# `furniture` 模块规范（R4-C）

父级导航见 [src/azimuth SPEC](../SPEC.md)；家具数据与坐标权威定义见 [家具契约](../../../docs/contracts/furniture.md)。

## 职责（Responsibility）

读取并解析冻结 `chair.json` 碰撞盒、座面/地面字段与椅子契约；为运行期几何检查与精修提供只读家具几何数据。保持原 JSON 字段与数值，不替换为 R1 有限面判定。

## 对外公开入口（Public Surface）

- `azimuth.furniture.chair.load_chair(path)`：读取椅子 JSON，返回供 `MeshTraining`、`Refiner` 与 `verification.mesh` 使用的冻结椅子表示。

- `azimuth.furniture.geometry.load_furniture(logical_id, version, members)` 接收已验证成员的路径与摘要。查询语义以家具契约为准。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`core`、标准库/JSON、NumPy、PyTorch；只读取显式传入的家具资产文件。
- 禁止：`human`、`perception`、`reconstruction`、`interaction`、`refinement`、`verification`、`generation`、`training`、`research`、`experiments`、历史 `outputs` 或评分模块；不读图像、参考姿态或权重，不生成候选或做验收。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：显式逻辑资产 `furniture.chair`（旧清单 `chair_cad`）对应的只读 JSON 文件；资产哈希由 `adapters.assets` 校验。
- 输出：椅子碰撞盒/座面/地面等只读字段；JSON 解析失败或字段不合法须报错。
- 单位/坐标：家具坐标系用米；盒范围、地面与座面字段保持历史单位/轴序，不隐式缩放或旋转。
- 验收：`chair.json` 字节身份受清单保护；R3-A/R3-B/R3-C 三图 `measure`/`checks` 与精修结果严格一致；家具资产篡改/缺失由解析器与负例拒绝。

## 关键取舍与已知边界（Decisions & Known Limits）

保留历史 expanded 数值算法。见 [R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。

### R4-C.1 查询不变量

共面区域内部接缝保持闭合。仅最近距离数值并列的候选可提供面内投影，优先面内、再按索引选取同一个 Hit 来源。不同法向不平均。舍入界限见家具契约，物理容差保持原值。

### R4-C 家具边界

由 pipeline 从 adapters.assets 获取已授权、经内容验证的成员，将身份与路径传入 furniture。家具层仅依赖 core 与基础库，提供家具系米制几何，不裁决交互、静力或物理通过。expanded 在人体初始化前校验硬椅，保留原碰撞盒和座面算法。

通过 pipeline.expanded_inference.registered_furniture(resolver, role) 加载完整几何。geometry.Furniture.query(name, xyz) 接收 XYZ 或 N×3，返回 Hit 或元组。详见 [家具契约](../../../docs/contracts/furniture.md)。
