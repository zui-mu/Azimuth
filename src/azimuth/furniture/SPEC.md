---
id: azimuth/furniture
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/furniture/, src/azimuth/furniture/README.md, src/azimuth/furniture/SPEC.md]
---

# `furniture` 模块规范（R3-C）

父级导航见 [src/azimuth SPEC](../SPEC.md)；家具数据与坐标权威定义见 [家具契约](../../../docs/contracts/furniture.md)。

## 职责（Responsibility）

读取并解析冻结 `chair.json` 碰撞盒、座面/地面字段与椅子契约；为运行期几何检查与精修提供只读家具几何数据。保持原 JSON 字段与数值，不替换为 R1 有限面判定。

## 对外公开入口（Public Surface）

- `azimuth.furniture.chair.load_chair(path)`：读取椅子 JSON，返回供 `MeshTraining`、`Refiner` 与 `verification.mesh` 使用的冻结椅子表示。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`core`、标准库/JSON、NumPy、PyTorch；只读取显式传入的家具资产文件。
- 禁止：`human`、`perception`、`reconstruction`、`interaction`、`refinement`、`verification`、`generation`、`training`、`research`、`experiments`、历史 `outputs` 或评分模块；不读图像、参考姿态或权重，不生成候选或做验收。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：显式逻辑资产 `furniture.chair`（旧清单 `chair_cad`）对应的只读 JSON 文件；资产哈希由 `adapters.assets` 校验。
- 输出：椅子碰撞盒/座面/地面等只读字段；JSON 解析失败或字段不合法须报错。
- 单位/坐标：家具坐标系用米；盒范围、地面与座面字段保持历史单位/轴序，不隐式缩放或旋转。
- 验收：`chair.json` 字节身份受清单保护；R3-A/R3-B/R3-C 三图 `measure`/`checks` 与精修结果严格一致；家具资产篡改/缺失由解析器与负例拒绝。

## 关键取舍与已知边界（Decisions & Known Limits）

本轮不迁移 R1 有限表面与 R6 资产注册表，仅保留冻结 expanded 椅子路径。见 [R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。
