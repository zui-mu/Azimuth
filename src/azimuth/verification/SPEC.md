---
id: azimuth/verification
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/verification/, src/azimuth/verification/README.md, src/azimuth/verification/SPEC.md]
---

# `verification` 模块规范（R3-C）

父级导航见 [src/azimuth SPEC](../SPEC.md)；阈值/判定权威契约见 [验证契约](../../../docs/contracts/verification.md)。

## 职责（Responsibility）

独立重算并判定网格碰撞/穿入、地面/座面支撑、脚高差与运动预算：`mesh.py::assess_mesh` 使用冻结椅子与体网格，`rules.py` 提供 `clear`、`foot_heights`、`seat_gap`、`within_motion_budget`、`build_checks`。不读取生成器/优化器损失作为判决，不信任候选自报。

## 对外公开入口（Public Surface）

- `azimuth.verification.mesh`：`assess_mesh(vertices, faces, chair, template)`、`triangle_box_hits`、容差常量。
- `azimuth.verification.rules`：`clear`、`foot_heights`、`seat_gap`、`within_motion_budget`、`build_checks`（返回完整 checks 字段）。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`core`、`human`、`furniture`、标准库/NumPy/PyTorch，原 CAD 查询按需加载 libigl、SciPy 与 rtree；输入由 pipeline 显式注入。
- 禁止：`refinement`、`generation`、`reconstruction`、`perception`、`training`、`experiments`、历史 `outputs` 或评分标签；不得调用生成/优化损失，不得修改输入姿态/阈值以通过。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：家具系米制顶点/面/关节、椅子契约、初始/最终检查快照、方法名、漂移/图像误差、观测证据；姿态/网格来自 `human.BodyModel` 或显式夹具。
- 输出：`checks.json` 全字段（`method`、`collision_free`、`initial`、`final`、`seat_supported`、`joint_drift_mm`、`image_error_px_before`、`image_error_px_after`、`image_observations` 及其初始/最终嵌套检查）；判定均为布尔/数值按原单位（mm、px）。
- 单位/坐标：家具系米输入、报告 mm/px；碰撞为穿透/三角交叠，地面/座面 gap 与脚高差按冻结毫/毫米换算；常数不可漂移。
- 不变量：保持原阈值（ground penetration 0.1mm 等；seat gap max(5,old+3)；joint≤5mm；image≤1.5px；脚高差≤4mm）；`seat_supported=false` 且 `collision_free=true` 时退出码仍由 `collision_free` 决定为 0；不修改 `checks` 字段命名/类型。
- 验收：R3-A/B/C 8/8 `checks.json` 全字段精确一致（`seat_supported` 7/8、`collision_free` 8/8、`unchanged`6/`image_geometry_fit`2）；合成夹具覆盖四类决策与边界；负例篡改输入/字段缺失会被严格比较器拒绝。

## 关键取舍与已知边界（Decisions & Known Limits）

原 expanded 部分继续复现冻结规则；不添加 R4 权值/静力新规则，不把代理损失并入最终判决。见 [R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。

### R4-E.1

`environment.verify(Request)` 独立重算身份绑定的姿态，`policies.strategy` 固定必检集合，`cad.check_meshes` 仅供原网格策略使用。输入、单位、阈值及缺测状态遵循[验证契约](../../../docs/contracts/verification.md)。不读取候选自评或外部网格作为认证依据，不引入资产解析或历史研究依赖。策略通过只代表相应环境子集，自交、限位、接触和静力未检。

### R4-E.2

`body_checks` 在同一验证请求中复用已重算的人体，独立生成同模板零姿参照。`self_collision` 同时计算历史 SAT 与原面非邻接相交，`joint_limits` 分别处理 Placement 分量与 StaticVerifier 局部先验。必检项和不确定证据由[验证契约](../../../docs/contracts/verification.md)约束。

### E.2.1 与 E.3

全网格自交采用去根姿和位移的独立前向，静息局部姿复用零姿。历史 SAT 保持家具系。
`legacy_contact` 处理原座面与 Placement 集合，`contact` 查询原始有限面和外部支撑，`statics` 复核非负摩擦力和力矩。版本 3 不导入 interaction，接收 pipeline 已绑定的字节与摘要。未登记完整任务不能签发完整通过。

### R4-E.4 声明与判定边界

`Request.intent` 只接受 `BoundIntent` 或无声明。消费端从原文复核数据契约和资源身份，拒绝普通元组。接触、支撑与联合判定采用 `policies.aggregate`，壳体按共边连通检查朝外性。
