---
id: azimuth/refinement
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/refinement/, src/azimuth/refinement/README.md, src/azimuth/refinement/SPEC.md]
---

# `refinement` 模块规范（R3-C）

父级导航见 [src/azimuth SPEC](../SPEC.md)；严格物理验收与代理损失隔离见 [验证契约](../../../docs/contracts/verification.md)。

## 职责（Responsibility）

运行冻结 expanded 几何精修：`Refiner.measure` 重算网格/关节/初始检查，`Refiner.optimize` 以 11 变量 LBFGS（26 iter、strong_wolfe、pitch 0.10、translation 0.006）生成修正候选，`Refiner.refine` 依次考虑 `unchanged`/`vertical_clearance`/`image_geometry_fit`/`unresolved` 并保持候选顺序与时域预算。`mesh.py` 提供 `MeshTraining` 运行子集，`geometry.py` 提供 `sole_heights`/代理损失/`MARGIN_M`，`observations.py` 提供 `image_evidence`/`image_scores`/`Observations`。

## 对外公开入口（Public Surface）

- `azimuth.refinement.refiner.Refiner(body, chair, locator, mesh, model, normal, mode, verification)`：`measure`、`optimize`、`refine`。
- `azimuth.refinement.mesh.MeshTraining`：保持原 `chair_boxes`/`surface` 数值行为。
- `azimuth.refinement.geometry`：`MARGIN_M`、`optimize_loss`、`sole_heights` 等冻结函数。
- `azimuth.refinement.observations`：`image_evidence`、`image_scores`、`Observations`。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`core`、`camera`、`furniture`、`human`（及数值库）；`Refiner` 不静态导入 `verification`，通过 pipeline 注入的显式 `verification` 契约调用判决谓词；`observations` 通过 `camera.projection::project_joints`（R4-A 委托共享 `camera.model.project_normalized_torch`）投影，数值/可微行为不变。
- 禁止：导入 `verification` 模块/阈值、`generation`、`training`、`experiments`、历史 `outputs` 或评分标签；不修改最终验收阈值，不宣布合格，不读取参考姿态。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：初始 `q[55,3]`/`t[3]`（float32 CPU）、tokens、人体/椅子/网格运行对象、冻结观测与 verification 契约；所有输入来自 pipeline 显式传递。
- 输出：最终 `pose[55,3]`、`translation[3]`、完整 `checks` dict（经 verification `build_checks`）；中间 `measure` 返回 `(check, joints, vertices)`；优化候选返回 `(pose, translation)`。
- 单位/坐标：家具系米、检查/漂移/图像误差按原单位（mm、px、弧度），`vertical` 抬升上限 0.012 m、预算边界保持原阈值（joint ≤5mm、image ≤1.5px、脚高差 ≤4mm、seat gap ≤max(5,old+3)）不可调和放宽。
- 不变量：LBFGS 固定迭代/数值顺序；候选顺序 `vertical_clearance` 先于 `image_geometry_fit`，平手保留首候选；未触发优化时不额外调用 `measure`/`optimize`；C0–C6 所有真实 8 例 `measure_initial`、branch evidence、候选/最终 refine 语义阶段 `max_abs_diff=0`。
- 验收：8/8 真实例 6 unchanged + 2 image_geometry_fit、collision_free 8/8、seat_supported 7/8；合成夹具覆盖 vertical_clearance/unresolved/tie/budget；`Refiner.optimize` 执行顺序与 RNG 稳定。

## 关键取舍与已知边界（Decisions & Known Limits）

本轮不改变算法、损失、优化迭代或阈值；仅移除上游冗余模型初始化，精修函数定义与数值顺序保持不变。见 [R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。
