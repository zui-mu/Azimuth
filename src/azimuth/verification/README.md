# `verification` 目标模块

> 状态：R3-C（模块 SPEC：[SPEC.md](SPEC.md)）。R3-C 未改任何碰撞/地面/座面/预算判定或阈值；checks 全字段在 C0–C6 与迁移组精确一致，保持 `seat_supported=false` 且 `collision_free=true` 的退出码 0 语义。历史 R3-B 已抽取 `verification/mesh.py`（`assess_mesh`/`triangle_box_hits`/`_mesh_winding`/`_minimum_mm`/容差常量）与 `verification/rules.py`（`clear`/`foot_heights`/`seat_gap`/`within_motion_budget`/`build_checks`）；保持原米/毫米/驱动判定表达式与 checks 字段，不引入生成器/优化器损失作为判决，不依赖 refinement/generation。

## 职责

独立、严格的物理与几何验收：从姿态重新前向得到网格、碰撞/穿入、有限面接触、自交区域、地面、关节限位、支撑/载荷与未来静力；输出逐项数值证据与判决。

## 不负责

不信任生成器/优化器/训练器自报成功；不修改输入姿态或阈值以通过；不训练模型、不做实验评分调度、不读评分标签作为运行输入；不实现可微代理生成逻辑。

## 数据定义与契约

严格验收规则、可微代理隔离、逐项证据字段与阈值版本由 docs/contracts/verification.md 定义；接触语义引用 docs/contracts/interaction.md，家具表面引用 docs/contracts/furniture.md。

## 输入与输出

- 输入：待验姿态/平移或网格（明确身份与模板）、家具资产、阈值配置；必要时经 human 前向重算。
- 输出：独立 verifier 判决、逐项数值/布尔、失败原因、有限面/区域见证与版本哈希。

## 依赖边界

- 允许依赖：core、furniture、human。可读取显式阈值配置，但不得依赖 generation/refinement/training 模块。
- 禁止依赖：generation、refinement、reconstruction、perception、interaction 的候选生成逻辑、training、experiments、outputs、评分标签；不得调用生成器损失作为最终判据。

## 现有来源与迁移

- 当前来源：research/furniture_placement/verifier.py、signature.py、finite.py（R1-B 候选）；code/azimuth/collision.py 的 assess_mesh/场景验收部分；geometry_refiner 的 guard_geometry/upper_quality；L5 StaticVerifier 历史源码（仅对照，静力未运行）。
- 迁移阶段：R4 统一验收接口与阈值版本；R5 完成生成器/验证器拆分；R7 全链路验收。

## 晋升前回归要求

独立 verifier 与历史冻结阈值/区域对等价；正例/拒绝例/镜像类；R1-A/B/C 历史证据保留；静力明确标注未实现直至 R4+ 专项。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)，全量所有权表见 `outputs/local_audit/architecture-r2-20261216T030536Z/module_ownership.csv`（本地审计）。总架构索引见 [模块地图](../../../docs/architecture/module_map.md)。

## 离线验证一份项目内输出

在项目工作树设置 `PYTHONPATH=src`，原 CAD 策略还需要按安装指南加入已配置的 SciPy、libigl 与 rtree。替换下列项目根、已有姿态路径与全新运行名。

```powershell
python -B -m azimuth.pipeline.verify_pose outputs/runs/example/baseline.npz furniture.table_variant outputs/runs/verify-example/certificate.json --project-root $ProjectRoot --policy cad/1
```

硬椅可使用 `furniture.legacy_hard_chair` 与 `expanded/1` 或 `placement/1`。策略 PASS 仅证明本次环境项目通过。[验证契约](../../../docs/contracts/verification.md)规定输出、状态和兼容范围。

## 同时检查人体

在上面的命令追加 `--body-policy body/1`，输出改用全新运行名。需本地注册的中性模板和关节表，以及 SciPy、libigl、rtree。检查 `environment_status`、`body_status`、`policy_status` 和逐项证据。退出 2 包括无法解释的相交，退出 0 也不代表完整物理认证。

## 验证预先声明的交互

在项目根的开发工作树设置 PYTHONPATH 为 src 和可选几何依赖。以独立任务摘要为准，输出目录须全新。示例命令使用 PowerShell 已绑定的项目路径与摘要变量。

```powershell
python -B -m azimuth.pipeline.verify_pose $pose furniture.table_variant outputs/runs/check-contact/result.json --project-root $project --policy cad/1 --body-policy body/1 --interaction-policy static/1 --intent $task --intent-sha256 $pin
```

任务按[交互契约](../../../docs/contracts/interaction.md)生成，放在项目 outputs 下。省略任务和摘要只做距离诊断。硬椅可改用 expanded/1 配 seat，或 placement/1 配 sit_seat、lean_back、touch_back、stand_beside，不带任务文件。核对 checks.contact、support 和 statics，未覆盖范围返回 NOT_CHECKED。退出 0 只代表策略通过。
