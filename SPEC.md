---
id: azimuth
parent: null
status: legacy-default
owns: [SPEC.md, architecture.md, AGENTS.md, README.md, .gitignore]
---

# Azimuth

## 职责（Responsibility）

使用同一公制坐标系中的家具和三张标定 RGB 重建全身 SMPL-X 动作，给出可编辑的姿态、网格与验收证据。
当前验证集中于静态坐姿、落地与抬脚、搭扶手、手放腿及近距离悬空。家具定位、动作观测、重建和接触评分各有证据边界。

第二条研究线做几何条件下的静态摆放：只读家具几何与中性人体模板，不读图像、相机或配准，
输出候选、逐例验收及合格去重结果（允许为空）。它以独立验证器为唯一仲裁者，不参与、不改变图像重建路线。

## 对外公开入口（Public Surface）

- [README](README.md) 提供正式路径和研究入口。[架构](architecture.md) 记录依赖、里程碑证据和放行决定。
- 正式入口的发布选择仍为 `expanded`，以既有 `outputs/training/combined_motion_study/results/outcome.json` 为准。
- [项目代码](code/SPEC.md) 提供旧重建 CLI 和实验工具。[研究入口](research/SPEC.md) 提供可单独调用的冻结推理及精修。
  [家具摆放](research/furniture_placement/SPEC.md) 是第二条研究线，只读几何与人体模板。
- [资产目录](model/SPEC.md) 定义 CAD、授权 SMPL-X 和本地资产的来源。[工作规范](AGENTS.md) 约束训练与复验。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- `research` 可依赖 `code` 声明的几何公共入口，`code` 的正式运行时保持独立。
- 代码和研究包通过文件契约读取 `model` 中的资产。划分清单与数据由批准的实验读取，评分标签留在评分侧。
- `outputs` 保存运行和证据。正式 `expanded` 保留既有本地运行路径，新研究入口只使用依赖图上的源码和显式资产。
- 新实现、模块说明和测试分别放在其拥有模块。历史运行和已有参考资产以只读方式接入。

## 数据契约与不变量（Data Contract & Invariants）

- 三视图对应同一人物与动作，保留视图顺序、图像尺寸、针孔相机参数和家具配准。
- CAD、关节与网格接触量使用家具坐标系中的米。像素用于图像投影，报告可用毫米和度。
- SMPL-X 姿态与平移使用原生坐标约定。冻结候选的人体模板为中性、形体向量为零、比例为 1.0。
- 同一测评比较同一批输入、评分、阈值和分母。合成参考与历史 AI 人工标点只进入评价。
- 摆放线 geometry_only 只读公制家具与区域、中性模板、限位、类别及冻结预算配置，不读图像、相机、配准、参考姿态和既有推理结果。
  显式 reference_seed_diagnostic 单列历史热启动，禁止自动切换或合并统计。合法性由从姿态重新前向得到的网格判定，生成器自己的目标值不参与验收。

## 关键取舍与已知边界（Decisions & Known Limits）

- 模块关系与全局取舍由 [架构决策](architecture.md) 维护，叶子规范拥有局部行为。
- Unified v1 和 Geometry Refiner v2 是研究候选；后者是可选第二步。正式默认切换需要单独授权和新证据。
- 历史 AI 复验属于已审阅案例的可行性检查。第二阶段和全链路自动批量仍待放行。
- 摆放线当前只覆盖一把带椅背硬椅、中性体型、手指放开和四个交互类别。任意网格、体型与
  批量生成是后续放大点，各自的边界变更需先更新 [家具摆放规范](research/furniture_placement/SPEC.md)。
