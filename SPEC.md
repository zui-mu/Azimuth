---
id: azimuth
parent: null
status: legacy-default
owns: [SPEC.md, ARCHITECTURE.md, AGENTS.md, README.md, .gitignore, docs]
---

# Azimuth

## 职责（Responsibility）

使用同一公制坐标系中的家具和三张标定 RGB 重建全身 SMPL-X 动作，给出可编辑的姿态、网格与验收证据。
当前验证集中于静态坐姿、落地与抬脚、搭扶手、手放腿及近距离悬空。家具定位、动作观测、重建和接触评分各有证据边界。

## 对外公开入口（Public Surface）

- [README](README.md) 提供正式路径和研究入口。[架构](ARCHITECTURE.md) 记录依赖、里程碑证据和放行决定。
- `mainline/mv-recon-refiner` 按三图粗重建、最小接触草图、节点 B 原 CAD 精修与[双轨独立验收](docs/EVALUATION_SPEC.md)推进。模块状态与接入先后见[研发路线](docs/ROADMAP.md)。
- 正式入口的发布选择仍为 `expanded`，以既有 `outputs/training/combined_motion_study/results/outcome.json` 为准。
- [项目代码](code/SPEC.md) 提供旧重建 CLI 和实验工具。[研究入口](research/SPEC.md) 提供可单独调用的冻结推理及精修。
- [资产目录](model/SPEC.md) 定义 CAD、授权 SMPL-X 和本地资产的来源。[工作规范](AGENTS.md) 约束训练与复验。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- `research` 可依赖 `code` 声明的几何公共入口，`code` 的正式运行时保持独立。
- 代码和研究包通过文件契约读取 `model` 中的资产。划分清单与数据由批准的实验读取，评分标签留在评分侧。
- `outputs` 保存运行和证据。正式 `expanded` 保留既有本地运行路径，新研究入口只使用依赖图上的源码和显式资产。
- 新实现、模块说明和测试分别放在其拥有模块。历史运行和已有参考资产以只读方式接入。

## 数据契约与不变量（Data Contract & Invariants）

- 冻结三图基线接收同一人物与动作的三个视图。新主线接收同一目标动作的三张 AI 图并显式处理跨视角偏差和冲突。始终保存视图顺序、尺寸、针孔相机与家具配准。
- CAD、关节与网格接触量使用家具坐标系中的米。像素用于图像投影，报告可用毫米和度。
- SMPL-X 姿态与平移使用原生坐标约定。冻结 Unified v1 中性形体系数为零、比例为 1.0。节点 B 支持显式十维目标形体及原网格复验。
- 同一测评比较同一批输入、评分、阈值和分母。合成参考与历史 AI 人工标点只进入评价。

## 关键取舍与已知边界（Decisions & Known Limits）

- 模块关系与全局取舍由 [架构决策](ARCHITECTURE.md) 维护，叶子规范拥有局部行为。
- Unified v1 和 Geometry Refiner v2 为冻结对照。正式默认切换需要单独授权和新证据。
- 历史 AI 复验属于已审阅案例的可行性检查。随机、结构化批量提议与纯文本 B 组沿 [分支锚点](docs/BRANCHING_AND_WORKFLOW.md)归档。
