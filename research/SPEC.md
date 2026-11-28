---
id: azimuth/research
parent: azimuth
status: candidate
owns: [research/SPEC.md]
---

# 研究运行时

## 职责（Responsibility）

维护冻结三图推理、可选 CAD 精修和家具条件静态交互的独立研究包。提供可审计输入、模型状态和结果。
研究和正式默认的发布状态以 [根规范](../SPEC.md) 为准。

## 对外公开入口（Public Surface）

- [Unified v1](unified_v1/SPEC.md) 从标定 RGB、CAD 与三图证据直接生成姿态和网格。
- [Geometry Refiner v2](geometry_refiner/SPEC.md) 独立接受冻结输出并做受限 CAD 修整。
- [家具条件全身交互](interaction_generation/SPEC.md) 提供主线后端可复用的固定体型求解、原家具有限区域、针孔和草图路由、分层坐姿及原网格验收。静态交互批量提议保留为历史对照。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 兄弟依赖为 `geometry_refiner → unified_v1`，通过公开入口和已声明的冻结对象兼容布局读取推理与几何。
- 家具条件全身交互直接使用核心公开人体契约和外部原网格库。它拥有自己的开发夹具和验收口径。
- 研究精修的核心几何依赖边见 [根规范](../SPEC.md)；准入、预注册和评分证据见 [架构](../ARCHITECTURE.md)。
- 运行时依赖限于源码包、声明的库和资产。历史目录可供独立评估读入证据。
- 每个包通过其公开接口交付网格。其他模块的私有实现或实验目录属于边界之外。

## 数据契约与不变量（Data Contract & Invariants）

- 冻结推理及其精修保持相同视角、家具坐标、SMPL-X 拓扑和体型。家具条件全身交互接收十维显式形体系数，共用坐标和拓扑约定。
- 直接预测与精修输出分别记录，模型姿态与平移可复现各自的最终网格。
- 文件夹推理将有序原图、标定、配准、CAD 与冻结前端身份绑定至线索缓存。精修导出记录同一来源及 NPZ 哈希。
- 手部门控用 `rail`、`thigh`、`free` 记录状态。下身护栏记录支撑和抬脚。
- 默认发布由 [根规范](../SPEC.md) 管理。研究包各自保留显式入口和状态。

## 关键取舍与已知边界（Decisions & Known Limits）

- 一次前向的 v1 和第二阶段精修各自产生独立证据。若后者退回裸输出，保留决策与拒绝原因。
- 主线与冻结组件状态见 [主线架构](../ARCHITECTURE.md)；历史 AI 清单的可行性诊断见 [实验记录](../docs/ARCHITECTURE_HISTORY.md)。
