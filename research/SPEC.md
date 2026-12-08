---
id: azimuth/research
parent: azimuth
status: candidate
owns: [research/SPEC.md]
---

# 研究运行时

## 职责（Responsibility）

维护冻结三图推理、可选 CAD 精修和独立的资产回读研究入口。提供可审计输入、模型状态和结果。
研究和正式默认的发布状态以 [根规范](../SPEC.md) 为准。

## 对外公开入口（Public Surface）

- [Unified v1](unified_v1/SPEC.md) 从标定 RGB、CAD 与三图证据直接生成姿态和网格。
- [Geometry Refiner v2](geometry_refiner/SPEC.md) 独立接受冻结输出并做受限 CAD 修整。
- [Video-guided pose](video_guided_pose/SPEC.md) 的 E1 提供指定绑定人体的本地写出与回读。
- 同一研究模块的 L4 提供隔离的已见四姿自训、运行时独立重载和可编辑输出。
- [Calibrated pose](calibrated_pose/SPEC.md) 提供冻结几何基线的验证入口，供共享二维观测校准研究使用。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 兄弟依赖为 `geometry_refiner → unified_v1`，通过公开入口和已声明的冻结对象兼容布局读取推理与几何。
- 研究精修的核心几何依赖边见 [根规范](../SPEC.md)；准入、预注册和评分证据见 [架构](../architecture.md)。
- 运行时依赖限于源码包、声明的库和资产。历史目录可供独立评估读入证据。
- 每个包通过其公开接口交付对应资产。其他模块的私有实现或实验目录属于边界之外。

## 数据契约与不变量（Data Contract & Invariants）

- 冻结三图推理与 CAD 精修保持相同视角、家具坐标、SMPL-X 拓扑和体型。
- 直接预测与精修输出分别记录，模型姿态与平移可复现各自的最终网格。
- 文件夹推理将有序原图、标定、配准、CAD 与冻结前端身份绑定至线索缓存。精修导出记录同一来源及 NPZ 哈希。
- 手部门控用 `rail`、`thigh`、`free` 记录状态。下身护栏记录支撑和抬脚。
- 默认发布由 [根规范](../SPEC.md) 管理。研究包各自保留显式入口和状态。

## 关键取舍与已知边界（Decisions & Known Limits）

- 一次前向的 v1 和第二阶段精修各自产生独立证据。若后者退回裸输出，保留决策与拒绝原因。
- 参照 [里程碑及放行条件](../architecture.md)。现有历史 AI 清单具有可行性诊断意义。
