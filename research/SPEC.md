---
id: azimuth/research
parent: azimuth
status: candidate
owns: [research/SPEC.md]
---

# 研究运行时

## 职责（Responsibility）

维护三个可独立启动的包：冻结三图推理、可选 CAD 精修、以及只读几何的静态摆放。提供可审计输入、模型状态和结果。
研究和正式默认的发布状态以 [根规范](../SPEC.md) 为准。

## 对外公开入口（Public Surface）

- [Unified v1](unified_v1/SPEC.md) 从标定 RGB、CAD 与三图证据直接生成姿态和网格。
- [Geometry Refiner v2](geometry_refiner/SPEC.md) 独立接受冻结输出并做受限 CAD 修整。
- [家具摆放](furniture_placement/SPEC.md) 只读家具几何与中性人体模板，提出静态交互候选。显式参考热启动仅作诊断，分开登记。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 兄弟依赖为 `geometry_refiner → unified_v1`，通过公开入口和已声明的冻结对象兼容布局读取推理与几何。
- `furniture_placement` 与另两包无导入关系，只依赖 [核心重建](../code/azimuth/SPEC.md) 的公开几何入口。
  三个包互不读取彼此的私有实现、运行目录或封存证据。
- 研究精修的核心几何依赖边见 [根规范](../SPEC.md)；准入、预注册和评分证据见 [架构](../architecture.md)。
- 运行时依赖限于源码包、声明的库和资产。历史目录可供独立评估读入证据。
- 每个包通过其公开接口交付网格。其他模块的私有实现或实验目录属于边界之外。

## 数据契约与不变量（Data Contract & Invariants）

- 两种运行保持相同视角、家具坐标、SMPL-X 拓扑和体型。
- 摆放线与图像路线共用家具系、SMPL-X 原生轴角和米制；它不要求视图顺序、配准或任何图像字段。
- 直接预测与精修输出分别记录，模型姿态与平移可复现各自的最终网格。
- 文件夹推理将有序原图、标定、配准、CAD 与冻结前端身份绑定至线索缓存。精修导出记录同一来源及 NPZ 哈希。
- 手部门控用 `rail`、`thigh`、`free` 记录状态。下身护栏记录支撑和抬脚。
- 默认发布由 [根规范](../SPEC.md) 管理。研究包各自保留显式入口和状态。

## 关键取舍与已知边界（Decisions & Known Limits）

- 一次前向的 v1 和第二阶段精修各自产生独立证据。若后者退回裸输出，保留决策与拒绝原因。
- 参照 [里程碑及放行条件](../architecture.md)。现有历史 AI 清单具有可行性诊断意义。
