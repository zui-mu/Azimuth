# Azimuth 术语与历史代号表

本页集中解释项目术语与历史实验代号，避免同一定义散落在多份文档。坐标/坐标轴、姿态/接触/验收、资产/实验版本定义分别引用唯一权威契约，不在本页重复字段细节。

## 架构与工程术语

| 术语 | 含义 |
| --- | --- |
| 正式默认（formal default） | 当前默认交付入口；Azimuth 为 `expanded`，切换需单独授权。见 [分支策略](architecture/branch_strategy.md) |
| 冻结研究组件 | 已封存可复跑的研究包/实现，哈希/清单受保护；当前 Unified v1、Geometry Refiner v2。见 [能力矩阵](architecture/capability_matrix.md) |
| 可进入公共模块的候选 | 接口与正确性经独立验证、可按晋升政策进入公共模块的候选；R1 几何/验证接口属于此类 |
| 独立验证器（independent verifier） | 不依赖生成/训练/优化器成功声明的严格验收者；见 [验证契约](contracts/verification.md) |
| 可微代理（differentiable proxy） | 用于搜索/精修候选的可微损失或近似几何量；不等于严格验收，零损失不证明合格 |
| 有限表面（finite surface） | 由家具 CAD/区域定义、带法向/切向边界/原面索引的有限接触表面；非无限平面或整个碰撞盒 |
| 接触候选 / 接触验收 | 候选由 interaction 定义目标、refinement/generation 提候选；验收由 verification 独立判断；两者不混 |
| 逻辑资产 ID / 清单 / 哈希 | 资产/权重/数据的稳定标识、版本清单与 SHA-256；见 [实验契约](contracts/experiment.md) |
| 预注册协议 / 分母 | 运行前冻结协议、输入/权重哈希、seed、分区、分母与验收门槛；分母不是目录文件数 |
| 镜像商类（mirror class） | 同一家具刚体变换与矢状面镜像下的等价类，每类保留一个代表元 |
| 历史 outputs Python 兼容债务 | main 基线 `outputs/` 下 403 个 Git 跟踪 Python，精确路径/blob 受守卫保护，禁止新增；见 [当前状态](overview/current_status.md) |
| R0–R7 | 架构整理分阶段：R0 盘点冻结、R1 物理正确性修复、R2 目录/文档/契约、R3 分离历史源码、R4 核心接口、R5 流程分离、R6 资产注册、R7 全链路回归；见 [路线图](overview/roadmap.md) |

## 坐标/人体/家具/观测术语

| 术语 | 含义 |
| --- | --- |
| 家具系 / 相机系 / SMPL-X 原生系 / 目标世界系 | 坐标系定义见 [坐标契约](contracts/coordinates.md)；原生轴 `+X` 左、`+Y` 上、`+Z` 前，家具系 `+X` 坐者右、`+Y` 前、`+Z` 上 |
| native pose / translation / packed | SMPL-X 原生轴角 `pose[55,3]`、原生轴序 `translation[3]`、`packed[69]`（前 22 关节局部轴角 + 平移）；见 [SMPL-X 契约](contracts/smplx.md) |
| 关节编号 / 皮肤顶点编号 | 两个不同索引域；禁止互换（R1-A 根因）。见 [SMPL-X 契约](contracts/smplx.md) |
| 原始网格 / 渲染网格 / 碰撞代理 | 家具资产三层几何概念；见 [家具契约](contracts/furniture.md) |
| 观测 / 线索缓存（evidence cache） | 从允许运行输入得到的图像/几何证据及身份指纹；见 [观测契约](contracts/observation.md) |
| support / touch / incidental / hover / proximity / unknown | 交互语义术语；见 [交互契约](contracts/interaction.md) |
| placement-contact/2 | R1-B 有限面接触语义版本；见 [交互契约](contracts/interaction.md) |
| `S=(M,C,A,P)` 类别签名 | Placement 交互签名：`M∈{load,incidental,proximity}`、`C` 部位-区域角色接触对、`A∈{above,below,beside}`、`P` 姿态类别；见 [交互契约](contracts/interaction.md) |

## 历史实验与路线代号

| 代号 | 含义（据历史文档/代码命名；不作为现存正式 API） |
| --- | --- |
| G0 / G1 | 三图/多视角几何粗摆阶段；G0/G1 使用相同拟合机位与纯图像几何拟合，第五机位独立评分；G1 产出观测与初姿（pilot `video_guided_pose.geometry.coarse`） |
| M1 | 观测校准与轮廓仲裁（pilot `calibrated_pose.m1_runtime`），依赖合法观测/图像证据，不读参考真值 |
| B1 / B2 | 可选环境物理后处理：B1 有界根高/下肢联动，B2 在 B1 后的上肢候选；可观测手部线索缺失时有冻结上限，护栏触发保留 B1 产物 |
| A1 / A2 | 研究推理/评估入口代号：A1 离线三图/多视角研究入口（`wholebody_eval infer ... --pose-policy m1 --physics-policy b1_b2`）；A2/A2-T1 指校准三角化/拟合候选与对照（历史协议单列，非正式 API） |
| CP2 | pilot `calibrated_pose` 的研究阶段/候选前缀（如 `cp2.py`、`cp2_*` 工具）；研究实验代号，不是正式接口 |
| C1 | 历史接触/稳定性模型代号（Unified v1 冻结包 `_core/c1_model.py` 的源码 provenance 来自历史 `azimuth-c1-*` 运行）；不是当前公开接口 |
| E1 / E2 / E3 / E4 | pilot 研究交付：E1 本地资产回读（Blender 骨架/蒙皮、新进程回读）、E2 相机/标定、E3 粗摆/人体交接、E4 本地视频归档 |
| L4 / L5 | pilot 研究：L4 全身残差接线/隔离自训/重载；L5 四家具接线与 `l5_physics`/StaticVerifier 研究；L5 静力仅历史源码对照，未在当前环境执行 |
| N1 / N2 | L5 训练中的两臂/两组候选更新代号（按同八姿序列配对提交；见 pilot 架构） |
| P4 / P5 / P6 / P7 / P8A / P9A 等 | `research/interaction_generation` 的历史研究阶段代号（P4 阶段 2 先导、P5 求解前准入/评测、P6 单图/桌面切片、P7 影子核验、P8A 起姿采样策略、P9A 连续可微搜索/有限面代理研究）；仅历史研究证据，当前未晋升 |
| P5D / P5D 固定预算后处理 | interaction/pilot 历史研究中固定预算后处理/精修步骤代号；在 R1/expanded 对照中代表冻结预算的后处理，不是当前统一 pipeline 阶段 |
| P5B / P5C / P5F | interaction_generation 历史分支/批量模板与迭代搜索研究代号（如 P5B 端到端、P5C 批量模板、P5F 显式联动求解）；研究实现，未正式闭环 |
| P2x / P6x / P9A-v2/v3A | interaction_generation 历史实验分支名中的阶段代号（如 P6D/P6E/P6F 单图/重配准、P9A-v2/v3A 可微搜索/接触吸引研究）；保留历史记录，不代表当前产品能力 |
| Unified v1 / Geometry Refiner v2 | 冻结研究组件：三图推理与可选 CAD 精修；见 [能力矩阵](architecture/capability_matrix.md) |
| expanded | 正式默认原始三图发布选择；见 [当前状态](overview/current_status.md) |
| L5 StaticVerifier | 历史静力验收实现（源码对照；含接触图支撑点、法向、载荷、摩擦锥与线性规划），未在当前目标统一验证中实现；见 [验证契约](contracts/verification.md) |

## 引用约定

- 坐标/单位 → [坐标契约](contracts/coordinates.md)；相机 → [相机契约](contracts/camera.md)；SMPL-X → [SMPL-X 契约](contracts/smplx.md)；家具 → [家具契约](contracts/furniture.md)；观测 → [观测契约](contracts/observation.md)；交互 → [交互契约](contracts/interaction.md)；验收 → [验证契约](contracts/verification.md)；实验/版本 → [实验契约](contracts/experiment.md)。
- 历史实验叙述与原始数字/复跑命令见 [实验文档索引](experiments/README.md)；本表只做索引与术语解释。
