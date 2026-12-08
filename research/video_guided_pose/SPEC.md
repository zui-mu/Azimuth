---
id: azimuth/research/video_guided_pose
parent: azimuth/research
status: prototype
owns: [research/video_guided_pose/SPEC.md, research/video_guided_pose/__init__.py, research/video_guided_pose/__main__.py, research/video_guided_pose/asset_contract.py]
---

# Video-guided pose 研究入口

## 职责（Responsibility）

提供指定人体的本地资产回读、家具标定素材和首次几何粗摆。模块归属见 [研究运行时](../SPEC.md)。

## 对外公开入口（Public Surface）

- `python -m video_guided_pose asset-roundtrip` 写出资产并执行新进程验收。
- `python -m video_guided_pose asset-verify` 对已写出的副本单独执行验收。
- [E1 资产规范](assets/SPEC.md) 定义首例格式、依赖与量测。
- [E2 标定素材](camera/SPEC.md) 从有序轨迹生成米制逐帧相机、空视频和同机位尺度照。
- [E3 人体观测](observations/SPEC.md) 与 [E3 几何粗摆](geometry/SPEC.md) 提供已知姿态的 G0/G1 隔离对照。
- [E4 视频交接](video/SPEC.md) 导入本地原片并核对来源和时轴。
- [L4 数据](dataset/SPEC.md)、[全身粗摆](model/SPEC.md) 与 [短训和独立评分](training/SPEC.md) 提供显式研究入口。
- L5 由相同三个子模块提供四家具数据核验、逐案例绑定推理、配对训练和独立评分。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许使用 [Azimuth 人体契约](../../code/azimuth/SPEC.md)、NumPy、PyTorch 和本机 Blender。
- 输入由调用者显式提供。许可模板与实验产物保留在本地。
- E1–E3 的研究入口独立于正式默认。许可资产以显式路径和哈希接入。

## 数据契约与不变量（Data Contract & Invariants）

- 版本、格式、SHA-256、根变换归属和列向量矩阵约定随资产清单交付。
- 家具系 `+X` 向右，`+Y` 向前，`+Z` 向上。长度为米，地面 `z=0`。
- 原生 SMPL-X 角度为弧度，平移保留原生轴序。几何验收报告使用毫米。
- L4 推理只消费运行时观测和 G1。正式入口与冻结评估不依赖 L4。
- L5 逐姿绑定 CAD、有限面、相机、观测和 G1。开发进程以独立收据核对第四件家具的分母。

## 关键取舍与已知边界（Decisions & Known Limits）

- E2–E3 复用 E1 的同一件家具和人体。E3 输出首次几何姿态及可编辑交接。E4 对明确已标定的本地对照片复用 G1。

### L5 三视图整身重建

`geometry.wholebody` 编译原登记前三个拟合机位。`training.wholebody` 训练并在开发集选权。
`training.wholebody_eval` 提供标定 RGB 到 SMPL-X 与运行时物理收据的独立推理，以及封存后的 A/B 评分。
默认发布入口保持 `expanded`。
wholebody_eval infer 支持独立 baseline 阶段，默认物理策略为 off。显式 m1 与 b1_v2 组合在冻结首摆后独立写出位姿、网格和收据，保留首摆及特征封印。
