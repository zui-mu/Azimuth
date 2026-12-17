---
id: azimuth/code/azimuth
parent: azimuth/code
status: stable
owns: [code/azimuth/SPEC.md, code/azimuth/__main__.py, code/azimuth/body.py, code/azimuth/case.py, code/azimuth/collision.py, code/azimuth/geometry.py, code/azimuth/reconstruct.py, code/azimuth/fit.py]
---

# 核心重建

## 职责（Responsibility）

读取案例与标定相机，构建观测、三角化关节、拟合或实例化 SMPL-X，并测量完整人体网格相对家具、座面和地面的关系。
训练的归属见 [训练规范](training/SPEC.md)。

## 对外公开入口（Public Surface）

- `python -m azimuth verify-case` 核对标定案例及投影。
- `python -m azimuth reconstruct-joints` 运行检测和三角化。
- `python -m azimuth fit-pose` 基于已有观测拟合姿态，可选独立评分。
- [人体模板](body.py) 提供 `BodyModel` 和姿态序列化。
- [几何验收](collision.py) 提供 `assess_mesh`、`triangle_box_hits` 与 `TRIANGLE_TOLERANCE_M`；
  并以 `triangle_pairs_intersect`、`checked_region_pairs`、`self_intersection_pairs`、`surface_clearance`
  暴露不依赖相机与训练数据的网格谓词。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 使用 [项目代码](../SPEC.md) 声明的基础依赖及显式提供的图像、相机和人体模板。
- 参考关节、第三视图对照与合成网格进入验收函数，生产输入使用观测与配准数据。
- 研究包持有自己的冻结推理。基础 CLI 可独立于研究包与实验产物运行。

## 数据契约与不变量（Data Contract & Invariants）

- 相机投影由内外参和正相机深度确定。图像宽高、标定与读入的 RGB 保持一致。
- 拟合用 SMPL-X 原生姿态与平移，输出关节和网格用于家具系几何计算。
- 碰撞按部件和完整三角面报告，穿入、座面间隙、足跟与前掌可分别计量。
- 自交调用方显式提供蒙皮后的人体区域顶点集合。核心验证整数索引与网格范围，接受最大合法顶点编号。
  未提供区域或注册区域没有任何完整三角面时拒绝检查。面归属要求三个顶点都在同一区域。
  共享顶点的三角面对按网格邻接排除。区域边界和未注册的区域对不纳入该检查。
- 数值容差由 `TRIANGLE_TOLERANCE_M` 固定。验收保留具体数值，见 [全局契约](../../SPEC.md)。

## 关键取舍与已知边界（Decisions & Known Limits）

- 零侧视、像素不一致或遮挡使三角化不稳定时，保留缺失与观测质量信息。
- 已知 CAD 的座面、地面和碰撞盒负责建模已声明支持区域。资产定义见 [模型](../../model/SPEC.md)。
- 三角面相交、区域对与区域间最小间隙对任意网格成立，不依赖 CAM 或训练数据；
  摆放线是这三件套的首个非图像调用方。
