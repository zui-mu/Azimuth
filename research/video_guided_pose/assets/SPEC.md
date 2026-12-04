---
id: azimuth/research/video_guided_pose/assets
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/assets/]
---

# E1 本地资产写出与回读

## 职责（Responsibility）

将已知非零姿态写出成独立可编辑人体，核对同一家具坐标中的几何和蒙皮随动。模块归属见 [研究入口](../SPEC.md)。

## 对外公开入口（Public Surface）

- [复跑与文件说明](README.md) 给出本机输入、运行命令和诊断。
- 产物为 `posed_body.blend`、`reference_pose.npz`、`asset_manifest.json`、回读报告与同机位前后图。
- E3 可在 E1 绑定人体副本上应用已封存的 G1 姿态。输出以 G1 为回读参考。
- `python -m video_guided_pose asset-export-pose` 应用经哈希核验的 L4 预测，以预测网格为独立回读参考。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 读入原始三角面桌子 OBJ、绑定人体 Blender 文件、已许可 SMPL-X 模板和对应原生 NPZ。
- 新进程读取交付人体、原 CAD 和声明的模板，独立前向作坐标比较。Blender 人体可直接在本机编辑。
- 验收预览只向回读进程的内存场景加入原 CAD、相机和照明。

## 数据契约与不变量（Data Contract & Invariants）

- `uniform_scale=1`。家具从 CAD 的变换是单位矩阵。人体世界变换按 `furniture_from_source_world @ source_world_from_armature` 左乘一次。
- 保留 55 个同名关节、父子关系、绑定姿态、顶点组和权重、10,475 皮肤顶点、20,908 原三角面。渲染与量测取求值后网格。
- 全部同名关节和同索引顶点在初始、左肘转 20°、恢复三种状态中按家具系欧氏距离验收，最大误差均 ≤ 1 mm。
- 左腕和皮肤应随编辑改变，骨盆与右腕保持稳定。独立 CPU 模型同时核对编辑方向和姿态修形。
- 原生快照的姿态与平移逐值相等。缺失依赖、身份漂移与不支持的 schema 分别返回失败。

## 关键取舍与已知边界（Decisions & Known Limits）

- 静态参考修形随文件交付，左肘附带绑定于局部四元数的原生驱动修形。其他关节保留原绑定，姿态修形仅验证左肘。
- G1 的骨盆朝向在骨架局部旋转，原生根平移以轴变换写入骨架对象一次。E1 样件放置量不进入 G1。
- 该夹具用于验证文件和坐标契约。L1 收据与后续交互碰撞、接触、支撑判定各自独立。
