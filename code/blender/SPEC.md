---
id: azimuth/code/blender
parent: azimuth/code
status: stable
owns: [code/blender]
---

# Blender 输入和导出

## 职责（Responsibility）

从已有 Blender 场景导出标定图像、参考姿态、遮罩和网格检查素材，并将独立重建的人体网格放回公制家具场景。

## 对外公开入口（Public Surface）

- [渲染视图](render_views.py) 生成相机参数和 RGB，[渲染遮罩](render_masks.py) 生成同视角对照。
- [导出场景](export_scene.py) 从网格 NPZ 生成 Blender 场景，并重开文件核对形态、面拓扑和家具。
- [姿态网格审计](audit_pose_surfaces.py) 提供已有的肤面与三角面核验脚本。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 运行环境为 Blender 自带 Python 和 `bpy`。对 [项目代码](../SPEC.md) 的跨调用通过明确文件契约。
- 运行参数指向用户允许的场景、素材和输出位置。历史审核结果作为只读证据。
- 生图服务与研究模型推理由各自入口管理，Blender 脚本负责已选机位与几何场景。

## 数据契约与不变量（Data Contract & Invariants）

- 渲染相机、画幅和 RGB 同步保存。相机的裁切、缩放和坐标变换需同步反映在内外参上。
- 网格导出保持顶点、三角面和人体相对家具的位置，并在重新打开后验证。
- 独立实验必须用新路径导出。场景模板、许可人体资源与参考网格按冻结许可使用。

## 关键取舍与已知边界（Decisions & Known Limits）

- Blender 生成的参考网格适合做已知真值的对照。历史 AI 图使用有标定的图像和几何证据评价。
- 配准坐标和碰撞盒的含义见 [模型规范](../../model/SPEC.md)，全局图像和评分边界见 [架构](../../ARCHITECTURE.md)。
