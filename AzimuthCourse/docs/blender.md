# Blender 可编辑三维交互场景（Course-4）

## 1. 资源与版本

- Blender：本机 `E:/Applications/Model/blender/blender.exe`，实测版本 **5.2.3 LTS**；通过 `--blender` 或 `AZIMUTH_BLENDER` 显式指定，不在源码中硬编码本机路径。普通本科推理不需要 Blender。
- 人体模板：`SMPL-X_NEUTRAL.npz`，SHA-256 `376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992`。
- 绑定体：`assets/humans/smplx_neutral/v1/authoring_rig.blend`，SHA-256 `7858e682ecc4bba489d32401f1077d4df66c68d62447dbdb8708ec68ae032cda`；保留原始 55 骨骼、10475 顶点、20908 三角面、顶点组、Armature Modifier 与 pose corrective shape keys/drivers。
- 家具：`examples/furniture/armchair_high/furniture.obj`，SHA-256 `04c3329e0962fda2d46dc04315f8e008d50e67adba8d74ba78d5017df81c1d74`，144 顶点、108 四边形、18 组件、地面 Z=-0.45 m、座面 Z=0 m；与 `examples/furniture/armchair_high/furniture.json` 语义一致。
- 资产登记：`configs/assets_manifest.json` 增加 `blender.authoring_rig` 与 `furniture.armchair_high_mesh` 两个逻辑 ID；独立模式未来需准备 `assets/blender/authoring_rig.blend` 与家具网格并安装 Blender。

## 2. 坐标与骨骼映射

- 课程 `result.npz` 中 `v1_vertices/v1_joints/refined_vertices/refined_joints` 已经位于家具坐标系（米）；Blender 场景世界坐标即家具坐标系，Blender Metric 1 unit = 1 m。
- 原生 SMPL-X axis-angle（rad）经 `MODEL_TO_CHAIR` 共轭映射到原始绑定体骨骼局部 frame：`B = rest.T @ M @ native @ M.T @ rest`；根平移只应用一次 `M @ translation`；已经在家具坐标系的顶点/关节不重复转换。
- 地板高度读取家具描述 `floor_z=-0.45`，不把地面放在 Z=0；不缩放人体、不人工平移修补。
- 初始与精修人体分别独立复制骨架、蒙皮和 shape keys，共享同一家具/比例；`Human_Initial` 集合默认隐藏（Viewport/Render），默认显示 `Human_Refined`，避免重叠闪烁。`Diagnostics` 默认隐藏，可单独显示。

## 3. 命令与输出

```powershell
python -B main.py --case fresh_rest --export-blender --blender <blender.exe>
python -B main.py --demo-all --export-blender --blender <blender.exe>
python -B main.py --export-result <已有运行目录> --export-blender --blender <blender.exe>
```

`--export-result` 只消费既有 `result.npz`/JSON，不重新推理、不覆盖已有结果；Blender 失败不破坏 NPZ/JSON。输出到 `<run>/blender/`：

- `interaction.blend`：可编辑场景（`Human_Initial` / `Human_Refined` / `Furniture` / `Cameras` / `Environment` / `Diagnostics`）
- `initial.obj`、`refined.obj`、`furniture.obj`：静态交换网格（语义不同于 BLEND）
- `preview_initial.png`、`preview_refined.png`、`preview_comparison.png`
- `fresh_rest` 额外：`preview_front/side/oblique/hand_closeup/foot_closeup/rig_overlay/edit_left_elbow.png`
- `export_receipt.json`、`verification.json`、`camera_projection.json`、`blender_readback.json`、`bone_edit_validation.json` 等

## 4. 独立回读与验收

- 独立 Blender 进程重新打开 `.blend`，读取 evaluated mesh 与 pose bone head，对照 `result.npz`：55 关节、10475 顶点、20908 三角面、根旋转矩阵误差 ≤2e-6、关节/顶点最大误差 ≤1 mm、家具误差 ≤1 mm。
- 标定相机由原始 `cameras.json`/`registration.json` 恢复；Blender `world_to_camera_view` 与课程原始 K/R/t+registration 独立投影计算比较，目标最大误差 ≤0.5 px（实测约 1e-4 px）。
- 骨骼编辑验证：对精修人体左肘、右肘、左膝、左手指（`index1.L`）及初始人体左肘施加局部旋转，分别对照课程 `BodyModel` 独立前向；检查目标皮肤移动、非关联区域稳定、另一人体/家具不变、恢复误差 ≤1 mm，以及动态 corrective 响应。只验证已列出的骨骼，不扩大解释为全部 55 骨骼均已编辑验证。
- 能力分层：`static_mesh_export`、`bound_human_export`、`blender_independent_readback`、`camera_projection`、`bone_edit_validation` 分别记录；任一失败不标 PASS。
