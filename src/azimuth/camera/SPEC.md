---
id: azimuth/camera
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/camera/, src/azimuth/camera/README.md, src/azimuth/camera/SPEC.md]
---

# `camera` 模块规范（R4-A / R4-A.1 / R4-B.5 / R4-B.6.1）

父级导航见 [src/azimuth SPEC](../SPEC.md)；唯一权威相机契约见 [相机契约](../../../docs/contracts/camera.md)，坐标/单位见 [坐标契约](../../../docs/contracts/coordinates.md)。

**R4-A.1 定点修复（要点）**

- 序列化/读取保留 `input_frame`（`to_record` 写出；`camera_from_record`/`load_camera_records` 保留显式支持帧；缺失历史字段默认 `furniture`；非法/空值/不支持值拒绝）；`resize_camera_model`/`register_camera` 完整传播；`load_case_cameras`、`camera_vector`、`calibrated_crop`/`crop_for_camera` 等 expanded 家具系适配器拒绝世界系记录；已家具系相机重复配准拒绝。
- `project_pixels`/`project_normalized`/`project_pixels_torch`：`near_clip` 必须有限非负标量（拒绝 bool/非标量/负数/NaN/±Inf）；有效需有限相机坐标、Z>0、Z>near_clip、最终像素有限；NumPy/Torch 同语义；有效梯度有限、无效点隔离；历史 `project_joints` safe-depth/float32 不变。
- 裁剪边界：`image_transform_matrix`/`crop_intrinsics`/`pixel_to_cropped`/`cropped_to_pixel`/`transformed_size`/`resize_camera_model` 共用原始输入整数边界验证，接受 Python `int`/NumPy 整数，拒绝 bool 与所有浮点（含 `1.0`）；`scale` 为长度 2 有限正数值对；保留合法图像外整数裁剪与原有整数数值。
- 回归测试单独统计：R4-A `test_core_camera_r4a.py` 19 项；R4-A.1 `test_camera_r4a1.py` 7 项。R4-A 两种反投影误差口径均记录（5.0976337073895364e-08 m 与 1.2953609535788686e-07 m）。

## 职责（Responsibility）

提供公制 OpenCV 针孔相机模型、标定解析与严格/历史兼容校验、像素与归一化图像投影、反投影/射线、相机中心、世界→家具配准、通用裁剪/缩放内参与 expanded 固定椅子下肢裁剪策略，并保持冻结 expanded 相机读取、16 维相机特征、投影及裁剪数值路径。沿用 R3-C 冻结 expanded 语义。

## 对外公开入口（Public Surface）

- `azimuth.camera.model`：`CameraModel`（`project_pixels`/`project_normalized`/`pixels_to_normalized`/`normalized_to_pixels`/`ray_from_pixel`/`backproject_pixel`/`camera_center`/`projection_matrix`/`to_camera`）、`split_camera_vector_torch`、`project_normalized_torch`、`project_pixels_torch`。
- `azimuth.camera.calibration`：`CalibratedImage`（loader 签发的不可变单视图联合快照）、`CalibratedViewSet`（loader 签发的不可变有序视图集合与集合身份）、`validate_calibration_record`（strict/legacy）、`validate_calibrated_image`、`load_calibrated_images`/`load_calibrated_view_set`（通用多视角）、`validate_calibrated_images_bindings`、`validate_expanded_camera_view_set`、`load_camera_records`（保留顺序/显式顺序/排序/相机数/图像绑定/可选 views）、`normalized_camera_feature`（legacy 16 维/严格可表示性）、`crop_camera_feature`、`camera_from_record`、`register_camera`、`look_at_camera`。
- `azimuth.camera.rays`：`camera_center`、`ray_from_pixel`、`backproject_pixel`、`project_pixels`、`project_normalized`。
- `azimuth.camera.crop`：`EXPANDED_LOWER_CROP_POLICY`、`EXPANDED_LOWER_WORK_VOLUME_M`、`image_transform_matrix`、`crop_intrinsics`、`pixel_to_cropped`/`cropped_to_pixel`、`transformed_size`、`resize_camera_model`、`pixel_bounds_from_projected`、`expanded_lower_crop_bounds`、`crop_for_camera`、`calibrated_crop`。
- `azimuth.camera.projection`：`_camera_parameters`、`project_joints`（兼容 Torch 归一化投影入口，实际调用 `camera.model.project_normalized_torch`）。
- `azimuth.camera.io`：兼容入口 `validate_camera`、`load_case_cameras`（返回保留字段/历史兼容的记录）、`load_case_camera_bundle`（返回 loader 签发 `CalibratedViewSet`）、`camera_vector`、`calibrated_crop`、`read_json`，实际委托 `camera.calibration`/共享裁剪实现。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`core`、标准库、NumPy、PyTorch、Pillow（仅用于严格图像格式/尺寸校验）；同模块内部依赖。
- 禁止：`perception`、`reconstruction`、`human`、`interaction`、`refinement`、`verification`、`generation`、`training`、`research`、`experiments`、历史 `outputs` 或评分模块；不读取参考姿态/评分标签，不做图像检测、三角化/姿态求解、Blender 渲染或相机规划调度；不得引入 `bpy` 或 `sys.path` 旧实现。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：相机记录 `id/image/width/height/K/R/t/distortion`；严格路径额外要求相对路径 containment、PNG 格式/实际宽高、唯一 ID/图像，`t` shape `(3,)`，K 正焦距、`K[2]=(0,0,1)`、`K[1,0]≈0`，通用相机允许非零斜切；输出：`CameraModel`、严格/legacy 记录、16 维 `float32` 特征、像素/归一化坐标与深度/有效掩码、射线/反投影点、配准相机、裁剪内参与像素映射。
- 坐标/单位：`X_cam=R@X_furniture+t`（列向量）；`C=-R.T@t`；`t` 不是相机位置；米/像素/归一化像素（像素/宽高，不是 [-1,1]）；`K_new=A@K`；expanded 固定椅子工作区域裁剪为专用策略。
- 深度/退化：`CameraModel` 有效 = 有限且 Z 深度 > near_clip，无效像素 NaN + valid False；零/负/NaN/Inf/退化 look_at/position==aim/奇异输入显式拒绝或掩码；Z 与欧氏射线距离分离；Torch `project_joints` 保留原 safe_depth 与 4/1 线程外部设置外无变化。
- 兼容：旧 `validate_camera` 错误语义与字段兼容、旧 `load_case_cameras` 3 相机按 id 排序、缺少 distortion/input_frame 历史兼容、旧 16 维特征/裁剪字节与 `project_joints` 数值完全保留；严格接口拒绝不可表示斜切/畸变，不静默丢弃；R4-B.5 在实际消费入口强制图片路径/身份/格式/尺寸/链接/重复绑定校验，`check_images=False` 显式拒绝（不允许关闭校验）；R4-B.6.1 扩展 `CalibratedImage` 为联合身份快照（ID/规范化 case root/图片相对路径/文件与 RGB 内容/宽高/格式/K/R/t/distortion/input_frame/额外字段摘要），缺失 distortion/input_frame 规范化为零/furniture，数值按有限 float64 精确规范化不舍入，外部引用不保留，构造器仅 loader 签发；`CalibratedViewSet` 显式集合身份，`frames`/`observations`/`encode_tokens`/`predict_case` 仅消费 loader 签发视图集合，拒绝裸 tuple/list、伪造内容、记录变更与旧新/跨案例混用；合法重标定需重新加载生成新身份，快照不重读文件；expanded 约束由 `validate_expanded_camera_view_set` 统一强制，generic 多视角保留；旧 13 项/compact 10 项资产与 R3-C/D 输出不变。
- 验收：`tests/contracts/test_core_camera_r4a.py`（19 项 R4-A）、`tests/contracts/test_camera_r4a1.py`（7 项 R4-A.1）、`tests/contracts/test_camera_image_boundary_r4b5.py`（R4-B.5 正负控与直接/入口边界）、`tests/contracts/test_camera_identity_binding_r4b61.py`（R4-B.6.1 联合身份/多视角/重标定/伪造/expanded 集合/原八例）、R3-B/R3-C 既有契约、独立 `synth_001` 80 条参考（float64 <0.001 px、float32 <0.01 px、roundtrip 门槛）、R4-A/R4-A.1 A/B/C 八例最终/中间等价 `max_abs_diff=0`。

## 关键取舍与已知边界（Decisions & Known Limits）

公共相机只统一 R4-A 相机数学/标定/投影/反投影/射线/裁剪；三角化仍属 `reconstruction`，Blender 适配属后续 adapters，Unified v1/Refiner v2/`code/azimuth` 只读参考不修改；expanded 默认入口/权重/阈值不变。详见 [ADR-002](../../../docs/decisions/ADR-002-coordinates-and-camera.md)、[R4 计划](../../../docs/migration/r4_core_interfaces.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。
