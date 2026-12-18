# `camera` 目标模块

> 状态：R4-A / R4-A.1 / R4-B.5 / R4-B.6.1（模块 SPEC：[SPEC.md](SPEC.md)）。R4-B.6.1 将 `CalibratedImage` 扩展为 loader 签发的不可变单视图联合快照（ID/case root/相对路径/文件与 RGB 哈希/宽高/格式/K/R/t/distortion/input_frame/额外字段及规范化摘要），并新增显式集合身份 `CalibratedViewSet`；`load_calibrated_view_set`/`load_camera_records` 保留通用多视角，`load_case_camera_bundle`/`validate_expanded_camera_view_set` 强制 expanded 三视角/排序/furniture/零畸变；`frames`/`observations`/`encode_tokens`/`predict_case` 只接受 loader 签发视图集合并在消费前拒绝身份/集合错误；旧快照与新标定混用拒绝，合法重标定经重新加载产生新身份；构造器受可信加载器限制，不依赖布尔 `validated` 标志。R4-B.5 统一强制图片相对路径 containment、盘符/UNC/反斜杠/点段拒绝、符号链接/junction/`cameras.json` 重定向拒绝、PNG 解码/实际宽高/唯一 ID 与图像绑定；合法历史三视角/缺 distortion/排序/16维特征/裁剪数值保持。R4-A 新增公共 `model.py`、`calibration.py`、`rays.py` 和通用 `crop.py` 几何，并让 `io.py`/`projection.py` 兼容入口委托共享实现。R4-A.1 修复三个边界漏洞：`input_frame` 在 `to_record`/读取/裁剪/缩放/配准中保留并阻止世界系记录绕过 expanded 家具系适配器；`near_clip` 严格有限非负标量，NumPy/Torch 统一 Z>0/Z>near_clip/有限像素有效性，非法点不污染有效梯度；裁剪边界在转换前校验整数（拒绝 bool/浮点包含 1.0）并统一 scale 校验。R4-A.1 新增 `tests/contracts/test_camera_r4a1.py` 7 项；R4-A 原测试 19 项；expanded 的 16 维特征、`project_joints` 数值与裁剪边界保持字节/数值一致（A/B/C 八例最终与语义中间阶段 `max_abs_diff=0`）。

## 职责

公制 OpenCV 针孔相机模型、标定解析与严格/历史兼容校验、像素/归一化投影、相机中心/射线/反投影（Z 深度与欧氏 range 显式区分）、世界→家具配准、通用裁剪/缩放内参与像素映射、expanded 固定椅子工作体积裁剪策略；不做三角化（`reconstruction`）、不做图像检测（`perception`）、不引入 Blender/外部渲染依赖。

## 不负责

不负责多视图三角化与观测校准（属于 reconstruction），不负责图像检测/分割（perception），不负责 Blender 渲染或视频编码（adapters），不负责参考姿态/评分或模型/物理阈值定义。

## 数据定义与契约

相机记录、严格与历史兼容范围、顺序/图像身份、深度与退化规则、16 维特征可表示性由 [相机契约](../../../docs/contracts/camera.md) 与 [坐标契约](../../../docs/contracts/coordinates.md) 定义。

## 输入与输出

- 输入：相机 JSON/配置、图像根/尺寸/格式；可选显式相机 ID 顺序/数量；世界→家具 `RigidTransform`。
- 输出：`CameraModel`、校验记录、像素/归一化坐标及 Z 深度/有效掩码、射线与反投影点、配准相机、裁剪/缩放内参、16 维相机特征。

## 依赖边界

- 允许依赖：`core`（坐标/变换）、标准库、NumPy、PyTorch、Pillow（严格图像元数据校验）。
- 禁止依赖：`perception`、`reconstruction`、`human`、`interaction`、`refinement`、`verification`、`generation`、`training`、`research`、`experiments`、`outputs`、`scoring`、`bpy`。

## 现有来源与 R4-A 迁移

- 历史只读参考：`code/azimuth/geometry.py`（Camera/look_at/投影）、`code/azimuth/case.py`（标定读取）、Unified v1 `_core/{case,geometry,contact_data,triangulation}.py`、`code/blender/render_case.py`。
- 新公共归属：`camera.{model,calibration,rays,crop}` + `camera.io`/`projection` 兼容适配；实际调用方 `perception.images`、`pipeline.expanded_inference`、`refinement.observations`、测试与独立几何验证。未迁移的冻结/历史实现原因与兼容差异见本地审计 `compatibility_differences.csv` 与 `docs/contracts/camera.md`。

## 晋升前回归要求

投影/反投影/射线/深度边界/像素归一化/裁剪缩放/斜切与畸变/严格与历史加载/顺序与图像联合身份/通用多视角/显式重标定与旧新混用拒绝/退化 look_at/世界配准夹具；只读 `synth_001` 80 条 Blender 参考独立验证（float64 <0.001 px、float32 <0.01 px、roundtrip 门槛）；expanded A/B/C 八例最终/中间阶段精确等价。见 [tests/contracts/test_core_camera_r4a.py](../../../tests/contracts/test_core_camera_r4a.py)、[test_camera_identity_binding_r4b61.py](../../../tests/contracts/test_camera_identity_binding_r4b61.py) 与 [R4 计划](../../../docs/migration/r4_core_interfaces.md)。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)。
