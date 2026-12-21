---
id: azimuth/core
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/core/, src/azimuth/core/README.md, src/azimuth/core/SPEC.md]
---

# `core` 模块规范（R4-A）

父级导航与公共契约见 [src/azimuth SPEC](../SPEC.md)，职责登记见 [模块地图](../../../docs/architecture/module_map.md)。

## 职责（Responsibility）

提供跨领域稳定基础数学与坐标语义：坐标帧/单位与单位换算、原生→家具冻结映射、刚体 SE(3) 变换、基础旋转表示转换/组合/误差、既有 `box_signed_distance` 与姿态/输出维度常量。不承载相机标定、家具业务语义、人体前向、感知、精修、验收或训练策略。

## 对外公开入口（Public Surface）

- `azimuth.core.coordinates`：`NATIVE/FURNITURE/WORLD/CAMERA_OPENCV/PIXEL/NORMALIZED_IMAGE/CROPPED_IMAGE`、`SPATIAL_FRAMES`、`IMAGE_FRAMES`、`MODEL_TO_CHAIR`（float32）、`validate_frame`、`meters_to_millimeters`/`millimeters_to_meters`/`radians_to_degrees`/`degrees_to_radians`、`model_to_chair_matrix`、`native_to_furniture`、`furniture_to_native`、`native_to_furniture_vectors`、`furniture_pelvis_from_native`。
- `azimuth.core.rotations`：`axis_angle_to_matrix`（NumPy/PyTorch，零角有限导数与既有 Torch 操作顺序）、`rotation_matrix_to_axis_angle`、`quaternion_to_rotation_matrix`、`rotation_matrix_to_quaternion`（默认标量优先，可标量后置；q 与 -q 等价）、`compose_rotations`、`rotation_error`。
- `azimuth.core.transforms`：`RigidTransform`（`identity`/`inverse`/`compose`/`transform_points`/`transform_vectors`/`transform_normals`/`to_homogeneous`/`from_homogeneous`、显式 `from_frame`/`to_frame` 名称如 `world_from_furniture`）、`rotation_change_of_basis`、`identity_transform`/`compose_transforms`/`invert_transform`。
- `azimuth.core.math`：兼容导出 `MODEL_TO_CHAIR`、`axis_angle_to_matrix` 与 `box_signed_distance`。
- `azimuth.core.constants`：`POSE_JOINTS=22`、`OUTPUT_DIM=69`、`JOINT_COUNT=55`（不变）。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：标准库、NumPy、PyTorch；不依赖任何其他 Azimuth 业务模块。
- 禁止：`camera`、`furniture`、`human`、`perception`、`reconstruction`、`refinement`、`verification`、`adapters`、`pipeline`、`cli`、`training`、`research`、`experiments`、历史 `outputs` 或评分模块；不读取图片、资产、权重或配置；不得通过 `sys.path` 或本机绝对路径接入旧实现。

## 数据契约与不变量（Data Contract & Invariants）

- 单位/坐标：SI 米/弧度；图像帧与空间帧分开；原生 `translation[3]` 是原生位移，家具系骨盆 = `MODEL_TO_CHAIR @ (rest_pelvis_native + translation_native)`；当前椅子 `floor_z=-0.45 m` 属于家具资产而非公共常量。
- `MODEL_TO_CHAIR` 正交、`det=+1`、逆为转置；`furniture_xyz=(-x,z,y)`；冻结 float32 常量保持旧 buffer 兼容。
- `RigidTransform` 校验形状/有限/正交/`det=+1`/齐次底行；`transform_vectors` 只施加旋转不叠加平移；`compose(first, second)` 先应用 second，帧链必须匹配；换基 `S.T @ R @ S`。
- 输入输出：新 NumPy 数学默认 float64（除保持冻结 dtype 的兼容常量/路径）；PyTorch 输入保留 dtype/device，零角梯度有限；批量形状 `(...,3)`/`(...,3,3)`/`(...,4)`；非法形状、NaN/Inf、非 proper rotation、零范数四元数显式拒绝。
- 验收：`tests/contracts/test_core_camera_r4a.py`、`tests/contracts/test_expanded_runtime_r3b.py`、`tests/contracts/test_expanded_runtime_r3c.py` 与独立 `rotation_equivalence.json`/`coordinate_contract.json`；不得用 `utils`/`common` 收纳业务逻辑。

## 关键取舍与已知边界（Decisions & Known Limits）

本模块只统一 R4-A 坐标/旋转/刚体变换原语与冻结展开所需兼容导出；历史 `code/azimuth/body.py`、Unified `_core` 与 Placement 不修改，三角化/碰撞/网格几何完整统一留待后续 R4 专项。见 [ADR-002](../../../docs/decisions/ADR-002-coordinates-and-camera.md)、[坐标契约](../../../docs/contracts/coordinates.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。

### R4-E.4 声明与判定边界

`intent_record` 定义 `azimuth.intent/1` 的只读数据格式、必填字段和校验函数。只处理调用方提供的字节与身份，不接触文件、几何、求解与授权。
