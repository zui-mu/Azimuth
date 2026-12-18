# 坐标与单位契约

本页是 Azimuth 坐标系与单位语义的唯一权威定义；其他文档引用本页而不重复定义字段。R4-A 已实现公共坐标、单位、刚体变换与基础旋转接口（`src/azimuth/core/coordinates.py`、`transforms.py`、`rotations.py`），历史/冻结实现保持只读。

## 坐标系

| 坐标系 | 定义 | 轴 / 单位 | 所有者 |
| --- | --- | --- | --- |
| 家具系（`furniture`） | 当前评估基准；具体家具资产定义原点、朝向与地面（当前 `model/chair.json` 座面上表面中心，`+X` 坐者右、`+Y` 家具前、`+Z` 上，`floor_z=-0.45 m` 是该椅子资产属性，不是所有家具的公共常量） | 米（m）；右手系 | `furniture`（资产定义）；`core` 类型/变换；`camera` 使用 |
| 相机系（`camera_opencv`） | OpenCV 针孔约定：图像 x 向右、y 向下、z 向前；`X_cam = R @ X_furniture + t`，`pixel = (K @ X_cam)[:2] / X_cam[2]` | 米（m）与像素（px） | `camera` |
| SMPL-X 原生系（`native`） | 模板/关节/顶点原生轴：`+X` 人物左侧、`+Y` 向上、`+Z` 向前；`pose[55,3]` 为原生局部轴角，`translation[3]` 依原生轴序保存 | 弧度（rad）与米（m） | `human`（模板/前向/序列化）；`core` 坐标变换 |
| 目标世界系（`world`） | 房间/场景公制场景系；当前不宣称跨路线统一世界系，临时世界坐标与家具坐标不得静默混用；通过显式 `RigidTransform` 与配准变换 | 米（m）；右手系 | `core` 类型 + `adapters` 场景输入 |
| 图像坐标（`pixel`/`normalized_image`/`cropped_image`） | 与三维坐标系分开建模；像素坐标原点左上、x 右、y 下；`normalized_image = pixel / [width,height]`（单位宽高，不是 [-1,1]）；裁剪图像坐标经显式图像变换 A | 像素（px）或归一化比值 | `camera` |

## 公共坐标接口（R4-A）

- `azimuth.core.coordinates`：帧常量 `NATIVE/FURNITURE/WORLD/CAMERA_OPENCV/PIXEL/NORMALIZED_IMAGE/CROPPED_IMAGE`；`validate_frame`；单位换算 `meters_to_millimeters`、`millimeters_to_meters`、`radians_to_degrees`、`degrees_to_radians`；冻结矩阵 `MODEL_TO_CHAIR`（float32，兼容旧 buffer）；`native_to_furniture`/`furniture_to_native`（点）、`native_to_furniture_vectors`（方向/位移）、`furniture_pelvis_from_native`。
- **原生到家具系冻结映射**：`furniture_xyz = (-x, z, y)`，矩阵 `[[-1,0,0],[0,0,1],[0,1,0]]`（列向量左乘；float32 常量保持与原 `core.math`/`human.body` 缓冲一致）。该矩阵正交、`det=+1`，逆映射为转置。
- **原生根平移 vs 家具系根位置**：`translation[3]` 是原生轴序位移，不是家具系骨盆位置；必须用 `MODEL_TO_CHAIR @ (rest_pelvis_native + translation_native)` 得到家具系骨盆位置（`furniture_pelvis_from_native`）。不得把原生 `translation` 直接加到家具坐标。
- `azimuth.core.transforms.RigidTransform`：表示 `X_to = R @ X_from + t`，支持显式 `from_frame`/`to_frame`（如 `world_from_furniture`、`camera_from_world`）、`identity`、`inverse`、`compose`（`first.compose(second)` 先应用 second 再应用 first，帧链需匹配）、`transform_points`、`transform_vectors`/`transform_normals`（只施加旋转、不叠加平移）、`to_homogeneous`/`from_homogeneous`、`rotation_change_of_basis`（`S.T @ R @ S`，S 为 proper frame rotation）。构造校验形状/有限性/正交性/`det=+1`，齐次矩阵校验底行 `[0,0,0,1]`。
- 单点与批量：点/向量接口接受 `(3,)` 或 `(...,3)`；NumPy 后端新接口默认 float64 高精度，PyTorch 张量输入保留 dtype/device（可微路径保持 float32 CPU 操作顺序）；不静默改变 dtype。旋转往返用旋转矩阵/角距离验证，不要求轴角向量逐元素相同。

## 相机转换与图像坐标

- 相机系 → 像素：`X_cam = R @ X + t`，`u = (K @ X_cam)[0] / depth`, `v = (K @ X_cam)[1] / depth`，`depth = X_cam[2]` 为光轴 Z 深度；正深度且大于 near clip 有效。
- 反投影/射线：`local = solve(K, [u,v,1])`，单位射线方向 `R.T @ local` 归一化，原点为相机中心 `C = -R.T @ t`；使用 Z 深度或欧氏射线距离需显式 `depth_kind`，不得混用。
- 裁剪/缩放：`K_new = A @ K_original`，`A = [[sx,0,-sx*left],[0,sy,-sy*top],[0,0,1]]`（先裁剪后缩放）；像素原图像素与裁剪后像素双向映射使用同一 A；像素原点/中心约定与 PIL 裁剪/OpenCV 像素坐标一致；expanded 固定椅子工作区域裁剪是该模型专用策略，不是通用相机数学。
- 家具/世界系配准：`X_world = R_wf @ X_furniture + t_wf`，`X_camera = R_cw @ X_world + t_cw`，则 `R_cf = R_cw @ R_wf`、`t_cf = R_cw @ t_wf + t_cw`；相机模型显式记录 `input_frame`，已在家具系的相机不得重复配准。

## 单位与约定

| 量 | 规范单位 | 说明 |
| --- | --- | --- |
| 长度（几何/平移/间隙/碰撞容差） | 米（m） | 报告显式换算毫米（mm）；阈值字段注明米/毫米 |
| 旋转（姿态、轴角、矩阵） | 弧度（rad） | 轴角为 native XYZ 局部轴角；报告显式换算度（°） |
| 图像坐标/焦距/主点 | 像素（px） | 归一化图像坐标（像素/宽高）仅用于模型张量与部分损失 |
| 时间 | 秒（s） | 毫秒字段使用 `_ms` |
| 质量/力/摩擦 | 未统一 | L5 静力为历史源码对照，静力验收留待 R4 后续专项 |

## R4-A 后差异与边界

| 项目 | 当前状态 |
| --- | --- |
| 原生轴角/旋转 | `core.rotations` 提供轴角↔矩阵、四元数↔矩阵、组合/误差，支持 NumPy/PyTorch；原 `axis_angle_to_matrix` 可微路径操作顺序与数值保留 |
| 刚体变换/坐标类型 | `core.transforms.RigidTransform` 与 `core.coordinates` 已统一并实际被 `human.body`、`camera` 使用 |
| 相机模型/投影/反投影/裁剪 | `camera.model`/`calibration`/`rays`/`crop` 公共接口已接入 expanded 运行时；历史/冻结 `code/azimuth`、Unified `_core`、Blender 脚本保持只读 |
| 地面基准 | 当前椅子 `floor_z=-0.45 m` 是资产属性；其他家具/历史 L5 地面 0 的差异登记待后续统一，不硬编码为公共常量 |
| 世界系/配准 | 新 CameraModel 支持输入坐标系与 world→furniture 显式配准；expanded 默认家具系输入未切换，Unified 冻结实现不变 |
| 三角化 | 属 `reconstruction`，R4-A 不修改算法；新相机接口可提供旧三角化所需内参/外参及射线参数 |

## 所有者与回归

- 唯一权威定义：本页；`core` 拥有坐标/单位/刚体变换/旋转类型，`camera` 拥有相机模型/投影/反投影/射线/裁剪，`human` 拥有 SMPL-X 前向与原生轴序，`furniture` 拥有家具资产基准系定义，`verification` 独立度量。
- R4-A 回归：`tests/contracts/test_core_camera_r4a.py`、独立 `synth_001` 80 条 Blender 投影验证（float64 <0.001 px、float32 <0.01 px）、原 expanded A/B/C 八例最终/中间阶段 `max_abs_diff=0`；见 R4-A 本地审计记录与 `docs/migration/r4_core_interfaces.md`。
