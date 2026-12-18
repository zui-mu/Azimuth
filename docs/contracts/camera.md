# 相机契约

本页定义相机模型、输入结构、投影与标定校验。坐标系与单位引用 [坐标契约](coordinates.md)。相机投影/反投影/射线/裁剪属于 `camera`；多视图三角化与姿态求解属于 `reconstruction`。R4-A 已建立公共 `CameraModel`/严格与历史兼容标定层/投影反投影/射线/裁剪接口并实际接入 `src/azimuth` expanded 路径。

## 相机模型（R4-A 公共接口）

- `azimuth.camera.model.CameraModel(camera_id, width, height, K, R, t, distortion=None, image=None, input_frame="furniture")`
  - 公式：`X_camera = R @ X_input + t`（列向量语义；批量行向量实现使用转置并以成对测试验证）；`t` 是外参平移项 shape `(3,)`，**不是相机位置**；相机中心 `C = -R.T @ t`。历史合同文字中的“3×1”已纠正，实际记录与严格接口均为 `(3,)`；旧 3×1 不接受为新严格形状。
  - `K`：3×3 有限矩阵，像素单位；`fx=K[0,0]>0`、`fy=K[1,1]>0`、`K[2]≈(0,0,1)`、`|K[1,0]|≤1e-8`；**通用数学相机允许非零斜切 `K[0,1]`** 并在投影/反投影/射线中完整使用。神经网络 16 维特征只能表达 `fx/w,fy/h,cx/w,cy/h`，严格特征构建拒绝不可表达的斜切/畸变，不静默丢弃。
  - `R`：3×3 proper rotation（`R Rᵀ=I`、`det=+1`、有限）；`t` 3 元有限。
  - `distortion`：5 元有限向量；针孔 `CameraModel` 对非零畸变显式拒绝；历史兼容 `validate_camera` 保留仅形状/有限性检查并由图像读取阶段拒绝非零畸变的旧行为（官方默认输入接受范围不改）。
  - `image` 必须是 POSIX 相对路径（如 `images/<id>.png`）：禁止反斜杠、绝对路径、盘符/冒号、UNC、空段、`.` 与 `..`；实际消费入口拒绝符号链接/junction、case 根或 `cameras.json` 重定向以及案例目录外图片。`input_frame` 为可选/显式字段，支持 `native/furniture/world/camera_opencv` 之一；序列化 `to_record()` 写入并保留 `input_frame`，`camera_from_record`/`load_camera_records` 保留显式声明；缺少该字段的历史 `cameras.json` 默认 `furniture`；非法、空值或不支持值在 strict/legacy 校验与直接构造中拒绝，不得静默回退。`resize_camera_model` 保持 `input_frame`；`register_camera` 仅接受 `world` 相机并输出 `furniture`，家具系相机重复配准拒绝。`load_case_cameras`、`camera_vector`、`calibrated_crop`/`crop_for_camera` 等 expanded 家具系适配器显式要求 `input_frame=furniture`（历史缺省字段仍兼容），世界系记录不得绕过配准。通用相机模型不强制恰好三台相机；expanded 三视角属于模型输入契约。
- R4-A.1 数值夹具：`K` 的 fx=fy=100 px、cx=cy=50 px、`R=I`、`t=0`，家具相对世界沿 X 平移 1 m，家具点 `[0,0,5]` 正确配准后像素 `[70,50]`；跳过配准为 `[50,50]`（已由测试捕获）。
- 投影：
  - `project_pixels(points, near_clip=0.0) -> (pixels, depth_z, valid)`：输入 `(...,3)`，输出像素 `(...,2)` 原图像素、光轴 Z 深度 `(...,)` 与有效掩码。R4-A.1 契约：`near_clip` 必须为有限、非负的标量（拒绝 bool、负值、NaN/±Inf、数组/字符串/None 等非标量或非法形状）；有效必须同时满足相机坐标有限、`depth_z > 0`、`depth_z > near_clip` 且最终投影像素有限；零/负/非有限/恰好近平面点无效（像素 NaN，valid=False）。Torch `project_pixels_torch` 使用同一验证与有效性语义，支持标量/批量/混合有效无效点；有效点梯度有限，无效点不污染有效点损失/梯度。历史兼容 `project_joints` 保持原 float32 `safe_depth` 行为与可微操作顺序不变。
  - `project_normalized(points) -> (normalized, depth_z, valid)`：`normalized = pixels / [width,height]`，左上原点，x 右/y 下，不是 [-1,1]；模型 resize 后的 `[192,144]` 归一化图像误差缩放规则保持原样；继承 `project_pixels` 的 near_clip/深度/有限像素规则。
- 反投影/射线：
  - `rays.ray_from_pixel(camera, pixel) -> (origin, direction)`：origin 为输入系相机中心；`local=solve(K,[u,v,1])`，方向 `R.T @ local` 归一化；奇异 K/退化像素拒绝。
  - `backproject_pixel(camera, pixel, depth, depth_kind="z"|"range")`：`z` 使用光轴深度 `local*depth`；`range` 使用单位射线乘欧氏距离；depth 必须有限正数；恢复点验证位于射线上并能用正确深度恢复原三维点。
- 标定输入校验（`camera.calibration`）：
  - `validate_calibration_record(record, strict=False/True, allow_skew=..., allow_distortion=...)`：legacy 模式保持历史 `validate_camera` 的错误消息/字段接受范围（不关闭实际图片校验）；strict 模式要求完整字段、唯一 ID/合法图像引用、有限值、positive 焦距、proper rotation、非零畸变拒绝（可按参数允许）、K 斜切策略显式。图像路径字段在所有实际消费边界统一验证。
  - `validate_calibrated_image(folder, record, image_directory=None)`：校验相对路径 containment、无链接/junction/重定向、PNG 可解码、实际宽高匹配，返回解析图片路径；不替代联合身份快照。
  - **单视图联合身份（R4-B.6.1）**：`CalibratedImage` 是由可信 `camera` 加载器创建的不可变联合快照，覆盖相机 `id`、规范化 case root 与 POSIX 相对图片路径、原始文件与解码 RGB 内容哈希、实际宽高/PNG 格式、`K/R/t/distortion/input_frame` 及可 JSON 规范化的额外记录字段。数值按已验证的有限 float64 精确值规范化（不通过舍入掩盖不同标定；`-0.0` 可归一为等价 `0.0`）；缺失 `distortion` 规范化为五个零并与显式全零等价；缺失 `input_frame` 规范化为 `furniture` 并与显式 `furniture` 等价；非零畸变/其他合法帧保留在身份中并由消费入口拒绝。分别记录标定摘要与含图像内容的联合身份摘要；路径身份与内容身份分离。快照不保留外部 dict/list/NumPy 引用，修改原记录或其嵌套 K/R/t、额外字段后旧快照比对拒绝。构造器只接受可信加载器内部签发，外部手工构造（即使自带自洽 RGB 哈希）被拒绝；不依赖布尔 `validated` 标志。
  - **视图集合与 loading（R4-B.6.1）**：`CalibratedViewSet` 为加载器签发的不可变有序视图集合，含 case root、逐视图联合身份和显式集合身份。`load_calibrated_view_set(folder, records, ...)` / `load_camera_records(..., return_views=True)` 支持通用多视角（任意合法相机数量/顺序；显式重新排序或子集通过新加载产生新的集合身份）；`load_camera_records` 保持通用顺序/显式 `camera_ids`/排序选项，每张图片只读取解码一次，`check_images=False` 拒绝关闭安全校验。`load_case_cameras(folder)` 保留历史兼容（恰好 3 个唯一相机按 id 排序、缺少 `distortion`/`input_frame` 兼容、合法嵌套目录、16 维特征/裁剪数值及原记录字段）并返回记录；`load_case_camera_bundle(folder)` 返回扩展加载器校验后的 `CalibratedViewSet`。`validate_calibrated_images_bindings(folder, records, images, ...)` 只接受可信加载器签发的视图集合，校验 case root/集合身份/逐视图完整身份与记录规范化字段一致、唯一 ID/图像绑定，可选数量/排序/furniture/rectified 约束；`validate_expanded_camera_view_set` 统一要求恰好三相机、唯一 ID/图像、按 id 排序、furniture frame、零畸变与联合一致。`frames`/`observations` 只接受该可信视图集合（或未提供时从 records 新建通用快照），拒绝裸 tuple/list 与伪造内容对象；`perception` 只做张量化/裁剪/观测。`predict_case(case_bundle=...)`/`encode_tokens` 的 `case_bundle`/`images` 只接受 loader 签发的 `CalibratedViewSet`，不保留任意 tuple/list 注入；expanded 入口在图片张量化/裁剪、locator forward、decode、refine、export 之前统一拒绝数量/排序/frame/畸变/身份错误，`run_expanded` 在读资产/构建模型前验证并沿调用链复用同一次读图/解码。合法重新标定通过修改磁盘 `cameras.json` 并重新调用 loader（新快照/新集合身份）完成；旧快照仍作为历史快照保留，旧快照与新记录混用、不同案例快照混用均拒绝；内容/标定摘要只能证明身份一致，不能证明原始物理标定正确。`perception` 不反向被 `camera` 依赖。
  - `normalized_camera_feature(record, strict=False)`：16 维 float32 `[R row-major 9, t 3, fx/w, fy/h, cx/w, cy/h]`；legacy `camera_vector` 字节与 R3-C/D 完全一致；strict 模式要求 `|K[0,1]|≤1e-6` 且零畸变，拒绝静默丢弃不可表示参数。
  - `look_at_camera(...)`：新建安全 look_at，position≈aim 拒绝；forward 与 up 平行/近共线时按确定性备用轴选择，不产生 NaN；单位正交 proper R；旧只读 `code/azimuth/geometry.py::look_at` 保留。
  - `register_camera(camera_world, world_from_furniture)`：仅接受 `input_frame=world` 的 `CameraModel`；`R_cf=R_cw@R_wf`、`t_cf=R_cw@t_wf+t_cw`，返回 `input_frame=furniture`；已在家具系的相机重复配准显式拒绝。
- 裁剪/缩放（`camera.crop`）：
  - 通用 `image_transform_matrix(bounds, scale)`、`crop_intrinsics(K, bounds, scale)`（`K_new=A@K`）、`pixel_to_cropped`/`cropped_to_pixel`、`transformed_size`、`resize_camera_model`、`pixel_bounds_from_projected`；像素原点/中心与 PIL crop/OpenCV 约定一致；支持裁剪、非等比例缩放、裁剪加缩放与像素双向映射。R4-A.1 明确裁剪边界是整数像素：在任何截断前验证原始输入，接受 Python `int` 与 NumPy 整数，拒绝 bool、全部浮点值（包括数值为整数的 `1.0`；现有调用者均传整数）、NaN/Inf、非法结构与宽高非正区域；`scale` 必须为长度 2 的有限正数值对（拒绝 bool/非法长度）；全部上述接口共用验证。允许图像边界外整数裁剪/padding 的既有用途不变。
  - `EXPANDED_LOWER_CROP_POLICY = "expanded_fixed_chair_leg_work_volume"` 明确登记 `crop_for_camera` 的固定椅子下肢工作区域 `[-.32,.32]×[-.06,.73]×[-.46,.08]` 是 expanded 专用策略，不是通用相机数学；`crop_for_camera`/`calibrated_crop` 输出与原实现逐字节一致。原 `perception.images` LANCZOS 192×144/256×192 等 resize 与归一化规则未改变。

## 输入结构（当前案例格式与兼容差异）

既有案例（如 `data/cases/synth_001` 与三图研究）的 `cameras.json` 是记录列表；每条记录字段：
- `id`：相机唯一 ID（同组不可重复；expanded 三图恰 3 个不同 ID）；
- `image`：相对路径（如 `images/<id>.png`，禁止反斜杠/绝对/逃逸/链接）；
- `width`、`height`：正整数尺寸；
- `K`：3×3 针孔内参（像素单位，`K[2]=(0,0,1)`，`K[1,0]≈0`；通用相机允许斜切，16 维模型特征严格模式要求 `|K[0,1]|≤1e-6`）；
- `R`：3×3 proper rotation；`t`：3 元平移；
- `distortion`：5 元向量；严格针孔拒绝非零畸变，历史兼容路径形状/有限性后由图像读取拒绝。

## 几何约定与顺序

- 相机系 → 像素：`X_cam=R@X+t`；像素 `u=(K@X_cam)[0]/Z`, `v=(K@X_cam)[1]/Z`，仅有限正深度有效；归一化坐标 `pixel/[width,height]`。
- 反投影/射线：`local=solve(K,[u,v,1])`，单位方向 `R.T@local`，原点 `-R.T@t`；Z 与 range 显式分开。
- 相机顺序是契约：严格通用加载默认保留 JSON 顺序，支持显式唯一 ID 顺序或排序选项；历史 expanded `load_case_cameras` 保持按 `id` 排序；Unified 支持显式顺序或默认排序；不得静默改变视角语义。
- 相机记录与图像联合身份绑定：`load_camera_records`（generic 多视角）、`load_calibrated_view_set`、`load_case_cameras`、`load_case_camera_bundle`、`validate_calibrated_image`、`validate_calibrated_images_bindings`、`validate_expanded_camera_view_set`、`frames`、`observations`、`encode_tokens`、`predict_case`、新 CLI 与 legacy 包装均验证相对路径 containment、无链接/junction/重定向、PNG 格式、实际宽高、唯一相机 ID/唯一图像绑定，并拒绝目录穿越、绝对/盘符/UNC/反斜杠路径、缺失或损坏图像；合法历史 expanded 三视角/缺失 distortion/嵌套相对目录保留。可信 `CalibratedImage`/`CalibratedViewSet` 联合覆盖相机记录与图像内容身份；generic 接口不写死三相机，expanded 专用验证在消费前强制三视角/按 id 排序/furniture/零畸变。`camera` 负责记录/图像联合身份与可信快照，`perception` 消费并做张量化/裁剪；不允许 `camera` 反向依赖 `perception`。

## 模型张量相机特征（Unified v1 / Refiner / expanded）

- 三图模型使用 `float32[3,16]` 相机特征，每行 `camera_vector(record)`：`R` 9 值（row-major）、`t` 3 值、归一化内参 `fx/w,fy/h,cx/w,cy/h`。
- 冻结文件夹入口要求 `|K[0,1]|≤1e-6` 并与缓存身份绑定；新严格接口显式拒绝不可表达斜切/畸变，历史 16 维输出字节不变。
- 世界/furniture 配准相机：`R_cf=R_cw@R_wf`，`t_cf=R_cw@t_wf+t_cw`；`CameraModel.input_frame` 区分 world/furniture，防止重复注册。

## 相机规划 / 渲染元数据（适配器边界）

相机规划、Blender/视频捕获与渲染由 `adapters` 产生；适配器导出本契约所需记录及帧时钟/原始哈希，不得把 `bpy`/外部渲染带入 `camera`。只读 `code/blender/render_case.py` 与 `synth_001` 是独立验证夹具来源，不重新渲染。

## 所有者与回归

- 所有者：`camera` 拥有相机模型/投影/反投影/射线/裁剪/标定合法性；`core` 拥有坐标/旋转/刚体变换；`reconstruction` 拥有三角化与观测校准；`adapters` 拥有外部场景相机导出。
- 回归：`tests/contracts/test_core_camera_r4a.py`（19 项，R4-A）、`tests/contracts/test_camera_r4a1.py`（7 项，R4-A.1：input_frame 序列化/传播/配准夹具、near_clip/深度 NumPy+Torch 及梯度、裁剪整数边界）、`tests/contracts/test_camera_image_boundary_r4b5.py`（R4-B.5 相机图片路径/身份/格式/尺寸/链接/junction/重复绑定/直调绕过/记录变更/CLI+legacy 正负控）与 `tests/contracts/test_camera_identity_binding_r4b61.py`（R4-B.6.1 联合身份/缺失字段规范/深复制/通用多视角/显式重标定/旧新混用/伪造内容/expanded 集合/调用次数/原八例）覆盖投影/反投影/射线/Z-vs-range/像素归一化/裁剪缩放/斜切/畸变/严格与历史加载/顺序/图像绑定/退化 look_at/世界配准/非法输入；独立 `synth_001` 4 相机×20 点=80 条 Blender 投影 float64 误差 <0.001 px、float32 批量 <0.01 px、逆投影/射线/中心一致；R4-A 原归档两种反投影误差均保留：自身投影像素做投影-反投影往返最大 `5.0976337073895364e-08 m`，Blender 独立参考像素 + 真实 Z 深度反投影最大 `1.2953609535788686e-07 m`（不修改历史归档）；R4-A/R4-A.1 expanded A/B/C 八例最终与中间阶段 `max_abs_diff=0`；`scripts/check_architecture.py` 检查 `camera` 不依赖 human/reconstruction/训练/评分/Blender/历史源码并确认实际接入路径。
