---
id: azimuth/perception
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/perception/, src/azimuth/perception/README.md, src/azimuth/perception/SPEC.md]
---

# `perception` 模块规范（R3-C / R4-B.5 / R4-B.6.1）

父级导航见 [src/azimuth SPEC](../SPEC.md)；输入观测契约见 [观测契约](../../../docs/contracts/observation.md)。

## 职责（Responsibility）

读取三张标定 RGB 图像，生成图像张量、归一化输入、上半身编码器 tokens、下半身裁剪与编码 tokens。`upper_body_net.py` 保持冻结 `UpperBodyNet`/`decode_pixels`；`lower_body.py::encode_lower` 构造原 lower locator 并通过显式 lower encoder 权重完成编码。`arm_pose.py` 与 `locators.py::load_pose_weights` 仅为历史兼容定义保留，R3-C 优化 expanded 路径不构造、不加载、不 forward `ArmPoseFusion`。

## 对外公开入口（Public Surface）

- `azimuth.perception.images`：`frames(folder, records, *, images=None)`、`image_tensor`、`observations(folder, records, *, images=None)`、`normalize(images)`。`frames`/`observations` 在未提供视图集合时从当前 records 经 `camera.calibration.load_calibrated_view_set` 新建通用联合快照（读取/解码一次）；传入 `images` 时只接受 loader 签发 `CalibratedViewSet`，通过 `validate_calibrated_images_bindings` 校验完整联合身份/集合身份，拒绝记录修改、旧新/跨案例混用、裸 tuple/list 与伪造内容，不依赖布尔标记且不重复打开原图片；`observations` 仍强制合法家具系裁剪。expanded 三视角/排序/畸变约束不在通用感知函数硬编码，由 pipeline 的 expanded validator 在调用前统一执行。
- `azimuth.perception.upper_body_net`：`UpperBodyNet`、`decode_pixels`、`expectation_pixels`、`JOINT_NAMES`。
- `azimuth.perception.locators`：`load_locator(path, device)`（冻结校验 `joint_names` / `IMAGE_SIZE`）；`load_pose_weights` 兼容定义不进入优化路径。
- `azimuth.perception.lower_body`：`lower_locator`、`encode_lower(pictures, camera, lower_encoder_path)`。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`core`、`camera`、标准库、NumPy、PyTorch、PIL；权重仅由显式路径加载并由 `adapters.assets` 校验；R4-A 图像观测/下肢裁剪通过 `camera` 公共 `crop_for_camera`/`calibrated_crop` 路径（expanded 固定椅子工作区域策略明确登记）。
- 禁止：`reconstruction`、`interaction`、`refinement`、`verification`、`generation`、`training`、`experiments`、历史 `outputs`、评分标签/参考姿态；不得导入训练/旧 `code/azimuth`。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：`cameras.json` 与目录内三张 RGB 图像；图像尺寸/相机身份必须匹配。输入张量 `uint8` `[3,3,144,192]`；归一化后 float32 CPU 分量 `(x/127.5 - 1)`；不得使用自动修改的尺寸/裁剪坐标。
- 输出：`encode_tokens` 拼接的 float32 CPU tokens（总 2384 维 = upper 1186 + lower 1198）；upper/lower `maps`、`confidence`、`visual`、`camera`、`crop_camera`、`encode_lower` ret 的 dtype/shape/bytes 必须与冻结 C0 一致。
- 模型/加载不变量：优化路径仅执行 2 次 `UpperBodyNet` 构造与 2 次 forward（upper_encoder + lower locator），`ArmPoseFusion` 构造/forward 均为 0；upper_encoder、lower_encoder 各 1 次 `torch.load`；`requires_grad_(False)` / `eval()` 状态保持；不保留无用的随机初始化消费要求但必须证明后续计算 RNG 稳定且输出精确。
- 验收：R3-C C0–C6/迁移组 8/8 中间阶段 `visual/maps/confidence/camera/upper/lower/crop_camera/encode_lower/merged_tokens` 字节级一致；负例中 encoder 互换/权重缺失/篡改被拒绝。

## 关键取舍与已知边界（Decisions & Known Limits）

已消融丢弃的 upper locator 与 stage4 ArmPoseFusion 初始化/加载（C2/C3/C5/C6），保留类定义作历史/兼容资料但不构成运行依赖；真实案例未覆盖的新检测模型不在本轮。见 [R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。

### R4-D.1 诊断入口

observations.RawObservations 绑定加载器签发的图像和相机、点序、检测来源、缺测原因与独立可见性证据。原数组按字节快照。见[观测契约](../../../docs/contracts/observation.md)。

### R4-D.2

RawObservations 保存原图与工作内参，逐视图核对 H 与原图 K，像素域和工作标定进入身份。
