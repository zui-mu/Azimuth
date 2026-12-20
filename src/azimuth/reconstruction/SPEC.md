---
id: azimuth/reconstruction
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/reconstruction/, src/azimuth/reconstruction/README.md, src/azimuth/reconstruction/SPEC.md]
---

# `reconstruction` 模块规范（R3-C）

父级导航见 [src/azimuth SPEC](../SPEC.md)；姿态/网格契约见 [SMPL-X 契约](../../../docs/contracts/smplx.md)。

## 职责（Responsibility）

定义冻结 `FullBodyNet`（输入 2384、输出 69，10 个参数张量、原层名/state_dict）与 `pose_codec::unpack_pose`/`decoding::decode`；R3-C 的 `model_loading.py` 对已核验的 expanded 完整 checkpoint 做严格结构验证并一次加载构造网络，取消 geometry_weights 加载。只接受已核验冻结 `expanded` 选择。

## 对外公开入口（Public Surface）

- `azimuth.reconstruction.full_body_net.FullBodyNet(input_features=...)` 与 `forward(tokens)`。
- `azimuth.reconstruction.decoding.decode(model, tokens, normal)`：返回 `(q, t, raw)`。
- `azimuth.reconstruction.pose_codec.unpack_pose`。
- `azimuth.reconstruction.model_loading.validate_expanded_checkpoint(checkpoint, *, expected_step)`、`load_expanded_checkpoint(*, training_manifest_path, weights_path, geometry_decision_path, geometry_training_path, encoder_path, lower_encoder_path)`。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：观测链可使用 `camera`、`perception`、`human` 公共接口，另允许 `core`、标准库、NumPy、PyTorch；只读显式传入 checkpoint/元数据路径；不依赖其他业务模块内部。
- 禁止：`refinement`、`verification`、`generation`、`training`、`experiments`、历史 `outputs`、评分标签；不读取参考姿态/参考网格，不导入训练包或假设旧目录布局。

## 数据契约与不变量（Data Contract & Invariants）

- Checkpoint 顶层必须含 `state`/`normal`/`input_features`/`step`；`input_features` 必须为 int 2384；`step` 必须与 expanded training manifest `selected_fast.step`（600）一致；`state` 的 10 个键、shape、dtype（float32 CPU）、有限值必须与 `FullBodyNet(2384).state_dict()` 完全一致；`load_state_dict(strict=True)` 无 missing/unexpected，全部参数恢复精确一致；`eval()` 生效、CPU float32、输出维度 69。
- `normal` 必须恰好包含 `fixed[55,3]`、`mean[69]`、`scale[69]`，全部 float32 CPU 有限值；`mean/scale/fixed` 与 geometry checkpoint 原始字节相同（SHA-256 分别 `7aaa1a9d…d7b3f`、`79d7d0f1…5bf082`、`53042164…7c0c3e`），实际 decode 使用值严格一致。
- 元数据绑定：expanded weights SHA-256 必须匹配 expanded training manifest；`geometry_decision.selected == geometry`；geometry training 历史 `weights_sha256` 保留为 `cea3bce8…b29f31` 血缘记录；geometry decision/training 的 weights/encoder/lower 字段一致；upper/lower encoder 实际文件 SHA-256 必须匹配 geometry training manifest。
- 加载计数：最终路径每 run 1 次 `torch.load` 仅加载 expanded checkpoint；`FullBodyNet` 构造 1 次、forward 1 次；不加载 geometry weights。
- 验收：C4/C5/C6 8/8 语义阶段 `checkpoint_normal_metadata`、`normal_parameters_actual_decode`、`full_body_forward_raw`、`decode_initial_q_t_raw` 全精确；负例覆盖 input_features、normal 缺失/形状/非有限、state_dict 缺失/多余、encoder 互换与元数据绑定。

## 关键取舍与已知边界（Decisions & Known Limits）

C4 直接构造替代 C0/C1–C3 的 geometry 权重双加载，仅在冻结 `expanded` 选择下启用；其他选择模式明确拒绝，不静默回退旧路径。见 [R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。

### R4-D.1 诊断入口

landmarks.mapping 复用 human 原生索引。observations.Observations 绑定独立校准坐标和可靠度。triangulation.triangulate 要求显式 profile，保持配对次序和历史状态。Unified 只登记身份。见[观测契约](../../../docs/contracts/observation.md)。

### R4-D.2

g1 负责骨架初始化与图像拟合，contour 负责原 CAD 深度可见性与轮廓损失，calibrator 执行 CP2 和 Tier 1，research_pose.solve 管理单案例复用与候选选择。允许冻结 CPU 轮廓和旋转运算使用 OpenCV，线程数固定为 2。

### R4-D.3

landmarks.require_body12 为 G1 targets、CP2 特征与预测应用、留一、支持保护和 research_pose.solve 的共同入口检查。通用三角化不要求 Pilot 点序。
