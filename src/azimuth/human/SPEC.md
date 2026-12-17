---
id: azimuth/human
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/human/, src/azimuth/human/README.md, src/azimuth/human/SPEC.md]
---

# `human` 模块规范（R4-B / R4-B.1）

父级导航见 [src/azimuth SPEC](../SPEC.md)；唯一权威人体契约见 [SMPL-X 契约](../../../docs/contracts/smplx.md)，坐标/单位见 [坐标契约](../../../docs/contracts/coordinates.md)。

## 职责（Responsibility）

统一中性 SMPL-X 模板加载/结构校验/身份记录、55 关节骨架与索引域、原生姿态与 13 字段序列化/69 维 packed 编解码、FK/pose blendshape/LBS 可微前向、人体区域注册与已核实代表点；保留 `BodyModel`/`load_pose`/`save_pose` 与既有 buffers/state_dict/数值路径，为 expanded 运行时和 E1 Blender 回读提供公共接口。不负责姿态求解/优化、训练、Blender `bpy` 执行或验收阈值。

## 对外公开入口（Public Surface）

- `human.model`：`SMPLXTemplate`、`TemplateIdentity`、`load_template(path, expected_sha256=None)`、`validate_template_arrays`；固定 10475 顶点/20908 面/55 关节/486 姿态特征。
- `human.skeleton`：`JOINT_NAMES`、`JOINT_INDEX`、`JOINT_GROUPS`、`SIDES`、`SKELETON_PARENT_INDICES`/`NAMES`、`Skeleton`、`validate_joint_index`/`vertex_index`/`face_index`/`index_domain`、`validate_parent_indices`、`validate_kintree_table`、显式域标签 `JOINT_DOMAIN`/`VERTEX_DOMAIN`/`FACE_DOMAIN` 与 1D 集合校验 `validate_joint_indices`/`validate_vertex_indices`/`validate_face_indices`。
- `human.pose`：`BodyPose`、`POSE_SLICES`、`NPZ_FIELDS`、`split_sections`/`merge_sections`、`pack_pose`/`unpack_pose`（要求显式 `fixed_pose`）、`validate_pose`/`validate_translation`。
- `human.serialization`：`PoseArchive`、`load_pose_archive`、`save_pose_archive`、`load_pose`、`save_pose`、`unpack_packed_pose`、`pack_full_pose`；13 字段严格保留，`use_pca=False`、`flat_hand_mean=True`。
- `human.kinematics`：`local_rotations`、`forward_skeleton`、`forward_batch`；`human.skinning`：`pose_feature`、`skin_vertices`（pose blendshape+LBS）。
- `human.body`：兼容公开入口 `BodyModel(model_path, *, expected_sha256=None)`（`forward`/`forward_batch`/`skeleton`/`template_identity`）、`load_pose`、`save_pose`、`JOINT_INDEX`/`POSE_SLICES`/`MODEL_TO_CHAIR`/`axis_angle_to_matrix`。
- `human.regions`：`body_regions`、`region_registry`、`REGION_DEFINITION`/`REGION_POLICY`；`human.landmarks`：`JOINT_LANDMARKS`、`verified_region_landmarks`、`LANDMARK_STATUS`；手掌顶点明确 `pending_verification`。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`core`（坐标/旋转/常量和公共数学）、标准库、NumPy、PyTorch/NumPy NPZ；只读取显式模板路径。
- 禁止：`camera`、`perception`、`reconstruction`、`interaction`、`refinement`、`verification`、`generation`、`training`、`experiments`、`adapters`、`pipeline`、`cli`、历史 `outputs` 或评分模块；不得导入 `bpy`，不训练/优化姿态，不定义验收阈值。

## 数据契约与不变量（Data Contract & Invariants）

- 模板：SHA-256 `376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992`，10475 顶点/20908 面/55 关节；`betas=0`、`expression=0`、`uniform_scale=1.0`；`v_template`/`J_regressor`/`weights`/`posedirs`/`kintree_table`/`hands_meanl/r`/`f` 形状/dtype/有限性/索引/父子/权重归一化校验；完整 `kintree_table` 校验根哨兵（真实模板 `4294967295`，接受有符号 `-1`/无符号最大值等合法表示）、子编号严格 `0..54` 唯一有序、父节点在子节点之前且禁止自环/重复/布尔父索引；`RuntimeAssets` 负责 manifest/hash，`human.model` 可接收调用方显式 `expected_sha256` 核对。
- 输入与索引域：公共消费入口在实际索引前校验；`BodyModel.forward`/`skinning.skin_vertices` 仅接受 1D 整数 `vertex_indices`（拒绝负索引、越界、bool、浮点、标量/2D 等非法形状；合法顺序/重复/空集合保持兼容），`54` 仍是合法顶点也仍是合法关节，跨域只经显式域标签/转换，不靠禁止小编号顶点；姿态/根平移及批量输入要求 shape/dtype/device 合法且有限，NaN/Inf 在计算前拒绝；`load_pose_archive(require_fields=True/False)` 有明确布尔语义（严格 13 字段/异常字段拒绝；`False` 为显式放宽核心姿态字段读取并记录 `missing_fields`），非法参数拒绝。
- 姿态/单位：`pose[55,3]` 原生弧度轴角，`translation[3]` 原生平移；NPZ `transl[1,3]`；`MODEL_TO_CHAIR` 仅应用一次；原生根平移与家具骨盆位置明确区分。
- 手部：实际与历史输出 `use_pca=False`、`flat_hand_mean=True`（文档勘误）；literal hand axis-angle；`BodyModel.hand_mean` buffer 保留但不额外叠加；恢复 69 维 packed 必须显式 `fixed_pose`。
- 前向/梯度：`BodyModel.forward` 返回家具系米制 `(vertices, joints)`，`mesh=False`/`vertex_indices`/批量语义明确；Torch float32 冻结路径逐字节等价，局部子集与完整同索引误差保留既有 ~6e-8 m 量级；梯度有限且形状正确。
- 验收：`tests/contracts/test_human_r4b.py`（7 项，清理全部 `if False` 死分支）与 `tests/contracts/test_human_r4b1.py`（6 项 R4-B.1 修复/负控），以及独立 `human_contract_matrix.csv`/`forward_equivalence.csv`/`gradient_equivalence.csv`/`serialization_equivalence.csv`/`blender_roundtrip`；A/B/C expanded 八例与冻结 C0 最终/中间 `max_abs_diff=0`；R4-B.1 审计另保存 `index_domain_negative_controls.json`、`skeleton_structure_negative_controls.json`、`hand_pose_diversity.json`、`terminal_joint_skinning.json`、`human_gradient_equivalence.csv`。

## 关键取舍与已知边界（Decisions & Known Limits）

R4-B.1 只做人体索引/骨架/有限性、Blender 资产身份/来源清单与末端手指验收，不改碰撞/物理验收阈值或 R1 历史数字；R1-A 的 599 个未分配三角面属于**人体区域划分与自交覆盖**问题，37 个注册区域对与头部覆盖属于**独立物理验证**，家具 CAD 有限表面留给 R4-C，人体-家具接触语义/承重/虚拟邻近/静力留给后续专项；手/掌顶点核验仍 `pending_verification`，本轮手势 Blender 编辑仅覆盖登记的可编辑骨骼 `elbow.L`/`index3.L`/`index3.R`（动态 corrective 注册含 `index1.L`），不声称覆盖全部手指、全部骨骼或掌面接触。见 [ADR-003](../../../docs/decisions/ADR-003-human-smplx-interface.md)、[SMPL-X 契约](../../../docs/contracts/smplx.md) 与 [R4 计划](../../../docs/migration/r4_core_interfaces.md)。
