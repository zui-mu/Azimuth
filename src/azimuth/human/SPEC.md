---
id: azimuth/human
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/human/, src/azimuth/human/README.md, src/azimuth/human/SPEC.md]
---

# `human` 模块规范（R4-B / R4-B.1 / R4-B.2.1 / R4-B.3 / R4-B.5）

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
- 前向/梯度：`BodyModel.forward` 返回家具系米制 `(vertices, joints)`，`mesh=False`/`vertex_indices`/批量语义明确；Torch float32 冻结路径逐字节等价，局部子集与完整同索引误差保留既有 ~6e-8 m 量级；梯度有限且形状正确。R4-B.2.1 以测试侧 `BodyModel.double()` 完整双精度路径（模型 buffer、姿态、旋转、蒙皮与输出均为 float64）核对末端手指皮肤梯度：E1_reference 与 R4B_target 的关节 25/27/42、三轴角分量、非手部 knee.L 对照、根平移对照及关节中心不动但皮肤移动均与中心有限差分一致；双精度主判据最大绝对误差约 3.1e-10（步长 1e-4），float32 仅作生产路径诊断且不得替代双精度验证。R4-B.3 将公开测试夹具改为确定性合成姿态（逻辑 ID/仓库相对路径/哈希/许可依据，无本机路径、无历史真实姿态、无许可模板或网格），并新增夹具清单/原始 shape/dtype/有限性/左右手与平移/pickle 拒绝负控；原始两份真实姿态仅保留在本地受保护审计目录，经显式 `AZIMUTH_HUMAN_GRADIENT_REAL_MANIFEST` 单独执行补充回归并与公开合成回归分别报告，不虚构等价。双精度向量指标均来自同一标量损失，有限差分记录名义步长、实际扰动值/有效步长及舍入/坍缩诊断；R4-B.5 修正 R4-B.4 发现的梯度报告勘误：R4-B.3 报告原称 prediction detach 时有限差分同时为零有误，实测 autograd=None、有限差分有限且非零，validator 正确识别 `missing_gradient`；长期测试显式断言 self-target 两者为零、prediction detach autograd 缺失且 FD 范数显著非零并与连通前向 FD 一致、target detach 有效。测试运行保存并恢复 `sys.path`、项目 `azimuth*` 模块的 `sys.modules` 项、Torch `num_threads` 与 NumPy 全局 RNG；第三方 Torch 懒加载模块缓存可保留，不视为项目主动污染，带模板实际隔离见 R4-B.4/R4-B.5 审计。
- 验收：`tests/contracts/test_human_r4b.py`（7 项，清理全部 `if False` 死分支）、`tests/contracts/test_human_r4b1.py`（6 项 R4-B.1 修复/负控）与 `tests/contracts/test_human_gradient_r4b21.py`（R4-B.5 修订版：公开夹具契约/负控 2 项、公开合成姿态双精度/中心差分/负控 6 项（显式自目标零/零、prediction detach、target detach 与连通前向 FD 一致性）；需 `AZIMUTH_MODEL_DIR` 或 `AZIMUTH_SMPLX_TEMPLATE` 指向本地许可模板；可选本地原始姿态补充回归 2 项需显式 `AZIMUTH_HUMAN_GRADIENT_REAL_MANIFEST`，缺失时明确跳过），以及独立 `human_contract_matrix.csv`/`forward_equivalence.csv`/`gradient_equivalence.csv`/`serialization_equivalence.csv`/`blender_roundtrip`；A/B/C expanded 八例与冻结 C0 最终/中间 `max_abs_diff=0`；R4-B.1 审计另保存 `index_domain_negative_controls.json`、`skeleton_structure_negative_controls.json`、`hand_pose_diversity.json`、`terminal_joint_skinning.json`、`human_gradient_equivalence.csv`；R4-B.2.1 审计保存历史梯度证据；R4-B.3 审计保存 `fixture_provenance.json`、`fixture_negative_controls.json`、`gradient_regression.json` 与 `gradient_perturbation_diagnostics.csv`。

## 关键取舍与已知边界（Decisions & Known Limits）

R4-B.1 只做人体索引/骨架/有限性、Blender 资产身份/来源清单与末端手指验收，不改碰撞/物理验收阈值或 R1 历史数字；R1-A 的 599 个未分配三角面属于**人体区域划分与自交覆盖**问题，37 个注册区域对与头部覆盖属于**独立物理验证**，家具 CAD 有限表面留给 R4-C，人体-家具接触语义/承重/虚拟邻近/静力留给后续专项；手/掌顶点核验仍 `pending_verification`，本轮手势 Blender 编辑仅覆盖登记的可编辑骨骼 `elbow.L`/`index3.L`/`index3.R`（动态 corrective 注册含 `index1.L`），不声称覆盖全部手指、全部骨骼或掌面接触。见 [ADR-003](../../../docs/decisions/ADR-003-human-smplx-interface.md)、[SMPL-X 契约](../../../docs/contracts/smplx.md) 与 [R4 计划](../../../docs/migration/r4_core_interfaces.md)。

### R4-E.2

`human.ownership` 定义 Placement 14 组关节列及蒙皮归属。与 `regions` 原有座面与足底几何掩码独立。保留顶点编号、原面编号及两种未归属原因，不负责碰撞裁决。

### 交互采样

`contact_sites` 复用 Placement 蒙皮归属、原座臀和足底区域、P5C 静息模板解剖点。仅适用于固定中性拓扑。掌代表点、骨盆点和局部邻域均在摆姿前确定，不接收外部索引，不修改人体前向。
