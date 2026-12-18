# SMPL-X 人体契约

本页定义人体模板、骨架、原生姿态与序列化、手部语义、蒙皮前向与区域身份。坐标/单位引用 [坐标契约](coordinates.md)。核心人体模型与前向属于 `human`；姿态求解属于 `reconstruction`/`refinement`；Blender 读写属于 `adapters`。

## 模板与拓扑身份

- 指定冻结中性 SMPL-X 模板（本地许可资产，`model/smplx/SMPLX_NEUTRAL.npz`，SHA-256 `376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992`，不入 Git）；`betas=0`、`expression=0`、`uniform_scale=1.0`。
- 固定拓扑：`10,475` 顶点、`20,908` 三角面、`55` 关节。模板数组：`v_template [10475,3]`、`J_regressor [55,10475]`、`weights [10475,55]`（行和 ≈1，容差 1e-5）、`posedirs [10475,3,486]`、`kintree_table [2,55]`、`hands_meanl/r [45]`、`f [20908,3]`。
- 模板身份分层：`adapters.RuntimeAssets` 负责显式 manifest、文件 SHA-256 与资产路径解析（旧 `smplx_neutral_template` / 新 `human.neutral_template`）；`human.model` 负责结构与数值校验及调用方显式传入的 `expected_sha256` 核对（`load_template(path, expected_sha256=...)`）；不得建立第二套相互冲突的资产注册系统。实际 expanded pipeline 将 `RuntimeAssets.digest(neutral_template)` 传入 `BodyModel`。模板缺失/篡改/结构非法被明确拒绝。

## 骨架、关节索引与解剖左右

- 完整 55 关节名称和层级在 `azimuth.human.skeleton`（`JOINT_NAMES`、`SKELETON_PARENT_INDICES`、`SKELETON_PARENT_NAMES`、`Skeleton`），与模板 `kintree_table` 及 E1 Blender 骨名一致；`pelvis=0`、`hip.L=1`、`hip.R=2`、`knee.L=4`、`knee.R=5`、`ankle.L=7`、`ankle.R=8`、`foot.L=10`、`foot.R=11`、`shoulder.L=16`、`shoulder.R=17`、`elbow.L=18`、`elbow.R=19`、`wrist.L=20`、`wrist.R=21`、`jaw=22`、`eye.L/R=23/24`、左手 25–39、右手 40–54。旧公开键 `left_hip` 等仍由 `JOINT_INDEX`/`human.body.JOINT_INDEX` 保留。
- 索引域严格区分并经校验：关节 `0..54`（55 非法）、皮肤顶点 `0..10474`（10475 非法）、三角面 `0..20907`（20908 非法）；`human.skeleton` 提供显式域标签/转换（`JOINT_DOMAIN`/`VERTEX_DOMAIN`/`FACE_DOMAIN` 与 `validate_*_indices`），裸整数 `54` 同时是合法关节和合法顶点，禁止以“禁用小编号顶点”伪造跨域保护。公共实际消费入口（`BodyModel.forward`/`skinning.skin_vertices`）拒绝负值、越界、bool/非整数及标量/2D 等非法索引形状，同时保留合法顺序、重复索引与空集合。完整 `kintree_table` 校验根哨兵（真实模板 `4294967295`，支持有符号 `-1`/无符号最大值）、子编号 `0..54` 唯一有序、父子拓扑前瞻、父索引类型（拒绝 `0.5`/bool）；姿态/根平移及批量输入要求有限，NaN/Inf 在计算前拒绝。关节中心与皮肤顶点/蒙皮权重列绝不可混用。
- 解剖左右：原生 `+X` 为人物左侧（`SIDES={"left":+1,"right":-1}`），家具系 `+X` 为坐者右侧；原生→家具映射 `(-x,z,y)`。
- 人体区域：`human.regions.body_regions(template)` 使用登记几何阈值给出左右 `seat`/`heel`/`forefoot` 顶点索引；`region_registry` 记录定义、计数、索引哈希。手/掌代表顶点映射尚无充分证据，在 `human.landmarks` 明确标记 `pending_verification`，不随意发明通用索引。

## 原生姿态、平移与序列化

- `pose[55,3]`：原生局部轴角（弧度，XYZ），分段 `global_orient[0]`、`body_pose[1:22]`、`jaw_pose[22]`、`leye_pose[23]`、`reye_pose[24]`、`left_hand_pose[25:40]`、`right_hand_pose[40:55]`。
- `translation[3]`：原生轴序根平移/位移；NPZ 字段名为 `transl`、存储 shape `(1,3)`，运行时 shape `(3,)`。不得把原生 `translation` 当地址家具系骨盆位置；家具系骨盆位置 = `MODEL_TO_CHAIR @ (rest_pelvis_native + translation_native)`（`core.coordinates.furniture_pelvis_from_native`）。
- 历史 `pose.npz` 13 字段严格保留：`global_orient`、`body_pose`、`jaw_pose`、`leye_pose`、`reye_pose`、`left_hand_pose`、`right_hand_pose`、`transl`、`betas`、`expression`、`model_to_chair`、`use_pca`、`flat_hand_mean`。读取使用 `allow_pickle=False`，要求 `betas=0`、`expression=0`、`use_pca=False`、`flat_hand_mean=True`、`model_to_chair == [[-1,0,0],[0,0,1],[0,1,0]]`；字段缺失/非零体型/PCA/错误矩阵/非有限值拒绝；R4-B.1 明确 `require_fields` 为布尔参数：`True` 默认严格 13 字段且拒绝异常字段；`False` 为显式放宽核心姿态字段读取并记录 `missing_fields`，非布尔值拒绝。
- **手部语义（R4-B 勘误）**：实际运行时与 E1/R3-D 24/24 输出使用 `use_pca=False`、`flat_hand_mean=True`；此前文档误写 `flat_hand_mean=False` 已纠正。`pose[25:55]` 是 literal 手部 axis-angle；模板包含 `hands_meanl/hands_meanr` 并加载到 `BodyModel.hand_mean` buffer，但当前 `BodyModel.forward` **不额外叠加** hand_mean；不使用 PCA basis/均值偏移。验证规则必须与实际输出一致，不能修改历史 NPZ、模板或重复叠加 hand_mean。Placement 研究允许 30 个手指关节自由；Unified/Refiner/expanded 使用固定/解码手部姿态语义，按模型各自显式契约保留。
- `packed[69]`：前 22 关节（global_orient+body_pose）66 值与原生 `transl` 3 值；恢复完整 55 关节必须显式提供 `fixed_pose[55,3]` 并恢复其后 33 关节，缺少 `fixed_pose` 禁止静默补零。`reconstruction.pose_codec.unpack_pose` 委托 `human.pose.unpack_pose`，Torch 运算顺序不变。
- 接口：`human.pose`（`BodyPose`、`split_sections`/`merge_sections`、`pack_pose`/`unpack_pose`、`validate_pose`/`validate_translation`）；`human.serialization`（`PoseArchive`、`load_pose_archive`、`save_pose_archive`、`load_pose`/`save_pose`）；`human.body.load_pose/save_pose` 保留原导入路径。

## 前向运动学、蒙皮与接口归属

- 计算顺序：原生局部轴角 → `core.rotations.axis_angle_to_matrix` → 骨架 FK (`human.kinematics.forward_skeleton`) → pose blendshape + LBS (`human.skinning.skin_vertices`) → 原生根平移一次 → `MODEL_TO_CHAIR` 家具系变换一次。`BodyModel.forward(pose, transl, mesh=True, vertex_indices=None)` 返回 `(vertices_furniture_m[V,3], joints_furniture_m[55,3])`；`mesh=False` 返回 `(None, joints)`；`forward_batch` 支持 `(B,55,3)`/`(B,3)` 批量并逐例一致；局部顶点子集与完整网格同索引结果保留原模型误差口径（float32 累加差异约 6e-8 m）。`BodyModel` 保留原 buffers/state_dict 名称与操作顺序，真实运行路径与冻结旧实现逐字节等价。
- 所有者：`human.model`（模板加载/结构/身份）、`human.skeleton`（55 关节/父子/索引域）、`human.pose`/`serialization`（姿态/编码/字段）、`human.kinematics`/`skinning`（FK/可微前向）、`human.regions`/`landmarks`（区域/代表点）、`human.body`（兼容公开入口）。`human` 仅依赖 `core`，禁止导入 reconstruction/refinement/verification/training/experiments/Blender/历史 outputs。
- `adapters.blender_human` 与 `scripts/blender_human_worker.py` 提供无头 Blender 人体姿态写出与独立进程回读；`bpy` 只在 worker 进程使用，`human` 运行时不导入 `bpy`。

## 已知边界与 R4-B 结果

- R4-B 统一了公共人体接口并实际接入 expanded（模板加载、姿态解码、BodyModel 前向/精修局部子模型/验证/pose.npz+mesh.npz 导出）；`BodyModel` state_dict/buffers 不变，A/B/C 八例最终与中间阶段 `max_abs_diff=0`。R4-B.1 进一步修复索引/骨架/有限性入口、Blender 资产身份/路径原子拒绝与来源清单位点，通用化登记可编辑骨骼动态 corrective 并补左肘+左右末端手指独立回读（皮肤损失梯度/有限差分、`index1.L=25`/`index3.L=27`/`index3.R=42` 评估；实际 Blender 编辑恢复覆盖 `elbow.L`/`index3.L`/`index3.R`，不宣称所有手指或全部掌面接触已验证）。R4-B.1 未改碰撞/物理验证阈值与 R1 历史数字；599 未分配三角面属于人体区域划分/自交覆盖问题，37 个注册区域对与头部覆盖属于独立物理验证，家具 CAD 有限表面留待 R4-C，交互/承重/虚拟邻近/静力留后续专项；手/掌代表顶点仍待核验。Blender 回读仅验证绑定/几何/可编辑姿态，不等同家具交互物理合格。R4-B.5 梯度测试勘误：R4-B.3 报告原称 prediction detach 时有限差分同时为零有误，实际 autograd=None、有限差分有限且非零；长期测试显式检查 self-target、prediction detach 与 target-detach 连通前向，validator 仍正确识别 `missing_gradient`；测试隔离仅承诺恢复 `sys.path`/项目 `azimuth*` 模块/Torch `num_threads`/NumPy 全局 RNG，不强制删除第三方 Torch 懒加载缓存。
