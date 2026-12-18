# R4 核心接口统一计划与 R4-A/R4-A.1/R4-B/R4-B.1/R4-B.2 历史完成记录

目标：统一家具、人体、相机、数学核心与独立验证接口；消除重复几何/坐标/接触实现与循环依赖；保持冻结研究包完整直至逐例等价。R2 建立规划与守卫；R4-A 完成公共坐标/单位/刚体变换/基础旋转与相机模型/标定/投影/反投影/射线/裁剪接口统一及 `src/azimuth` 实际接入；R4-A.1 修复相机三端口径；R4-B 完成人体接口/Blender 左肘回读；R4-B.1 完成人体索引/骨架/有限性入口、Blender 资产身份/来源清单与登记手指动态编辑验收；**R4-B.2 为历史阶段：正式纳入开发、验证与成果管理规则，完成架构成果版本收口、远端备份与独立恢复验收，历史阶段停止在 R4-B.2，未进入 R4-C/R4-D/R4-E/R4-F；当前工程状态以 [当前状态](../overview/current_status.md) 为准**。后续方向见 [路线图](../overview/roadmap.md)。

## 目标模块与接口

- `core`：单位/坐标系类型、旋转/线性代数、射线/AABB/SDF、三角面-盒/网格几何原语、数据类型；不依赖业务模块。
- `camera`：相机模型/投影/反投影/射线/标定校验；三角化不在本模块。
- `human`：SMPL-X 模板/前向/区域/序列化；姿态求解不在本模块。
- `furniture`：原始/渲染/碰撞代理、有限表面定义（法向、切向边界、原 CAD 面索引）、净空/可达性查询；交互语义不在本模块。
- `verification`：独立严格验收（碰撞、有限面接触、自交、地面、限位、支撑）；不信任生成/精修/训练声明；静力专项在 R4 登记/视授权实施。

## 迁移对象与顺序

1. **公共原语与人体/相机重复**：`code/azimuth/{geometry,body,case,collision,reconstruct,fit}.py` 与 `research/unified_v1/_core/{body,collision,geometry,case,triangulation,...}`、Placement `assets.py/finite.py/regions.py`、Refiner `contact_geometry.py` 做源码签名与数值比对；按模块接口逐一替换，先适配旧接口/兼容包装，保持冻结源哈希直到等价证据批准。
2. **冻结研究组件**：Unified v1（清单 55 项、275 例封装等价）、Geometry Refiner v2（11 数组/5 决策字段）保持冻结；`_core` 重复实现通过适配接口逐步替换，不能直接修改冻结包源文件；更新清单/等价证据需单独授权。R1-C 已发现 Refiner 的 `guard_geometry`/`upper_quality` 与验证口径差异，迁移时登记而不静默改判。
3. **R1 有限面/验证候选**：R1-B 的 `research/furniture_placement/finite.py`（有限切向投影/法向间隙）、`signature.py`（`placement-contact/2`）、`verifier.py`（独立 verifier）在等价回归后进入 `furniture`/`interaction`/`verification` 候选接口；R1 生成器与优化器继续留在研究层（R1-C 0/24、无晋升证据）。保持 R1 历史结论：原 6/8 初值直接通过、原优化器救回 0；R1-A 2/8；R1-B 0/8。
4. **pilot 双向依赖解除**：`video_guided_pose` 与 `calibrated_pose` 的互相导入改由共享 observation/geometry/contract 接口；`wholebody_eval` 的推理/策略/评分在 R5 拆分（R4 先定义接口）；G1/M1 重复计算在稳定观测/三角化接口后评估可合并范围，保留诊断重算。

## R4 已知边界与必须解决/登记项

- **自交覆盖**：R1-A 后 599 个未分配三角面（469 个跨区域边界面 +130 个触及未分配顶点）与头部 9,442 个面未在注册区域对中；该 599 面归属**人体区域划分及自交覆盖**问题，需明确覆盖策略，不把未覆盖当通过；37 注册区域对与头部覆盖属于**独立物理验证**，验证器保持完整三角面检查原阈值；家具 CAD 有限表面留给 R4-C。
- **接触/有限面差异**：Placement 有限面 `placement-contact/2`、expanded 最小座距/接触、Refiner 保护座/足跟/前掌、L5 显式接触边采样/静力均有差异；单人单项距离可复核，通过率不可互换；R4 建立差异基线与统一有限面/阈值版本，不合并未批准常量。
- **虚拟邻近/侧带语义与静力**：虚拟邻近带与人体-家具接触交互语义留后续专项，不与人体前向/Blender 编辑回读混为一项；静力专项留后续授权专项。R4 不改变历史数字，不通过修改阈值/区域定义使历史重新通过；不默认切换 `expanded`。
- **地面基准/包裹/绝对合格 vs 不退化保护**：Refiner 保护是相对原姿不新增碰撞/恶化地面/接触退化，不等同绝对合格；各实现地面基准（−0.45 m vs 资产地面 vs 历史 0）与包裹检查需登记差异并统一。
- **可微代理与精确网格差距**：R1-C 已实测代理零损失仍有真实自交/穿入/接触偏差；R4 区分代理与精确验证，不用代理值宣布合格。
- **静力**：当前目标验证尚未实现静力；L5 StaticVerifier 仅源码对照、未在独立数据执行；R4 需对载荷/摩擦锥/重心/线性规划做专项接口与验收，缺资产/授权时明确未验证。
- **R4 不改变历史数字**；不通过修改阈值/区域定义使历史重新通过；不默认切换 `expanded`。

## R4 回归与验收

- 公共原语/人体/相机/家具逐例等价（坐标、dtype、容差、矩阵/轴序、退化输入）；Blender 回读/重投影一致。
- Unified v1 55 项与 275 例封装回放；Refiner v2 11 数组/5 决策字段；R1-A/B 验证器/有限面测试与正反例；R1-C 历史 24 次/9,600 步 0/24 记录保留。
- 无参考/评分标签输入运行测试；架构守卫：目标依赖图无环、核心模块不反向依赖业务、无硬编码路径、历史基线精确保护。

## R4-A 完成记录（公共坐标与相机接口统一，停在 R4-A）

- 实施范围：仅公共坐标/单位、刚体变换、基础旋转与相机模型/标定/投影/反投影/射线/裁剪；未做人体管理重构（R4-B）、家具表面/验证器/三角化策略/生成器重构，未修改 `code/azimuth`、Unified v1、Geometry Refiner v2、历史 outputs、正式默认入口、权重/阈值；未进入 R4-B、未提交/推送/合并。
- 新增/改造接口：`src/azimuth/core/{coordinates,rotations,transforms,math}.py`；`src/azimuth/camera/{model,calibration,projection,rays,crop,io}.py`。实际接入：`human.body` 使用 `core.coordinates.MODEL_TO_CHAIR` 与 `core.rotations.axis_angle_to_matrix`；`camera.io` 兼容包装委托 `camera.calibration`；`load_case_cameras` 委托共享 `load_camera_records`（legacy 模式保持按 id 排序/3 相机/延迟畸变拒绝）；`camera_vector`/`calibrated_crop` 委托共享特征/裁剪实现；`project_joints` 委托 `camera.model.project_normalized_torch`；`perception.images` 使用 `crop_for_camera`/`calibrated_crop`，`pipeline.expanded_inference` 使用 `load_case_cameras`/`camera_vector`，`refinement.observations` 使用 `project_joints`；expanded 固定椅子下肢裁剪登记为 `EXPANDED_LOWER_CROP_POLICY`，公共裁剪数学独立实现。
- 坐标语义：显式 `native/furniture/world/camera_opencv` 与图像 `pixel/normalized_image/cropped_image` 分离；SI 米/弧度/像素；冻结 `MODEL_TO_CHAIR=[[-1,0,0],[0,0,1],[0,1,0]]`；原生 `translation` 是原生位移，家具系骨盆=`MODEL_TO_CHAIR@(rest_pelvis+translation)`；家具地面 `floor_z` 属于资产属性而非公共常量；`RigidTransform` 校验正交/`det=+1`/有限/齐次底行并支持 points/vectors（不叠加平移）/inverse/compose/换基。
- 旋转：复用并可微保持 `axis_angle_to_matrix`（NumPy/PyTorch，零角梯度与一般梯度验证）；新增矩阵↔轴角、四元数↔矩阵（标量优先/后置、q/-q 等价、零范数/非法矩阵拒绝）、组合与非负旋转误差；以矩阵/角距离验证往返。
- 相机：`CameraModel` 使用 `X_cam=R@X+t`（列向量），`C=-R.T@t`，`t` 形状 `(3,)`；通用相机允许非零斜切并完整投影，严格针孔拒绝非零畸变；严格 16 维特征拒绝不可表示斜切/畸变，legacy 特征字节不变；严格加载默认保留记录顺序/支持显式顺序与排序，校验唯一 ID、相对图像 containment/无链接/PNG/实际尺寸/重复缺失错配；旧 expanded 加载保留 3 相机按 id 排序与延迟畸变拒绝；投影输出像素/光轴 Z 深度/有效掩码并区分 Z 与欧氏射线距离，反投影支持 `z`/`range`，无效深度显式 NaN/掩码；`look_at_camera` 固定 position==aim 拒绝与平行 up 的确定性备用轴；`register_camera` 实现 `R_cf=R_cw@R_wf, t_cf=R_cw@t_wf+t_cw` 并拒绝重复配准；裁剪用 `K_new=A@K` 支持裁剪/非等比缩放/像素双向映射与 resize 模型。
- 独立几何验证：只读 `synth_001` 4 相机（front/left/right + independent side）12 关节 + 8 椅子角点 = 80 条 Blender 参考全部保留；float64 最大投影误差 `5.5707685795238374e-05 px`（<0.001 px），float32 批量最大 `7.925400800034839e-05 px`（<0.01 px），原始 float32 外参正交残差 `7.62026677314509e-08`、det 残差 `5.81487618056542e-08`（≤1e-6 冻结门槛），原始 roundtrip 最大 `1.2953609535788686e-07 m`（≤1e-6），相机中心公式误差 0；射线距离同量级；合成夹具覆盖分辨率/方向/退化 look_at/深度/多相机顺序/斜切/畸变/世界配准/裁剪缩放/非法输入；`invalid_input_tests` 38 项、`crop_equivalence` 33 行、`camera_projection` 95 行、`camera_roundtrip` 95 行。
- 等价与接入回归：A 新 CLI+compact 10、B legacy 包装实际执行+compact 10、C 新 CLI+旧 13 项兼容各 8/8；最终 `pose.npz` 13 数组、`mesh.npz` 3 数组、`checks.json`、stdout、退出码与冻结 C0 基线精确一致（`max_abs_diff=0`），每 run compact 3 次 `torch.load`，unchanged 6/image_geometry_fit 2、collision_free 8/8、seat_supported 7/8；语义中间阶段（相机记录/顺序、输入帧/归一化张量、16 维相机向量、下肢裁剪边界/裁剪相机、投影/深度、tokens、解码、精修观测/图像误差、决策/输出）与冻结 C0 对照全部 PASS、0 FAIL；追踪证据确认新公共模块实际被调用，隔离环境仅新源码/薄包装+资产+最小输入、无历史/研究源码/参考标签泄漏。
- R3-D 小范围修正：比较器区分 `execution_group` 与 `comparison_profile`，追踪记录实际运行 `stage` 与 `trace_tool_contract_version`；新回归行显式保存 `stage/execution_group/comparison_profile/case_id/run_id` 及旧端元数据；便携 `validate` CLI 与 replay 共用同一输入文件集合/身份/哈希/额外文件/链接拒绝规则并新增测试。历史 R3-D 审计原件只读未改。
- 守卫/测试/文档：`scripts/check_architecture.py` 新增 `check_r4a_core_camera`（模块/purity/实际接入/工具元数据）；R4-A 新增 `tests/contracts/test_core_camera_r4a.py`（**19 项**，勘误此前记录误写的 18 项）与 `tests/regression/test_r4a_tools_metadata.py`（3 项）；同步 `docs/contracts/{coordinates,camera,smplx,observation}.md`、core/camera 及父级 SPEC/README、模块地图、依赖/当前状态/README/architecture、ADR-002 与 `configs/architecture/modules.json`。全量回归按最终审计 `regression_results.json` 记录；保留 Unified 275 例在 R4 整体验收事项，本轮未替换冻结实现、不声明已实跑 275 例。
- R4-A.1 定点修复与回归（单独统计，停 R4-A.1）：修复相机 `input_frame` 序列化/读取/传播与家具系适配器检查（`to_record` 写出帧，缺省历史记录默认 furniture，非法值拒绝，世界系不得绕过配准；数值夹具正确配准 `[70,50]` vs 错误 `[50,50]`）；`near_clip` 有限非负标量与深度/有限像素有效性 NumPy/Torch 统一、无效梯度隔离、历史 `project_joints` 不变；裁剪整数像素边界在转换前验证并统一全部裁剪接口（接受 Python/NumPy 整数，拒绝 bool、浮点含 1.0、NaN/Inf、非法 scale）。新增 `tests/contracts/test_camera_r4a1.py` **7 项**。明确保留两种反投影误差口径：自身投影往返 `5.0976337073895364e-08 m`，Blender 独立参考像素+真实 Z 深度 `1.2953609535788686e-07 m`；原 R4-A 归档不改。保留 `docs/contracts/smplx.md` 中 `flat_hand_mean=False` 与实际输出 `True` 的待处理差异，交 R4-B 核对处理。原 R4-A 协议/报告/验证/交接与历史审计只读保护。
- R4-B 人体公共接口统一与 Blender 回读（单独统计，停 R4-B）：拆分并实际接入 `human.{model,skeleton,pose,serialization,kinematics,skinning,body,regions,landmarks}`，保留 `BodyModel`/`load_pose`/`save_pose` 与原 buffers/state_dict/操作顺序；expanded `_runtime` 传入 `RuntimeAssets` 模板 digest；`reconstruction.pose_codec` 委托 `human.pose.unpack_pose`；新增 `adapters.blender_human` + `scripts/blender_human_worker.py` 独立进程写出/回读与负控。纠正 `flat_hand_mean=True` 文档错误（历史 24/24 与 E1 均 True；`hands_meanl/r` 载入 buffer 但 forward 不叠加、无 PCA）；明确 NPZ `transl[1,3]`、packed 69 需显式 `fixed_pose`、模板身份分工（RuntimeAssets hash / human 结构+可选 expected sha）。新增 `tests/contracts/test_human_r4b.py` **7 项**；E1 历史 55 关节/10475 顶点/20908 面三状态前向复验与新非零姿态 `posed_body.blend` 独立 Blender 回读通过（阈值 1 mm、根旋转 2e-6、左腕/皮肤移动 >1 mm、骨盆/右腕稳定）；expanded A/B/C 八例最终与中间阶段保持精确等价。新增 R4-B 审计、保护与文档更新；不进入 R4-C，不改默认入口/冻结实现/物理阈值。
- R4-B.1 人体接口定点修复与资产身份收口（历史阶段，单独统计，停 R4-B.1）：先冻结 `protocol_r4b1.json` 与可恢复快照；修复 `vertex_indices` 负/越界/bool/浮点/非法形状在 `BodyModel.forward` 与实际消费入口 `skinning.skin_vertices` 前拒绝（显式 `JOINT_DOMAIN`/`VERTEX_DOMAIN`/`FACE_DOMAIN` 域标签，保留合法顺序/重复/空集合与顶点 0–54）；`validate_parent_indices` 拒绝 `0.5`/bool 等并校验完整 `kintree_table` 根哨兵（真实 `4294967295`，有符号/无符号）、子编号唯一有序与父拓扑；单/批量非有限姿态与根平移在计算前拒绝；`load_pose_archive(require_fields)` 有明确布尔行为；清理 `test_human_r4b.py` 所有 `if False` 死分支并新增 6 项 `tests/contracts/test_human_r4b1.py`。Blender 适配器/worker 在写文件/启动 Blender 前验证模板/源体 hash、完整绑定、必需资产与阶段、schema `1.0`/`1.1`、路径别名/链接/junction/已有目标不覆盖；`binding_matches({}, {})` 与空/缺/部分资产被拒绝，worker 两侧均 fail-closed。新审计重建 `asset_lineage.json` 与 schema `1.1` `asset_manifest.json`，所有相等性由实际数组/文件计算（原始姿态与目标姿态 8 字段不同，`transl` 最大差 0.04 m、`left_hand_pose` ≈0.140347 rad；原始许可人体、上游 E1 绑定体、实际输入副本 `659dbea6…`、目标姿态、新输出人体、独立回读分层登记），不修改 R4-B 原审计。动态 corrective 通用化为登记 `elbow.L`/`index1.L`/`index3.L`/`index3.R`，保留左肘并新增左/右 index3 独立 Blender 编辑/恢复（三状态 55 关节+10475 顶点误差 ≤0.0044 mm、根旋转误差 0、皮肤运动 >1 mm、骨盆/对侧稳定、绑定与骨长不变）；`index1.L=25`/`index3.L=27`/`index3.R=42` 完成皮肤损失自动微分+有限差分（最大误差 2.57e-8）与新旧/冻结前向逐字节比较，27/42 关节中心梯度为零而皮肤梯度非零；不宣称所有手指/骨骼/掌面接触已验证，未编造手掌代表点。文档归属明确：599 未分配三角面属人体区域/自交覆盖，37 区域对/头部覆盖属独立物理验证，家具 CAD 有限表面留 R4-C，交互/承重/虚拟邻近/静力留后续专项。全量回归：contracts 88、regression 34、main 141、verify_specs PASS 22、guard PASS、Unified 55、Refiner 11 数组/5 字段 PASS、expanded A/B/C 24/24 精确等价（384/384 NPZ 数组逐字节一致、最终/中间 `max_abs_diff=0`、unchanged 6/image_geometry_fit 2/collision_free 8/8/seat_supported 7/8）。
- R4-B.2 规则落地与工程版本收口（历史阶段，单独统计，停 R4-B.2）：正式纳入 [开发、验证与成果管理规则](../guides/development_rules.md)（来源 SHA-256 `289d46a2…d3f14b5` 留档记录），在 `AGENTS.md` 增加开读/交接要求，整理 R4-C/R4-D/R4-E/R4-F/R5/R6/R7/后续 A2 路线说明而不实施；对架构工作树 195 条目与 R1 工作树 32 条目建立独立进场快照并逐文件恢复验证；完成历史 R4-B.1 交接与快照 SHA 勘误记录（保留历史报告/快照不变）；按适用门禁分别保存架构基线/规则文档、R1 修复与可移植审计摘要，普通推送授权同名远端分支，并在独立克隆从远端提交恢复复验。未进入 R4-C、未改算法/物理阈值/权重/默认入口、未创建 PR/合并/训练；具体提交/远端 SHA、测试、遗漏与本地保留见本轮审计。
- 停止边界：历史阶段 R4-A/R4-A.1/R4-B/R4-B.1 均已完成并各自有报告/交接；历史阶段 R4-B.2 完成并停止在 R4-B.2，R4-B.3/R4-B.4/R4-B.5 及当前工程状态见 [当前状态](../overview/current_status.md)；R4-C/R4-D/R4-E/R4-F（家具资产/几何观测/独立物理验证/历史影响审计）、R5–R7、后续 A2、Unified 275 例全量整体验收均未在本轮实施，需单独授权。
