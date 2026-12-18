# ADR-003：统一 SMPL-X 人体公共接口与 Blender 可编辑回读（R4-B）

## 状态

已接受并在 R4-B 实施（2026-12-17）；R4-B.1 修订（2026-12-17）完成人体输入/骨架/索引域、Blender 资产身份与来源清单、登记手指动态编辑验收；R4-B.2 正式纳入开发/验证/成果规则并完成版本收口、远端备份与恢复验收（阶段状态见 [当前状态](../overview/current_status.md)）；R4-C 及后续家具/观测/验证重构未实施。

## 背景

R4-A 后公共坐标与相机接口已统一，但人体实现仍集中在 `human/body.py`：模板仅做结构检查且 hash 由 RuntimeAssets 单独负责、姿态编解码位于 reconstruction/pose_codec、人体区域在 regions、前向/蒙皮逻辑混合；`docs/contracts/smplx.md` 误写 `flat_hand_mean=False`，而实际 R3-D 24/24 输出与 E1 `reference_pose.npz` 均为 `flat_hand_mean=True`。E1 Blender 资产与回读能力位于只读 pilot 研究包，需要 minimal adapters 边界。

## 决策

1. `human` 拆分为 `model`（模板结构校验/可选 expected SHA 断言/身份记录）、`skeleton`（55 关节名称/父子/索引域）、`pose`/`serialization`（原生姿态、13 字段 NPZ、69 维 packed 需显式 fixed_pose）、`kinematics`/`skinning`（FK、pose blendshape、LBS）、`regions`/`landmarks`；`body.py` 保留兼容公开入口与全部 buffers/state_dict。
2. 模板 hash 身份由 `adapters.RuntimeAssets` 的 manifest 持有；`human.model` 不建第二套注册表，但支持调用方显式传入 `expected_sha256`；expanded `_runtime` 实际传入资产 digest。
3. 手部语义按真实输出纠正：`use_pca=False`、`flat_hand_mean=True`；`hands_meanl/r` 载入 `BodyModel.hand_mean` 但当前 forward 不额外叠加、不用 PCA；不修改历史 NPZ/模板/算法。
4. Blender 人体写出/回读放 `adapters.blender_human` + `scripts/blender_human_worker.py`；`bpy` 只在无头 Blender 独立进程内使用，`human` 不导入 `bpy`；保留 55 骨/拓扑/绑定签名/左肘 20° 编辑/恢复与 8 类负控口径。
5. R4-B 不改变物理阈值、R1 数字、默认入口或冻结 Unified/Refiner/code/azimuth 实现；只报告人体前向/Blender 可编辑回读，不将其等同于家具交互物理合格。
6. R4-B.1 修订：`BodyModel.forward`/`skinning.skin_vertices` 在消费前校验 1D 整数 `vertex_indices`（拒绝负/越界/bool/浮点/标量/2D，保留合法顺序/重复/空集合与顶点 0–54）；`JOINT_DOMAIN`/`VERTEX_DOMAIN`/`FACE_DOMAIN` 显式域标签，裸整数 `54` 仍是合法关节和顶点；`validate_parent_indices` 拒绝 `0.5`/bool，`validate_kintree_table`/模板加载校验完整行（真实根哨兵 `4294967295`，支持有符号/无符号）、子编号唯一有序和父子拓扑；单/批量非有限姿态/平移拒绝；`load_pose_archive(require_fields)` 固定布尔语义；清理测试死分支。
7. R4-B.1 资产身份/路径：`adapters.blender_human` 在写文件/启 Blender 前验证模板/源体 hash、完整绑定、必需资产及阶段、schema `1.0`/`1.1`、链接/junction/别名/已有目标安全；`binding_matches({}, {})`/空/缺/部分资产拒绝；worker 在打开/保存前同样 fail-closed；新 schema `1.1` 需非空 `asset_lineage`，新 `asset_lineage.json` 逐层分离原始许可人体与姿态、E1 绑定体、当前输入副本、输入/目标姿态、输出人体、独立回读，所有相等性由实际数组/文件计算，旧 schema `1.0` 仍可读取，历史 R4-B 清单不修改。
8. R4-B.1 动态 corrective 按登记可编辑骨骼生成 9 个原生修形驱动键（`elbow.L` 保留旧前缀，登记 `index1.L`/`index3.L`/`index3.R`），保留左肘 20° 并增加左/右 `index3` 独立编辑/恢复三状态比对；独立参考来自 Blender 骨骼局部 rest basis 与 SMPL-X 原生轴角正确转换，不用 Blender 变形结果作真值；阈值保持 1 mm / 根旋转 2e-6。皮肤损失自动微分+有限差分覆盖 `index1.L=25`/`index3.L=27`/`index3.R=42`；不宣称全部手指/骨骼/掌面接触合格，不编造掌面代表点。

## 后果

- expanded 路径实际复用新人体模块并保持逐字节等价；新增 `test_human_r4b.py` 7 项与 R4-B.1 `test_human_r4b1.py` 6 项；E1 历史与前向复验、新 Blend 写出/独立回读（含左/右 index3 手指编辑）纳入 R4-B/R4-B.1 审计。
- 未解决：手/掌顶点代表点待核验；599 个未分配三角面属于人体区域划分/自交覆盖问题，37 注册区域对与头部覆盖属于独立物理验证，家具 CAD 有限表面留给 R4-C，交互/承重/虚拟邻近/静力留后续专项；Unified 275 例全量回放仍属 R4 整体验收。R4-B/R4-B.1 阶段各自停止在对应边界；R4-B.2 为历史阶段停止点，R4-B.3–R4-B.5 及当前工程状态以 [当前状态](../overview/current_status.md) 为准，R4-C 未实施。
