# Azimuth 当前状态（R4-B.2 规则落地与工程版本收口时）

本页是当前状态的唯一进度入口；所有历史阶段成绩保持原记录。R2/R3-A/R3-B/R3-C/R3-D/R4-A/R4-A.1/R4-B/R4-B.1 的非提交证据保存在各自本地审计目录；R4-A 完成公共坐标/相机统一与 synth_001 80 条验证；R4-A.1 修复相机三项边界；R4-B 统一人体公共接口、纠正 `flat_hand_mean` 文档并完成 E1 历史复验与新 Blender 独立回读；R4-B.1 修复人体索引/骨架/有限性实际消费入口、Blender 导出资产身份与路径安全、登记手指动态回读与资产来源清单；**R4-B.2（当前）**正式纳入 [开发、验证与成果管理规则](../guides/development_rules.md)，完成必要文档一致性整理、架构与 R1 成果版本收口、普通远端推送及独立恢复验收。当前停在 R4-B.2，未进入 R4-C、未切换默认入口；后续路线见 [路线图](roadmap.md)。

## 正式默认与冻结研究

- **正式默认入口**：仍是 `expanded`。发布选择仍读取历史 `outputs/training/combined_motion_study/results/outcome.json` 的 `recommended` 字段及配套 `decision.json` 决策哈希；历史默认入口 `outputs/training/combined_motion_study/predict.py` 字节不变（历史完整默认实现）。新独立等价入口 `PYTHONPATH=src python -B -m azimuth.cli.expanded` 是研究迁移候选、不是当前默认；`legacy/expanded/predict.py` 是薄包装新 CLI 的兼容入口（并非旧默认副本），R3-D 已实际执行 wrapper 验证。R3-B 抽取独立运行时，R3-C 完成 C1–C6 消融与精简资产布局（`torch.load` 7→3、10 项 compact 运行资产），R3-D 重新隔离回归 A/B/C 均 8/8 精确一致；未切换默认；当前 R4-B.2 仍不切换正式默认。
- **Unified v1**：冻结研究组件，自带 `_core` 冻结几何/人体/读图实现，清单绑定 4 份项目训练 `.pt` 与外部 ONNX、中性模板；不是正式默认。
- **Geometry Refiner v2**：冻结研究组件，可选第二步，固定输出 11 个 NPZ 数组与决策字段；不是正式默认。
- 正式默认入口的切换、选择结果、配置和权重变更均需单独授权。

## 当前已验证能力与局限

| 路线 | 当前可核验结论 | 边界 / 未解决 |
| --- | --- | --- |
| expanded 三图推理 | R3-A 已在隔离环境真实运行 8 个固定输入（A/B/C 独立进程）并与历史黄金三处输出完全一致；R3-B 在 `src/azimuth/` 抽取独立运行时，A/B/C/D/E 8/8 最终输出与 1156 行中间阶段严格比较等价（`max_abs_diff=0`）；R3-C 逐项消融 C1–C6 全部通过（C1 去首次 geometry=6 次 `torch.load`、C2 去 upper_landmark=6、C3 去 stage4=6、C4 直接 expanded checkpoint 构造=5、C5 组合=3、C6 compact 布局=3；各 8/8 最终与语义中间阶段 `max_abs_diff=0`），最终 `FullBodyNet` 构造 1/forward 1、`UpperBodyNet` 构造 2/forward 2、`ArmPoseFusion` 0/0；旧 13 项清单字节/SHA 不变兼容，新 compact 10 项（`azimuth.expanded.compact` v1）最小隔离环境及第二路径迁移包各 8/8、仅新源码 + 10 项资产 + 最小输入、无历史/研究源码/标签/越界访问；R3-D 以便携八例清单重新隔离运行 A（新 CLI compact）/B（legacy 包装实际执行 compact）/C（旧 13 项兼容）各 8/8，最终与语义中间阶段 `max_abs_diff=0`、compact 三次 `torch.load`；历史公开结果仍为 36 姿势/两外观 72 次碰撞 72/72、座面+碰撞 68/72，未重算、不重做独立评估 | 已知一把椅、中性体型、标定合成/历史 AI 输入；默认入口仍是历史 `predict.py`，新运行时为独立等价迁移入口（R3-D 独立入口回归复核后，R4-A/R4-A.1/R4-B/R4-B.1/R4-B.2 见本页当前记录）；`vertical_clearance`/`unresolved` 无公开开发真实样例，仅由新旧独立合成夹具覆盖且不计入真实 8 例；R3-C 已移除的初始化/加载仅对已核验 expanded 选择启用，其他选择模式显式拒绝；未训练/外部生图/新独立评估 |
| Unified v1 | 清单 55 项验证；275 例封装回放与前向等价（历史证据）；R3-A 再次通过 `--verify-only`（55 文件） | 冻结包内几何与公共几何重复；真实/AI 新图与新家具仍待放行 |
| Geometry Refiner v2 | 11 个 NPZ 数组与 5 个决策字段对齐（历史/冻结回归）；R3-A 冻结冒烟逐字节/逐字段对齐 | 精修仍非默认；上限/保护不是最终全部通过保证 |
| video-guided-smplx-pilot | A1/M1/B1/B2 历史独立验收、Blender E1 55 关节/10475 顶点回读、E1–E4 研究入口 | 多视角身份错配、真实/AI 掩码与生成链未完成；`video_guided_pose` 与 `calibrated_pose` 存在双向包依赖；`wholebody_eval` 混合推理/策略/评分 |
| furniture-video-frames | 空镜、逐帧相机、渲染回执与本地视频交接历史证据 | 真生成视频与相机对齐需新验收 |
| interaction-generation | 单图接触/桌面锚点、anchor_v11_*、contact_readout 等历史研究实现 | 量测与弱监督到正式闭环未放行 |
| furniture_placement | R1-A 自交复核 2/8；R1-B 有限面接触 0/8；R1-C 三组正式优化 24 次、9,600 步、合格 0/24；工程修复通过 | 原历史成绩 6/8 均为初值直接通过，原历史优化器成功救回 0 次；当前生成器不具备晋升证据。职责归属：599 个未分配三角面属于**人体区域划分及自交覆盖**问题；37 个注册区域对与头部覆盖属于**独立物理验证**；家具 CAD 有限表面留 R4-C；交互/承重/虚拟邻近/静力验收留后续专项 |

## 历史 output 与基线债务（R3-A 修正后）

- `main@fd32eb4e20484639a27c9b8503bcc7808ff3c718` 跟踪 541 个 Python，其中 403 个位于 `outputs/`；`feat/video-guided-smplx-pilot` 跟踪 654 个 Python，同样 403 个位于 `outputs/`。403 个路径在 main 与 pilot 上相同且 blob 相同。
- R3-A 以逐文件记录重新汇总（不硬编码总数）的 403 个历史 outputs Python 分类为：
  - 正式运行时静态依赖：15 个（expanded 静态闭包；其中 11 个原属实验桶、4 个原待核验：`arm_ik.py`、`lift_mesh.py`、`floor_head.py`、`resolution_gate.py`）；
  - 研究运行时依赖：0 个；
  - 其他实验/诊断/训练/评分/兼容程序：244 个（原实验剩余 167、诊断 33、训练 21、独立评分 20、历史兼容 3）；
  - 测试：56 个；
  - 待运行核验：88 个。
  - 合计 403。R2 报告曾写 240/92，原因是 15 个正式静态依赖中有 4 个被误留在待核验桶；已由 `outputs_python_classification.csv` 与自动汇总修正。
- 静态闭包复核：R2 静态闭包 41 并非完整；R3-A AST 复核为 49（补 `code/azimuth/__init__.py` 与相对导入链）；经 R3-B 勘误，真实动态 B2 固定 8 例实际导入 **37** 个本项目文件（**13 outputs + 24 `code/azimuth`**，其中 1 入口、14 非入口函数实际执行文件、2 class-init-only 文件、20 仅模块初始化）；R2 41 中 35 个动态导入、6 个固定运行未导入（2 outputs + 4 training）；动态未观察不视为永久无用。
- 训练/评分边界：`code/azimuth/training/` 中 18/22 被导入、6 个实际执行、12 个仅初始化、4 个未导入；未观察到训练循环/批处理评分执行；`assess.py` 仅顶层初始化导入，其评分函数未执行；`code/azimuth/evaluate.py` 未导入。R3-B 仅抽取实际运行符号到 `perception`/`reconstruction`/`refinement` 等模块，未复制训练包；训练/评分/未观察模块留在历史源码。
- R3-C 资产与精简布局：旧 13 项清单（`configs/architecture/expanded_runtime_assets.json` 与包内 `src/azimuth/runtime_assets.json`，SHA-256 `d164d601…14aec`）字节不变、显式兼容（仅 `model/chair.json` 受 Git 跟踪）；新 compact 10 项定义 `configs/architecture/expanded_runtime_compact_v1.json`（SHA-256 `53fda25c…9241`，`azimuth.expanded.compact` v1，独立逻辑 ID/相对布局 `human/ furniture/ weights/ metadata/`）对应文件均为旧文件 copy-only 字节相同副本，仅本地审计目录生成许可包、不入 Git。`geometry_weights` 历史 SHA-256（`cea3bce8…b29f31`）与 geometry decision/training 血缘保留为历史来源记录，但 compact 运行环境不存在/不读取 `geometry_weights`、`pose_mesh_contact_stage4`、`upper_landmark_weights`；`RuntimeAssets` 显式 `--asset-manifest` fail-closed，无自动搜索/mtime/回退；R3-D 新增通用安全层 `scripts/replay_safety.py` 与便携清单 `configs/architecture/expanded_portable_cases.json`，复用 `scripts/run_expanded_r3c.py`/`scripts/prepare_expanded_compact_assets.py`/`compare_expanded_r3c.py`，拒绝已有输出/封存历史审计及内部子目录/受保护路径/穿越/符号链接与 Windows junction，比较器不覆盖已有 CSV/JSON；旧 R3-B 批量脚本（`run_campaign_r3b.py`/`rerun_ce_traces.py`/`prepare_new_envs.py`）因硬编码目标与 `shutil.rmtree` 风险禁止运行，登记见 [R3-C 安全复跑](../migration/r3c_safe_replay.md)。R3-B 最小隔离环境只含新 `src/azimuth`、13 项只复制资产与 8 个最小输入；R3-C C6 与 R3-D A/B 最小隔离环境只含新源码、compact 10 项资产、8 个最小输入（B 另含薄包装），均无参考姿态/标签/历史或研究源码/越界访问。
- R3-D 历史源码登记：403 个 Git 跟踪 outputs Python 已由 `configs/architecture/outputs_python_registry.json` 完整登记（九类：extracted_formal_runtime 8、reproducible_experiment 164、training_research_implementation 24、independent_scoring 21、dev_or_diagnostic_tool 33、unit_or_regression_test 57、historical_compatibility 5、one_off_audit_or_archive 39、pending_runtime_verification 52）；4 项重点纠正见 [R3-D 分类与迁移](../migration/r3d_history_classification.md)。全部登记不等于全部迁移：仅 3 个源文件 5 个纯符号与 3 个历史测试文件 7 项测试语义迁入 `experiments/legacy_repro/` 与 `tests/regression/`；其余 389 个文件原位只读登记，52 个待运行核验。几何与 expanded checkpoint 的 state 参数值不同，但 `normal.fixed/mean/scale` 原始字节及 SHA-256 完全一致（勘误旧记录）；R3-C 36 项阶段检查与最终 37 项检查关系见 R3-D 记录。
- R1 的 32 个未提交文件进场时已建立可恢复快照并验证恢复；R4-B.2 按 R1 分支适用门禁完成独立版本保存（历史不合并到架构分支/main），原始大清单保留本地，公开审计摘要/引用的移植性与断链检查结果见本地 R4-B.2 审计。

## R4 阶段记录与当前状态（历史记录 ≠ 当前停止点）

- 历史阶段（R4-B.1，已完成，非当前停止点）：人体索引/骨架/有限性、Blender 资产身份与来源清单、手指动态 corrective/独立 Blender 编辑恢复、文档归属与全量冻结回归已完成；expanded A/B/C 各 8/8 精确等价（24/24，384/384 NPZ 数组逐字节一致，最终/中间 `max_abs_diff=0`，每组 unchanged 6/8、image_geometry_fit 2/8、collision_free 8/8、seat_supported 7/8）；tests/contracts 88、tests/regression 34、main code/tests 141、`verify_specs.py` PASS 22、architecture guard PASS、Unified --verify-only 55、Refiner 11 数组/5 决策字段 PASS。历史阶段记录不作为当前进度声明。
- 当前（R4-B.2）：正式纳入 [开发、验证与成果管理规则](../guides/development_rules.md) 并在 `AGENTS.md` 确立开工阅读/交接证据要求；按变更类型分开纯重构、正确性修复、算法改进、测试/评分/资产/默认变更；统一当前状态/路线说明，明确 R4-C/R4-D/R4-E/R4-F/R5/R6/R7/后续 A2 方向而不实施；架构维护者与变更证据按规则第 9 节交接。已对架构工作树 195 条目与 R1 工作树 32 条目建立进场快照并验证逐文件恢复，完成架构基线/规则文档及 R1 成果的独立 Git 保存、授权分支普通远端推送和独立克隆恢复验收；实际提交/推送 SHA、逐项测试状态、缺失证据与剩余本地保留见本地 R4-B.2 审计报告与交接。**当前停在 R4-B.2，未进入 R4-C、未开发家具新接口、未改算法/物理阈值/权重/默认入口、未创建 PR/合并/训练。**
- 历史记录（R4-A 时点，已过时）：R3-D 完成 403 个历史 outputs Python 分类登记与迁移；R4-A 完成公共接口并停在 R4-A、当时未进入 R4-B；R4-A.1 完成相机三项修复并停在 R4-A.1；R4-B 完成人体公共接口并停在 R4-B。上述历史记录不作为当前进度声明；详细证据见 [R3 计划](../migration/r3_runtime_extraction.md)、[R3-D 历史源码分类与迁移](../migration/r3d_history_classification.md)、[R3-C 安全复跑](../migration/r3c_safe_replay.md)、[R4 计划](../migration/r4_core_interfaces.md) 及 R4-A/R4-A.1/R4-B/R4-B.1 审计目录。
- R4-A 历史时点记录（历史完成记录，非当前停止点）：`core/{coordinates,rotations,transforms,math}` 与 `camera/{model,calibration,projection,rays,crop,io}` 已建立并实际接入 `src/azimuth` expanded 路径（`human.body` 使用公共坐标/旋转；camera 读取/特征/投影/裁剪委托共享实现）。只读 `synth_001` 4 相机×20 点=80 条 Blender 投影参考全部保留：float64 最大误差 `5.5707685795238374e-05 px`（<0.001）、float32 批量 `7.925400800034839e-05 px`（<0.01）、原始 float32 外参正交残差 `7.62026677314509e-08`/det 残差 `5.81487618056542e-08`（≤1e-6 冻结门槛）、原始 roundtrip 最大 `1.2953609535788686e-07 m`（≤1e-6）；历史 `code/azimuth`/Unified `_core`/Blender 只读未改。expanded A（新 CLI compact）/B（legacy 包装实际执行 compact）/C（旧 13 项兼容）各 8/8 最终与语义中间阶段精确一致（`max_abs_diff=0`、compact 三次 `torch.load`），保持 unchanged 6/image_geometry_fit 2、collision_free 8/8、seat_supported 7/8、退出码语义；源文件/契约/ADR-002/守卫/测试已更新，详见 [R4 计划](../migration/r4_core_interfaces.md) 与 [ADR-002](../decisions/ADR-002-coordinates-and-camera.md)。
- R3-D 只在历史初态上完成 R3 总验收：R3 工程验收通过；R4-A 阶段未进入 R4-B、未切换正式默认入口、未删除历史实现、未提交/推送/合并；R4-B 准入建议与后续债务以 R4-A 报告/交接为准（R4-A 未改人体管理/家具表面/验证器/三角化/生成器；52 个 R3-D 历史文件待运行核验、389 个历史文件仅登记未迁移、正式默认入口仍为历史实现）。
- 真实能力边界仍受固定 8 输入与真实覆盖分支限制；缺分支由合成夹具覆盖，未观察到分支不等同永久无用；未执行任何新独立评估、外部生图或训练。
- 后续待单独授权：[路线图](roadmap.md) 中的 R4-C（家具资产身份/单位/地面/原始/渲染/碰撞代理/有限表面与几何查询，含 `chair.py` 输入合法性、硬椅与通用家具契约）、R4-D（公共几何/观测/关节映射/三角化/置信度/遮挡/缓存与重复计算治理，消除跨研究包双向依赖）、R4-E（独立物理验证：碰撞/自交/地面/净空/限位/有限面接触/承重/静力）、R4-F（历史实验/数据/监督/权重/评分影响范围审计）、R5（推理/训练/评分/流程编排分离）、R6（模块/算法/模型/数据/实验五类登记与追溯）、R7（干净部署/完整回归/恢复与全链路验收）及后续 A2（真实图/外部分割掩码/AI 视频/多帧输入验收）。新默认入口、正式权重/选择/物理阈值变更仍需单独授权；本轮未实施上述功能。
- 目标模块、契约与迁移清单见 [模块地图](../architecture/module_map.md)、[迁移总览](../migration/overview.md)、[能力矩阵](../architecture/capability_matrix.md)。
