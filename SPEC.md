---
id: azimuth
parent: null
status: legacy-default
owns: [SPEC.md, architecture.md, AGENTS.md, README.md, .gitignore, docs/, configs/architecture/]
---

# Azimuth

## 职责（Responsibility）

Azimuth 的长期目标是：输入家具公制三维模型与指定人体，批量生成自然、符合动作意图、物理合格且可编辑的人体-家具交互姿态，并以独立验证器作为交付仲裁。当前同时存在正式默认 `expanded` 三图推理、冻结研究组件 Unified v1/Geometry Refiner v2、下一代重建 pilot、视频/机位、单图接触研究与纯几何摆放研究线；各路线能力与成熟度不同，不能混为统一产品能力。

第二条研究线做几何条件下的静态摆放：只读家具几何与中性人体模板，不读图像、相机、配准或参考姿态，输出候选、逐例验收及合格去重结果（允许为空）；它不参与、不改变图像重建路线。当前摆放生成算法不具备晋升证据。

## 对外公开入口（Public Surface）

- [README](README.md) 提供项目目标、真实能力/局限、环境、资产、最短入口、测试与文档导航。[《开发、验证与成果管理规则》](docs/guides/development_rules.md)（v1.2）定义变更分类、问题/测试等级、最小充分验证、证据、交接与恢复要求；[架构](architecture.md) 记录当前程序结构、目标架构概览、关键依赖与 ADR 索引。
- 当前正式入口的发布选择仍为 `expanded`；默认入口、选择结果、配置和权重变更需单独授权；历史路径见 [当前状态](docs/overview/current_status.md)。
- [项目代码](code/SPEC.md) 提供旧重建 CLI 和实验工具；[独立运行时](src/azimuth/SPEC.md) 提供 R3-B 抽取、R3-C 精简/compact 10 项资产布局、R3-D 独立入口回归复核的 `src/azimuth` expanded 等价迁移运行时与 `legacy/expanded/predict.py` 兼容包装；[实验复现子包](experiments/legacy_repro/README.md) 仅保存 R3-D 迁移的独立历史实验纯符号与对应测试，不进入正式运行时；[研究入口](research/SPEC.md) 提供可单独调用的冻结推理/精修；家具摆放规范位于研究/修复分支（不在 main），其历史边界见 [摆放历史](docs/experiments/placement_r1_history.md)。
- 规范与唯一权威契约见 [文档体系](docs/overview/project_goals.md) 与 [坐标](docs/contracts/coordinates.md)/[相机](docs/contracts/camera.md)/[SMPL-X](docs/contracts/smplx.md)/[家具](docs/contracts/furniture.md)/[观测](docs/contracts/observation.md)/[交互](docs/contracts/interaction.md)/[验证](docs/contracts/verification.md)/[实验](docs/contracts/experiment.md)。[资产目录](model/SPEC.md) 定义 CAD、授权 SMPL-X 与本地资产来源；[工作规范](AGENTS.md) 约束开发/复验/提交门禁。
- 未来统一 `azimuth` CLI（`azimuth generate`、`azimuth reconstruct` 等）尚未实现，仅为规划；现有 CLI 与规划入口在文档中分开列出。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 目标依赖单向无环：`core` 不依赖业务模块；`camera`/`human`/`furniture` 不直接依赖训练/评分/实验运行器；`perception` 不读参考姿态与评分标签；`reconstruction` 只依赖合法观测与稳定几何接口；`interaction` 明确语义/候选/承重；`refinement` 不得自行宣布合格；`verification` 独立于生成器/训练器/优化器；`generation` 不得修改验收条件；正式运行时禁止反向依赖 `training`/`experiments`/历史 outputs/评分标签；Blender 与外部模型只经 `adapters`。
- 当前历史技术债（正式入口依赖历史 outputs/training、pilot 双向包依赖、wholebody_eval 混合职责、冻结包几何重复、绝对路径/sys.path）已登记并由静态守卫与迁移清单跟踪，不是目标设计；[依赖规则](docs/architecture/dependencies.md) 记录归属、解决策略与迁移顺序。
- `research` 可依赖 `code` 声明的公开几何入口，历史运行和已有参考资产只读接用；`code` 正式运行时保持独立。数据/资产/权重通过清单与哈希文件契约读取；评分标签留在评分/实验侧；`outputs` 只存运行与证据，新提交不添加 outputs 文件，既有 403 个 outputs Python 为兼容债务。

## 数据契约与不变量（Data Contract & Invariants）

- 坐标与单位遵守唯一权威 [坐标契约](docs/contracts/coordinates.md)：家具系 `+X` 坐者右/`+Y` 家具前/`+Z` 上，米；相机 OpenCV `X_cam=R@X_furn+t`；SMPL-X 原生轴 `+X` 左/`+Y` 上/`+Z` 前，原生 `pose[55,3]`/`translation[3]` 不混家具轴；报告可用毫米/度但底层保持米/弧度。
- 人体模板中性、`beta=0`、比例 1.0、55 关节/10,475 顶点/20,908 三角面；关节编号与皮肤顶点编号是不同索引域；原生姿态/平移与网格变换关系见 [SMPL-X 契约](docs/contracts/smplx.md)。
- 三视图对应同一人物与动作，保留视图顺序、图像尺寸、针孔相机参数、零斜切/畸变校验与家具配准；观测与身份/缓存指纹绑定；运行推理只接允许输入，参考姿态/参考网格/人工标点/评分标签仅进入评分/实验侧。见 [观测契约](docs/contracts/observation.md)。
- 家具原始网格/渲染网格/碰撞代理分开；有限表面包含法向、切向边界与原 CAD 面索引；坐标/接触/验收/资产版本与实验分母定义分别由家具、交互、验证与实验契约拥有；同一测评必须比较同一批输入、评分、阈值、分母与 seed。
- 摆放线 geometry_only 只读公制家具/区域/中性模板/限位/类别/冻结预算，不读图像/相机/配准/参考姿态/既有推理结果；显式 reference_seed_diagnostic 单列，禁止自动切换或合并统计；合法性由从姿态重新前向网格的独立验证器判定，生成器目标值不参与验收。

## 关键取舍与已知边界（Decisions & Known Limits）

- 模块关系、目标目录、依赖与关键取舍由 [architecture.md](architecture.md)、[ADR-001](docs/decisions/ADR-001-architecture-baseline.md)、[ADR-002](docs/decisions/ADR-002-coordinates-and-camera.md)、[ADR-003](docs/decisions/ADR-003-human-smplx-interface.md) 与 [模块地图](docs/architecture/module_map.md) 维护；R2 完成规划/目录/文档/守卫与快照，R3-A/B/C/D 完成独立运行时抽取、消融、403 分类迁移、安全复跑与总验收；R4-A 完成公共坐标/相机统一、synth_001 80 条验证与 expanded 精确回归，R4-A.1 修复 input_frame/near_clip/裁剪整数边界，R4-B 完成人体模板/骨架/姿态/前向蒙皮/区域公共接口统一、flat_hand_mean 文档纠正、E1 历史复验、新 Blender `posed_body.blend` 独立回读与 expanded A/B/C 精确回归，R4-B.1 完成人体输入/索引域/骨架/有限性、Blender 资产身份/路径与来源清单及手指动态回读；R4-B.2 正式纳入开发、验证与成果管理规则并完成版本收口、远端备份与独立恢复验收；R4-B.2.1 完成双精度梯度补验、三分支冻结组件源码绑定、视频配对测试与历史结论勘误；R4-B.3 完成公开确定性合成夹具与真实负控、文档同步、干净检出和架构基础 Draft PR 准备；R4-B.4–R4-B.6.2 完成独立审查、阻断修复与最终复核，架构基础 PR #2 已合并并建立 milestone/architecture-foundation；各历史阶段按授权边界停止，当前实时进度、默认入口与后续边界见 [当前状态](docs/overview/current_status.md)，未进入 R4-C，不切换正式默认入口。
- 正式默认入口仍为历史 `outputs/training/combined_motion_study/predict.py`（历史默认完整实现）；新独立等价入口为 `PYTHONPATH=src python -B -m azimuth.cli.expanded`（候选迁移入口，非默认）；`legacy/expanded/predict.py` 仅薄包装新 CLI 并校验新包来源（非旧默认副本）。新独立 `src/azimuth` 路径不导入历史 outputs/training、旧 `code/azimuth`、研究源码或评分标签。R3-C 优化路径显式支持旧 13 项清单（字节/SHA-256 不变、兼容）与 compact 10 项清单（`azimuth.expanded.compact` v1，独立逻辑 ID/相对布局）；每 run `torch.load` 恰 3 次（expanded/upper_encoder/lower_encoder），`FullBodyNet` 构造 1/forward 1，`UpperBodyNet` 构造 2/forward 2，`ArmPoseFusion` 构造/forward 0；C0–C6 及第二迁移路径 16 个隔离执行/8 个固定输入最终与语义中间阶段 `max_abs_diff=0`，真实分支保持不变（unchanged 6、image_geometry_fit 2、collision_free 8/8、seat_supported 7/8）；R3-D A/B/C 重新隔离 8/8 精确通过。geometry 与 expanded checkpoint 的 state 参数值不同，但 `normal.fixed/mean/scale` 原始字节与 SHA-256 完全一致（勘误旧记录）；R3-C 36 项阶段检查与最终 37 项检查关系见 [R3-D 记录](docs/migration/r3d_history_classification.md)。详见 [R3 计划](docs/migration/r3_runtime_extraction.md)、[安全复跑登记](docs/migration/r3c_safe_replay.md) 与 [运行时证据](docs/architecture/runtime_evidence_r3a.md)。
- 正式运行时边界（R3-B 复核）：实际动态导入项目文件 37 个 = 13 个 outputs + 24 个 `code/azimuth`；R2 41 静态文件中 35 个实际导入、6 个未导入；R3-A 静态 49 新增动态 2 个（`code/azimuth/__init__.py`、`detect.py`）；勘误不覆盖 R3-A 原报告。
- Unified v1 与 Geometry Refiner v2 是冻结研究组件；`expanded` 正式默认切换需单独授权与新证据；pilot 是下一代重建主要来源但存在已知依赖/评分边界；摆放 R1 验证器/几何接口是 R4 候选，生成器留在研究层；R1 历史数字（6/8 初值直接、R1-A 2/8、R1-B 0/8、R1-C 0/24）保持不变。
- 历史输出/旧实验脚本、资产与本地忽略模板按忽略规则管理；历史阶段记录各自保留，当前统一状态、合并里程碑与后续边界见 [当前状态](docs/overview/current_status.md)。历史阶段（R4-B.2 完成规则接入/版本收口/远端备份恢复，R4-B.2.1 完成双精度梯度/冻结组件补验/勘误，R4-B.3 完成测试资产可移植化/架构基础版本收口与 Draft PR 准备，R4-B.4 完成独立审查，R4-B.5 完成相机输入边界阻断修复、梯度负控断言、当前状态文档与测试隔离证据范围纠正，R4-B.6 完成独立增量复核，R4-B.6.1 完成相机与图像联合身份绑定、expanded 集合验证、合法重标定流程与文档/测试收口，R4-B.6.2 完成最终独立复核 PASS 并随 PR #2 合并）；正式默认 `expanded`、冻结权重/阈值/物理判定保持不变，R4-C 尚未开始。R4-B/R4-B.1 人体公共接口、索引/骨架/有限性与 Blender 适配验收已实际接入并保持 expanded 精确等价；历史/冻结实现只读；历史 403 个 outputs Python 全部登记但未全部迁移（仅 3 源文件 5 符号/3 测试文件 7 项语义）；历史兼容、独立实验复现与正式公共能力边界见 [R3-D 记录](docs/migration/r3d_history_classification.md) 与 [R4 计划](docs/migration/r4_core_interfaces.md)。后续 R4-C/R4-D/R4-E/R4-F/R5/R6/R7 与 A2 方向见 [路线图](docs/overview/roadmap.md) 与 [迁移总览](docs/migration/overview.md)，均需单独授权实施。

### R4-C 家具边界

由 pipeline 从 adapters.assets 获取已授权、经内容验证的成员，将身份与路径传入 furniture。家具层仅依赖 core 与基础库，提供家具系米制几何，不裁决交互、静力或物理通过。expanded 在人体初始化前校验硬椅，保留原碰撞盒和座面算法。

### 研究候选预测

独立重放以[预测包契约](docs/contracts/prediction.md)封存精修前后原生参数。预测阶段禁止消费评分证据，分母由冻结任务清单决定。独立评分不改变正式选择。

Expanded 的数据与梯度归 training，候选选择和留出复核归 experiments，正式晋升单独授权。见[训练与选择契约](docs/contracts/expanded_training.md)。
训练候选自带策略与来源身份。历史回放仅在活跃审计根下独占新建结果目录，完成标志绑定选择、诊断与推荐收据。
