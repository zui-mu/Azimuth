# R3-A 运行时证据摘要（冻结于 R3-A）

本页汇总 R3-A 对正式默认 `expanded` 入口的动态取证、资产身份、黄金回归与边界；详细逐例收据、输入哈希、动态事件和模型生命周期记录位于 R3-A 本地审计目录（`outputs/local_audit/architecture-r3a-*`，忽略目录，不作为 Git 链接目标；本页不包含机器路径）。本页保留 R3-A 冻结记录原值；R3-B 已完成独立 `src/azimuth` 抽取、legacy 包装、严格最终/中间等价、分支/负例与隔离验证并记录于 [R3 计划](../migration/r3_runtime_extraction.md)，R3-A 报告中的统计面积拆分由 R3-B 审计勘误而不覆盖原报告。

## 1. 真实运行范围与冻结协议

- 固定输入：1 个历史黄金样例（`paired_blind_01_combined_same` varied 外观，method=`image_geometry_fit`）加 6 个 `paired_devel_01_{base,combined_opposite,left}` 的 plain/varied 输入，加 1 个公开开发归档中碰撞通过但座面未通过的补充样例（`paired_devel_04_combined_same` plain），合计 8 个输入；3 对 plain/varied 属同一底姿谱系，登记 8 输入 / 5 独立 case 动作谱系，不混为 5 个独立动作数据。
- 决策分支：观察到的真实方法为 `image_geometry_fit` (2/8) 与 `unchanged` (6/8)；公开开发归档没有 `vertical_clearance` 与 `unresolved` 真实样例，已记录缺失并用独立合成夹具验证决策分支，不伪造真实案例。
- 运行矩阵：A（原入口正常）10 次（8 例 + 黄金 2 次独立复跑）、B（原入口动态追踪）8 次、C（最小隔离环境）10 次（8 例 + 黄金 2 次独立复跑）；加 B2 完整捕获重跑 8 次，总 36 次（协议上限 40）。B/B2 原因：捕获规则相对路径匹配缺陷与源文件误报修正，均在 R3-A 工具层修复并记录，不改变输入、资产或算法。
- 环境：Windows + conda Python 3.12；冻结入口内部使用 `torch.set_num_threads(4)` 与 `torch.set_num_interop_threads(1)`，未使用 pilot 的 2 线程配置，未改变 PyTorch 数值环境。

## 2. 数值回归与确定性

- 输入、输出、CLI 与决策层严格比较：A/B/B2/C 与历史黄金输出共 51 条比较全部逐数组、逐字节、逐值精确（max_abs_diff=0.0），`checks.json` 严格相等，stdout 与退出码相等；NPZ 容器 SHA/zip 元数据与解包数组身份分开记录。
- 历史黄金三处输出（`demo/input_only`、`demo/reconstruction`、`runtime_debug_20261210_032551_126`）的 `pose.npz`/`mesh.npz`/`checks.json` 哈希完全一致，且与本次 A/B/B2/C 输出逐数组一致；method=`image_geometry_fit`、collision_free=true、seat_supported=true，初始座面相交三角面 10、初始地面穿入 0.992703 mm、最终为 0。
- 黄金例 A 与 C 各 3 个独立进程（主运行 + rep1/rep2）结果完全一致；缺口分支 `vertical_clearance`、`unresolved` 及 unchanged/image_geometry_fit 分支选择由独立夹具单测覆盖，未依赖真实参考姿态。

## 3. 最小隔离环境与资产身份

- 最小隔离环境位于 R3-A 审计目录，采用仅复制（no hardlinks）的方式，只包含：登记的 49 个 Git 跟踪运行时源文件（静态闭包复核；动态实际导入 37 个）、13 项显式登记的运行资产、以及 8 个最小输入副本（每个仅 `cameras.json` + 三张图像；不含参考姿态/网格、评分标签、训练图集或其他历史实验成果）。
- 资产身份：13 项资产在 Git 对象、当前工作树、本机只读来源、临时隔离环境四处的状态已分别核对；`model/chair.json` 是唯一受 Git 跟踪的资产，`model/smplx/SMPLX_NEUTRAL.npz` 不受 Git 跟踪（修正 R2 `true` 记录）；新工作树默认只需本地 12 项忽略资产即可运行。expanded 权重 SHA-256 `5e0cf568...b1f43898`、geometry 权重 `cea3bce8...f29f31`、upper/lower encoder 及 outcome/decision/training 的哈希绑定由 `scripts/prepare_expanded_replay.py` 校验；任何缺失、哈希错误、decision/outcome 不匹配或权重选择记录不匹配都在复制前拒绝。
- isolated_env 在完全相同 CLI 语义下成功完成全部 8 例 C 运行，且所有 A/B/C 输出数值等价；证明即使不提供历史 `outputs/` 其他实验产物、训练数据集或参考目录，原入口仍可运行。C 运行只读取环境内来源、登记资产、复制的最小输入并写入审计目录内新输出。

## 4. 实际运行时依赖与动态取证

- 实际导入本项目文件 37 个（动态 B2 8 例并集，经 R3-B 勘误）：**`outputs/training/` 13 个 + `code/azimuth/` 24 个**；其中 1 个入口脚本、14 个非入口文件实际执行运行时函数、2 个 class-init-only 文件、20 个仅模块初始化。R2 41 静态中 35 个实际导入（13 outputs + 22 code；1 入口 + 14 非入口函数/类执行 + 2 class-init-only + 18 仅模块初始化）、6 个未被固定运行导入（2 outputs + 4 code/training），应视为条件/未观察而非死代码；R3-A 静态 49（15 outputs + 34 code）新增 2 个动态导入（`code/azimuth/__init__.py`、`code/azimuth/detect.py`），其余 6 个静态推导文件未被实际导入。R3-B 审计 `r3a_errata.json` 记录 37 文件逐文件机器可读分类（入口、函数执行、类实例化、类体、模块初始化、重导出/类型依赖、疑似冗余、未观察符号）。
- 训练/评分边界：`code/azimuth/training/` 22 个静态文件中 18 个被导入、6 个有运行函数/类实例化、12 个仅模块初始化、4 个未导入；动态观察到 `phase45_study.load_locator/load_pose_weights`、`upper_body_net` 网络/像素解码、`geometry_pose_net.project_joints`、`mesh_training.MeshTraining`、`pose_net.unpack_pose` 等训练包内运行符号，但未观察到训练循环、`fit`/`train`/评估批处理函数执行。评分模块 `full_body_refinement_study/assess.py` 仅被顶层导入初始化，其评分函数未执行；`code/azimuth/evaluate.py` 未导入。正式运行时仍禁止依赖训练/评分；R3-B 必须抽取上述少量运行符号而不是复制训练包。
- 实际权重加载（每 B2 run 7 次 torch.load）：`upper_landmark_weights` 1 次、`pose_mesh_contact_stage4` 1 次、`upper_encoder` 1 次、`lower_encoder` 1 次、`geometry_weights` 2 次、`expanded_weights` 1 次；合计 8 例 56 次。`outcome.json`/`decision.json`/training manifests/`model/chair.json`/SMPLX 通过 JSON/np.load 读取而非 torch.load。
- 泄漏检查：动态 B2 8 例修正后的 reference/label 读取为 0、外部工作树源码导入为 0、外部路径读取为 0；隔离 C 环境输入只含允许的三图/相机文件。动态追踪覆盖 Python 层 import、函数调用、open、torch.load；C 扩展内部文件访问不能完整观察，其能力边界由最小隔离运行成功佐证。

## 5. 重复初始化与模型生命周期发现

- `geometry_study.load_model` 每 run 调用 2 次，`geometry/weights.pt` 每 run `torch.load` 2 次；`Refiner.__init__` 创建的第 1 个 `FullBodyNet` 对象随后在 `predict.py` 中被 `run_study.load_model` 返回的第 2 个对象覆盖；最终 `Refiner.model` 指向第 2 个对象。第 2 次加载提供模型结构与 `normal`（mean/scale/fixed 哈希与 geometry checkpoint 一致），随后 `expanded/weights.pt` 的 state 载入该对象；每 run 只执行 1 次 `FullBodyNet.forward`。第 1 次 geometry 加载/建模为重复初始化候选；R3-B 保留并验证新旧加载/前向次数一致，待后续消融。
- `lift_study.setup` 每 run 载入 `upper_landmark_study/results/weights.pt`（locator）与 `pose_mesh_contact_study/results/stage4/selected.pt`（stage4）：各实例化 1 次，但 `full_body.runtime` 丢弃返回值；`ArmPoseFusion.forward` 观察 0 次，setup 的 locator 对象 ID 与最终 `Refiner.tokens` 使用的 locator 对象 ID 不同（后者来自 `upper_encoder`）。这两个加载为疑似冗余；R3-B 抽取后保留相同初始化/加载与 0 次 forward，待后续等价消融；本轮不删除。
- `upper_encoder` 与 `lower_encoder` 各 load 1 次并参与 `UpperBodyNet.forward`（每 run 两次：`Refiner.tokens` 与 `full_body.encode_lower`）；最终 expanded forward 使用唯一模型。`phase45.load_locator` 每 run 2 次、`UpperBodyNet.__init__` 每 run 3 次（含 `lower_locator` 1 次、setup discards 1 次），`FullBodyNet.__init__` 每 run 2 次。
- `outputs/training/lower_body_lift_study/lift_mesh.py`、`lower_body_material_contact_study/floor_head.py`、`lower_body_resolution_study/resolution_study.py`、`lower_body_scene_appearance_study/scene_pose_study.py` 在固定 8 例仅模块初始化、未观察到项目函数调用；`lower_body_lift_study/lift_mesh.py` 与 `floor_head.py` 的类体只在导入时执行，不等于实例被使用；R3-B 需处理别名/转导出链与移除未用导入。

## 6. 入口与唯一拥有权（R3-B 边界）

- 正式默认仍为 `expanded`，入口路径与语义不变；旧 CLI 契约（三台不同标定相机、图像尺寸、零畸变、项目内新输出目录、`collision_free` 退出码 0/2、`seat_supported` 独立记录、decision 绑定）在隔离负例中验证，旧入口正确拒绝的输入单独标注为原有能力；新资产准备/审计工具的前置拒绝不冒充旧入口能力。图像缺失/尺寸不符、相机数/ID 错误、非法/已存在输出路径等现有检查保留；未发现需要新增的旧入口安全行为变更，未重演危险行为。
- R3-B 首批抽取顺序与精确符号行见本地审计 `runtime_extraction_matrix.csv`；公开摘要见 [R3 计划](../migration/r3_runtime_extraction.md)。抽取需按拥有模块保留兼容包装，并通过同一黄金 A/C 精确回归；在 R3-B 前不创建基于历史 outputs 的运行时导入重定向或复制历史源码进 `src/`。
