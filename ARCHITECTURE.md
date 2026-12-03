# Azimuth 主线架构

项目交付固定目标体型的、可编辑的静态 SMPL-X 人物与输入家具的交互。主线以三张 AI 动作参考图为入口，先恢复一个共同的三维粗姿态，再读取最少的接触关系，由原 CAD 上的物理精修适配目标体型。评估分别使用合成真值和真实 AI 图交付协议。

| 状态 | 权威锚点 | 当前事实 |
| --- | --- | --- |
| 开发主线 | `mainline/mv-recon-refiner`，起点 `1dd5a8df6ca749f60a11dd299db6928ed3f9a620` | 本分支承载本页架构。抗跨视角抖动粗重建、自动接触与粗姿种子的完整编排待实现 |
| 现行发布 | `main@fd32eb4e20484639a27c9b8503bcc7808ff3c718` | 冻结选择仍为 `expanded`，以历史 `results/outcome.json` 的 `recommended` 字段及配套决策哈希为准 |
| 可复用后端 | `milestone/node-b-frozen`、`193cac5`、`8b52add`、`1dd5a8d` | 节点 B、针孔与多视角观察路由、自动拆面、分层坐姿已有独立接口和回归 |
| 粗姿精修研究 | `feat/robust-coarse-refiner` | [P0.5 两阶段精修](research/interaction_generation/P0_ROBUST_REFINER.md) 编排承重落位、粗姿上肢热启与分部位原网格自交求解，保留冻结节点 B 对照 |
| 相机重配准研究 | `feat/camera-cad-registration`，基于 `51cf139` | [P1 图像–CAD 配准](research/interaction_generation/P1_CAMERA_REGISTRATION.md) 在融合前用可见家具轮廓修正针孔相机，或保留原相机。通过 EXP2 合成像素证据与 P0.5 核对局部效果 |
| 主线里程碑 | `milestone/p1-camreg-and-p05@6993b48` | P0.5 和 P1 已快进研发主线。正式发布沿用 `expanded` |
| 粗姿交付研究 | `feat/crack-coarse-delivery-gap` | [P1.5 失败修复入口](research/interaction_generation/P15_COARSE_DELIVERY.md) 先保留通过的 P0.5，然后尝试去扭转与脱穿重启、接触图托底或外侧掌靶 IK。独立验证区分保形与回退 |
| 粗姿交付稳定性 | `mainline/mv-recon-refiner` | [粗姿入口](research/interaction_generation/P15_COARSE_DELIVERY.md) 包含机器精度轴角归零和由精确证书触发的有界下颌微开 |
| 归档研究 | `archive/task4-explorations`，`research/interaction-generation` 的收尾提交 | 随机及结构化提议、批量对照、B 组文字提议手工包保留原位置和复跑能力 |

[架构决策](docs/adr/ADR-001-mv-recon-plus-node-b-mainline.md) · [独立验收](docs/EVALUATION_SPEC.md) · [研发路线](docs/ROADMAP.md) · [分支与门禁](docs/BRANCHING_AND_WORKFLOW.md) · [旧架构与实验证据](docs/ARCHITECTURE_HISTORY.md)

单图接触观测作为独立研究入口。冻结视觉模块从一张 AI 主图生成初姿和图像特征，接触头识别皮肤部位与有限家具区域。三维适配使用同一初姿，依次估计位移、水平旋转和有界关节修正。冻结几何证书负责终验。样本按底姿来源分区，理想锚点仅用于合成诊断。入口及数据契约见[家具交互模块规范](research/interaction_generation/SPEC.md)。

单桌 v1.1 训练研究将有限面上的公制监督封装在数据缓存和损失中。两臂推理继续使用同一多峰接纳和三维适配，从运行时预测封存到查阅参考姿态的顺序由独立入口执行。

## 目标数据流

```mermaid
flowchart LR
    I["三张 AI RGB + 有序相机"] --> R["鲁棒三视角粗重建<br/>待实现与验证"]
    I --> A["可选 P1 配准<br/>需家具掩膜或轮廓证据"]
    A --> R
    R --> P["共同粗姿 q, t + 逐视角证据"]
    P --> M["轻量接触读出与冲突分支<br/>已有契约，自动接入待实现"]
    I --> M
    C["注册原 CAD + 地面"] --> S["有限表面与 BVH"]
    C --> A
    S --> M
    S --> B["节点 B 物理精修<br/>粗姿热启与目标体型适配待集成"]
    P --> B
    M --> B
    T["许可 SMPL-X + 指定 betas"] --> B
    B --> O["精修 q, t, betas / 网格 / 判定证据"]
    O --> E1["轨道 1 合成三维真值"]
    O --> E2["轨道 2 原 CAD / 意图 / 独立自然度"]
    G["封存真值与独立标注"] --> E1
    G --> E2
```

## 模块交接

| 边界 | 数据契约 | 当前接口和待补项 |
| --- | --- | --- |
| 三图与相机进粗重建 | 三张原图、稳定有序的 `view_id`、宽高与图像哈希。标定包括像素内参 `K`、家具系到相机的 `R,t` 与家具配准记录。保存实际读入的裁剪、缩放和变换 | 冻结 [Unified v1 证据契约](research/unified_v1/evidence_contract.py) 已校验三图顺序与缓存身份。新入口需显式描述各视角质量、过度冲突、缺失与拒答。具体接口待集成验证 |
| 粗重建进接触读出及精修 | 有限的 SMPL-X 本地轴角 `pose[55,3]`、原生根平移 `translation[3]`、源形体假设与许可模板身份。派生关节和顶点为家具系米，逐视角观测保留置信度和来源。粗阶段结果独立落盘 | 冻结历史模型可供起点。新主线要验证视角相互支持时输出共同姿态，明显冲突时保留不确定或拒答。记录送给后端的粗姿及对其实际使用情况 |
| 观测进最小接触草图 | 身体部位、家具有限区域候选、关系 `support / touch / clearance / unknown`、可见性、来源视角、置信度和互斥假设。可选二维肢段方向保留原视角及像素轴 | 使用 [草图 v1](research/interaction_generation/interaction_sketch.schema.json) 的 `image_observation`；只有 CAD 绑定才能给出带 CAD 哈希、原区域 ID 的 `cad_bound` 和可选公制落点。分支保持互斥，未知保留未知。最终自动读出器待选型 |
| 精修进交付 | 原 CAD 三角面、可确认的封闭实体与地面；显式目标 `betas[10]`；输出原生姿态、平移、目标形体、可重算网格、原始与精修记录、采用假设、回退或失败原因及源哈希 | [solver.solve](research/interaction_generation/solver.py) 已有草图求解与带已声明接触的 `starting_pose` 路径。后者与草图方向退让目前分开。 [seated_bridge.solve](research/interaction_generation/seated_bridge.py) 是支持先稳坐、再求上身的研究入口。把有效粗姿、草图与目标形体同时接通仍需验收 |
| 交付进独立验收 | 验收重新解码完整网格，使用同一份原 CAD。合成真值、真实 AI 图人工意图参考及盲评标签单独存放，冻结后由评价侧读取 | [验收器](research/interaction_generation/acceptance.py) 已有网格、接触、地面及支撑。双轨运行协议见[验收规范](docs/EVALUATION_SPEC.md)，统一发布汇总仍待建立 |

家具坐标为坐者右、前、上，对应 `+X,+Y,+Z`。历史人体的家具轴映射为 `(-x,z,y)`，原生根平移照原轴序保存。位姿存弧度，投影用像素，长度计算用米，报告可用毫米、度。当前节点 B 验收地面是家具系 `z=0`，接入任意原 CAD 需显式统一地面与相机。源体型与目标体型可以不同，目标形体由任务提供。输出为静态姿态。

## 模块清单

P6D 的三组开发首测由 `research/interaction_generation/p6d_pilot.py` 编排。P6C 路线 A 在同输入上完成选姿与独立意图评分后，`p6d_observations.py` 读取选定终态并形成 P7B 影子收据。人工二维点仅进入独立配对诊断运行。

P6E 通过 `--camera-reregister` 在相同 RGB 上估计每视图有效针孔相机。配准使用人物掩膜外的桌腿轮廓，保留交互桌沿独立检查。每组图共用一套有效相机投影 CAD、三角化人体、计算重投影与生成叠加图。默认入口仍读取开发包标定；独立意图和 P7B 影子读数仅在选定终态后使用。

P6F 在配准后的局部桌沿检查中，用 CAD 桌面投影和当前 RGB 的双侧材质证据识别桌面与人物的交界，使用同视图人体观测避开遮挡的手和前臂。逐站匹配位置随图像门收据保存，供三维重建前独立复核。

P8A 在起姿生成与既有物理求解器之间比较两种候选策略。`p8a_pool.py` 让两臂各自从原 RGB 冷启动人体观测与拟合。真实组共用 P6F 封存有效相机，并在两臂均计入原共享配准成本。`p8a_reach.py` 提供起姿与排序特征，编排器先封存 24 项排名和可进入线上的 Top4，再沿用原选择规则封存各臂终态。随后逐候选完成离线物理审计，最后才开放独立意图评分。`p8a_report.py` 读取这三个阶段的收据，以来源、体型、候选 ID 和姿态哈希关联结果，按同一相机展示两臂的选择和失败。实验范围是两个开发图像来源和一件 CAD。

P9A 将连续可微搜索放在独立 CUDA 进程，输入是只含运行时观测、固定形体、声明接触及有限 CAD 数据的文件。CPU 预计算的 2 mm SDF 只供 CUDA 提供碰撞梯度。CUDA 封存姿态 NPZ 与无标签候选顺序后，CPU 用原网格、可选冻结 P5D 抛光和独立意图评价。P8A 最低皮肤补偿、P9A 的通用起点及单独的热启用于拆分起姿与优化收益。P9A 不接入产品默认链路。

P9A-v2 用运行时接触图编译有限平面，以声明外侧的法向屏障处理薄构件背面，以原 CAD SDF 处理投影域外的碰撞梯度。显式形体对应的全拓扑自交代理与 D1 覆盖率收据可独立复核。CPU 冻结证书保持独立。v2 CUDA 程序对协议和前置门禁校验通过后才更新姿态，沿用同一 CPU 独立意图隔离和字节级负控。

P9A-v3A 保留冻结 v2 作为 `00`，独立交换声明接触链屏障与 D1 覆盖感知的接触吸引。完整原 CAD SDF 继续约束非声明皮肤。裁决器将能量格、raw 或固定 P5D 输出和协议哈希绑定为方法身份，独立终验与 240 秒计费共同决定交付。原样重放与 50 步已知解保持性用于诊断优化过程，冷启盲选用于交付。

v3A 独立负控发现，声明面边带残留的双向 SDF 可将接触链推向构件背侧，投影重叠处也可能漏掉前侧构件。该实验在 `00` 对齐后停止新格，将结论限制在已封存的对照与解析证据。运行时记录停跑收据，继续以独立原网格证书裁决。

Core Mainline 表示主线拟用的职责及已有可复用组件。冻结权重的历史归属见 Legacy Baseline。

| 归类 | 路径与组件 | 当前职责 |
| --- | --- | --- |
| Core Mainline | `code/azimuth/{case,geometry,detect,reconstruct,body}.py` 和 `code/blender/` | 标定 I/O、观测与三角化、人体与渲染公用设施。历史 `fit.py`、`collision.py`、`evaluate.py` 各有原接口，迁移须保留坐标与评分语义 |
| Core Mainline | `code/azimuth/training/{pose_net,train_views,pose_data,view_manifest}.py` | 既有 `MultiViewPose`、数据和训练组件的复用起点。当前仓库无确认的新主线抗 AI 抖动 checkpoint 或发布入口 |
| Core Mainline | `research/interaction_generation/{__init__,sketch,multiview,image_directions,surface_parser}.py`，`interaction_sketch.schema.json` | 包边界、观察与几何绑定、逐相机方向、兼容集合路由、原三角面有限区域解析。表面语义是面积、净空等提供的候选 |
| Core Mainline | `research/interaction_generation/{body,solver,solver_core,seeds,hand_seed,pose_priors,seat_reanchor,seated_wrist}.py` | 目标 SMPL-X 十维形体、稀疏蒙皮与有界阻尼最小二乘、可回退的根和手脚重锚 |
| Core Mainline | `research/interaction_generation/{seated_bridge,seated_foundation,seated_wrist_bridge,thigh_contact}.py` | 坐姿支撑后求轻触、扶手语义别名、原网格下的有限手搭大腿。仅支撑通过的结果记录 `partial_intent` |
| Core Mainline | `research/interaction_generation/{geometry,acceptance,fold_diagnostics,toe_intrinsic}.py` | 进程内 BVH 查询、原网格交叉与双向实体包含、独立自交和静力验收、获准局部模板例外 |
| Core Mainline | `research/interaction_generation/{development,fixture_bank,witness_sit_squat,witness_table,node_b,render_node_b}.py`，`assets/`、`tests/`、`requirements.txt` | 验收见证、冻结夹具、复跑及审阅图。测试辅助代码交给开发或评价入口 |
| Core Mainline 候选 | `research/interaction_generation/contact_readout/`，`batch_conditions.py` 的 CAD 标定渲染 | 读图协议、归一化、后端与独立评分。标定 RGB、深度、掩膜、轮廓可供图像条件和配准。固定位姿提示词批次归档于同文件 |
| Core Mainline 候选 | `research/interaction_generation/camera_registration.py` | 单视角原 CAD 轮廓配准及原相机回退。真实 AI 图上的家具掩膜和遮挡证据需要独立验证 |
| 独立研究 | `research/interaction_generation/{p4_protection,p4_nearfield,p4_joint_search,p4_support}.py` | P4 阶段 2 先导。候选保护独立于搜索。搜索对原 SMPL-X 局部面做试步路径检查，并用原静力 LP 执行自适应支撑门。交付使用独立完整证书和锁定的意图评分 |
| 独立研究 | `research/interaction_generation/boundary_funnel.py` | P5 求解前准入。将源交互转换为适用于目标体型的核心、条件和软约束，并核查有限 CAD 区域的净空与桌下通道 |
| 独立研究 | `research/interaction_generation/{dual_track_evaluator,p5_contact_overlap,semantic_dedup}.py` | P5 侧车评测保留冻结证书，另报严格与局部浅压轨，提供逐面裁片证据和语义合并映射 |
| 独立研究 | `research/interaction_generation/{p5b_e2e,p5b_route_a,p5b_route_b,image_cad_gate,occlusion_limb_completer}.py` | 同案从三视角 RGB 形成粗姿，核对局部 CAD 轮廓、分部位观察与遮挡，分别记录实际交付与影子精修 |
| 独立研究 | `research/interaction_generation/{p5c_proposals,p5c_batch_yield,p5c_review}.py` | 固定开发 CAD 与体型的批量模板基准，复用漏斗、阶段内精修、双轨评测和语义去重。逐案记录求解预算、碰撞证据、去重代表及算力账本 |
| 独立研究 | `research/interaction_generation/{p5d_autopsy,p5d_exact_search,p5d_equivalence,p5d_seed_cleanup}.py` | 归档首尾阻断解剖、试步精确几何与静力 LP 提速及锁定案例配对校验。模板局部清理保留声明接触，独立完整终验不依赖搜索性能路径 |
| 独立研究 | `research/interaction_generation/{p5e_probe,p5e_starts}.py` | 固定后端的起姿三臂探针。解析下肢拼接与有界几何起姿改良共享原接触约束，冻结意图只参与评分 |
| 独立研究 | `research/interaction_generation/p5f_search.py` | 显式联动求解实验开关。违规态连续净改善、原网格扫掠与冻结终验分开判定。默认选项沿用 P4/P5 现有搜索 |
| 独立研究 | `research/interaction_generation/{p6b_image_gate,p6b_kit,p6b_runtime,p6b_slice}.py` | 四腿桌的独立开发垂直切片。校准和可见桌沿质检先行，同预算比较读图候选。参考意图与持证正对照仅在评价端读取 |
| 独立研究 | `research/interaction_generation/p6c_seeding.py` | 四腿桌切片先用目标足底和骨长锁定站姿，再在有限桌面内耦合双掌和上肢方向。复用同一 P6B 开发 CLI，原网格证书与独立意图继续分立 |
| 独立研究 | `research/interaction_generation/{p7b_shadow_audit,b_contact_patch,b_fold_audit,b_shadow_controls}.py` | 仅显式离线回放平面接触斑、冻结承重点 LP 与原网格自交的影子读数。输出独立于产品选择、判分与终验 |
| Legacy Baseline | `research/unified_v1/`，`research/geometry_refiner/` | 冻结三视角推理和可选启发式历史精修，最近共同源码锚点 `fd32eb4` |
| Legacy Baseline | `outputs/training/combined_motion_study/{predict,run_study}.py` 及其他已跟踪历史研究脚本 | `expanded` 发布与历史研究复跑。选择、权重、配置、老评分器按原套件保存 |
| Legacy Baseline | `code/azimuth/{fit,collision,evaluate,stress,head,silhouette,pose_evidence,pilot_poses,expanded_poses}.py` 和其余 `code/azimuth/training/` 历史模块 | 传统拟合、几何盒体评分、合成姿态与变体构建、接触校正和历代训练、评估工具。按旧实验的入口与标签复跑。可共享的标定和人体算子继续由各自源码公开接口提供 |
| Legacy Baseline | `research/contact_calibration_joint_solver/` 在 `research/contact-calibration-joint-solver@c530e87` | P3/P4、冻结 Platt 和阶段 2 对照，P3 权重与配置锚点 `stage1-p3-frozen@e73e882`。该包位于独立分支 |
| Archived Experiments | `research/interaction_generation/{batch_proposals,batch_generate,batch_dedup,batch_sheet,web_vlm}.py` 及 `batch_conditions.py` 提议提示词路径 | 随机/规则提议和批量排名、去重、图板；旧 8 图读图与 H/A 回放适配属诊断。保留相应单测 |
| Archived Experiments | `outputs/local_audit/interaction-seated-bridge-20261127T234312-0600/{web-proposals,web-vlm}/` | 本地 B 组文字提议包和 Task 3 网页回放包，历史收据只读。B 组正式分数尚无 |

**历史三图入口。** [UnifiedV1](research/unified_v1/runtime.py) 经 [CLI](research/unified_v1/__main__.py) 或 `predict(views, furniture, camera_ids=…)` 使用冻结 YOLOX-L/DWPose-L、三角化与 `local`、900 步回归、240 步手部门控与 30 步手解码。核心张量入口使用 CPU `uint8[3,3,120,160]` 和 `float32[3,16]` 相机，输出中性 SMPL-X。历史 `MultiViewPose` 在 [pose_net.py](code/azimuth/training/pose_net.py)，对各视角图像和相机特征均值池化后回归 22 关节和根平移，[train_views.py](code/azimuth/training/train_views.py) 负责三图训练与评估。两者分别作为冻结基线和可复用源码，抗 AI 微不一致能力由新测试证明。

## 依赖与清理登记

P9A-v3A-r2 在独立 CUDA 研究入口叠加有限面接近屏障，同时对完整人体保留一份原 CAD SDF 惩罚。D1 接触吸引、地面与冻结 CPU 证书保持原契约。旧停机运行作为历史证据封存，新实验单独绑定几何正反控、运行源码及输入；解析力方向与整姿质量各有独立证据。

P9A-v3A-r3 单独复验真实 SDF 的分格插值及其导数。CUDA 入口认证同目录预检及 B 的完整执行收据。初始姿态、内部第 0 步及逐步膝角进入独立 CPU 分析。候选盲选仍只读取原有 GPU 读数。

主线运行时允许依赖 `code` 公共人体/几何与 `research` 声明接口，通过显式路径读取 `model` 和配置。根规范和各包 `SPEC.md` 管理接口所有权。可复跑证据落到新 `outputs/` 目录，历史证据只由回放读取。

| 实查到的边界 | 后续处理 |
| --- | --- |
| 核心求解、座椅托底、解析、针孔与路由的源码无到 `batch_proposals`、`batch_generate`、`web_vlm` 的运行时导入。 `batch_generate` 内部按模式导入 `batch_proposals` | 归档包保持单向依赖。接新主线时确认运行时进口不经过批量实验 |
| `batch_conditions.py` 同时含 CAD 渲染与旧批量提示词证据入口；`web_vlm.py` 回放消费带路径、哈希和旧审计来源的手工包 | 复用渲染函数时制订小接口。把手工包留在评测侧。正式入口显式接收相机、CAD、许可模板和配置 |
| `seated_bridge.py` 依赖同包 `_triangle_relation`、腕部私有辅助函数等；`geometry_refiner` 与冻结 v1 的部分对象布局耦合 | 接入时先明确可公开接口和等价性测试。冻结 v1、Refiner v2 原件留在基线侧 |
| `render_node_b.py` 有 `WINDIR` 下 Windows 字体回退。互动 README 和旧审计脚本包含本机解释器、依赖或历史路径；Legacy CLI 有包内/仓库相对资产位置 | 跨机器使用环境变量或参数。本地审计位置只在可复现收据中记录。代码保持原样 |
| `expanded` 的旧发布脚本处于已跟踪 `outputs/training/`，依赖同级历史源码及外部冻结产物 | 保留现行发布复跑。主线使用显式源包，旧脚本逐项保留归属 |

静态检查覆盖三个运行时子树、历史入口及主要训练组件。重组涉及文档和链接校验路径；包与数据文件留在既有目录。
