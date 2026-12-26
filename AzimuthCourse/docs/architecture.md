# Course-11.2 结果边界

索引仅供检索。登记前验证输入、模型、阶段、结果和几何状态，完整记录单独封存，历史缺证据时降级为只读。取消与登记在同一锁内裁决。导出使用独立子目录和已验证输入，不重写历史报告。界面仅消费统一判定 PASS / FAIL / INVALID / NOT_EVALUATED。离线使用，不接入评分真值。

# Course-11.1 本地交互工作台
gui.py 与 workbench/ 单向调用 main.py。仅回环同源会话可启动唯一子任务。结果来自本次运行根内成功收据，历史只读，姿态由 load_stage 校验。显示使用家具坐标米和已配准相机，不叠加人体根变换。上传只接受规定的七个输入文件，输出不提供目录浏览。旧部署仅显式读取资产与公开案例。无训练与评分入口。

# Course-11 部署边界

demo.py 显式选择 P3，main.py 无候选仍为 legacy。部署索引将可信训练来源映射到固定相对文件，开发模式继续使用原件。部署验证先检查索引与签发摘要，再加载权重。推理不读取评分和训练数据。安装目录由 configs/standalone.flag 标识。输出三阶段语义沿用下述契约。回滚时恢复上一版本源码与清单，保留权重原件。

# Course-9T.4 输出契约

显式 P3 保留最终分支的 v1 与 refined 展示对。独立评分按 run.candidate.stages 读取，切换才增加 pre_selected.npz。缺少独立分支证据时禁止替代。两路计算量分账，展示收据保留获选路。

# 课程运行架构与验收边界

## 真实运行依赖闭包

入口 `python -B main.py --case <fresh_rest|fresh_lap|test_high>` 的真实运行链：

1. `azimuth.core.assets`：显式资产根、文件大小与 SHA-256 校验、统一模型与模板定位。
2. `azimuth.prediction.unified.frontend` 与 `_core.dwpose`：YOLOX + DWPose ONNX 视觉前端。
3. `_core.triangulation`、`keypoint_observation`、`frontend_quality`、`local_calibration`：多视角观测、三角化、视觉证据与 `local.pt` 初始线索修正。
4. `runtime.UnifiedV1`：`regress900.pt` 初始姿态与 `gate_240.pt` 接触意图分类、`decoder_30.pt` 腕部/扶手目标解码、SMPL-X 前向与蒙皮。
5. `azimuth.solver.refiner`：Geometry Refiner v2 下半身与上半身约束搜索、逆运动学、碰撞/接触/自交检查、候选排序与回退。
6. `azimuth.core.collision`、`azimuth.core.geometry`：实际消费的 `TRIANGLE_TOLERANCE_M`、`assess_mesh`、`triangle_box_hits` 与 `box_signed_distance`。

仅用于训练、诊断、评分或历史复现的原研究文件不进入运行导入闭包。`_core/pose_train.py` 与 `_core/measure_thigh_contact.py` 虽命名含训练/研究词，但因被推理模块导入而保留，删除会破坏运行。

## 保留项与未修改项

- 模型结构、权重、特征顺序、图像预处理、归一化、相机/人体坐标约定、IK 算法、搜索范围与候选顺序、物理阈值、候选排序与回退规则保持不变。
- `code/azimuth/collision.py` 在课程路线基线 `7dfe1a3` 与当前主线 `d9ce903` 之间只删除了未被引用的辅助函数；实际消费函数实现一致。课程版仅提取被消费的函数。
- 原研究冻结 `research/unified_v1/manifest.json` 与 Refiner v2 源码未修改。

## 等价验收

以封存的 `course-route-20261222` 三例真实回放为旧版对照，同时核对其原始归档来源：

- 3/3 例真实原图运行；
- 11 数组 × 3 例逐字节一致（33/33），检查字段全集、shape、dtype、有限性与字节；
- 5 决策字段 × 3 例一致（15/15）：`mode`、`chosen`、`frozen_hand_route`、`applied_route`、`motion`；
- 4 份模型与 2 个 ONNX、SMPL-X 模板哈希不变；
- 参数更新 0 次；历史评分仅在预测等价后关联，保持原协议 1/3。

## 资产访问

课程源码通过 `configs/assets_manifest.json` 的逻辑 ID 读取资产；不按文件名、mtime 或目录搜索挑选权重。支持开发模式与独立课程模式，二者共用同一逻辑 ID 与内容哈希；`configs/unified_manifest.json` 记录课程运行源码与资产清单的 LF 字节身份，不冒充原始冻结包清单。

## 五个业务模块与调用关系

1. **视觉感知**：`Frontend` 真实读取三张标定 RGB → YOLOX ONNX 检测 → DWPose ONNX 关键点 → 三角化/视觉证据融合 → `local.pt` 修正几何证据。输出 observations、fused evidence、local calibration。
2. **自训练模型预测**：`UnifiedV1` 调用 `regress900.pt` 得到 v1 初始姿态与手状态 logits；`gate_240.pt` 输出接触路线；仅当家具含双扶手且路线非 free/free 时调用 `decoder_30.pt` 更新 active 手臂关节；其他 49 关节保持冻结。
3. **约束搜索与 IK**：`GeometryRefiner` 使用 v1 预测、视觉证据、家具与路线执行下半身/上半身搜索、IK、碰撞/接触/动作保护与候选排序；若需要，v1 arm resolve 分支再次调用共享 decoder。选择结果或回退 v1 均记录在 decision。
4. **几何检测与候选评价**：`physical_metrics` 计算座面/脚部间隙、碰撞三角面、闭合包容、采样穿深与地面穿入；`geometry_checks` 记录精修网格的 guard 谓词，不宣称完整静力/自交认证。
5. **结果输出与展示**：`export.py` 写 11 数组和四个核心文件；`visualization.py` 用真实原图/真实检测点/同一注册相机投影 v1 与精修骨架及轻量网格轮廓；`report.py` 生成离线中文 HTML，严格分层当前测量、历史等价、独立评分与未评估项。

模块契约与单位见 `src/azimuth/contracts.py` 的 `STAGE_CONTRACTS`。

## Course-7.1 独立运行模式与边界

课程源码现明确区分三种运行方式，共享模型定义、人体模板、几何与基础函数，但依赖闭包与访问权限独立：

1. **独立课程推理**：`main.py`、`pipeline.py`、`src/azimuth/**` 与 `configs/`；不导入 `training/`、`diagnostics/course61.py`、历史 `outputs/`、旧工作树或历史审计脚本；不需要历史训练数据与参考标签。资产只经显式 `assets_manifest.json` 逻辑 ID/哈希与显式根读取；课程家具网格使用 `development_base=course` 本地路径。
2. **训练与训练复现**：`training/**` 读取显式 `--data-root`/`--manifest` 或 `AZIMUTH_COURSE_*` 环境变量，按清单身份与 SHA-256 加载；不把固定时间戳历史目录作为唯一定位方式；训练监督/参考姿态不进入推理。
3. **历史研究诊断**：`azimuth.diagnostics.course61` 只作为独立可选工具，路径必须通过显式参数或 `AZIMUTH_HISTORY_*` 指定；不嵌入本机绝对路径或封存审计目录；正式推理不导入该模块。

Course-7.1 复核结论：`decoder_30.pt` 原始 A + `obstacle_v5`（A5）与 B30 + `obstacle_v5`（B5）在开发集均为严格 47/48、布尔通过与碰撞保护一致；A4/B4 为 46/48。A5 可仅用原始四份权重取得开发集 47/48，但已曝光历史回归 `blind_plain` 为 34/36（比 B5 少一个严格成功、hands_both 少一个、forearm_torso 多一个），B5 保持 35/36 且具有可复核收益。因此最终推荐 **B5（B30 研究 checkpoint + `obstacle_v5`）**，课程交付显式依赖 Course-6 B30 候选；A5 保留为不依赖研究 checkpoint 的备选。默认 `legacy`、正式 `expanded` 与正式权重保持不变，不自动替换权重。详细数据与已知限制见 `docs/course71_workflow.md`。

## Forward-rail 的训练与消费边界

数据模块 forward_rail.prepare 按顺序和摘要绑定训练、开发视觉证据，复用冻结 Regression、已指定人体与 CAD。训练用标签构造条件，评估时分别保留已知类别与运行时 Gate。训练与推理共享 ForwardRailTargets，优化器只接触 mapping。历史前臂采样覆盖分区全部三角面顶点，维持 Course-6 的独立构造。训练、预算、选权在 training 侧。预测加载只验证候选及外部固定的验收收据，不导入训练器。三图推理阶段不读取目标网格或参考动作，独立评分在预测封存后运行。

## Course-8.3.1 运行边界

main.py 在分配任务前用 azimuth.bundle 核对外部摘要、四个角色、文件及 Decoder 独立验收，再传入已有 pipeline。Frontend 实际校准原始视觉观测，UnifiedV1 执行 Regression、Gate 和有条件的 Decoder。求解器搜索、IK 及保留原姿逻辑不变。正式预测不反向导入 training。联合开发入口位于 training.evaluation.joint，predict 仅消费原始观测、图像、标定、CAD 与视觉上下文，先写每例预测再封存。score 独立进程校验完整文件集合与摘要后才加载参考缓存。评分端需自行保管 seal.json 的可信副本或摘要。

训练准备生成草案，独立授权与预算仍由 training_budget 负责。零步预检负责技术证据，短跑收据负责真实短跑完成性，独立重载验收负责候选资格。四者互不替代。课程可不加载历史研究 Python，仍需通过本地资产提供历史声明、数据和前置模型。

## Course-9 开发集消融

独立入口 experiments.ablation.runner 在新实例上切换 Frontend.calibration_mode、UpperPose.seed_only、UnifiedV1.skip_decoder / skip_lower 和 GeometryRefiner.skip_upper。只有实验入口设置这些属性。正式 CLI 不接收实验字典，默认模型和策略不变。实验 G0 只使用原有诊断白名单，零映射只替换临时实例。A7 保留手部保护、冻结路线，A8 保留足部意图，A10 复用首摆。评分进程 experiments.ablation.scoring 校验完整十组封存后才读取参考，按参考姿态摘要聚类。研究座面模式只描述两侧有限面窗口，不代表承重。复跑环境和命令见 experiments/ablation/README.md。

## Course-9T.3 显式研究路径
main.py 的 --candidate 仅用于单次标定三图推理，绑定 obstacle_v5 和 configs/course_candidates.json。省略时沿用 legacy 和原权重。original 显式使用打包组合，A 为 8.3.1 复现四模型，二者身份不能互换。P3 共享视觉与主干，分别精修 A 和 B 后根据身体相交、环境、手态、重投影顺序仲裁，同分取 B。result.npz 两阶段同属最终胜出分支，独立首摆选择记入 run.json。研究配置缺失或摘要不符直接失败。导出按本次记录绑定的三图与 CAD 核验，支持课程同拓扑 18 组件椅。没有新增正式物理认证或独立测试权限。

## 标定三图通用重建
main.py 的 general 和工作台通用入口共用 src/azimuth/general。参见该目录 GENERAL_SPEC.md。只依赖课程内冻结推理子集、运行库与显式资产。评分和标签留在程序外。

### 通用入口边界

main.py 分派 general.pipeline，GUI 使用同一命令。workbench.general 负责登记案例、任务隔离、结果摘要和相机展示。通用模式复用课程 Unified 私有几何、人体层与视觉前端。独立评分器不随推理加载。g1 与 cp2 保留历史像素和投票语义，optics 处理异构相机，consistency 处理身份，fitting 求人体，environment 验证局部候选，export 调用既有 Blender 工程。详细接口见 [通用模式](general.md)。

## 纯三图候选的职责

通用模式的 selection.evidence 从多视角支持、拟合人体与场景计算风险，selection.choose 仅消费这两份证据。校准观测改变了拟合目标，旧共同代价对原观测的偏好可能掩盖改进。因此提供显式 cp2_guarded_v1，分开保存原始代价、保护理由与独立评价。pipeline 将实际选中的阶段绑定到根初始化、三维支持、人体与导出。评分程序不参与运行时。原始默认、旧 C4 及配对空镜策略不变。参数和限制见 [通用模式](general.md)。

## 通用重建 1.2　有限平移与分区仲裁

显式 cp2_recovery_v2 仅适用于有 CP2 的纯图分支。T4、C2（校准重权）、C3（再保护支持）先独立拟合，检查后各自在场景中尝试最小向上平移，最多 10 mm，禁止下吸、截断超预算或改变任何局部旋转。原生位移用 NATIVE_AXIS 转置变换，重新前向并检查登记后的输出、几何、接近和视觉证据。关闭几何纠偏则仅评估原候选。该策略用整体平移取代末端局部提案，选后不再二次调整。配对空镜仍走旧轮廓策略。

recovery 模块消费运行时证据，不使用案例身份、目标动作或评分。分区规则区分严格远端阻断、掌腿界面、相邻、边界和模板可解释交叠，未解释保持不确定。选支保留原始支持和环境保护，实际阶段与其根、三维支持及展示绑定。未通过或未认证的输出须显示风险。原有 legacy、cp2_guarded_v1、关闭网络和导出契约保持。完整评分另行封签后进行。

## 通用重建 1.3 多视角证据选择实验

通用重建的 evidence_selection 仅依赖场景观测、模型模板及运行中生成的候选。CLI 与回放调用同一 decide。工作台读本任务的最终文件，不引入评分或训练依赖。

## 工作台内的只读测量

workbench/general.py 在所属会话校验后检查同一任务的实际选支、final 姿态和网格摘要，使用家具系 55 个关节构建单视图 T7。workbench/measurement.py 按选中骨架的编号、名称和本侧三点支持读取观测，计算三维屈曲角及空间弧线。界面按同一 WebGL 投影与实际视口定位，测量状态只在客户端存活。该展示层不写入预测文件，不参与选支、评分、导出或认证。操作与缺测规则见 [工作台](workbench.md)。
