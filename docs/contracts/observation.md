# 观测契约

本页定义图像、相机与观测的身份绑定、观测有效性以及运行输入与训练/评分真值的隔离。相机几何引用 [相机契约](camera.md)，人体姿态/网格引用 [SMPL-X 契约](smplx.md)，坐标/单位引用 [坐标契约](coordinates.md)。

## 观测是什么

观测（observation）是从**允许的运行输入**（标定 RGB 图像、相机参数、已声明的家具/模板身份）得到的图像证据与几何证据；观测不等同于真值。`perception` 负责产生图像观测与有效性门控；`reconstruction` 消费合法观测做三角化、观测校准（M1）、粗姿 G1 与姿态重建。

### 输入与身份绑定

- **图像与相机**：观测必须绑定有序图像文件（`images/<camera-id>.png` 等）、相机记录（[相机契约](camera.md)）、图像宽高与相机 ID 顺序；身份校验失败或尺寸不一致即拒绝。R4-B.6.1 起，可信加载器构造不可变 `CalibratedImage` 单视图联合快照（相机 ID/规范化 case root/图片相对路径/文件与 RGB 内容/宽高/格式/K/R/t/distortion/input_frame/额外字段）与显式集合身份的 `CalibratedViewSet`；`load_case_cameras` 保留恰好三相机按 id 排序、缺失 `distortion`/缺省 `input_frame=furniture` 兼容、合法 K/R/t/16维特征/裁剪语义；`load_camera_records`/`load_calibrated_view_set` 支持通用多视角（显式重排/子集需新加载生成新集合身份），expanded 专用 `validate_expanded_camera_view_set` 强制三相机/唯一 ID 与图像/按 id 排序/furniture/零畸变。`validate_calibrated_images_bindings`、`frames`、`observations`、`encode_tokens`、`predict_case`、CLI 与 legacy 包装均验证路径 containment、链接/junction/重定向、缺失/损坏/非 PNG/尺寸不符、重复 ID/图像及联合身份；只接受 loader 签发视图集合，拒绝裸 tuple/list 与外部伪造对象；修改 records/nested 数组/额外字段、旧新标定混用或跨案例视图混用被拒绝。`predict_case` 的 `case_bundle` 仅接受 loader 签发 `CalibratedViewSet`，expanded 错误在图片张量化/裁剪、locator/decode/refine/export 前拒绝；合法重新标定经修改 `cameras.json` 后重新加载得到新快照/新身份。`camera` 负责相机/图像联合身份，`perception` 只做张量化/裁剪/观测；`observations` 仍要求 furniture 裁剪坐标系；非法输入不得产生 pose/mesh/checks；内容哈希不能证明原始物理标定正确。模型输入归一化图像坐标保持像素/宽高定义（非 [-1,1]），下肢裁剪相机与固定椅子工作区域策略由 `camera.crop`/`perception.images` 共享并保持字节一致。
- **案例与注册**：案例必须携带家具/模板身份与版本身份；三图模型要求同一人物/同一动作的三视图，保留视图顺序、图像尺寸、针孔外参、家具配准记录。
- **线索缓存（Unified v1）**：文件夹入口先验证图片与相机顺序、零斜切 `K[0,1]`、完整 CAD，再把三图原图内容/相机 ID 顺序/标定/配准摘要/家具 CAD/前端资产版本指纹绑定到线索缓存。缓存只保存合格张量与来源；历史裸张量缓存需从原图重算后重新生成，不能沿用无身份的错配缓存。
- 观测必须绑定冻结中性 SMPL-X 模板/版本身份；R4-B 起姿态/网格由 `human` 公共前向（`BodyModel`/`kinematics`/`skinning`）计算，`pose[55,3]`/原生 `translation[3]`、`flat_hand_mean=True` literal 手部轴角与 13 字段 NPZ 语义见 [SMPL-X 契约](smplx.md)。观测线索/参考姿态与运行推理的隔离规则不变；手/掌顶点代表点仍待核验。

### 观测有效性

- 二维观测记录至少包含：相机 ID、像素位置、可见度/置信度、有效掩码/存在状态、来源图像/时间；无效观测必须显式标记或不产生，不得以 0 值冒充有效检测。
- 三角化/多视图约束（当前公共实现）：可见度阈值、视线夹角（min parallax 1° 基线）、重投影误差门限（当前 10 px 级别基线/历史设置）、支持视角数；低于两条有效观测保留缺失状态；观测权重为正有限数。
- 冻结模型线索（Unified v1）字段：`foot_xyz_m[4,3]`（左跟、左前掌、右跟、右前掌）、`hand_xyz_m[2,4,3]`（腕、掌根、桡侧、尺侧）、`palm_normal[2,3]`、`pelvis_z_m`；固定 `float32`、有限值、布尔掩码；无效坐标/置信度置零；入口返回 `input_identity`/`evidence_identity` 供下游复查。
- 可见性/遮挡与掩膜：图像轮廓、椅子遮挡/深度判定实验证据由 perception/experiments 管理；真实照片/外部掩膜与 AI 生成图尚未作为已放行通用感知能力；不得引用历史 AI 测试人工标点作为正式运行输入。

## 运行输入与训练/评分真值的隔离（强制）

| 数据类别 | 允许进入运行推理 | 允许进入训练 | 允许进入评分/实验 |
| --- | --- | --- | --- |
| 标定 RGB、相机、家具 CAD、人体模板、显式模型资产 | 是（按身份/哈希校验） | 是（训练侧输入） | 是（作为输入） |
| 观测/线索（由允许输入计算） | 是 | 是（训练特征） | 是 |
| 参考姿态 `pose.npz` / 参考网格 `mesh.npz` / 人工标点 | **否** | 仅训练标签侧且隔离 | 是（评分标签侧） |
| 评分标签、独立评估数据、冻结结果选择真值 | **否** | 仅经明确标注训练标签且与评分分区隔离 | 是（独立评分协议明确授权） |
| 历史 outputs 源码/结果 | 仅兼容迁移期间的登记例外；新正式运行时**否** | 仅显式实验配置 | 作为历史证据只读 |

- 生产推理测试须能在移除评分标签/训练数据/参考数据后仍运行；评分脚本只读封存的预测结果并记录分母；实验/评分目录不得被正式模块导入。
- 每次研究回放保存配置、输入及权重哈希、分母、时间、逐例分数、可复跑命令；动作/接触变化附同视角本地复查图与失败例。

## 当前实现来源与差异

- 当前来源：`code/azimuth/case.py`（案例/相机读取与验证）、`code/azimuth/detect.py`/`reconstruct.py`（MediaPipe 与三角化）、`research/unified_v1/evidence_contract.py`（线索缓存身份/字段）、`research/video_guided_pose/observations/keypoints.py`（pilot 观测映射）、`research/interaction_generation/anchor_perception*` 与实验 `camera_expansion_study` 等。
- 差异：历史多个实验使用不同检测器（MediaPipe Lite、YOLOX-L + DWPose-L）与不同缓存格式；旧案例是 1280×720 合成图，Unified v1 预期 `uint8[3,3,120,160]` 与 `float32[3,16]` 模型张量；三图研究另用 `192×144`/`256×192` 等不同输入尺度。上述张量形状与缓存格式属于各自模型契约，不可默认为统一；R4 建立统一观测/detector 适配接口，保留旧模型适配器与哈希。
- 未统一项：真实照片/AI 图掩码、遮挡身份一致、动态视角、外部视频帧抽取；当前均不宣称已放行。完整清单见本地审计迁移矩阵与分支能力矩阵。

## R4-D.1 标定观测与三维点

`RawObservations` 使用相机加载器签发的有序视图集。每列绑定点名、解剖侧、检测索引及映射版本。像素 [V,J,2] 与置信度 [V,J] 为浮点，检测掩码 [V,J] 为 bool。有效坐标有限，分数非负有限。无效坐标保留历史 NaN 或零及原因，禁止用坐标是否为零判断缺失。可见性可为 visible、occluded 或 unknown，不参与隐式权重换算。native 使用单位变换，work 绑定原图与原标定，另登记从原像素到工作像素的逐视图变换和精确工作内参。

`Observations.raw_a` 直接使用原始置信度。校准分支独立保存坐标、有效掩码、最终可靠度与参数摘要，学习结果通过 learned 提供权重摘要。禁止恢复原始无效槽。仅有效且可靠度大于零的点进入 DLT。二维像素与三维米分别记录。身份链按有序图像及相机、检测快照、校准快照、算法与支持策略逐层哈希，数组包含 dtype、形状与字节。预处理或校准实际依赖的 CAD、模板、掩码与配置须在该层提供摘要。纯二维回放无需模板。无磁盘缓存或模型选择。

`mapping(source)` 提供 expanded 六列、pilot 十二列、mediapipe、unified 二十二列、dwpose 原始 133 槽、smplx 55 关节与 palm 组合定义。未核实槽保持 unknown。身体腕与 pilot 腕同列义，手根独立。检测代理与人体原生中心仅近似对应，脚跟与前掌需皮肤代表点，掌区无已验证顶点。左右始终按人体自身定义。

旧版三视诊断 job 只有五个字段，单独提交一律视为未验证。metadata 为 observations.json 路径，同目录同名 NPZ 必须匹配其中 npz_sha256。metadata_sha256 为 JSON 原字节摘要，rgb_root 为原图目录，rgb 是按 frame_ids 排列的相对文件名数组，rgb_sha256 是对应的原文件 SHA-256 数组。接受已核验 e3-body12/1 DWPose 原像素或 A1 工作像素格式，阈值 0.30，点在画幅半开区间内。收据保存档案来源，不能证明检测器曾被重新执行。公共对象的 V 可变。

显式选择 geometry（1°、3 px）、reconstruct（1°、10 px）或 pilot_g1（2.5°、9 px）。入口对三档均保持检测置信度以隔离阈值。历史无权调用需显式提供单位可靠度。按视图顺序两两枚举，正深度投票，按票数、权重和、加权平方误差负值、锐角视差依次取大，完全同分保留先到者。支持集合不变才接受重拟合。成功记录家具系 point_m、最大支持视差、支持视角 RMSE 和全部有效视角重投影误差，无法正深度投影时该视角为 null。失败保留 visible_views、空 support、空点与空统计量，沿用 insufficient_views、low_parallax、inconsistent_views 且无 reproj_px。Unified v1 独立执行射线与迭代优化，8°、0.05 m、max(4 px, 0.0125 × 图像对角线)，公共 DLT 拒绝该配置。

## R4-D.2 已绑定的重建输入

离线编译器要求外部固定的 runtime.json 原字节 SHA-256。对照其 seal、views.json 每帧检测、RGB 摘要、检测器权重、元数据与 A1 optics.json，仅读出输入白名单。任务在原五字段上增加 masks 路径与 source。source 记录归档及视图摘要、元数据摘要、有序照片摘要、原相机、H、逐槽像素/分数/有效性、掩码摘要和准入、模板及家具摘要。推理要求独立传入编译端登记的 digest(source)，并重新核对实际文件、列映射、槽位、标定与顺序。预处理身份以封存格式、元数据及原观测文件内容为界。调用方必须信任归档并单独保管摘要，整套来源和摘要同时被替换超出该证明范围。没有重新执行检测或验证检测器内部预处理。

工作域沿用 A1 对角正尺度 H，K_work = H K_native，尺寸向上取整，按工作像素中心排除填充区。掩码采用归档的二值工作图和原准入结果。使用原始 RGB 的文件身份，禁止用原图内参解释工作域的点。

G1 使用 pilot_g1，原始髋权重乘 0.12。图像约束阶段为 30 + 80 步上限，轮廓阶段为 4 × 25 步，不额外预热。M1 的 26 列依次为 12 点独热、躯干局部坐标 2、轴与符号有效性 2、置信度、留一状态 3、残差/50 px、三维不确定度/150 mm、对极距离/20 px、CAD 深度差/100 mm、深度不确定度/150 mm 及有效位。CP2 输出局部偏移和可靠度修正，缺测保持缺测。Tier 1 保留原支持时用原置信度重拟合，候选人体使用最终可靠度并解除髋部降权。

原始初始化不足即失败。无有效掩码沿用图像解，M1 标注 no_mask。候选起姿失败回退 candidate_failed。宽 320 px 的可见 IoU 只有严格高于原候选加 1e-6 才采用，差的绝对值小于 1e-6 记 iou_tie，其余回退 iou_lower。输出 coarse_pose 与 baseline 为原生姿态 NPZ，coarse_geometry 与 baseline-mesh 含原生 q/t、家具系 55 关节、10475 顶点和拓扑。位置以米计，旋转为弧度，视差以度计。intermediate.npz 与 receipt.json 保留可用候选、观测、支持及调用记录，无物理认证含义。

## R4-D.3 消费与写入边界

通用观测保留可变点集和有序点名。G1 和 CP2 按列消费前通过 landmarks.require_body12 对照 mapping("pilot")，严格检查映射版本、DWPose 来源、点名、检测列和解剖侧。即使整列重排后按名称三角化仍正确，固定列消费者也拒绝重排。Tier 1 同时验证两份观测来自相同原始快照。低层单点重拟合只接收已选定关节的按相机索引数据。

三个研究命令均要求显式绝对 --project-root。使用 ProjectContext 和 resolve_project_target 将相对输出锚定到项目根。允许 outputs/local_audit 或 outputs/runs 之下的独立运行目录。编译与诊断使用 <run>/<name>.json，重建使用 <run> 或 <run>/<directory>。有子目标时 <run> 必须新建或为空，每次命令使用独立目录，禁止向历史证据目录追加。拟合前和写入前检查路径，最终文件或目录排他创建。只读归档输入沿用原契约。
