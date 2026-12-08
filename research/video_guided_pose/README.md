# E2–E3 标定与首次几何粗摆

从 Azimuth 根目录运行，使用 Python 3.12、NumPy、PyTorch 和 OpenCV CPU。
工作目录下准备一个新的本地忽略输出目录。Blender、FFmpeg 和 FFprobe 通过绝对路径传入。
本轮用 Blender 5.2.3 LTS 与支持 `libx264rgb` 的 FFmpeg。

## 本地资产准备

独立复验使用已验收的 E1 `asset_manifest.json`、同目录 `posed_body.blend` 和原始四腿桌 `table_variant.obj`。
原 CAD 来自 Node B 冻结夹具，SHA-256 以 E1 清单为准。许可 `SMPLX_NEUTRAL.npz` 通过 `$neutralTemplate` 显式传入。
在另一工作树复跑时只需重新绑定这些本机路径，不改清单哈希。E2 的 `planner/` 保存三个原始规划文件。
E3 的已知姿态与输入锁源自 P6C 中性案例，核对同一 CAD 和模板后只在合成夹具及评分使用。
两份冻结 ONNX `yolox_l.onnx` 和 `dw-ll_ucoco_384.onnx` 由此前本地物化的 Unified v1 资产目录提供。
运行时根据其清单复核文件，不从仓库自动下载。E2/E3 的 `protocol.json` 保存每次实际命令和输入身份。

单测的 `AZIMUTH_MODEL_DIR` 指向含 `seated_pose.npz` 和 `smplx/SMPLX_NEUTRAL.npz` 的本地模型目录，
`AZIMUTH_EXPANDED_GEOMETRY` 指向本地 `expanded_pose_geometry` 资产目录，`TEMP` 和 `TMP` 指向新审计目录。
冻结复验从具备清单内 ONNX 和许可模板的隔离运行树执行 Unified v1，再跑同原始三图、同 CAD 的 Refiner v2 封存冒烟。
独立验收归档为本地 `e23-independent-review-20261203T-post/REPORT.md`，该目录的 `regression/run.md` 保存实际资产配置。

## E2 素材

在独立的 camera-planning checkout 固定提交 `67f7f5c054d7b43a16e6bddf07ea5b6c76492ec0`。
使用其 `plan` 入口或 `camera_planning.planner.plan` API。
用 E1 原桌 AABB 作唯一目标，世界轴 Z 向上、地面零、米制，开启开放路径。
锁定五机位、种子 17、1280×720 和 32 mm 焦距。
首例实际规划请求和规划器输出随本地 E2 审计清单记录。规划器的隔离环境仅需为该入口提供 NumPy、Pydantic 2 和 PyYAML。
`$plannerOutput` 内应包含 `request.json`、`cameras.json` 和 `camera_path.json`。

```powershell
$env:PYTHONPATH = 'research;code'
python -B -m video_guided_pose camera-assets --manifest $e1Manifest --cad $cad --template $neutralTemplate --planner-output $plannerOutput --blender $blender --ffmpeg $ffmpeg --ffprobe $ffprobe --output $e2Out
```

检查 `e2_verification.json`、`empty_orbit.mp4`、`scale_reference.png`、`camera_track.json` 和无损源帧。
视频用无损 RGB H.264 保留标定边缘。需要常用 4:2:0 面向后续工具的版本时，须另做转码和校验。

## E3 配对与独立回读

首例使用 P6C 中性双掌撑桌终态 `neutral/A_clean_multi/coupled_palm_foot_reach-final.npz` 及该轮 `input-lock.json`。
两份未跟踪的 ONNX 由 `$dwposeWeights` 指定，使用冻结 Unified v1 清单核对。G0 和 G1 使用同一 E2 轨迹。

```powershell
python -B -m video_guided_pose geometry-compare --track (Join-Path $e2Out 'camera_track.json') --manifest $e1Manifest --cad $cad --template $neutralTemplate --truth-pose $truthPose --truth-lock $truthLock --weights $dwposeWeights --blender $blender --output $e3Out
python -B -m video_guided_pose geometry-fit --observations (Join-Path $e3Out 'g1_input/observations.json') --template $neutralTemplate --output $newFitOut
python -B -m video_guided_pose geometry-fit --verify --template $neutralTemplate --output $newFitOut
python -B -m unittest discover -s research/video_guided_pose/geometry/tests -v
```

`REPORT.md` 与 `e3_verification.json` 分别给配对摘要和逐点实测，`e3_comparison.png` 展示五个原机位。
原生 `coarse_pose.npz` 绑定本地模板，已处在家具系对应的位姿。独立回读证据在各臂的 `pose_readback.json`。
先查 E2 的逐帧投影，再查 G0 理想点，随后比较 G1 和同掩码 G0。若 G1 缺少站位所需的视差或躯干锚点，查看该臂的三角化收据。

| 指标 | 口径 |
| --- | --- |
| 12 点三角位置误差 | 双肩、肘、腕、髋、膝、踝的三角位置相对合成真值，按有效点给中位数及最大值，单列 12 点分母。 |
| 12 点绝对 / 去根 MPJPE | 粗摆后同一组关节的平均距离。绝对值在家具系直接比较，去根各自扣除骨盆位置。 |
| 55 关节绝对 MPJPE | 包含手指、面部与其他未直接观测关节的家具系逐关节平均距离。 |
| 全网格 PVE | 原拓扑 10,475 个逐索引顶点的家具系平均距离，不进行刚性对齐。 |
| 骨盆误差 | 第 0 号骨盆关节的三轴与欧氏误差。它独立于 12 点统计，也不等同于左右髋中点。 |

留出帧像素分数使用画幅和正深度判定。真实视频缺少独立三维真值时，MPJPE、PVE 和骨盆真值误差记为不适用。

## E3 末端与可编辑人体交接

```powershell
python -B -m video_guided_pose geometry-handoff --e3 $e3Out --manifest $e1Manifest --cad $cad --template $neutralTemplate --blender $blender --output $handoffOut
```

该入口读取已经通过验收的四帧缓存和 G1 初姿。读取、重建和输出文件各自以哈希核对。
`distal_evidence.json` 区分腕关节、足部表面代理、手部关节代理与缺失对应。可见性用冻结检测置信度和原 CAD 射线证据记录，
人体自遮挡另记未核实。掌平面要求相同两帧支持不共线的腕和 MCP。
`handoff.json` 分开记录交付副本的误差和原 G1 相对合成真值的误差。用 Blender 单独打开 `posed_body.blend` 即可在 Pose Mode 编辑。
保存时计算完整起姿的姿态修形，动态修形的独立新进程验证覆盖左肘。

## E4 本地视频导入

```powershell
python -B -m video_guided_pose video-kit --e2 $e2Out --manifest $e1Manifest --cad $cad --output $kit
python -B -m video_guided_pose video-import --kit $kit --video $originalVideo --kind manual --generation-meta $generationMeta --ffprobe $ffprobe --output $videoAudit
python -B -m video_guided_pose video-import --kit $kit --video $pairedBlenderVideo --kind paired_synthetic --pair-manifest $renderReceipt --template $neutralTemplate --weights $dwposeWeights --ffprobe $ffprobe --output $pairedAudit
```

手工交接用空镜、站姿尺度照和通用提示词。生成后交回原视频和已填的元数据，保留原码流。
库存片用 `--kind stock`，按实际来源标明预画交互图或站姿尺度照。手工或库存导入出具原始时轴与联系表，
待独立核实家具相机后进入粗摆。合成配对凭来源收据和原帧验证固定相机后，可直接复验四拟合一留出的 G1。

## L4 四姿自训接线

先按 [M06](dataset/README.md) 准备四个独立训练底姿和一份固定回归，再按 [M08](training/README.md)
训练并锁定权重。[M07](model/README.md) 在只含运行时文件的新进程中预测。
指标以未经精修的输出与 G1 比较。四姿同属开发集。

```powershell
& $py -B -m video_guided_pose asset-export-pose --prediction "$prediction/prediction.json" --assets $assets --output "$run/editable"
```

在新 Blender 进程里以模型预测为参考，对比根变换、55 个关节和原皮肤顶点，并检查左肘编辑与恢复。

## L5 四家具预检

正式配对执行入口、零更新验收与独立评分见 [L5 训练说明](training/README.md#l5-配对启动与评分)。

用同一零初始化模型预检开发桌和扶手椅。全量数据需通过逐家具原 CAD、相机、动作谱系和标签核验。
运行目录缺少合格姿态时，核验命令保留缺额收据并返回未就绪。

```powershell
& $py -B -m video_guided_pose.dataset preflight --protocol $draft --fixtures $twoFixtures --output $preflightOut
& $py -B -m video_guided_pose.dataset compile-l5 --scope development --sources $sources --output $development
& $py -B -m video_guided_pose.dataset verify --protocol $protocol --dataset $dataset --output $datasetReceipt
& $py -B -m video_guided_pose.training verify-protocol --protocol $protocol --dataset $dataset --output $gateReceipt
```

独立授权和制样由单独的 `compile-l5 --scope independent` 进程执行，开发清单只引用封存收据。
使用 `model predict-l5` 复验运行时的逐家具绑定。

## L5 四视角观测权重研究

显式入口只试验三角化观测权重。相机、人体、检测有效掩码和原 G1 拟合配置沿用冻结版本。没有足够特征时使用原置信度。
完整配对在独立运行目录登记，开发集评分只在粗摆结果封存后读取。需要复验已保存的研究权重时运行

```powershell
& $py -B -m video_guided_pose.geometry.reliability --observations $fourViewObservations --template $neutralTemplate --checkpoint $researchWeights --output $coarseOut
```

结果含 `triangulation-weights.json`、`triangulation.json` 和原 G1 格式的姿态、网格及收据。训练、评分真值与权重留在本地运行目录。
正式粗摆继续使用 `geometry-fit`。

## 标准三视图几何基线

按前视、左侧视、正上视提供三张相机锁绑定的原始图。固定 DWPose 与 G1 只进行一次检测和几何拟合。三维点、首姿和后处理按各自收据验收。

```powershell
& $py -B -m video_guided_pose.geometry.standard_views --camera-lock $cameraLock --rgb $standardRgb --template $neutralTemplate --dwpose-weights $dwposeWeights --output $standardFitOut
```

锁清单的 `cameras` 按 `front`、`left_side`、`top` 排列，`rgb_sha256` 同序。RGB 文件名为对应相机 ID 加 `.png`。仍用原 12 点映射、置信度门、2.5° 视差和 9 px 内点窗。原四视图接口不变。

### 可见轮廓研究

用同机位、同棚拍光照的空桌 RGB 提取可见人体，先复核掩码叠图。掩码依赖受控的中性黏土人物和灰蓝背景配色。用原桌三角面算候选可见深度，保留封存 G1 的全部关键点及其支持视图。

```powershell
& $py -B -m video_guided_pose.geometry.visible_silhouette extract --baseline $standardRun --empty-rgb $emptyRgb --output $maskDir
& $py -B -m video_guided_pose.geometry.visible_silhouette fit --baseline $standardRun --mask-dir $maskDir --cad-mesh $cadArrays --cad-sha256 $cadArraysSha --template $neutralTemplate --output $silhouetteOut
```

附加阶段默认使用已有的四轮轮廓配对，每轮最多 25 个优化步。候选单独封存，沿用原 P5D 接触候选、预算和冻结终验。

### 冻结 local.pt 配对验收

本地运行目录里的 `fit_pair.py` 复用 Unified v1 原始三视角 22 点观测、三角化和冻结校准。两臂共用同一 G1 起点和原二维点，
只改变进入 `geometry/local_targets.py` 的腕掌、法向和足点值。地面和座高来自原注册 CAD。查看两臂的 `fit-receipt.json` 复核皮肤目标及前后残差。
原姿、声明接触、配对评分与 Blender 导出在封存后执行，复跑见本地 `run.md`。

## L5 标定三视图整身重建

研究入口覆盖批量编译、一次整身残差训练、独立重载、六姿 P5D 与冻结评分。命令和输入格式见 [训练复跑](training/README.md#l5-三视图整身候选)。
