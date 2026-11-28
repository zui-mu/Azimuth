# Azimuth

Azimuth 从三张标定参考图获得可编辑的静态 SMPL-X 交互。当前开发主线以三视角 AI 图恢复粗姿，将最低限度的接触证据交给节点 B 和原 CAD 完成精修。完整编排和鲁棒性验证见[主线架构](ARCHITECTURE.md)与[研发路线](docs/ROADMAP.md)。当前发布入口为历史冻结的 `expanded`。

目前从同一动作的三张标定 RGB 图预测全身 SMPL-X 姿态，用几何精修检查座面、椅子和地面。组合动作扩充版在36个留出姿势、两种外观上将组合动作关节误差从42.24降至39.54 mm，72次精修结果均通过碰撞检查，68次同时通过座面接触检查。每脚抬起判定约66%，仍需改善。[最新实验报告](outputs/training/combined_motion_study/report.md) · [三图推理入口](outputs/training/combined_motion_study/predict.py)

## 三图直接预测的历史研究记录

研究分支使用三张标定图和公制家具，一次预测 69 个 SMPL-X 参数。原 C 组在长凳和床沿的 24 个留出姿势、两种外观上有 19/48 组同时通过动作、碰撞和座面检查。局部家具几何和多机位抽样经过了独立对照；最新多机位试验在换家具、动作和机位后有 5/48 条记录联合通过，分母是 16 个姿势和三个训练种子，输入使用 Blender 提供的支撑状态与脚高。[三图直接预测](outputs/training/direct_pose_geometry_study/report.md) · [局部家具与接触](outputs/training/local_contact_study/report.md) · [机位组合实验](outputs/training/multiview_triplet_study/report.md)

当时的扶手研究计划检验 AI 多视角图中能否保持手侧和动作，并让手掌落在真实扶手表面。方案包含改变动作、升高扶手和单视角画错三种对照。[扶手交互训练计划](outputs/training/armrest_interaction_study/plan.md)

扶手训练分支的首轮小试包含 20 个姿势与家具组合、120 张标定合成图。训练机位的五类动作匹配从原 C 的 4/20 提高到 20/20，换三台相机后为 8/20。两组三图各有 8 个需要搭扶手的案例，通过掌面接触的均为 0。该权重作为诊断实验保存在本地。[首轮结果与复现方式](outputs/training/armrest_interaction_study/train_pilot_report.md)

## 仓库与本地资源

仓库保存源码、测试和椅子几何。复跑依赖本地的 `data/`、`model/` 中的场景与模型资产，以及部分实验的已有检查点。请按原目录放置这些资源，SMPL-X 模型需要从官方渠道按其许可单独获取。训练检查点和评估结果写入 `outputs/`。仅克隆仓库可以查看和开发源码，完整复跑及依赖数据的测试需要先准备原实验资源。

`outputs/training/` 下提交的是实验脚本和报告。训练图片、模型权重、逐例评估、Blender 场景以及归档实验保存在本地。报告中的本地产物路径可用来定位对应文件。当前三图流程需要 `model/smplx/SMPLX_NEUTRAL.npz`、`model/chair.json`、扩充版权重及其训练与选择记录，另需上肢、下肢和初始化所依赖的既有权重。具体目录见[组合动作训练报告](outputs/training/combined_motion_study/report.md)。

## 第一组实验 synth_001

- `model/` 保存椅子、SMPL-X 和已有的参考坐姿。
- `data/cases/synth_001/images/` 保存正面、坐者左前方、坐者右前方的三张 1280×720 RGB 图。根目录的 `cameras.json` 只包含这三台输入相机。
- `data/cases/synth_001/reference/` 保存留出侧视图及其相机，以及 12 个身体关节、8 个椅面顶底角点的三维坐标和四视角投影。
- `outputs/synth_001/calibration/` 保存 4 张叠加图、三角化关节和误差。青色是关节及骨架，黄色是椅角，白色十字是 Blender 参考投影。侧视图能显示被挡住的已知关节。

三维坐标使用米。椅面上表面中心为原点，+X 指向坐者右侧，+Y 朝椅前，+Z 向上。相机采用 OpenCV 坐标约定，右、下、前为正。用 `X_cam = R @ X_chair + t` 将椅子坐标变换到相机，再用 K 投影到像素。合成相机采用零畸变。

标定验证从 Blender 导出的精确二维点恢复三维关节，误差衡量相机与坐标实现的一致性。照片自动检测的结果另存于 MediaPipe 实验目录。

## 复跑

在本项目根目录打开 PowerShell。以下例子使用 PATH 中的 Blender。也可在本机设置 `AZIMUTH_BLENDER` 指定解释器。图像重渲染到新试次目录。已有图像时，可直接运行第二段中的核对命令，将 `synth_001_replay` 换为 `synth_001`。

```powershell
& $(if ($env:AZIMUTH_BLENDER) { $env:AZIMUTH_BLENDER } else { 'blender' }) -b --factory-startup .\model\seated.blend `
    -t 8 --python-exit-code 1 -P .\code\blender\render_case.py -- `
    --output .\data\cases\synth_001_replay
```

用装有 NumPy 和 Pillow 的 Python 运行相机核对与测试。

```powershell
python -m pip install -r .\code\requirements.txt
Set-Location .\code
python -m azimuth verify-case --case ..\data\cases\synth_001_replay --output ..\outputs\synth_001_replay\calibration
python -m unittest discover -s tests -v
```

验收目标为四视角最大投影误差小于 1 像素，使用三台输入相机恢复的最大三维关节误差小于 0.05 mm。三角化与盒体距离函数沿用课设合成骨架基线。

## 从图片检测并重建关节

MediaPipe 官方 Lite 模型在 `model/pose_landmarker_lite.task`。上面的依赖安装命令也会安装固定版本的 MediaPipe。进入 `code/` 后运行。

```powershell
python -m azimuth reconstruct-joints --case ..\data\cases\synth_001 --model ..\model\pose_landmarker_lite.task --output ..\outputs\synth_001\mediapipe_lite --evaluate
```

`observations.json` 保存每个输入视角的二维坐标、可见度和有效标记。`joints.json` 保存各三维关节、状态和参与估计的相机。初始阈值为 0.5 可见度、1° 视线夹角和 10 像素三角化重投影门限，作为后续比较的固定基线。低于两条有效观测时保留缺失状态。输入阶段只读三张照片与其相机参数。`--evaluate` 额外读取参考数据，输出叠加图与 `metrics.json`。

在 `synth_001` 上，36 条二维观测全部通过可见度门限，12 个关节均有三维估计，其中 6 个由两台相机支持、6 个由三台支持。与 Blender 的 SMPL-X 内部关节中心比较，平均二维差为 13.69 px，三维平均差为 45.37 mm，留出侧视图平均重投影差为 14.06 px。双髋三维差接近 100 mm。差值同时包含检测误差与关节定义差异。这是一组合成灰模图的基线，后续用它检验人体拟合的改善。

[MediaPipe Pose Landmarker 与官方 Lite 模型](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#models)


## 从照片拟合 SMPL-X 坐姿

本阶段在 Python 3.12、PyTorch 2.15.0 CPU 版与 Blender 5.2.3 上运行。先按上文安装依赖并生成 `observations.json`。使用 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 安装与本机匹配的 CPU 版。重算已有坐姿时，Python 与 Blender 实际网格的最大顶点差为 0.00117 mm，面拓扑相同。正式拟合使用通用坐姿和三角化位置作为初值。

从项目根目录进入 PowerShell。下例用新目录复跑三个对照，输出 `fit.npz`、`mesh.npz`、`joints.json`、四张叠加图和 `metrics.json`。每次 Blender 导出均保存场景并重新打开核对人体与椅子。

```powershell
$project = (Get-Location).Path
$blender = $(if ($env:AZIMUTH_BLENDER) { $env:AZIMUTH_BLENDER } else { 'blender' })
Set-Location .\code
foreach ($mode in @('image_only', 'collision', 'contact')) {
    $out = Join-Path $project "outputs\synth_001_replay\$mode"
    python -m azimuth fit-pose --case ..\data\cases\synth_001 --observations ..\outputs\synth_001\mediapipe_lite\observations.json --model ..\model\smplx\SMPLX_NEUTRAL.npz --chair ..\model\chair.json --mode $mode --output $out --evaluate
    if ($LASTEXITCODE -ne 0) { break }
    & $blender -b --factory-startup ..\model\chair.blend -t 8 --python-exit-code 1 -P .\blender\export_scene.py -- --mesh "$out\mesh.npz" --output "$out\scene.blend" --preview "$out\side.png"
    if ($LASTEXITCODE -ne 0) { break }
}
```

三组共用图像观测和初值。图像项用稳健损失，髋点权重乘 0.12，以减轻 MediaPipe 与 SMPL-X 髋关节定义差异。仅切换环境约束。座面和脚底项的目标间隙为 0.5 mm，最终逐部件检测时，碰撞盒的每个面向内收 0.1 mm 作为数值容差。`--evaluate` 在拟合结束后读入 Blender 参考关节和留出侧视图。每个场景使用已求解的静态网格，姿势另存到 `fit.npz`，可以计算或导入新的网格。

| synth_001 | 输入观测平均误差 px | 参考三维平均误差 mm | 留出视角平均误差 px | 左/右座面间隙 mm | 穿透 |
|---|---:|---:|---:|---:|---|
| 仅图像 | 10.11 | 34.38 | 11.03 | 37.54 / 39.72 | 未检出 |
| 加避碰 | 10.11 | 34.38 | 11.03 | 37.54 / 39.72 | 未检出 |
| 加接触 | 13.02 | 21.30 | 5.80 | 0.65 / 0.82 | 未检出 |

接触版左右脚的脚跟和前掌间隙约 0.77–3.88 mm。`synth_001` 说明座面接触可以修正悬空。碰撞检测也用人为下移的参考网格验证过，原始图像拟合在当前样本上没有产生椅子穿透。


## 穿模和遮挡对照

[synth_001 压力测试指标](outputs/synth_001/stress/metrics.json)包含两个受控实验。

- 穿模测试将参考姿态关节下移 28 mm 后生成精确二维观测，三种拟合共用观测和初值。仅图像、加避碰、加接触的最大采样穿入深度分别为 13.98、0.29、0.14 mm，座面相交三角面分别为 110、12、6。后两组仍有残余相交，指标采用碰撞盒向内收 0.1 mm 的核验设置。另将参考网格下移 12 mm，用于独立检查检测器。
- 从真实运行的 MediaPipe 观测中移除右斜视图的左膝点，前视和左斜视仍能支持三角化。接触拟合的左膝三维误差由 19.56 mm 增至 31.25 mm。移除全部视角的右踝点后，三角化保留空值，接触拟合由姿势和几何先验估计的位置相差 75.49 mm，见相应的关节来源文件。
- [12 组试采的自动检测扫描](outputs/synth_001/stress/pilot_scan.json)中，仅图像拟合没有检出座椅穿透。两组出现地面穿入。椅面穿透修正的数据来自上面的受控试验。

从项目根目录执行以下命令。压力测试使用固定 4 个 PyTorch CPU 线程。

```powershell
$project = (Get-Location).Path
Set-Location .\code
python -m azimuth.stress --project $project --output ..\outputs\synth_001_replay\stress
```

## 关节点可靠性试训

12 个坐姿的渲染数据位于 data/cases/pilot_001 至 pilot_012，每组有三张输入图、一张留出侧视图及标定参数、参考坐标。生成姿态和实际渲染用网格位于 data/training/pilot_geometry。坐姿检查了椅子、地面、手与腿、左右手间的相交，机位绕椅子小范围变化。所有试次共享同一把硬椅和 SMPL-X 中性体型。

训练集、验证集和测试集分别有 8、2、2 个基础姿态。432 个观测位置中，有 408 个能生成训练用的三视角特征，其余按不可评分保留。误差在图像对角线 0.75% 以内的点标为可靠，相当于 1280×720 图上约 11 像素。标签测量与 SMPL-X 内部关节投影的一致性，受关节定义差异影响。模型使用可见度、存在置信度、关节类别、极线与重投影误差和视线夹角。标准化参数只用训练集计算，验证集选择轮次和分类阈值。

本地用 CPU 训练了 120 轮逻辑回归。权重记录特征顺序、标准化参数和训练数据散列，保存后重载分数一致。软加权使用预测分数，分类阈值仅用于分类评价。缺少合格三视角时，回退到可用的可见度权重。两测试姿态 72 条记录的分类准确率为 81.9%，F1 为 0.840。

| 权重 | 估计三维关节 | 三角化平均误差 mm | 接触拟合平均误差 mm | 拟合后的留出视角误差 px |
|---|---:|---:|---:|---:|
| 等权 | 24/24 | 50.77 | 25.64 | 7.02 |
| 可见度与几何规则 | 24/24 | 50.08 | 23.89 | 6.88 |
| 学习权重 | 24/24 | 49.90 | 23.17 | 5.94 |

完整拟合对照共用初始姿态、髋点系数和碰撞及接触损失。学习版两组最终网格仍分别有 4、2 个座椅相交三角面。因此本阶段将学习版本保留为实验选项。当前数据规模只够检验训练与评估流程，后续扩充不同姿态、机位和实拍条件。

在同一个 code 目录用以下命令复跑。把运行设备设为 cuda 即可用已安装的 CUDA 版 PyTorch 运行训练。云端训练时仅需代码和 features.json。

```powershell
python -m azimuth.training.build_pilot --cases ..\data\cases --model ..\model\pose_landmarker_lite.task --output ..\data\training\pilot_replay
python -m azimuth.training.train --features ..\data\training\pilot_replay\features.json --output ..\outputs\training\pilot_replay --device cpu
python -m azimuth.training.compare --cases ..\data\cases --training-data ..\data\training\pilot_replay --weights ..\outputs\training\pilot_replay\weights.json --output ..\outputs\training\pilot_replay --fit-project ..
```

重新生成试采姿态和渲染时，仍在 code 目录执行，Blender 输出放入独立目录。

```powershell
python -m azimuth.pilot_poses --model-dir ..\model --output ..\data\training\pilot_geometry_replay
& $(if ($env:AZIMUTH_BLENDER) { $env:AZIMUTH_BLENDER } else { 'blender' }) -b --factory-startup ..\model\seated.blend -t 8 --python-exit-code 1 -P .\blender\render_pilot.py -- --geometry ..\data\training\pilot_geometry_replay --output ..\data\pilot_renders_replay
```



## 头部点和可见轮廓对照

每个样本用同一组标定输入图、通用初值和椅子接触约束，比较三种求解。body 使用原身体点，head 额外使用 MediaPipe 鼻尖和双耳并开放颈部、头部旋转，head_silhouette 再使用三张输入图的人体可见掩膜。掩膜由 Blender 渲染，椅子遮住人体的部分计为背景。该实验检验准确二维轮廓的增益。真实照片的自动分割尚未接入。

轮廓项对当前网格按相机投影，用深度区分人体和椅子，冻结最近轮廓点的双向匹配后优化姿态，再更新匹配，共四轮。轮廓求解用宽 320 像素的掩膜，评测用宽 640 像素；所有误差换回原图尺度。鼻尖与双耳中点的向量用来测量头部朝向。四组结果分别在各自第四个相机的图像上核对人体前景的交并比、轮廓距离和关节点误差。侧视图、参考头部方向及三维参考姿态只用于求解后评测。

| 样本 | 头部朝向误差 °，原版 / 加头部点 / 再加轮廓 | 留出侧视轮廓 IoU，原版 / 加头部点 / 再加轮廓 | 参考三维关节误差 mm，原版 / 加头部点 / 再加轮廓 |
|---|---:|---:|---:|
| synth_001 | 9.78 / 2.69 / 2.34 | 0.829 / 0.876 / 0.898 | 21.30 / 21.07 / 16.17 |
| pilot_002 | 18.71 / 0.72 / 1.07 | 0.741 / 0.827 / 0.859 | 31.94 / 29.70 / 21.01 |
| pilot_006 | 9.40 / 4.63 / 4.31 | 0.833 / 0.877 / 0.906 | 19.31 / 19.11 / 12.95 |
| head_turn_001 | 34.92 / 15.23 / 14.79 | 0.759 / 0.838 / 0.875 | 28.08 / 27.13 / 18.68 |

head_turn_001 从 pilot_006 派生，只改变颈部与头部，单独列为压力样本。可靠性训练脚本的 pilot_* 数据选择不包含它。四组轮廓版的座面间隙为 0.28–3.51 mm，在内缩 0.1 mm 的检查下均未检出椅子相交或地面穿透。手掌与手指仍使用当前姿态先验。此轮比较优化目标，没有再训练权重，主拟合命令沿用原有默认行为。

从项目根目录运行。已有掩膜时可跳过第一条命令。实验结果写到独立复跑目录。

```powershell
$project = (Get-Location).Path
$blender = $(if ($env:AZIMUTH_BLENDER) { $env:AZIMUTH_BLENDER } else { 'blender' })
& $blender -b --factory-startup .\model\seated.blend -t 8 --python-exit-code 1 -P .\code\blender\render_masks.py -- --project $project --output .\data\evidence_replay --cases synth_001 pilot_002 pilot_006 head_turn_001
Set-Location .\code
python -m azimuth.pose_evidence --project .. --masks ..\data\evidence --output ..\outputs\pose_evidence_replay --cases synth_001 pilot_002 pilot_006 head_turn_001
& $blender -b --factory-startup -t 8 --python-exit-code 1 -P .\blender\render_pose_review.py -- --chair ..\model\chair.blend --cases ..\data\cases --results ..\outputs\pose_evidence_replay --pairs synth_001/body synth_001/head synth_001/head_silhouette head_turn_001/head_silhouette
```

结果汇总位于 outputs/pose_evidence 下的各样本目录。comparison.png 采用相同的第四个相机和裁切范围。



## 三视角 RGB 直接预测 SMPL-X 初值

这项监督学习实验使用三张 192×144 RGB 图和相应的相机内外参。共享卷积编码器处理每个视角，融合图像与对应的 16 个相机数值后沿视角取平均，输出 69 个数值：全局朝向、21 组身体关节旋转和三维平移。旋转沿用 SMPL-X 原生轴角，平移用米，体型固定为中性模板，面部表情和手部使用训练集平均姿态。Blender 提供标签。训练损失由参数误差和 SMPL-X 前向骨架的 13 个三维关节点误差组成。

固定 8/2/2 个姿势的训练、验证、测试划分。每组只有三个输入视角，第四张保留给评测。标准化只使用训练集，验证集选择 100 轮中的检查点。同一套网络另外用全零图像训练相机对照。随后分别把训练集均值、RGB 模型和三角化初值送入现有的坐姿接触拟合，三种初始化使用相同优化流程和接触权重，姿态先验各自以初始姿势为中心。精修使用 MediaPipe 身体与头部观测，当前对照没有使用轮廓。参考姿势只在评估阶段读取。

| 两组留出姿势的平均误差 | 三维关节（mm） | 网格顶点（mm） |
|---|---:|---:|
| 训练集平均姿态 | 12.25 | 21.25 |
| 仅相机参数网络 | 11.79 | 19.52 |
| RGB + 相机参数网络 | 15.36 | 15.13 |
| 训练集均值 + 精修 | 25.18 | 15.00 |
| RGB 预测 + 精修 | 24.87 | 15.25 |
| 三角化初值 + 精修 | 24.40 | 26.11 |

两组测试姿态都派生自既有普通坐姿。RGB 模型的初始网格更贴近真值，关节点误差则高于均值和相机对照。现有样本的机位与姿势编号有关联，相机对照可能利用这种相关性。轮廓、贴座和碰撞是后续系统验证指标，当前拟合在部分样本上仍检测到相交。派生的转头样本单列为压力检查。它的初始头朝向误差 23.09°，精修后 15.09°，未进入普通样本平均值。

复跑在 Azimuth 的 code 目录进行。沿用 Python 3.12、Torch、NumPy、Pillow 和 MediaPipe。输入试次按已有 cameras.json 与 images 结构组织。predict 命令的原始预测只读三张图、相机和模型资产，加入 --refine 后再用 MediaPipe 与椅子约束。原始输出 pose.npz 与 mesh.npz，分别保存 SMPL-X 参数和三维网格，可用 Blender 导出脚本查看。运行结果目录应为新的路径。

```powershell
$run = '..\outputs\training\rgb_pose_replay'
python -m azimuth.training.pose_train train --project .. --output $run --epochs 100 --device cpu
python -m azimuth.training.pose_train evaluate --project .. --weights-dir $run --output "$run\evaluation"
python -m azimuth.training.pose_train predict --project .. --case ..\data\cases\pilot_006 --weights "$run\rgb\weights.pt" --output "$run\inference" --refine
```

支持将训练设备设为 cuda。正式扩充数据时应让不同姿势共用相同机位组，并为同一姿势拍摄多组机位，按基础姿势划分数据。首轮权重位于 outputs/training/rgb_pose_pilot/rgb/weights.pt。


## 共享机位与分辨率训练对照

multiview_v2 包含 12 个姿态 × 1,152 个共享机位，共 13,824 张 256×192 图片。沿用 8/2/2 姿态划分，机位分为 1,080/36/36 个训练、验证和测试机位，实际训练图为 8,640 张。每一步抽取三个训练机位，同一批不同姿态使用同一个机位组合。所有姿态共享相机表，避免通过机位编号推断姿态。

分辨率实验保持数据、网络、损失、增强和评价机位组合一致，比较 192×144 与原生 256×192。每组最多 30,000 步。验证误差停止改善时降低学习率，连续 4,000 步未改善至少 0.02 mm 时提前停止，但至少训练 12,000 步。权重始终保存实际最低验证误差的检查点。验证指标包含骨盆在内的 13 个关节，测试表中的 MPJPE 为 12 个肢体关节，二者口径不同。

从项目 code 目录执行以下命令。B 组将 image-width/image-height 改为 256/192，并使用新的 output 路径。独立重复训练仅更改 seed，evaluation-seed 保持 2026。

```powershell
python -m azimuth.training.train_views --project .. --dataset ..\data\training\multiview_v2 --output ..\outputs\training\rgb_multiview_v2_a192_replay --image-width 192 --image-height 144 --steps 30000 --batch-size 8 --triplets 32 --threads 4 --device cpu --seed 2026 --evaluation-seed 2026 --eval-interval 100 --lr-patience 10 --lr-factor 0.5 --improvement-mm 0.02 --min-lr 0.00001 --early-stop-patience 4000 --early-stop-min-steps 12000 --train-only
```

每次验证后以原子写入保存 training_state.pt，包含当前模型、最优模型、优化器、调度器、随机数状态与进度。意外中断后原命令追加 --resume，恢复到最后一次验证保存点。不能在续跑时修改数据、分辨率、训练种子、预算或调度参数。已提前停止的实验再次 resume 不会继续训练。training.json 记录实时进度，rgb/curve.json 和 camera_only/curve.json 记录训练曲线。

先完成 A/B 的 train-only，再根据 validation_joint_mm 选择分辨率。对选中配置更换训练种子重复一次。随后使用原参数加 --resume，并去掉 --train-only，生成 evaluation.json。测试包括原始 RGB、错误姿态图片、零图片相机模型与训练均值对照。已有权重不含 image_size 字段时按 192×144 读取，新权重由其元数据指定尺寸，混合对照分别从原图做预处理。

该实验仍仅覆盖同一合成椅子、中性体型和少量相近坐姿。推理需要照片对应的已标定相机。当前目标函数尚未包含网格穿透或接触项，不能由关节误差推出“不穿模”，也不能据此声称已具备真实照片或任意新动作的重建能力。

本轮训练、相机对照、评估已完成。下表中的训练步数为 RGB 实际完成步数，三组相机对照均训练 12,000 步。A/B 使用相同的最高步数和提前停止规则，实际完成步数不同。重复试验保持评价照片不变，更换初始化与训练抽样种子。

| 实验 | 分辨率 | RGB 完成步数 / 最佳步数 | 最低验证误差（13 点，mm） | 新姿态新机位（12 点，mm） | 熟悉姿态新机位（12 点，mm） |
|---|---|---:|---:|---:|---:|
| A，seed2026 | 192×144 | 15100 / 11100 | 17.036 | 13.331 | 16.320 |
| B，seed2026 | 256×192 | 12000 / 1300 | 18.612 | 13.383 | 17.767 |
| A 复验，seed2027 | 192×144 | 12000 / 7700 | 16.988 | 12.046 | 15.849 |
| 之前 v2，固定学习率 | 192×144 | 12000 / 9300 | 16.309 | 13.166 | 15.962 |

分辨率按验证误差选择 A，决定记录在测试运行前写入 selection.json。新姿态的均值基线为 12.2455 mm。复验虽略低于均值，但仍高于该轮相机对照的 11.449 mm 和同机位错图对照的 11.774 mm。三轮均未显示正确照片在未见姿态上的稳定优势。每组 64 个测试三图组合仅对应两个相近姿态，不能当作 64 个独立动作。上一轮使用不同学习率与预算，和它的差异不能单独归因于分辨率。

完整逐姿态、逐机位组合指标位于 outputs/training/resolution_study/summary.json。三组模型各在 rgb_multiview_v2_a192、rgb_multiview_v2_b256、rgb_multiview_v2_a192_seed2027 下。A 组 demo/reconstruction/scene.blend 已保存并重开核对，网格顶点完全一致；该单个示例的椅子、地面相交检查均为零，不能据此保证所有输出无穿模。

复验曾因 Windows 进度读取句柄短暂阻止原子替换而中断。已复现并修复，加入最多 1.26 秒的有界重试，从第 600 步完整状态恢复。训练参数和抽样过程未改变。现有 47 项测试通过，包括中断续跑等价、发布失败恢复、分辨率和评价种子隔离检查。




## 扩充基础坐姿与三视角 RGB 训练对照

`multiview_poses_v1` 保留 `multiview_v2` 的 12 个基础坐姿、原始图像及划分，加入 24 个基础坐姿。姿态按基础姿势分组划分，同一姿势的各视角留在同一组。所有姿态共用 1,152 个标定机位，机位另分为 1,080/36/36 个训练、验证、测试机位。数据集共 36 个姿态、41,472 张原生 256×192 图像。

| 姿态来源 | 训练池 | 验证 | 测试 | 合计 |
|---|---:|---:|---:|---:|
| 原有 | 8 | 2 | 2 | 12 |
| 新增 | 16 | 4 | 4 | 24 |
| 合计 | 24 | 6 | 6 | 36 |

基线仅用原有 8 个训练姿态（8,640 张训练图），扩充组用训练池全部 24 个姿态（25,920 张训练图）。各组分别用实际训练子集计算参数均值、尺度及固定关节先验。每步抽取三个训练机位，同一批的不同姿态使用相同机位组合。两组共用验证姿态、测试姿态和固定机位组合，每个姿态评估 32 个三图组合。评估同时汇报留出姿态和训练池姿态，分别列出原有、新增及逐姿态指标。新增的 16 个训练池姿态只参与扩充组训练。

网络以三张 192×144 RGB 图及其对应相机内外参为输入，回归 69 个 SMPL-X 参数，包括全局朝向、21 组身体关节轴角和三维平移。两组使用相同网络、增强、参数损失和三维关节损失，训练与评估种子均为 2026。最多训练 30,000 步，每 100 步评估一次，沿用学习率调度和提前停止规则。各组实际训练步数可不同。保存和比较 RGB 检查点以最低验证误差为准。验证误差包含骨盆在内的 13 个关节，测试 MPJPE 为 12 个肢体关节，另报骨盆误差。

五种评估输入或对照如下。

| 评估项 | 输入 |
|---|---|
| `rgb` | 姿态与机位均正确的三张照片和相机参数 |
| `training_mean` | 该组实际训练子集的平均姿态 |
| `camera_only` | 用全零图像单独训练的同结构网络，输入仍含相机参数 |
| `rgb_shuffled` | 保留相机参数和三个机位，在同一评估划分内循环替换为其他姿态的照片 |
| `rgb_shuffled_within_origin` | 保留相机参数和三个机位，分别在原有姿态组和新增姿态组内循环替换为其他姿态的照片 |

### 复跑

在项目根目录用 Blender 从已审核的几何目录渲染，输出到新的复跑目录。每次最多渲染 6,000 张新图，重复相同命令直至 `manifest.json` 的 `complete` 为 `true`。训练前核对完整解码、原图字节、相机标定、姿态标签与分组划分。

```powershell
$project = (Get-Location).Path
$dataset = Join-Path $project 'data\training\multiview_poses_v1_replay'
& $(if ($env:AZIMUTH_BLENDER) { $env:AZIMUTH_BLENDER } else { 'blender' }) -b --factory-startup .\model\seated.blend `
    -t 6 --python-exit-code 1 -P .\code\blender\render_pose_expansion.py -- `
    --project $project --geometry .\data\training\expanded_pose_geometry `
    --base-dataset .\data\training\multiview_v2 --output $dataset --new-image-limit 6000
```

已有完整数据时，可将 `$dataset` 指向 `data/training/multiview_poses_v1`。以下在 `code/` 目录使用项目 Python 环境，先运行数据审核，确认通过后再训练。保留命令中的变量以便继续训练和汇总。

```powershell
Set-Location .\code
python -m azimuth.training.audit_expanded_data --project $project --dataset $dataset `
    --base-image-hashes ..\data\training\multiview_v2\audit\image_hashes.json `
    --output ..\outputs\training\pose_expansion_audit_replay
$common = @('--project', $project, '--dataset', $dataset, '--device', 'cpu', '--threads', '4',
    '--image-width', '192', '--image-height', '144', '--steps', '30000', '--batch-size', '8',
    '--triplets', '32', '--seed', '2026', '--evaluation-seed', '2026', '--eval-interval', '100',
    '--lr-patience', '10', '--lr-factor', '0.5', '--improvement-mm', '0.02', '--min-lr', '0.00001',
    '--early-stop-patience', '4000', '--early-stop-min-steps', '12000')
$baseline = '..\outputs\training\rgb_pose_expansion_baseline8_replay'
$expanded = '..\outputs\training\rgb_pose_expansion_train24_replay'
$oldPoses = '..\outputs\training\pose_expansion_study\train_pose_ids_baseline8.json'
python -m azimuth.training.train_views @common --output $baseline --training-pose-ids $oldPoses --train-only
python -m azimuth.training.train_views @common --output $expanded --train-only
```

训练中断时，在原命令末尾追加 `--resume`。两组训练都结束后，将各自命令的 `--train-only` 换成 `--resume`，生成 `evaluation.json`。验证结果可指定报告展示的检查点，两组权重及测试指标均保留。

```powershell
python -m azimuth.training.compare_expansion --baseline $baseline --expanded $expanded --dataset $dataset `
    --output ..\outputs\training\pose_expansion_study\summary_replay.json
```

### 评估与核验

全量审核解码了 41,472 张 RGB PNG，错误、缺失、多余或 RGB 像素完全相同的图像均为零。继承的 13,824 张图与历史图像的字节和哈希全部一致。独立复算的最大投影差为 0.000281 px。[数据审核报告](data/training/multiview_poses_v1/audit/audit_report.json)

| 训练组 | 模型 | 完成步数 | 最佳步数 | 最低验证误差（13 点，mm） |
|---|---|---:|---:|---:|
| 基线 8 姿态 | RGB | 12,000 | 3,100 | 79.071 |
| 基线 8 姿态 | 仅相机 | 12,000 | 400 | 79.630 |
| 扩充 24 姿态 | RGB | 12,000 | 1 | 59.315 |
| 扩充 24 姿态 | 仅相机 | 12,000 | 1 | 59.274 |

四个模型均按预设规则提前停止。扩充组 RGB 的第 1 步已经完成一次优化更新。之后的训练未降低其最低验证误差。报告按验证误差选用扩充组 RGB 检查点展示。

| 留出姿态（测试机位） | 训练组 | 正确 RGB | 训练均值 | 仅相机 | 同机位错图 | 同来源同机位错图 |
|---|---|---:|---:|---:|---:|---:|
| 全部 6 个 | 基线 8 | 81.279 | 82.523 | 82.025 | 81.627 | 81.616 |
| 全部 6 个 | 扩充 24 | 65.144 | 65.044 | 65.057 | 65.145 | 65.145 |
| 原有 2 个 | 基线 8 | 10.918 | 12.246 | 11.458 | 10.957 | 10.930 |
| 原有 2 个 | 扩充 24 | 83.272 | 80.624 | 84.331 | 83.272 | 83.272 |
| 新增 4 个 | 基线 8 | 116.460 | 117.662 | 117.309 | 116.962 | 116.959 |
| 新增 4 个 | 扩充 24 | 56.080 | 57.253 | 55.420 | 56.081 | 56.082 |

上表均为 12 个肢体关节的 MPJPE（mm），每个姿态使用相同的 32 个机位组合。扩充组降低了全部六个留出姿态的平均误差，四个新增姿态各自改善 45.85–71.78 mm，两个原有姿态各自恶化 69.88–74.83 mm。扩充组的训练均值对照也呈现同样的变化方向，说明更换训练子集后的姿态先验足以产生这种变化。新增四个姿态上，扩充组正确 RGB 比自身训练均值低 1.173 mm，但比仅相机模型高 0.660 mm，且四个姿态逐一比较均落后于仅相机模型。保留机位、替换为同来源错图后，扩充组平均误差仅上升 0.00124 mm，逐姿态变化在 −0.00053 至 +0.00399 mm 之间。总误差下降不足以作为模型学会从照片恢复姿态的证据。[六组汇总与逐姿态结果](outputs/training/pose_expansion_study/summary.json)

预先固定的独立推理示例 `seated_003` 使用首个测试机位组合 `view_144`、`view_171`、`view_200`。独立预测和批量评估的最大顶点差为 0.000209 mm，面拓扑一致。Blender 保存并重开后顶点差为零，椅子仍在场景中。该组三图的关节 MPJPE 为 22.979 mm，网格平均顶点误差为 38.628 mm。未检测到椅子相交，地面穿入深度为 1.442 mm，左、右座面间隙分别为 1.137 和 1.976 mm。

测试使用同一把合成硬椅和同一 SMPL-X 中性体型。新增姿态主要扩展手臂动作，手指沿用姿态先验。32 个机位组合是同一姿态的重复观测，新增测试动作仍只有四个。训练目标未包含网格接触或穿透项，网格接触需单独检查。实验结论限于这一合成数据设置。

本轮数据、训练、固定测试和独立推理实验已经完成；“根据照片准确恢复动作”这一效果尚未通过对照检验。新增目录、分组、续跑和表面检查相关测试与既有测试共 67 项通过。阶段进度为：第一阶段机位与分辨率实验完成；第二阶段动作扩充和对照训练完成；第三阶段图像特征与相机几何融合、第四阶段网格接触与穿透约束尚未开始。后续应先改善模型利用照片的能力，再检验碰撞和接触约束。

可直接打开 [预测场景](outputs/training/rgb_pose_expansion_train24/demo/reconstruction/scene.blend) 旋转检查，查看 [参考正面](outputs/training/rgb_pose_expansion_train24/demo/reference_front.png)、[预测正面](outputs/training/rgb_pose_expansion_train24/demo/prediction_front.png) 和 [预测侧面](outputs/training/rgb_pose_expansion_train24/demo/prediction_side.png)。该示例的头部朝向有明显偏差。它是预先选定的单个示例，不能代替全部测试结果。



## 图像学习诊断：历史权重与固定机位小样本

2026-11-15 完成。先比较上一轮验证选出的第1步权重与实际训练到第12,000步的权重，再用固定机位检查原有网络能否学会不同动作。沿用同一 SMPL-X、椅子、三视角 RGB 网络与原有参数/关节损失。这是训练样本诊断，下面的极低误差不能作为未见样本准确率。

只从原有训练划分选择 `pilot_001`、`seated_016`、`seated_011`、`seated_002`、`seated_024`、`seated_023` 六个动作，使用共享机位 `view_009`、`extra_0165`、`extra_0741`。动作按训练标签的关节差异选择，机位按标定、完整构图和分离角度选择，未参考预测结果。六个动作的两两13关节平均距离为59.08–147.54 mm；18张输入图均完整容纳人体，最小网格顶点边界余量7.48 px。[固定输入与选择证据](outputs/training/image_learning_diagnostic/selection.json)

历史权重诊断另使用24个训练动作、8组预先固定的训练机位。下表误差都包含骨盆，共13个关节，和前文12肢体关节测试 MPJPE 的口径不同。

| 历史权重 | 固定6动作/3机位误差 mm | 24训练动作×8组机位误差 mm | 换图引起的平均预测位移 mm（后者） |
|---|---:|---:|---:|
| 验证选出的第1步 | 65.522 | 64.373 | 0.0189 |
| 最终第12,000步 | 65.945 | 63.620 | 0.8778 |

两组权重的图像编码器都存在有限、非零的梯度，隔离副本执行一次优化后权重确实改变。最终权重比第1步更受图片影响，但仍不能准确还原这批训练动作。仅“选回早期检查点”不足以解释现象。[完整历史权重诊断](outputs/training/image_learning_diagnostic/checkpoint_probe/checkpoint_probe.json)

小样本训练从随机初始化开始，种子2026，6样本全批次、192×144、4个CPU线程、AdamW学习率0.001/权重衰减0.001，不使用外观增强或学习率调度。参数标准化和固定姿态只由这6个训练标签计算。最多4000步，每50步检查一次。预设门槛为每个动作平均13关节误差≤5 mm、换图后最近的标准动作正确、相对原动作的错图误差比正确图至少增加20 mm，连续三次通过才停止。

RGB 在第200/250/300步连续通过，于第300步结束。仅相机网络使用相同初始化和相同300步预算，其图片输入恒为零。下表使用两个网络各自的最终第300步权重。

| 固定6动作/3机位 | 平均13关节误差 mm | 说明 |
|---|---:|---|
| RGB，正确照片 | 0.012994 | 最差单个动作平均误差0.030683 mm |
| RGB，换入其他动作照片，对原动作评分 | 106.692 | 输出已经跟随照片变化 |
| RGB，换入其他动作照片，对换入动作评分 | 0.012994 | 六个动作身份全部对应正确 |
| 仅相机网络，最终第300步 | 61.431 | 同机位条件下无法靠相机区分动作 |

RGB 的最佳和最终权重均为第300步。仅相机网络若按“最差动作误差最低”选取，最佳是第1步，平均误差62.261 mm；这个检查点也保留，但没有用它代替表中的同预算最终对照。新权重的均值、尺度与固定关节先验均经独立复算，与源标签逐位一致。[小样本结果与完整控制指标](outputs/training/image_learning_diagnostic/fixed_camera/summary.json)

保持这6个动作不变，在上述8组未用于本次小样本训练的训练机位上做前向检查，不更新模型。平均13关节误差升至65.480 mm。它证明网络能学会固定图像和动作的对应，但还不能迁移到这些新机位。小样本实验同时简化了动作数量、机位抽样、外观增强和学习率安排，因此尚未隔离出上一轮失败的单一原因。[换机位检查](outputs/training/image_learning_diagnostic/fixed_camera/transfer_check.json)

六个动作均通过正式 `pose_train predict` 命令独立预测，输入目录只有图片和标定，不含参考姿态。与批量输出相比最大顶点差不超过0.000481 mm，面拓扑一致。每个预测场景均保存并重新打开，顶点差为零且椅子保持不变。六个训练样本的平均网格顶点误差范围为0.0074–0.0460 mm；在现有0.1 mm内缩容差检查下，未检出椅子相交和地面穿入。这个结果来自对已知姿态的准确拟合，当前仍未训练接触或防穿模损失，不能推广到新输入。

新增5项诊断测试与既有67项测试共72项通过。独立审查发现的源权重子集/分辨率不一致问题已增加拒绝校验，并通过先失败后通过的回归测试验证。历史数据和权重保持原样。

[前三个动作对照图](outputs/training/image_learning_diagnostic/fixed_camera/comparison_1.png) · [后三个动作对照图](outputs/training/image_learning_diagnostic/fixed_camera/comparison_2.png) · [展开双臂的预测场景](outputs/training/image_learning_diagnostic/fixed_camera/predictions/seated_016/scene.blend)

从项目 `code` 目录可使用下列命令复跑到新目录。probe目前明确限于本轮24训练姿态、192×144的RGB源权重，会拒绝不一致的训练子集、图像尺寸或数据指纹。train只使用selection指定的训练样本。输出目录必须不存在。

```powershell
python -m azimuth.training.image_diagnostic --mode probe --project .. --dataset ..\data\training\multiview_poses_v1 --selection ..\outputs\training\image_learning_diagnostic\selection.json --source-run ..\outputs\training\rgb_pose_expansion_train24 --output ..\outputs\training\image_probe_replay
python -m azimuth.training.image_diagnostic --mode train --project .. --dataset ..\data\training\multiview_poses_v1 --selection ..\outputs\training\image_learning_diagnostic\selection.json --output ..\outputs\training\image_fixed_replay
```

本轮完成了历史检查点诊断和固定机位学习验证。下一步保持6个动作与训练设置固定，逐步增加机位并留出未参与训练的机位评估；再单独检验增强与学习率的影响。几何融合架构和接触约束尚未实现。已经看过的旧测试结果继续作为历史对照，最终盲测需要另行封存独立样本。



## 已知动作的机位扩展：渐进与直接训练

2026-11-15 完成。保持上一轮6个动作、SMPL-X体型、椅子、网络、参数标准化与损失不变，比较逐步扩展机位与直接使用全部机位。两组都从固定机位诊断第300步RGB权重开始，重新建立相同AdamW优化器，各追加6000步；渐进组切换阶段时继续沿用模型和优化器状态。固定机位模型作为冻结基线，不是额外训练6000步的第三组。

训练设置：192×144，6动作全批次，每一步所有动作使用同一组三机位；学习率0.001、权重衰减0.001、种子2026、4个CPU线程，无外观增强或学习率调度。三机位之间的方位角差至少25°，每200步在固定验证组合上评估。没有重新拍摄图片。

| 训练安排 | 第1–2000步 | 第2001–4000步 | 第4001–6000步 |
|---|---:|---:|---:|
| 渐进组 | 12机位 | 48机位 | 144机位 |
| 直接组 | 144机位 | 144机位 | 144机位 |

12机位从原3机位附近选择；48、144机位覆盖水平360°，每30°区间分别4、12个机位。因此渐进过程同时扩大机位数量和覆盖范围，不能把结果只归因于数量。所有入选机位对6个人体网格均满足完整入镜、至少2px边界余量、人体图像高度至少80px；俯仰范围−10°到55°、滚转绝对值≤8°。画面内仍可能存在人体自遮挡与椅子遮挡。

在原数据的训练机位目录内，为本实验重新划分144个训练机位、24个验证机位、24个评估机位，三者互不重叠；源权重只在原3个机位训练过，这3个也不在留出池内。验证和评估池各有24组固定三机位组合，覆盖各自全部24个机位。机位依据几何与标定选择，未参考预测结果。相关1152张图片全部解码、校验哈希。[固定机位方案与来源](outputs/training/camera_expansion_study/camera_plan.json)

全部组始终使用同样6个已知动作。这是在未训练机位上重建已知动作的实验，不是未见动作测试；144个动作/机位组合也不能当作144个独立动作。

| 模型 | 追加完成步数 | 验证选中的追加步数 | 验证误差 mm | 同一批评估机位误差 mm |
|---|---:|---:|---:|---:|
| 冻结固定机位模型 | 0 | 原第300步 | — | 63.671 |
| 渐进12→48→144 | 6000 | 5200 | 32.749 | 36.787 |
| 直接144 | 6000 | 4600 | 24.429 | 29.932 |

表中平均误差均为包含骨盆的13关节误差。按验证误差选择直接组第4600步，选择文件在读取评估结果前写入。直接组第4000步的评估误差为28.832 mm，虽略低于第4600步，但验证误差更高，因此不据此更换检查点。旧实验使用不同机位组合，本表的冻结基线才是本轮共同对照。[固定选择](outputs/training/camera_expansion_study/results/selection.json) · [完整阶段与逐动作评估](outputs/training/camera_expansion_study/results/evaluation.json)

| 评估对照（同一批机位，mm） | 冻结模型 | 渐进组 | 直接组 |
|---|---:|---:|---:|
| 正确图片 | 63.671 | 36.787 | 29.932 |
| 同机位换成其他动作图片，对原动作评分 | 72.006 | 88.845 | 89.770 |
| RGB网络输入置零 | 69.403 | 68.031 | 89.063 |
| 6动作平均姿态 | 62.340 | 62.340 | 62.340 |

置零输入是已训练RGB网络的消融，不是重新训练的仅相机网络。换图后再对实际换入动作评分，平均误差分别为63.671、36.787、29.932 mm。按最近参考关节姿态判断换入动作身份，正确率分别为22.22%、57.64%、76.39%；这个指标不是全身姿态或mesh准确率。

直接组在这批保留机位上的平均误差比冻结模型低约53%，每个动作均改善。直接组相对渐进组在6个动作中改善5个，seated_023略差。直接组各动作平均误差为17.98–41.91 mm。正确图片显著优于错图与均值对照，支持模型在这些已知动作的新机位下有效利用图像，但尚不能据此声称任意动作、真实照片、其他体型或家具的可靠重建。单种子结果只比较这里的两种6000步安排；没有证明渐进训练普遍优劣，也没有单独隔离训练时长与数据覆盖对冻结基线改善的贡献。

演示在训练前固定为 `seated_016`、`extra_0121 / extra_0398 / view_267`，两组使用相同输入。单次演示的渐进组/直接组关节误差分别为41.865/24.471 mm，平均网格顶点误差62.015/35.639 mm。独立正式预测命令不读取参考姿态，输出与批量评估的最大顶点差不超过0.000388 mm，拓扑一致。两个Blender场景保存重开后顶点差为零，椅子未改变。示例未检出椅子相交，但地面穿入分别为0.753/1.657 mm。头部、手臂仍有可见偏差；当前没有加入接触或穿透训练损失。

[参考/两组预测对照](outputs/training/camera_expansion_study/results/demo/comparison.png) · [验证曲线](outputs/training/camera_expansion_study/results/validation_curves.png) · [直接组预测场景](outputs/training/camera_expansion_study/results/demo/direct/scene.blend)

机位扩展模块及回归测试已安装。全项目80项测试通过；独立核验了14个发布检查点、两个训练状态、六动作标准化、阶段/全局验证选择及评估算术。阶段末检查点可从权威状态恢复；标定角度比较接受负角度与加360°的等价表示。历史数据与权重保留。

在项目 `code` 目录，用已冻结方案复跑到新目录。两组都结束后执行evaluate；它先按验证结果固定选择，再读取评估机位。训练中断时在同一原命令后追加 `--resume`，完整恢复模型、优化器和相机随机抽样状态，协议变化会被拒绝。

```powershell
$common=@('--project','..','--dataset','..\data\training\multiview_poses_v1',
    '--plan','..\outputs\training\camera_expansion_study\camera_plan.json',
    '--source-weights','..\outputs\training\image_learning_diagnostic\fixed_camera\rgb\weights.pt',
    '--output','..\outputs\training\camera_expansion_replay')
python -m azimuth.training.camera_curriculum --mode train --variant curriculum @common
python -m azimuth.training.camera_curriculum --mode train --variant direct @common
python -m azimuth.training.camera_curriculum --mode evaluate @common
```

本轮完成了固定动作的机位扩展及相同预算对照。显式图像/相机几何融合、未见动作泛化、裁切健壮性、未知相机估计和网格接触约束仍未完成。


## 冻结网络后的图片拟合与接触对照

2026-11-15 完成四组对照；没有更新网络权重。本轮保留144机位直接训练第4600步的模型，比较原始输出、图片拟合、图片＋避碰、图片＋避碰＋条件接触。每组仍是同一组三张图片、相机标定和初始姿态。

24组验证输入先运行并锁定设置，48组全新机位输入用于评估，12组旧机位输入用于回归。全部来自同样6个已知动作、同一中性体型和椅子；新评估的24台相机与之前训练、验证、评估及诊断机位均分离。246张不同图片均核验来源。此处48组不是48个独立动作，上一轮29.93 mm使用不同机位，不能直接与本表当作同一对照。

[冻结机位方案](outputs/training/refinement_study/camera_plan.json) · [完整评估](outputs/training/refinement_study/results/assessment/summary.json)

| 处理方式 | 13关节误差 mm | 网格误差 mm | 平均穿地 mm | 最大穿地 mm | 优于原始预测的组数 |
|---|---:|---:|---:|---:|---:|
| 原始网络预测 | 24.745 | 33.331 | 0.099 | 1.360 | 0/48 |
| 图片拟合 | 58.452 | 52.405 | 11.863 | 148.037 | 9/48 |
| 图片＋避碰 | 59.731 | 54.389 | 0.001 | 0.021 | 10/48 |
| 图片＋避碰＋条件接触 | 50.657 | 47.500 | 0.232 | 5.522 | 12/48 |

关节误差包含骨盆，共13个关节，未做刚体对齐；另外保留12肢体关节和骨盆单项。网格误差按相同拓扑逐顶点比较。失败结果显式回退原始预测并保留在总体均值，另存成功子集和各指标有效数量。全部84组的四个分支均产生有限且位于输入相机前方的输出；计算成功不代表动作准确。

| 处理方式 | 与检测点的误差 px | 与真实关节投影的误差 px | 椅子相交案例 |
|---|---:|---:|---:|
| 原始网络预测 | 5.987 | 1.779 | 0/48 |
| 图片拟合 | 3.506 | 3.902 | 23/48 |
| 图片＋避碰 | 3.680 | 4.007 | 23/48 |
| 图片＋避碰＋条件接触 | 4.043 | 3.318 | 22/48 |

像素指标使用原始256×192标定尺寸。第一列误差对照MediaPipe的检测点，第二列对照合成模型真实内部关节的投影；检测点不是标准答案，也存在解剖位置定义差异。降低第一项不能代替降低第二项或三维误差。

结果不支持把当前精修方式替换为默认输出。网络给出的初值有时较准，现有图像观察/拟合反而使其偏离参考；相对仅图片拟合，避碰和接触分支降低了穿地，但没有同步保证姿态准确。条件接触的平均穿地仍高于原始网络，精修后也仍有椅子相交。保留原始模型作为默认，四组结果均供检查。没有根据新评估结果更换权重、修改约束或筛除难例。

[48组逐例对照图](outputs/training/refinement_study/results/assessment_comparison.png)显示接触精修只在12/48组改善关节误差，其余36组更差。预先指定的演示恰好属于改善案例，因此不能只看演示判断总体效果。

验证集的独立诊断中，864个身体关节观测槽有524个通过可见度门限，288个关节/三视图组合中187个能三角化。检测点与SMPL-X内部关节投影的平均差为4.28px（包括定义差异）；每一种精修在24/24组都降低对检测点的残差，但20/24组的真实13关节误差升高。这种关联提示需要检查观察误差、几何条件及优化约束，不能把所有偏差归因于单一检测器。[事后最差验证案例诊断](outputs/training/refinement_study/validation_diagnostic.png) · [诊断数据](outputs/training/refinement_study/validation_diagnostic.json)

实现复用现有MediaPipe Lite检测、三角化及SMPL-X优化。三种精修各自从同一个原始预测开始，不串联优化。接触开关从初始网格冻结：座面候选必须位于椅面范围且距离≤30mm；脚跟/前掌须接近地面且至少两视角的踝关节估计也支持接触。缺失或矛盾证据关闭相应接触项，避碰与地面约束保持开启。该规则是保守启用条件，不是训练出的接触识别器；碰撞优化项按顶点采样，最终另做三角面相交与包围检查，因此不能声称绝对不穿模。

参考姿态仅在四个分支输出后用于评分；代码、权重、标定、图片、参考文件和缓存输出均有哈希校验。报告内计时为各分支预测/优化及导出阶段，不包含共享检测、初始化和评分，不是端到端延迟。

实验前固定的演示为 seated_016，输入 view_021 / view_103 / extra_0602；它是单例，不代表总体均值：

- 原始网络预测：13关节 60.015 mm，网格 69.833 mm，穿地 0.000 mm，椅子相交三角面 0。
- 图片拟合：13关节 53.581 mm，网格 41.037 mm，穿地 0.000 mm，椅子相交三角面 0。
- 图片＋避碰：13关节 53.581 mm，网格 41.037 mm，穿地 0.000 mm，椅子相交三角面 0。
- 图片＋避碰＋条件接触：13关节 39.079 mm，网格 32.716 mm，穿地 0.006 mm，椅子相交三角面 0。

[五组正侧面对照](outputs/training/refinement_study/results/demo/comparison.png) · [原始预测场景](outputs/training/refinement_study/results/demo/raw.blend) · [条件接触场景](outputs/training/refinement_study/results/demo/contact.blend)

全部90项测试通过。独立审查指出的来源校验、正深度校验和空指标分母问题已用失败→通过测试修复。第一次验证输出另行保留；修复未改优化权重、机位、接触门限或学习模型。Blender场景保存后重开，核对网格顶点、拓扑与原椅子几何。

复跑时在项目code目录安装既有requirements.txt及PyTorch，使用新目录保存结果；按顺序执行：

```powershell
$common=@('--project','..','--plan','..\outputs\training\refinement_study\camera_plan.json','--output','..\outputs\training\refinement_replay')
python -m azimuth.training.refinement_study @common --role validation
python -m azimuth.training.refinement_study @common --role assessment
python -m azimuth.training.refinement_study @common --role regression
```

本机缺失的MediaPipe0.10.33装在独立实验deps目录，通过--extra-deps传入并追加到现有搜索路径，保留NumPy2.3.5/Pillow13.0.0/Torch2.15.0 CPU。源码或输入变化时缓存复用会被拒绝，需使用新输出目录。

本轮完成的是精修对照，没有进行新的神经网络训练。后续应先提高图像观察与SMPL-X关节定义的一致性、避免不可靠视角拉偏姿态，再比较网格/图像监督的训练；未见动作、真实照片、其他体型家具及未知相机仍待验证。


## 三视角相机几何融合短训

在同一训练预算下比较原模型与使用热图和标定相机进行几何融合的新模型。在 6 个留出姿态的 24 组输入上，300 步关节误差分别为 61.61 和 61.78 mm，训练均值姿态为 59.84 mm。三角化消融、完整设置和可复跑命令见[实验记录](outputs/training/geometry_fusion_pilot/report.md)。


## 单图上肢定位与三角化核验

用 1,152 张图单独训练肩、肘、腕定位。在 72 张留出图中两腕优于均值投影，六点总体误差 7.72 px，均值投影为 5.42 px。三角化误差为 130.99 mm，均值姿态为 106.70 mm。[实验与复跑命令](outputs/training/upper_body_landmark_study/report.md)。


## 三视角姿态融合与网格接触训练

冻结上肢定位器后训练相机几何与 SMPL-X 参数回归，第 4 步开发误差为 35.12 mm。第 5 步从同一权重各继续训练 600 步，接触组穿地为 4/24，姿态组为 16/24。[报告、权重与复跑入口](outputs/training/pose_mesh_contact_study/report.md)。


## 保留姿态的局部接触优化

冻结第 4 步模型，训练小幅下肢修正。加入髋部与地面裕度后，超过 0.1 mm 的穿地在旧机位由 15/24 减至 1/24，在额外机位由 8/12 减至 0/12，肩肘腕坐标一致。[报告、结果和复跑入口](outputs/training/contact_preservation_study/report.md)。


## 新姿态与单视角裁切的独立验收

封存 12 个新坐姿与完整或单张裁切图，比较冻结姿态模型与接触优化版。接触版在这批输入上通过地面检查，但四个参考抬脚均预测到地面附近。[独立验收报告、逐例数据与场景](outputs/training/blind_seated_assessment/report.md)。

## 全身统一姿态回归

新增 168 个姿势与 1,584 张图，训练同时输出根朝向、21 个身体关节转角与平移的网络。加入下肢图片特征后，两种外观的留出全身误差为 24.06 / 22.73 mm，训练均值姿态为 43.86 mm。原始网格仍有椅子和地面穿透，作为独立实验保留。[全身训练报告、权重与推理入口](outputs/training/full_body_pose_study/report.md)。

后续完成两组各600步网格监督续训，按验证集选择第300步。已有48姿势、两种外观共96次重建的椅子穿透由37减至5，穿地由49减至9，脚高误差9.45→7.57mm，全身关节误差基本持平。仍有残余穿透。[全身网格续训报告与三图推理](outputs/training/full_body_geometry_study/report.md)。

三图精修接在全身预测之后，以重投影、动作偏移和网格碰撞为约束。在96次旧样本重建及48次新机位合成样本重建中分别修复9次、4次穿透，精修后全部通过椅子和地面检查。新样本仍有6次座面接触未达阈值。[三图精修、评估和 Blender 示例](outputs/training/full_body_refinement_study/report.md)。

## 座面监督与组合动作扩充

四组各400步续训检验座面、肢体损失，最终保留原权重。在24个独立姿势的48次重建中，精修后48次通过碰撞、45次同时通过座面接触。[座面续训报告](outputs/training/seated_pose_continuation/report.md)

后续新增108个训练姿势、24个开发姿势和36个独立验收姿势。旧数据对照和扩充组各训练600步；加入新动作的模型通过预设验收，作为三图入口的推荐权重。独立验收全身关节误差为32.63 mm，旧数据对照为35.00 mm。适用范围为已知硬椅、固定中性体型和标定合成图。[组合动作扩充报告](outputs/training/combined_motion_study/report.md)

## 里程碑研究入口

[根 SPEC](SPEC.md) · [架构与决策录](ARCHITECTURE.md) · [Unified v1](research/unified_v1/README.md) · [Geometry Refiner v2](research/geometry_refiner/README.md)

本里程碑封装已验证等价的三图研究底座和确定性 CAD 精修。项目默认仍是 `expanded`。历史归档联合通过从 138/176 到 168/176，36 组已评估基础留出从 21/36 到 28/36，历史 AI 从 0/3 到 1/3。新家具和新 AI 三图独立盲测仍待研究放行。

选择已配置 PyTorch 2.15 CPU、NumPy 2.3.5、Pillow 13.0.0、OpenCV 5.0.0 的 Azimuth Python 3.12 环境。可在本机设置 `AZIMUTH_PYTHON` 为解释器绝对路径，`AZIMUTH_DEPS` 为该环境外已有的第三方依赖目录。安装在解释器环境内的依赖无需设置额外目录。以下 PowerShell 命令从仓库根目录执行。

```powershell
$root = (Get-Location).Path
$python = if ($env:AZIMUTH_PYTHON) { $env:AZIMUTH_PYTHON } else { 'python' }
$env:PYTHONPATH = (@("$root/code", $env:AZIMUTH_DEPS) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
& $python -B code/verify_specs.py
Push-Location research
try {
    & $python -B -m unified_v1 --verify-only
    & $python -B -m geometry_refiner --help
} finally {
    Pop-Location
}
```

仓库只跟踪四份已列入清单的项目自训轻权重，合计约 5.51 MiB。推理所需的第三方 ONNX 与获许可的中性 SMPL-X 从已有本地资产同步，再校验清单。每次里程碑验收保存命令、输入和权重哈希、逐例成绩与同视角复查图。
