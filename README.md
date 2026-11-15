# Azimuth

单人、单把已知硬椅、静态坐姿的多视角重建课设。

## 仓库与本地资源

仓库保存源码、测试和椅子几何。复跑依赖本地的 `data/`、`model/` 中的场景与模型资产，以及部分实验的已有检查点。请按原目录放置这些资源，SMPL-X 模型需要从官方渠道按其许可单独获取。训练检查点和评估结果写入 `outputs/`。仅克隆仓库可以查看和开发源码，完整复跑及依赖数据的测试需要先准备原实验资源。

## 第一组实验 synth_001

- `model/` 保存椅子、SMPL-X 和已有的参考坐姿。
- `data/cases/synth_001/images/` 保存正面、坐者左前方、坐者右前方的三张 1280×720 RGB 图。根目录的 `cameras.json` 只包含这三台输入相机。
- `data/cases/synth_001/reference/` 保存留出侧视图及其相机，以及 12 个身体关节、8 个椅面顶底角点的三维坐标和四视角投影。
- `outputs/synth_001/calibration/` 保存 4 张叠加图、三角化关节和误差。青色是关节及骨架，黄色是椅角，白色十字是 Blender 参考投影。侧视图能显示被挡住的已知关节。

三维坐标使用米。椅面上表面中心为原点，+X 指向坐者右侧，+Y 朝椅前，+Z 向上。相机采用 OpenCV 坐标约定，右、下、前为正。用 `X_cam = R @ X_chair + t` 将椅子坐标变换到相机，再用 K 投影到像素。合成相机采用零畸变。

标定验证从 Blender 导出的精确二维点恢复三维关节，误差衡量相机与坐标实现的一致性。照片自动检测的结果另存于 MediaPipe 实验目录。

## 复跑

在本项目根目录打开 PowerShell。以下例子使用本机的 Blender 路径，图像重渲染到新试次目录。已有图像时，可直接运行第二段中的核对命令，将 `synth_001_replay` 换为 `synth_001`。

```powershell
& 'E:\Applications\Model\blender\blender.exe' -b --factory-startup .\model\seated.blend `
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
$blender = 'E:\Applications\Model\blender\blender.exe'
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
& 'E:\Applications\Model\blender\blender.exe' -b --factory-startup ..\model\seated.blend -t 8 --python-exit-code 1 -P .\blender\render_pilot.py -- --geometry ..\data\training\pilot_geometry_replay --output ..\data\pilot_renders_replay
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
$blender = 'E:\Applications\Model\blender\blender.exe'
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


