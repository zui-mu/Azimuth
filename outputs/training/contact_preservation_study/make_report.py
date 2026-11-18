"""Generate the bounded contact training report from archived scores."""

import json
from pathlib import Path


stage = Path(__file__).resolve().parent
results = stage/'results'
load = lambda path: json.loads(path.read_text(encoding='utf-8'))
scores = load(results/'evaluation.json')
validation = load(results/'validation.json')
extra = load(results/'hip_clearance/evaluation.json')
extra_validation = load(results/'hip_clearance/validation.json')
assert scores['complete'] and scores['steps_per_variant'] == 600
assert extra['complete'] and extra['identity']['steps'] == 600

labels = {'frozen':'第 4 步冻结权重', 'previous_contact':'原第 5 步接触版',
          'bounded_pose':'局部修正，姿态与网格', 'bounded_contact':'局部修正，加接触训练',
          'hip_clearance':'局部修正，加入髋部与贴地裕度'}


def summarize(models):
    lines = ['| 模型 | 关节误差 mm | 网格误差 mm | 椅子相交 | 穿地超过 0.1 mm | 最大穿地 mm | 合格脚底接触 | 脚底间隙误差 mm |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, row in models.items():
        geometry = row['geometry']['summary']
        joints = row['pose']['aggregate']['correct']['mean_13_joint_mm']
        foot = geometry['foot_contact']
        count = geometry['cases']
        lines.append(f"| {labels[key]} | {joints:.3f} | {geometry['mesh_mpvpe_mm']:.3f} | "
                     f"{geometry['chair_intersection_cases']}/{count} | "
                     f"{geometry['ground_penetration_cases_over_0_1_mm']}/{count} | "
                     f"{geometry['ground_penetration_max_mm']:.3f} | "
                     f"{foot['predicted_contact_count']}/{foot['true_contact_count']} | {foot['gap_mae_observed_mm']:.3f} |")
    return '\n'.join(lines)


regression = scores['assessment']['regression']['models']
new = scores['assessment']['new_cameras']['models']
dev = validation['models']
regression['hip_clearance'] = extra['assessment']['regression']['model']
new['hip_clearance'] = extra['assessment']['new_cameras']['model']
dev['hip_clearance'] = extra_validation['model']
for item in (regression, new):
    for key in ('bounded_contact','hip_clearance'):
        assert item[key]['preservation']['max_arm_joint_displacement_mm'] == 0.
        assert item[key]['preservation']['translation_exact']
gate_status = '通过' if scores['validation']['passed'] else '未通过'
extra_gate = '通过' if extra['validation']['passed'] else '未通过'

report = f'''# 保留姿态的局部接触训练

冻结第 4 步的三视角姿态模型。训练一个小网络，利用左右脚跟和前掌到地面的间隙以及当前关节角度，修正左右膝、踝和前脚掌关节的本地轴角 X 分量。三个部位的限幅分别为 1°、2°、1.5°。由模型输出重新生成整个人体网格。

在 24 个训练姿态和 48 个训练机位上，两组使用同一批次顺序，各训练 600 步。每次使用六个姿态和同一组三相机。AdamW 学习率 0.001，权重衰减 0.001。对照组使用关节误差、网格误差和修正幅度惩罚，接触组增加椅子穿透、地面穿透、座面间隙以及脚底间隙约束，权重分别为 0.4、0.8、0.2、0.6。网格项权重 0.25，修正幅度项权重 0.01。物理损失复用阶段 5 的采样表面与参考接触标记。

开发集的预设验收为关节误差至多增加 0.4 mm，平均顶点误差至多增加 1 mm，椅子相交组数至多持平，穿地组数和脚底平均间隙误差降低。第 600 步接触组{gate_status}该验收。两个留出机位评估在训练完成后运行。

第一轮局部接触训练降低了穿地深度，超过 0.1 mm 的穿地组数分别为 16/24 和 8/12。追加一组 600 步训练，允许髋部本地 X 分量各修正不超过 0.45°，输入亦包括左右座面间隙。加入 0.35 mm 的采样地面裕度，以 3 mm 归一化并对不足的高度施加平方损失，权重为 0.2。椅子与座面损失权重分别调整为 0.8 和 0.35。该组合同时改变了可调整部位和损失。追加组{extra_gate}前述所有条件和座面间隙增量不超过 0.5 mm 的开发验收。后续复核仍使用已查看过的评估机位。

开发集的 6 个姿态和 4 组机位。

{summarize(dev)}

原评估机位的 24 组输入，用于核对上轮结果和比较局部修正。

{summarize(regression)}

额外机位的 12 组输入，沿用同样的 6 个留出姿态。两组新相机组合与上一轮评估以及本轮训练和开发机位分离。

{summarize(new)}

含髋部修正组的肩、肘、腕 FK 坐标和整体平移在两批评估均逐值相同。座面接触分别为 48/48 和 24/24，座面间隙误差分别为 0.531 和 0.511 mm。平均顶点误差按全部 10,475 个顶点评分。碰撞采用原有椅子盒体、三角面相交与地面深度。各组共享接触区间 −0.1 至 5 mm。旧划分和额外机位仍使用同一硬椅与 SMPL-X 中性体型，参考姿态的双脚接近地面。

[初次局部修正逐例数据](results/evaluation.json) · [髋部修正与贴地裕度逐例数据](results/hip_clearance/evaluation.json) · [新增机位选择与图像校验](fresh_camera_plan.json) · [同一组三张照片的重建对照](results/demo/comparison.png) · [优化版 Blender 场景](results/demo/hip_clearance/scene.blend)

从项目 `code` 目录复跑，Python 环境包含 PyTorch、NumPy、Pillow。

```powershell
$outputs = '..\\outputs\\training'
$prior = "$outputs\\pose_mesh_contact_study"
$new = "$outputs\\contact_preservation_study"
$locator = "$outputs\\upper_body_landmark_study\\results\\weights.pt"
$base = "$prior\\results\\stage4\\selected.pt"
python -m azimuth.training.contact_optimization train --project .. --locator $locator --baseline $base --plan "$outputs/geometry_fusion_pilot/pilot_protocol.json" --regression "$prior/assessment_plan.json" --fresh "$new/fresh_camera_plan.json" --previous "$prior/results/mesh_contact/weights.pt" --output "$outputs/contact_preservation_replay"
python -m azimuth.training.hip_contact_optimization --project .. --locator $locator --baseline $base --plan "$outputs/geometry_fusion_pilot/pilot_protocol.json" --regression "$prior/assessment_plan.json" --fresh "$new/fresh_camera_plan.json" --output "$outputs/hip_contact_replay"
python -m azimuth.training.predict_hip_contact --project .. --locator $locator --baseline $base --weights "$new/results/hip_clearance/weights.pt" --case "$new/results/demo/input" --output "$outputs/contact_preservation_prediction"
```
'''
(stage/'report.md').write_text(report, encoding='utf-8')
print(stage/'report.md')
