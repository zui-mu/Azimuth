# 三视角相机几何融合短训

本机 CPU 完成四次 300 步训练。先在 6 个已知姿态和固定三机位上验证训练链路，再让两组分别从相同的公共层初始化出发，在 24 个姿态和 48 个机位上重训 300 步。两组共享数据顺序、随机种子、AdamW、标准化、姿态参数和三维关节监督。每批 6 个姿态共享同一组三机位，图像尺寸为 192×144。以预设的第 300 步权重比较。验证包含 6 个留出姿态与 4 组验证机位，共 24 个输入组合。

基线沿用现有的多视角特征均值融合。新版用同一个图像编码器预测每视角 13 个关节的热图和置信度，用相机标定将这些预测三角化到椅子坐标，再把它们用于修正对 SMPL-X 参数的估计。两组都输出根朝向、21 个身体关节旋转与平移，共 69 个参数。辅助标签由参考骨骼投影生成，置信度标签根据画面边界、椅子遮挡及骨骼胶囊近似计算。这个对照同时改变了热图监督与几何融合。

| 数据及拍摄条件 | 原模型关节误差 mm | 相机几何模型关节误差 mm | 训练平均坐姿关节误差 mm |
|---|---:|---:|---:|
| 6 姿态短训，固定训练机位 | 0.013 | 8.266 | 62.340 |
| 6 姿态短训，同姿态新机位 | 65.112 | 102.495 | 62.340 |
| 24 姿态短训，从训练姿态选 6 个，新机位 | 67.601 | 67.406 | 66.071 |
| 24 姿态短训，6 个留出姿态，新机位 | 61.606 | 61.779 | 59.836 |

全部误差采用椅子坐标下包含骨盆的 13 关节平均误差。固定机位训练的两组在同机位换图后均能对应换入的姿态，6 个动作识别全部正确。24 姿态开发短训在留出姿态上，基线换图后的误差为 61.606 mm，几何版为 61.822 mm，只增加约 0.043 mm。两组换入姿态的最近参考匹配率均为 1/6。零 RGB 输入的误差分别为 61.607 mm 与 60.864 mm。均值基线由实际训练姿态参数得到。

在固定实验的 78 个参考关节上，用真实投影像素的回算最大误差为 0.014 mm。开发实验在留出姿态上的预测图点误差由 20.85 px 降至 15.18 px，以 722 个近似可见标记计。用这些预测点三角化的平均误差仍为 288.51 mm，以 280 个至少两视角有参考可见性且求解有效的关节计。对几何版的同一份最终权重，仅在推理时关闭三角化对姿态的修正，留出误差从 61.78 mm 降至 60.26 mm。本轮训练未达到陌生姿态优于训练均值且根据换入图片改变动作的目标。

预先指定的演示来自验证姿态 `pilot_010`，使用 `view_020`、`view_108`、`view_186`。两组的平均网格顶点误差为 59.84 和 60.98 mm，参考模型的双手贴近大腿，两个预测都向前抬臂。三个 Blender 场景保存重开后的顶点完全一致，椅子几何也一致。几何模型的独立预测入口仅需三张图片、相机参数与权重。

[完整训练结果](results) · [冻结机位方案](pilot_protocol.json) · [几何分支消融](results/geometry_residual_audit.json) · [演示对照图](results/demo/comparison.png)

从项目的 `code` 目录复跑，Python 环境需能导入 NumPy、Pillow 和 PyTorch。

```powershell
$common = @('--project','..','--plan','../outputs/training/geometry_fusion_pilot/pilot_protocol.json','--output','../outputs/training/geometry_fusion_replay')
foreach ($phase in @('fixed', 'development')) {
    foreach ($variant in @('baseline', 'geometry')) {
        python -m azimuth.training.geometry_pilot train @common --phase $phase --variant $variant
    }
}
python -m azimuth.training.geometry_pilot demo @common
```

```powershell
$study = '../outputs/training/geometry_fusion_pilot/results'
python -m azimuth.training.geometry_pilot predict --project .. --case "$study/demo/input" --weights "$study/development/geometry/weights.pt" --output ../outputs/training/geometry_fusion_prediction
```

`train --resume` 从最近保存的 50 步检查点恢复。训练入口提供 `--device cuda`，本轮实测使用 PyTorch CPU。300 步短训使用同一中性体型、硬椅和既有开发集，下一次可单独训练和评估图点定位，以同机位不同动作的肩、肘、腕误差判断图像证据是否改善，再复测三角化与姿态。训练中的网格与接触约束保留为后续验证。
