# 家具条件静态交互

节点 A 入口用于恢复两个 SMPL-X 体型、解析草图、重放独立验收器。模型资产显式提供。单图草图仍保留二维方向、语义区域以及左右与遮挡备选。开发见证素材与草图格式都在本包内。边界见 [规范](SPEC.md)。

## 本地运行

使用项目 Python 3.12，在 Azimuth 环境安装 [额外依赖](requirements.txt)。命令从 checkout 根运行。许可模型可以从原工作区绝对路径提供，审计目录使用新路径。

```powershell
$py = 'E:/Applications/Develop/conda/miniforge/envs/azimuth/python.exe'
$env:PYTHONPATH = "$(Resolve-Path code);$(Resolve-Path research);$env:AZIMUTH_DEPS"
$env:AZIMUTH_SMPLX_PATH = '<本机绝对路径>/SMPLX_NEUTRAL.npz'
& $py -B -m unittest discover -s research/interaction_generation/tests -v
& $py -B -m interaction_generation.development --smplx $env:AZIMUTH_SMPLX_PATH --output '<新审计目录>'
```

每个夹具记录独立原 CAD、原生轴角及形体档案、接触图、模型与几何哈希和判定。原网格使用 libigl AABB 查最近点和有限区域。三角面精确测试前使用同进程 Rtree 宽相位。许可人体的原始相交和姿态新增相交分别记录。

静态支撑使用重量归一化的摩擦锥与力矩约束。使用固定家具、分段人体重心近似和摩擦系数 0.5，每个声明承重组至少承受体重 1% 的法向力。接触窗口为 10 mm，要求至少三个点及区域采样的 15% 进入窗口，样本不足三个时要求全部进入。碰撞与接触窗口各自独立。

自然度首轮检查膝过伸、极端屈膝、头颈和腕部轴向旋转。它给出可解释的姿态反例读数。自然度与人体静力模型的总体有效性仍需后续验证。

[草图契约](interaction_sketch.schema.json) · [几何接口](geometry.py) · [独立验收](acceptance.py)
