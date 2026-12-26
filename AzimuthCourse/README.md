## Course-14B · 标定三图通用模式

用途是从已有三张标定照片还原同一人体，包括桌上站立、俯卧、倒立和桌下仰卧。只有家具时尚不能生成动作。
使用 Python 3.12，安装 requirements-general.txt。按 configs/general_assets.json 的文件名及摘要准备用户自己的资产根。下载源码不附许可模板、模型和 Blender 骨架。先读 [通用重建说明](docs/general.md)。

在 AzimuthCourse 目录运行以下命令。案例目录下每个子文件夹含 job.json。独立源码包内附部分公开输入。目录可替换为自有案例。自定义文件名不限于编号。

~~~powershell
python -B gui.py --general-cases .\examples\general --general-assets .\runtime-assets
python -B main.py --pipeline general --asset-root .\runtime-assets --case .\examples\general\standing --output .\results\standing01
~~~

未带 --pipeline 时保留原扶手椅专项。以下旧版说明适用于专项，通用结果没有静力证书。

[本地三维工作台使用说明](docs/workbench.md) · 在已准备资产的课程目录运行 `python -B gui.py`。

# Azimuth · 基于深度学习与约束搜索的人体家具交互姿态生成系统

从同一姿态的三张标定 RGB、配准信息与扶手椅 CAD 重建固定中性 SMPL-X。输出姿态、网格、几何测量、可视化和可编辑 Blender 场景。单独提供家具还不能生成动作。

## 快速开始

使用 Python 3.12 CPU 环境，安装 requirements.txt。源码包不含授权模型，请先按 [部署说明](docs/deployment.md) 准备。完整本机布局可直接执行以下命令。

```shell
python -B main.py --verify-profile P3
python -B demo.py --case fresh_rest
python -B demo.py --case fresh_lap --candidate D300
python -B demo.py --case test_high --candidate A
python -B demo.py --case fresh_rest --blender
python -B demo.py --views "views" --furniture "chair/furniture.json"
```

在终端显示的 results 子目录打开 report.html。查看 result.npz、decision.json、metrics.json 与可选 blender/interaction.blend。技术成功允许保留几何有缺陷的结果。三阶段解释见 [架构](docs/architecture.md)。main.py 无候选沿用 legacy，demo.py 默认显式 P3。

## 能力范围

|方法|公开开发|独立 V2|
|---|---:|---:|
|A|52/108|26/72|
|D300|81/108|44/72|
|P3|84/108|49/72|

公开开发有历史近重复暴露。V1 因谱系门禁停止。V2 独立验收含 36 姿、每姿两种外观。68.06% 为课程 strict 通过率，完整物理认证尚未完成。仅验证限定扶手椅拓扑与固定人体，不支持任意场景、家具、人体。真实照片泛化尚未系统验证。

[模型](docs/models.md) · [训练](docs/training.md) · [候选](docs/course9_candidates.md) · [历史记录](docs/history.md)
