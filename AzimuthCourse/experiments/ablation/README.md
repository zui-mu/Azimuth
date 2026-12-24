# 四模型配对消融

在 AzimuthCourse 下用课程 Python 3.12 和既有本地资产运行。设置 PYTHONPATH 为 src、当前目录及声明的 AZIMUTH_DEPS，D 为新建独立的 outputs/experiments/course9-ablation-时间戳目录，Z 为 course831-four-model-release-20261223T170920Z，G0 为 course82-gate-training-20261223T142219Z/review/g0/gate.pt 的绝对路径。设置 AZIMUTH_MODEL_BUNDLE_SHA256 与 AZIMUTH_DECODER_RECEIPT_SHA256 为已独立核验的联合清单及 Decoder 收据摘要。要求 9cfb067 基线及同一份未提交源码，不能复用已有输出目录。禁止使用 Python -O。

```
python -B -m experiments.ablation.runner smoke freeze
python -B -m experiments.ablation.runner 0 1 2 3 4 5 6 7 8 9
python -B -m experiments.ablation.scoring
python -B -m experiments.ablation.analysis
python -B -m experiments.ablation.diagnostics
python -B -m experiments.ablation.plots
python -B -m unittest experiments.ablation.test_ablation
```

每组新建模型实例。A0 全量，A1 固定偏移，A2 原始，A3 种子上肢，A4 G0，A5 零映射，A6 旁路 Decoder，A7 仅下肢，A8 仅上肢，A9 stable_v4。A10 直接引用 A0 首摆。先确认协议和所有 seal 的可信摘要再审阅。每个 NPZ 含两阶段原生轴角、平移、关节和顶点。索引从 0 开始。评分缓存只在评分进程内以索引和网格、关节完整字节寻址。每行以 arm、index、stage 定位。距离单位 mm，世界坐标 xyz 与根平移为 m，原生旋转为 rad，角误差为度，投影误差为 px。计时不包含原始检测、模型加载和写盘。模型计时来自前向钩子，嵌套项不可重复相加。对外报告须明确已曝光开发集和重复外观。
