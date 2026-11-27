# Azimuth Unified v1

独立研究候选对应 `decoder_30.pt`。输入是一组三张标定 RGB 图，以及同一公制坐标系内的 Azimuth 家具描述。输出包含一套 SMPL-X 轴角姿态、整体平移、关节和网格。网格与关节采用家具坐标系，单位为米。姿态与平移采用 SMPL-X 原生坐标约定。推理中的座面反馈、手部避让和双骨解算都位于模型前向中。

## 脚本使用

在仓库的 `research` 目录执行。等价性复验使用 Python 3.12、PyTorch 2.15 CPU、NumPy 2.3.5、Pillow 13.0.0 和 OpenCV 5.0.0。先按[仓库运行说明](../../README.md#里程碑研究入口)配置解释器及本地依赖。如依赖已装在该解释器的环境中，可省略 `PYTHONPATH` 设置。

```powershell
$env:PYTHONPATH = $env:AZIMUTH_DEPS
& $env:AZIMUTH_PYTHON -B -m unified_v1 --verify-only
```

```powershell
& $env:AZIMUTH_PYTHON -B -m unified_v1 --views '<三视图目录>' --furniture '<家具 JSON 文件>' --output '<新建的 .npz 文件路径>'
```

视图目录沿用项目的 `cameras.json`、`registration.json` 和 `images/` 结构。相机文件记录 RGB 相对路径、图像宽高和零斜切针孔内外参。目录含多于三个机位时，用三个 `--camera-id` 指定顺序。省略 `--cache` 会重新得出 DWPose、三角化和 `local` 线索。已有同一组三图的已绑定证据时，可加 `--cache <证据 .pt>`，多案例证据还要指定 `--cache-key <案例键>`。旧格式缓存可从原图重算。用 `--write-cache <新文件.pt>` 保存带来源的线索。一份实例用于串行推理。

四份项目自训权重随 Git 保存在 `assets/`。从有权限的本地资产库同步 `yolox_l.onnx` 与 `dw-ll_ucoco_384.onnx` 至 `assets/`，同步中性模板至仓库 `model/smplx/SMPLX_NEUTRAL.npz`。也可用 `--smplx` 指向同一模板。来源、体积及 SHA-256 见[资产清单](manifest.json)。同步后用 `--verify-only` 检查资产。更换 OpenCV 或 PyTorch 版本时重新执行逐例等价性核验。

## Python 入口

```python
from unified_v1 import UnifiedV1

model = UnifiedV1()
result = model.predict(views, furniture)
vertices_m, faces = result["vertices"], model.body.faces
```

`predict_tensors` 可复用现有三张已调整大小的 CHW uint8 图像、三行 float32 相机特征、CAD 描述及对应的无批次维线索字典。结果包括 `pose`（55×3）、`translation`（3）、`packed`（69）、`vertices`、`joints` 和 `trace`。CLI 将网格三角面一并写入 NPZ。

坐标、冻结字段和依赖见[模块规范](SPEC.md)。
