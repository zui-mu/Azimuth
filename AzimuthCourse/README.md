# Azimuth Course

Azimuth —— 基于深度学习与约束搜索的人体家具交互姿态生成系统。

本目录是课程项目的独立运行源码。三张同姿标定 RGB 依次经过 YOLOX 人体检测、DWPose 关键点检测、多视角三角化与视觉证据融合、Unified v1 自训练模型、Geometry Refiner v2 局部约束搜索与逆运动学，输出 SMPL-X 参数、人体网格与运行记录。

## 运行环境

- Python 3.12，Azimuth 环境（例如 `E:/Applications/Develop/conda/miniforge/envs/azimuth/python.exe`）
- 依赖见 `requirements.txt`
- CPU 推理，`torch.set_num_threads(4)`、`torch.set_num_interop_threads(1)`

## 资产根

课程运行不复制大型权重、ONNX 或 SMPL-X 模板。默认通过 `configs/assets_manifest.json` 引用项目内已有权威资产，并逐项校验字节数和 SHA-256。可用 `--asset-root <根目录>` 或环境变量 `AZIMUTH_COURSE_ASSET_ROOT` 显式指定资产根。资产缺失或哈希不一致会在模型加载前拒绝。

## 命令

```powershell
# 校验源码、资产、四份自训练权重与模型加载
python -B main.py --verify-only

# 三例固定真实案例（从原图执行完整前端与精修）
python -B main.py --case fresh_rest
python -B main.py --case fresh_lap
python -B main.py --case test_high

# 自定义输入与新输出目录
python -B main.py --views <三视图目录> --furniture <家具描述> --output <新输出目录>
```

可选参数：`--asset-root`、`--config`、可重复三次的 `--camera-id`。

## 输出

每次运行创建独立 `<output>/`，包含 `result.npz`（11 个数组）、`decision.json`、`run.json`、`metrics.json`。结果目录已存在时拒绝覆盖。`metrics.json` 区分当前运行测量、历史等价关联、独立评分与尚未测量项。

## 目录

- `main.py`：课程命令行入口
- `src/azimuth/core/`：共享资产解析与几何/碰撞评估
- `src/azimuth/prediction/unified/`：独立视觉前端与 Unified v1 推理源码
- `src/azimuth/solver/refiner/`：Geometry Refiner v2 搜索与逆运动学
- `src/azimuth/pipeline.py`、`contracts.py`、`export.py`：阶段编排、输入契约与结果导出
- `configs/`：课程资产清单、源码清单与模型清单
- `examples/`：三例小型固定输入与已注册扶手椅
- `tests/`：输入、资产身份、隔离运行与不覆盖测试
- `training/`：四份自训练模型的独立训练源码、数据/损失辅助与零更新 CLI（不执行 `optimizer.step()`）
- `docs/`：运行、训练说明与模型/数据来源记录

## 训练源码课程标准（Course-2）

```powershell
python -B -m training.train_classifier --inspect|--dry-run|--evaluate
python -B -m training.train_local --inspect|--dry-run|--evaluate
python -B -m training.train_regression --inspect|--dry-run|--evaluate
python -B -m training.train_decoder --inspect|--dry-run|--evaluate
```

训练模块只从 `src/azimuth/prediction/unified/` 导入共享网络定义；推理不导入 `training/`。详情见 `docs/training.md`、`docs/models.md`、`docs/datasets.md`。

原始研究目录保持只读；原冻结 `research/unified_v1/manifest.json` 未修改。
