---
id: azimuth/code
parent: azimuth
status: stable
owns: [code/SPEC.md, code/requirements.txt, code/verify_specs.py]
---

# 项目代码

## 职责（Responsibility）

维护核心重建、训练工具、Blender 脚本和项目测试的源码树，以及规范图的自动核验入口。

## 对外公开入口（Public Surface）

- [核心重建](azimuth/SPEC.md) 支持 `python -m azimuth`。
- [训练工具](azimuth/training/SPEC.md) 负责数据迭代、优化和同口径评分。
- [Blender 工具](blender/SPEC.md) 提供标定渲染与网格导出入口。
- [测试](tests/SPEC.md) 支持 `python -m pytest code/tests`。
- [规范校验](verify_specs.py) 在仓库根目录运行 `python code/verify_specs.py`。
- [通用依赖](requirements.txt) 记录基础库版本。CPU PyTorch、OpenCV 和 Blender 按实际入口安装。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 训练使用核心人体、几何、评估和相机约定。核心 CLI 的基础重建可独立于训练执行。
- Blender 脚本通过 CAD、相机 JSON、姿态或网格 NPZ 与 Python 入口交换数据。
- 测试可调用被测公共入口或已有专项实现，保持项目数据与输出目录隔离。
- `azimuth.collision` 是独立研究精修可复用的几何入口，根依赖边见 [Azimuth](../SPEC.md)。

## 数据契约与不变量（Data Contract & Invariants）

- 依赖和运行入口可被 Python 或 Blender 明确定位。命令使用显式输入路径与新输出路径。
- 模型、CAD、相机和人体网格须符合 [全局坐标及评测契约](../SPEC.md)。
- 每个跨模块调用遵循该模块公开入口。几何验收与重建输出具有可区分的调用边界。

## 关键取舍与已知边界（Decisions & Known Limits）

- 训练脚本和临时实验保留已有复跑方式。部分已跟踪的历史工具仍位于 `outputs/training`。
- 当前正式发布选择属于历史兼容入口。核心工具、研究候选和正式选择具有各自的状态。
