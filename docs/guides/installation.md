# 安装与环境指南

本指南说明当前可复跑环境与依赖边界；未来统一 `azimuth` CLI 尚未实现，见 [推理指南](inference.md)。

## Python 与依赖

- 使用 Python 3.12 的 Azimuth 环境。当前已验证/冻结研究说明使用 Python 3.12、PyTorch 2.15.0 CPU、NumPy 2.3.5、Pillow 13.0.0、OpenCV 5.0.0；CPU PyTorch、OpenCV 与 Blender 按实际入口安装。
- 安装版依赖可直接由解释器导入；额外依赖目录仅在本机通过 `AZIMUTH_DEPS` 显式配置并加入 `PYTHONPATH`；本机解释器可用 `AZIMUTH_PYTHON` 指定（不要把解释器绝对路径写入源码/文档）。
- 基础依赖清单见 `code/requirements.txt`；目标位置见 [配置目录](../../configs/README.md)（R6 考虑统一 `pyproject.toml`，本轮不创建环境锁定）。

## Blender

- 当前 Blender 工具通过子进程按显式路径调用（本机可设 `AZIMUTH_BLENDER`），例如渲染案例/导出场景/资产回读；Blender 不作为核心 Python 模块导入。
- 当前脚本位于 `code/blender/`，属于未来 `adapters`；文档/脚本使用相对路径与显式参数（见历史实验脚本中的 `--` 参数用法）。

## 本地资产与路径配置

- 许可资产（如中性 SMPL-X 模板）与第三方模型/历史权重不随仓库分发，按 [资产准备指南](asset_preparation.md) 从本地授权资产库放置/登记；不得提交密钥、私人身份数据或大文件。
- 环境自检：（仓库根目录）`python -B code/verify_specs.py` 校验规范与链接；`python -B scripts/check_architecture.py` 校验架构边界与历史基线（R2 新增）；`research/` 下 `python -B -m unified_v1 --verify-only` 校验研究清单本地资产（需先准备本地资产）。
- R2 初始工作树的历史基线为 `main@fd32eb4e20484639a27c9b8503bcc7808ff3c718`，该工作树不包含本地忽略的 `model/smplx/`、实验权重与 `outputs/` 运行产物；当前工作树与阶段状态以 [当前状态](../overview/current_status.md) 为准。缺失资产时按 [故障排查](troubleshooting.md) 记录缺失项与重试命令，不复制其他工作树全部产物伪装独立运行。

## 最小核对命令（现有，不含未实现 CLI）

```powershell
# 仓库根目录
& $env:AZIMUTH_PYTHON -B code/verify_specs.py
& $env:AZIMUTH_PYTHON -B scripts/check_architecture.py
Push-Location research
try {
    & $env:AZIMUTH_PYTHON -B -m unified_v1 --verify-only
} finally {
    Pop-Location
}
```

统一 CLI 规划中的 `azimuth assets validate`、`azimuth reconstruct` 等命令**尚未实现**，不得作为现有入口使用。
