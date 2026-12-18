<!-- 迁移自原根 README.md 的历史章节；标题、数字、证据、限制与复跑命令按原文保留，仅调整相对链接路径 -->

## 里程碑研究入口

[根 SPEC](../../SPEC.md) · [架构与决策录](../../architecture.md) · [Unified v1](../../research/unified_v1/README.md) · [Geometry Refiner v2](../../research/geometry_refiner/README.md)

本里程碑封装已验证等价的三图研究底座和确定性 CAD 精修。项目默认仍是 `expanded`。历史归档联合通过从 138/176 到 168/176，36 组已评估基础留出从 21/36 到 28/36，历史 AI 从 0/3 到 1/3。新家具和新 AI 三图独立盲测仍待研究放行。

选择已配置 PyTorch 2.15 CPU、NumPy 2.3.5、Pillow 13.0.0、OpenCV 5.0.0 的 Azimuth Python 3.12 环境。可在本机设置 `AZIMUTH_PYTHON` 为解释器绝对路径，`AZIMUTH_DEPS` 为该环境外已有的第三方依赖目录。安装在解释器环境内的依赖无需设置额外目录。以下 PowerShell 命令从仓库根目录执行。

```powershell
$root = (Get-Location).Path
$python = if ($env:AZIMUTH_PYTHON) { $env:AZIMUTH_PYTHON } else { 'python' }
$env:PYTHONPATH = (@("$root/code", $env:AZIMUTH_DEPS) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
& $python -B code/verify_specs.py
Push-Location research
try {
    & $python -B -m unified_v1 --verify-only
    & $python -B -m geometry_refiner --help
} finally {
    Pop-Location
}
```

仓库只跟踪四份已列入清单的项目自训轻权重，合计约 5.51 MiB。推理所需的第三方 ONNX 与获许可的中性 SMPL-X 从已有本地资产同步，再校验清单。每次里程碑验收保存命令、输入和权重哈希、逐例成绩与同视角复查图。
