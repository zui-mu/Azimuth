# Azimuth Geometry Refiner v2

这个研究入口在冻结的 Unified v1 预测之后运行受限 CAD 精修。一次调用保留原输出及精修输出，便于逐例核对姿态、接触和碰撞。依赖关系、输入字段与冻结约束见[模块规范](SPEC.md)。

## 本地 CPU 冒烟

按 [Unified v1 使用说明](../unified_v1/README.md)准备解释器和模型资产。从仓库 `research/` 运行。`../code` 提供精确碰撞检查，`AZIMUTH_DEPS` 可省略。

```powershell
$codePath = (Resolve-Path ../code).Path
$env:PYTHONPATH = (@($codePath, $env:AZIMUTH_DEPS) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
& $env:AZIMUTH_PYTHON -B -m unified_v1 --verify-only
& $env:AZIMUTH_PYTHON -B -m geometry_refiner --views '<注册三图目录>' `
  --furniture '<家具 JSON>' --output '<新比较文件.npz>' --trace '<新记录文件.json>'
```

冒烟只读输入视图、相机、CAD 和模型资产。比较文件和记录文件必须是尚未存在的路径。通过三个 `--camera-id` 可指定视图顺序。默认执行原图检测，已有匹配线索缓存时可通过 `--cache` 和 `--cache-key` 显式传入。

NPZ 包含 `v1_` 和 `refined_` 两组 `pose`、`translation`、`packed`、`vertices`、`joints` 以及共用的 `faces`。JSON 记录候选决策和时序统计。封存等价检查使用同一组输入和相机顺序，对比 11 个 NPZ 数组及候选决策。紫衣右搭扶手 `fresh_rest` 的原图比较中，11 项数组均逐字节一致。测试夹具和核验记录保存在本地运行目录。

## Python 入口

```python
from geometry_refiner import GeometryRefiner
from unified_v1 import UnifiedV1

model = UnifiedV1()
before = model.predict(views, furniture_path)
after = GeometryRefiner(model).refine(before, furniture_asset, before['evidence'])
```

`furniture_path` 指向 CAD JSON，`furniture_asset` 是同一文件解码得到的对象。完整评分使用项目现有协议独立执行。已审阅集成绩及当时的验证范围见[历史实验记录](../../docs/ARCHITECTURE_HISTORY.md)。
