# E1 资产回读

首例采用本地 `seated.blend` 作为可编辑人体，`table_variant.obj` 作为固定家具。
另需该人体对应的 `seated_pose.npz` 和许可 `SMPLX_NEUTRAL.npz` 作为独立量测输入。
从仓库根目录运行。首例使用 Azimuth Python 3.12 与 Blender 5.2.3。

```powershell
$env:PYTHONPATH = 'research;code'
python -B -m unittest discover -s research/video_guided_pose/assets/tests -v
python -B code/verify_specs.py
python -B -m video_guided_pose asset-roundtrip --blender $blender --body $sourceBody --cad $cad --template $template --reference-pose $sourcePose --output $out
python -B -m video_guided_pose asset-verify --blender $blender --manifest (Join-Path $out 'asset_manifest.json') --cad $cad --template $template --output $verifyOut
```

`$blender`、`$sourceBody`、`$cad`、`$template` 和 `$sourcePose` 指向本机原件。
`$out` 和 `$verifyOut` 使用 `outputs/local_audit/` 下不同的新目录。
受限 Windows 会话可把 `TEMP` 和 `TMP` 指向该目录下另建的可写临时目录。

| 查看文件 | 用途 |
| --- | --- |
| `posed_body.blend` | 在 Blender 打开人体，选择骨架并在 Pose Mode 本地旋转 `elbow.L` |
| `asset_manifest.json`、`reference_pose.npz` | 绑定、米制家具变换、哈希和原生姿态快照 |
| `reload_report.json`、`reloaded_geometry.npz` | 初始、编辑与恢复时的误差和原始在场坐标 |
| `reloaded.png`、`left_elbow_edited.png` | 同机位人工复查 |
| `negative_controls.json`、`negative/` | 单变量负控与非零退出码 |
| `report.md`、`protocol.json`、`run.json` | 阶段摘要、复跑参数和进程收据 |

若全身误差呈同向偏移，先查根矩阵是否重复应用。若点间距呈比例改变，查 Blender 单位与 OBJ 导入。
若只有左肘编辑后的顶点失败，优先查看修形驱动和原始 Armature modifier。
若程序在回读前终止，查看对应 Blender 日志或清单完整性报错。
