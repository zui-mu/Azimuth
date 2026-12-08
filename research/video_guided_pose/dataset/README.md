# M06 本地数据

`sources.json` 登记原生姿态、独立谱系、用途、分区和冻结证书。`assets.json` 指向本机 `cad/template/manifest/track/blender/detector`。
新姿的可复跑参数见 `python -m video_guided_pose.dataset.author --help`。仅作者进程需要旧研究 checkout。

```powershell
& $py -B -m video_guided_pose.dataset inventory --sources $sources --assets $assets --output "$run/inventory.json"
& $py -B -m video_guided_pose.dataset prepare --inventory "$run/inventory.json" --protocol "$run/protocol.json" --assets $assets --output "$run/data"
& $py -B -m video_guided_pose.dataset verify --dataset "$run/data" --assets $assets
```

L5 使用每姿对应的 CAD、表面和证书。本地候选清单登记来源、镜像距离、交互证据及分区。已有编译产物改变分区时生成新的监督元数据并重新核验配套文件。
正式数据门禁和训练命令见 [L5 启动](../training/README.md#l5-配对启动与评分)。
