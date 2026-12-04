# M06 本地数据

`sources.json` 登记原生姿态、独立谱系、用途、分区和冻结证书。`assets.json` 指向本机 `cad/template/manifest/track/blender/detector`。
新姿的可复跑参数见 `python -m video_guided_pose.dataset.author --help`。仅作者进程需要旧研究 checkout。

```powershell
& $py -B -m video_guided_pose.dataset inventory --sources $sources --assets $assets --output "$run/inventory.json"
& $py -B -m video_guided_pose.dataset prepare --inventory "$run/inventory.json" --protocol "$run/protocol.json" --assets $assets --output "$run/data"
& $py -B -m video_guided_pose.dataset verify --dataset "$run/data" --assets $assets
```
