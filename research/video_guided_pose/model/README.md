# M07 独立预测

在本地 Azimuth CPU 环境加载 igl。`$runtimeAssets` 指向只有 CAD 和模板的 JSON。
输出 `pose.npz`、`geometry.npz`、`prediction.json`。单独追踪根修正与局部旋转增量。

```powershell
& $py -B -m video_guided_pose.model predict --observations "$pose/observations.json" --initial-pose "$pose/g1/coarse_pose.npz" --assets $runtimeAssets --checkpoint "$run/train/last.pt" --output $prediction
```
