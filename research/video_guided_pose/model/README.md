# M07 独立预测

在本地 Azimuth CPU 环境加载 igl。`$runtimeAssets` 指向只有 CAD 和模板的 JSON。
输出 `pose.npz`、`geometry.npz`、`prediction.json`。单独追踪根修正与局部旋转增量。

```powershell
& $py -B -m video_guided_pose.model predict --observations "$pose/observations.json" --initial-pose "$pose/g1/coarse_pose.npz" --assets $runtimeAssets --checkpoint "$run/train/last.pt" --output $prediction
```

L5 使用 `predict-l5` 和选权记录中的 /2 checkpoint。每次推理按运行时包核验原 CAD、有限表面和中性模板。

三视图整身权重使用独立的 `azimuth-three-view-wholebody/1` 契约。推理入口和运行时标定输入见 [训练复跑](../training/README.md#l5-三视图整身候选)。
