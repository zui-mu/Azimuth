# M08 短训与评价

协议须登记 `seed=1701`、`steps=300`、`smoke_steps=20`、`seconds=1800`、`learning_rate=0.0003`。
对每姿分别用第零步和最后更新权重运行独立预测。冻结物理记录可在独立环境使用 `training.physics` 生成，并经 `--physics` 传入评分。

```powershell
& $py -B -m video_guided_pose.training fit --dataset "$run/data" --assets $assets --protocol "$run/protocol.json" --output "$run/train"
& $py -B -m video_guided_pose.training evaluate --dataset "$run/data" --predictions "$run/reloaded" --zero "$run/zero" --output "$run/evaluation"
```
