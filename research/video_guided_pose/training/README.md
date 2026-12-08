# M08 短训与评价

协议须登记 `seed=1701`、`steps=300`、`smoke_steps=20`、`seconds=1800`、`learning_rate=0.0003`。
对每姿分别用第零步和最后更新权重运行独立预测。冻结物理记录可在独立环境使用 `training.physics` 生成，并经 `--physics` 传入评分。

```powershell
& $py -B -m video_guided_pose.training fit --dataset "$run/data" --assets $assets --protocol "$run/protocol.json" --output "$run/train"
& $py -B -m video_guided_pose.training evaluate --dataset "$run/data" --predictions "$run/reloaded" --zero "$run/zero" --output "$run/evaluation"
```

## L5 配对启动与评分

`$dataset` 为包含 `dataset.json` 的新入册副本，`$protocol` 指向已注册 L5 协议。独立清单和它的 SHA-256 由保管侧提供。

```powershell
& $py -B -m video_guided_pose.training verify-protocol --protocol $protocol --dataset $dataset --output "$run/start-receipt.json"
& $py -B -m video_guided_pose.training fit-l5 --protocol $protocol --dataset $dataset --output "$run/preflight" --zero-update
```

正式授权生效后启动。中断后在同一训练目录使用相同命令并追加 `--resume`。有效更新、损失、预算与选权写入 `steps.jsonl`、`budget.json`、`training.json`、`validation.json` 和 `selection-lock.json`。

```powershell
& $py -B -m video_guided_pose.training fit-l5 --protocol $protocol --dataset $dataset --output "$run/train" --start-training
$scoreArgs = @('--protocol',$protocol,'--dataset',$dataset,'--selection',"$run/train/selection-lock.json",
               '--independent-manifest',$custodianManifest,'--independent-manifest-sha256',$custodianHash,
               '--lock',"$run/score-lock.json")
& $py -B -m video_guided_pose.training score-l5 @scoreArgs --lock-only
& $py -B -m video_guided_pose.training score-l5 @scoreArgs --reveal --output "$run/score"
```

只在揭晓获得授权且锁定通过后运行最后一条命令。独立评分须在训练全轮的剩余预算内完成。

## 三视图掌足目标监督

本地运行目录的 `compile_views.py` 按原登记顺序读取前三个拟合机位，生成一份公共 G1。原始照片、相机、目标掩码和各自哈希随包留档。
`train_distal.py` 分别编译训练监督、运行唯一训练配置及生成封存的六姿配对。第一步检查计入 600 步预算。
`score_six.py` 在封存后打开开发验证标签，记录目标、首姿与同预算 P5D。独立沙发无需读取。完整命令见该次运行的 `run.md`。

## L5 三视图整身候选

使用既有 L5 Azimuth 环境，在 pilot 工作树设置 `PYTHONPATH` 包含本仓 `research`、`code` 及冻结 interaction-generation 工作树的 `research`。
PowerShell 运行以下命令，`$roster` 指清单目录，`$run` 指新的本地训练目录，`$job` 指运行时标定 JSON。

```powershell
& $py -B -m video_guided_pose.geometry.wholebody $roster $run
& $py -B -m video_guided_pose.training.wholebody train $roster $run
& $py -B -m video_guided_pose.training.wholebody_eval infer $job "$run/weights.pt" "$run/raw-inference" --refine
& $py -B -m video_guided_pose.training.wholebody_eval backend $roster $run
& $py -B -m video_guided_pose.training.wholebody_eval score $roster $run --aliases "$run/score-aliases.json"
& $py -B -m video_guided_pose.training.wholebody_review $roster $run
```

编译可选 `--cached-g1` 指向通过哈希绑定的三视图归档。有 Blender 进程权限的环境可补渲空家具。
独立 `infer` 读取三张同姿标定 RGB 的绝对路径与 SHA-256、同顺序相机及其锁哈希、原 CAD OBJ 与注册有限面 JSON、模板和它们的 SHA-256、冻结检测器目录。
从任一编译后的 `runtime.json` 取 `inputs` 字段即可获得等价输入。可附 `empty_rgb`、`empty_sha256` 使用已核验的空家具图，否则指定本机 `blender` 补渲。
字段 `cameras` 使用 K、R、t、width、height 和安全的 id，`camera_sha256` 为 `digest({cameras, rgb_sha256, cad_sha256})`。
推理输出 `first/pose.npz`、`first/geometry.npz`、可选 P5D 后的 `final/` 和按运行时推断接触图的物理结果。评分文件只用于独立 `score`。
`--aliases` 可为冻结证书读取已核验的原 CAD 面别名，无缺名时省略。选权和六姿报告限开发判断。

### L5 五部位轮廓有界监督

复用已验证的整身三视图 run 目录作为 `$baseline`，新建本地 `$run`。沿用上一节本机 Azimuth 环境。

```powershell
& $py -B -m video_guided_pose.training.wholebody_parts train $roster $baseline $run
& $py -B -m video_guided_pose.training.wholebody_parts_eval $roster $baseline $run
& $py -B -m video_guided_pose.training.wholebody_eval infer "$baseline/raw-inference-job.json" "$run/weights.pt" "$run/from-rgb"
```

`weights.pt` 是含第 0 步的选权结果，`learned-weights.pt` 是最好的非零实验检查点。两份权重都可通过同一 infer 入口重载。
