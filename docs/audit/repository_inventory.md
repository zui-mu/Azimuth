# R0 仓库盘点

本次物理修复工作树从 04 的 35e27037d83aff9eddeb141d32b948d938f44f39 切出。主仓路径对应 03 工作树，main 本地分支另有工作树。R0 按 Git 对象读取所有本地分支，`git-before.json` 保存实际引用和工作区摘要。

| 分支 | 跟踪 Python | 位于 outputs |
|---|---:|---:|
| main | 541 | 403 |
| research/03_placement_generator | 552 | 403 |
| research/04_placement_baseline_eval | 554 | 403 |
| fix/placement-self-intersection 冻结基线 | 554 | 403 |
| feat/video-guided-smplx-pilot | 654 | 403 |
| feat/furniture-video-frames | 595 | 403 |
| exp/table-anchor-v1-1-metric | 765 | 403 |
| eval/p4-intent-scoring | 633 | 403 |
| mainline/mv-recon-refiner | 630 | 403 |
| wip/unreviewed-training-and-notes | 545 | 403 |

源码、测试、配置、规范共 6,328 条分支文件记录，涉及 1,007 个 blob。依赖表含 52,252 条静态边、歧义引用及运行时核查项。pilot 的 403 个 outputs Python 包含实验执行 178、待核验 92、测试 56、诊断 33、训练 21、独立评分 20、兼容 3。其余分支统计、同路径异 blob 和同 blob 异路径见本地 inventory-stats.json。

本地盘点登记 3,701 个内容身份、4,003 条资产路径、997 个权重或候选工件身份、395 份历史实验条目。权重总数包含历史 checkpoint 和状态待核验的 .pt。图像和常规渲染缓存按生产目录归档。受保护分区只登记公开收据。model.zip 为 288,895,739 字节，中央目录有 345 项，完整允许查看的成员清单位于本地审计目录。它是本地备份，现行入口读展开后的资产。

原工作树在启动时已有 AGENTS.md、architecture.md、model/SPEC.md 修改及未跟踪 model.zip。各文件的 SHA-256 与 Git 差异摘要见本地 Git 快照；机器级登记原件保留本机，公开逻辑摘要与哈希见 [本地内部登记摘要](local_internal_inventory_summary.md)。
