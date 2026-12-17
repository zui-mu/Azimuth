# Azimuth 历史实验文档索引

本目录保存原根 `README.md` 的历史实验叙述与证据。原章节标题、数字、证据、限制与复跑命令均保留；仅把相对链接调整为当前仓库路径，并把本机未跟踪的历史产物目标保留为可读路径文本。当前根 [README](../../README.md) 只保留项目目标、当前能力/局限、安装、最短入口、测试与文档导航。

## 旧 README 标题到新位置对照

| 原 README 标题 | 新文档位置 |
| --- | --- |
| `三图直接预测的研究进度` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `仓库与本地资源` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `第一组实验 synth_001` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `复跑` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `从图片检测并重建关节` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `从照片拟合 SMPL-X 坐姿` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `穿模和遮挡对照` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `关节点可靠性试训` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `头部点和可见轮廓对照` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `三视角 RGB 直接预测 SMPL-X 初值` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `共享机位与分辨率训练对照` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `扩充基础坐姿与三视角 RGB 训练对照` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `图像学习诊断：历史权重与固定机位小样本` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `已知动作的机位扩展：渐进与直接训练` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `冻结网络后的图片拟合与接触对照` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `三视角相机几何融合短训` | [docs/experiments/legacy_core_reconstruction.md](legacy_core_reconstruction.md) |
| `单图上肢定位与三角化核验` | [docs/experiments/legacy_research_trials.md](legacy_research_trials.md) |
| `三视角姿态融合与网格接触训练` | [docs/experiments/legacy_research_trials.md](legacy_research_trials.md) |
| `保留姿态的局部接触优化` | [docs/experiments/legacy_research_trials.md](legacy_research_trials.md) |
| `新姿态与单视角裁切的独立验收` | [docs/experiments/legacy_research_trials.md](legacy_research_trials.md) |
| `全身统一姿态回归` | [docs/experiments/legacy_research_trials.md](legacy_research_trials.md) |
| `座面监督与组合动作扩充` | [docs/experiments/legacy_research_trials.md](legacy_research_trials.md) |
| `里程碑研究入口` | [docs/experiments/legacy_milestones.md](legacy_milestones.md) |

## 当前状态与历史结论

- 正式默认入口仍为 `expanded`，其推理闭包与本地资产依赖见 [当前状态](../overview/current_status.md)；详细闭包、分支表与迁移矩阵保存在本轮本地审计目录（不作为 Git 文档链接）。
- Unified v1 与 Geometry Refiner v2 仍是冻结研究组件，不是正式默认。
- 单图、视频、桌面锚点等历史路线与报告保留在本目录、[分支能力矩阵](../architecture/capability_matrix.md) 和本地审计清单中。
- 摆放线历史成绩与 R1 复验结论保持原值：原始 6/8 均为初值直接通过；R1-A 2/8；R1-B 0/8；R1-C 0/24；不因架构整理调整历史数字。
