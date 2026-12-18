# R6 资产、数据与权重注册表计划

目标：统一资产、数据、权重与实验管理；建立逻辑资产 ID、版本、清单、哈希与可追溯迁移；保持许可资产不入 Git 与现有本机只读资产。R2 不执行本计划。

## 目录与逻辑 ID

- `assets/characters/<character_id>/`：`asset.json`（来源/许可/版本/拓扑/哈希）、模板、`rig.blend`、`joint_limits.json`；中性 SMPL-X 为 `smplx_neutral_001` 逻辑 ID（本地许可模板不入 Git）。
- `assets/furniture/<furniture_id>/`：`asset.json`、`original.obj`、`authoring.blend`、`surfaces.json`（有限表面/角色/原 CAD 面索引）、`preview.png`；当前椅为 `chair_001`。
- `assets/poses/<furniture_id>/<pose_id>/`：`asset.json`、`pose.npz`、`posed_body.blend`、`certificate.json`、`preview.png`；区分人工/合成/预测姿态，记录父姿态/谱系、镜像类与来源。
- `assets/registry/{characters,furniture,poses}.json`：资产注册表；`models/{pretrained,released,candidates,manifests}/` + `models/registry.json`；`data/{raw,processed,annotations,datasets,splits,registry}/`。
- `outputs/`：`experiments/<experiment_id>/`、`deliveries/`、`diagnostics/`、`local_audit/`、`archive/`；历史 `outputs/training/agent_runs/` 现有契约继续只读/兼容；新规则逐步启用。

## 当前 -> 目标迁移映射

| 当前路径/资产 | 目标逻辑 ID/位置 | 规则 |
| --- | --- | --- |
| `model/chair.json`、`model/chair.obj` | `assets/furniture/chair_001/` | 保留原几何/哈希；增加 `asset.json`/`surfaces.json`；旧路径在 R7 前兼容只读；不得改变 `chair.json` 指纹 |
| `model/smplx/SMPLX_NEUTRAL.npz` | `assets/characters/smplx_neutral_001/` | 本地许可；清单/哈希绑定（Unified manifest SHA-256）；不入 Git |
| Placement `chair_regions.json`/`joint_limits.json` | `assets/furniture/chair_001/surfaces.json` / `assets/characters/.../joint_limits.json` | 保留区域文件名/schema/阈值版本；不改变 `chair.json`；R1 等价回归 |
| Unified 4 份训练 `.pt` | `models/released/` 或冻结包清单绑定 | 跟踪的轻量 `.pt` 与 manifest 哈希保持；冻结包修改需授权与等价证据 |
| 历史实验权重/选择文件（`outputs/training/**` 本地） | `models/candidates/`/`manifests/` + 选择收据 | 显式模型 ID/结构/训练数据/源码 SHA/权重 SHA-256；禁止按 mtime 自动选；实验不覆盖正式模型 |
| 历史实验产物/报告 | `outputs/experiments/<id>/` 或 `outputs/archive/` | 保留原证据与数字；新规范逐步启用；输出不入 Git |

## 检查与验收

- 资产合法性自动检查：唯一 ID、许可/来源/版本、哈希、文件缺失/重复、目录内符号链接/外置大文件、忽略规则、收据完整性；`model.zip` 内容/用途在 R6 前需核对/归档（R0 仅检查目录索引，未展开）。
- 权重契约：每份模型有输入/输出/归一化契约与结构；加载前检查兼容性与清单哈希；不按修改时间选择；运行实验不覆盖正式模型；Unified/Refiner 冻结包原始绑定保留直到等价验证。
- 数据：固定 train/val/独立评估分区与底层姿势谱系 ID；记录已见样例/已揭晓独立集；禁止通过目录文件数推断独立底姿数；泄漏/重复/身份错配检查；用清单重建派生数据。
- 回归：旧路径与新路径资产哈希一致；冻结研究清单通过；R1 资产/区域/限位哈希一致；不新增 tracked 大文件/密钥/私人身份数据；忽略规则与文档 [资产准备指南](../guides/asset_preparation.md) 一致。
- 不启动训练/外部生成/视频生成；不重揭晓独立评估数据；许可资产仅本机只读管理。
