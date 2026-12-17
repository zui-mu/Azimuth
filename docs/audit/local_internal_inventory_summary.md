# 本地内部登记摘要（公开发布用）

以下机器级内部登记保留在 R1 工作树 `docs/audit/` 的本地未跟踪原件中，并已完整保存于 R4-B.2 审计的 `r1_original_docs_audit/`。本页仅登记逻辑角色、结构、原字节 SHA-256、大小与不公开原因；不包含本机路径、用户名、许可资产路径或私人数据。公开文档引用已调整为可移植摘要或本页。

| 登记 | 角色 | 原文件 SHA-256 | 字节数 | 结构 | 本地保留与公开替代 |
| --- | --- | --- | ---: | --- | --- |
| `asset_inventory.json` | 历史内容身份与资产路径登记 | `2e542117324776a2c6a1386f9ff956cc6b44d82b4bb4f4d98d67908704fe71e3` | 3576644 | dict with assets list (3701 entries) | 本地原件未删除；包含本机路径、用户名/机器标识与本机许可/私有资产清单，不适合公开提交；替代：逻辑摘要见本页与 R4-B.2 原始字节快照 |
| `baseline_manifest.json` | R0 基线 Git 引用与工作区摘要 | `43b25f6935c0991f33b18450fef19b98eb7853d630a509bd72011ce7362b1f53` | 41834 | dict with assets list (19 entries) | 本地原件未删除；包含本地分支引用、工作树位置与本地 Git 收据信息，作为本地内部登记保留；替代：逻辑摘要见本页与 R4-B.2 原始字节快照 |
| `experiment_registry.json` | 历史实验/运行登记 | `1a934d22f04c79af1393bc2b056ed3b60bed41016041ab7cb8cd3d9e518fb3c5` | 435414 | list (395 entries) | 本地原件未删除；包含本机绝对路径、private 资产标识与本地运行目录，不适合公开提交；替代：逻辑摘要见本页与 R4-B.2 原始字节快照 |
| `weight_inventory.json` | 历史权重与候选工件登记 | `35c80b33c188944bb70281297749f3e718aa7e43646a29d0a84cefd50414f7a6` | 898326 | list (997 entries) | 本地原件未删除；大型内部工件登记（路径/许可/候选状态），保留本地原件；公开侧仅保留逻辑 ID/哈希/角色摘要；替代：逻辑摘要见本页与 R4-B.2 原始字节快照 |
| `file_inventory.csv` | 历史逐文件分支盘点 | `59df656d038c1e982dcf271476b9ad63dba5bb2b80a4bbc4417dc82aab2c65e0` | 4626809 | csv (6328 rows) | 本地原件未删除；大型机器级逐文件清单（含历史分支/路径/依赖/风险），公开引用调整为可移植聚合摘要；替代：[file_inventory.portable.csv](file_inventory.portable.csv) |
| `dependency_edges.csv` | 历史逐行依赖边登记 | `6fa53617261b12ee7e47dc7a5b75c1e85109f882a4983c0f06c88b3977fb4a83` | 7836875 | csv (52252 rows) | 本地原件未删除；大型机器级逐边清单（含分支/路径/行内证据），公开引用调整为可移植聚合摘要；替代：[dependency_edges.portable.csv](dependency_edges.portable.csv) |

可移植聚合摘要文件 `file_inventory.portable.csv` 与 `dependency_edges.portable.csv` 仅保留逻辑 ID、原字节哈希、行数/分支数及聚合计数，不包含逐文件路径或机器信息。
