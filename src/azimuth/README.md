# `src/azimuth` 目标包结构

> R3-C 完成独立 expanded 运行时抽取后的逐项消融与精简资产布局：优化 C5/C6 路径每 run 仅 3 次 `torch.load`、10 项运行资产，兼容旧 13 项清单。R3-D 完成历史 403 个 outputs Python 分类/迁移登记、通用安全层/便携八例清单与 A/B/C 独立隔离回归（本包运行时未加入实验损失/训练代码）。R4-A 完成公共 `core.{coordinates,rotations,transforms}` 与 `camera.{model,calibration,rays,crop}` 接口统一并实际接入本包 expanded 路径，`synth_001` 80 条 Blender 参考验证通过；其后 R4-A.1/R4-B/R4-B.1/R4-B.2 分别完成相机定点修复、人体接口/Blender 回读、索引/资产身份/手指回读及开发规则/版本收口，未切换正式默认入口；当前状态见 [当前状态](../../docs/overview/current_status.md)，停在 R4-B.2、未进入 R4-C。规范导航见 [独立运行时 SPEC](SPEC.md)、[R3 计划](../../docs/migration/r3_runtime_extraction.md)、[R3-D 记录](../../docs/migration/r3d_history_classification.md)、[ADR-002](../../docs/decisions/ADR-002-coordinates-and-camera.md)、[R4 计划](../../docs/migration/r4_core_interfaces.md) 与 [依赖规则](../../docs/architecture/dependencies.md)。

模块 SPEC 与职责：

| 模块 | 目录 | 模块 SPEC | 一句话职责 |
| --- | --- | --- | --- |
| core | `core/` | [core/SPEC.md](core/SPEC.md) | 坐标/单位/刚体变换/旋转、数学、常量与几何基础原语 |
| camera | `camera/` | [camera/SPEC.md](camera/SPEC.md) | 针孔相机模型、标定严格/兼容校验、投影/反投影/射线、配准与裁剪缩放 |
| furniture | `furniture/` | [furniture/SPEC.md](furniture/SPEC.md) | 家具 CAD/椅子碰撞与座面契约 |
| human | `human/` | [human/SPEC.md](human/SPEC.md) | SMPL-X 模板、前向、区域与姿态序列化 |
| perception | `perception/` | [perception/SPEC.md](perception/SPEC.md) | 图像/观测、UpperBodyNet 与 tokens |
| reconstruction | `reconstruction/` | [reconstruction/SPEC.md](reconstruction/SPEC.md) | FullBodyNet、严格 checkpoint 构造与 decode |
| refinement | `refinement/` | [refinement/SPEC.md](refinement/SPEC.md) | 冻结 Refiner、候选优化与观测证据 |
| verification | `verification/` | [verification/SPEC.md](verification/SPEC.md) | 独立碰撞/规则/checks 判定 |
| adapters | `adapters/` | [adapters/SPEC.md](adapters/SPEC.md) | 显式旧/新运行时资产清单解析 |
| pipeline | `pipeline/` | [pipeline/SPEC.md](pipeline/SPEC.md) | 决策绑定、推理编排与输出 |
| cli | `cli/` | [cli/SPEC.md](cli/SPEC.md) | 独立 migrated CLI 入口 |

约束：本目录只作为显式新运行时的 `azimuth` 包来源（不把 `code/` 放入其搜索路径）；目标依赖图与禁止边由 [dependencies](../../docs/architecture/dependencies.md) 和 `scripts/check_architecture.py` 约束；真实子进程导入来源探针验证 `azimuth.__file__` 与全部加载模块位于本目录。各模块 README/SPEC 与 `configs/architecture/modules.json` 描述 R3-C 当前运行时职责与允许依赖；R3-D 的安全/分类/实验迁移不在本正式包内新增运行时依赖。
