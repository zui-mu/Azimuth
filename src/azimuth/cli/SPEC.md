---
id: azimuth/cli
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/cli/, src/azimuth/cli/README.md, src/azimuth/cli/SPEC.md]
---

# `cli` 模块规范（R3-C）

父级导航见 [src/azimuth SPEC](../SPEC.md)；命令与迁移说明见 [推理指南](../../../docs/guides/inference.md)。

## 职责（Responsibility）

提供独立研究迁移入口 `python -B -m azimuth.cli.expanded`：解析 `--case/--destination/--asset-root/--asset-manifest/--project-root`，验证 `azimuth.__file__` 指向本包（防旧包遮蔽），设置冻结线程（4/1），调用 `run_expanded`，输出有效结果字典并按 `collision_free` 返回退出码。`legacy/expanded/predict.py` 仅转发到本入口。

## 对外公开入口（Public Surface）

- `azimuth.cli.expanded.main(argv=None, default_project_root=None)`：返回 0（`collision_free=true`）或 2（`collision_free=false`）；参数错误返回 2；成功时 stdout 输出 `{'model': ..., 'collision_free': ..., 'seat_supported': ...}`。
- 输入 `--case` 必须存在；`--destination` 必须在 `--project-root` 内且不存在；`--asset-root` 可显式传入或来自 `AZIMUTH_ASSET_ROOT`；`--asset-manifest` 显式传入旧或 compact manifest 路径（不自动搜索）。
- 本入口不是正式默认；正式默认仍是历史 `outputs/training/combined_motion_study/predict.py`，直至单独授权切换。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`pipeline`（经 `run_expanded`）、标准库、PyTorch 线程设置；`azimuth` 包来源断言。
- 禁止：`training`、`experiments`、`research`、历史 `outputs`/旧 `code/azimuth`、评分标签/参考姿态；不实现算法/阈值/验收规则，不读取或写历史审计目录，不导入其他算法私有实现。

## 数据契约与不变量（Data Contract & Invariants）

- 输入/输出：案例目录（`cameras.json` + 三 RGB）、新增输出目录、只读资产根与显式 manifest；输出 `pose.npz`/`mesh.npz`/`checks.json` 与 stdout 有效结果行。
- 单位/坐标：不引入新单位/变换；完全委托 pipeline/human/camera/verification 冻结约定。
- 不变量：包来源错误（旧 `azimuth` 遮蔽）必须显式失败；输出路径不得覆盖已有目录/逃逸 project root；CPU float32；`torch.set_num_threads(4)`、`torch.set_num_interop_threads(1)`；退出码 `seat_supported=false` 且 `collision_free=true` 仍为 0；不加载历史脚本/不经 `sys.path` 注入历史目录。
- 验收：R3-B/R3-C 现有 CLI 参数/错误测试保持通过；R3-C C0–C6/迁移路径 8/8 stdout/exit/中间/最终严格一致；旧包 `PYTHONPATH=code` 下直接运行新模块被拒绝、legacy 包装仍正确引导新包；安全回放入口拒绝已有/历史目录与路径逃逸。

## 关键取舍与已知边界（Decisions & Known Limits）

统一 `azimuth assets/...` 未来命令仍未实现，保留声明；R3-C/R3-D 只维护 expanded 独立入口与薄 legacy 包装（R3-D 已实际隔离运行两者 8/8），不切换默认入口；后续 R4 阶段与当前状态见 [当前状态](../../../docs/overview/current_status.md)。见 [R3 计划](../../../docs/migration/r3_runtime_extraction.md)、[R3-D 记录](../../../docs/migration/r3d_history_classification.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。
