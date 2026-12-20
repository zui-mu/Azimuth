---
id: azimuth/cli
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/cli/, src/azimuth/cli/README.md, src/azimuth/cli/SPEC.md]
---

# `cli` 模块规范（R3-C / Asset-2A / Asset-2B / Asset-3.1）

父级导航见 [src/azimuth SPEC](../SPEC.md)；命令与迁移说明见 [推理指南](../../../docs/guides/inference.md)。

## 职责（Responsibility）

提供独立研究迁移入口 `python -B -m azimuth.cli.expanded`：解析 `--case/--destination/--asset-root/--asset-manifest/--project-root` 及 Asset-2A/2B 的 `--asset-registry/--asset-registry-sha256/--source-root/--asset-lock/--run-id`，验证 `azimuth.__file__` 指向本包（防旧包遮蔽），设置冻结线程（4/1），调用 `run_expanded`，输出有效结果字典并按 `collision_free` 返回退出码。`legacy/expanded/predict.py` 仅转发到本入口。`--asset-registry` 模式要求显式绝对 `--project-root`，禁止同时传 `--asset-manifest`；相对 `--destination`/`--asset-root`/`--asset-lock` 均按项目根解释（不依赖当前工作目录），由 pipeline/adapters 验证受信任根、实际源码、必要依赖与项目内目标/锁路径。未指定 `--asset-registry` 时保持原 legacy-13/compact-10 行为。

## 对外公开入口（Public Surface）

- `azimuth.cli.expanded.main(argv=None, default_project_root=None)`：返回 0（`collision_free=true`）或 2（`collision_free=false`）；参数错误返回 2；成功时 stdout 输出 `{'model': ..., 'collision_free': ..., 'seat_supported': ...}`。
- 输入 `--case` 必须存在；`--destination` 必须在 `--project-root` 内且不存在；旧模式 `--asset-root` 可显式传入或来自 `AZIMUTH_ASSET_ROOT`；`--asset-manifest` 可选（省略时使用包内 `src/azimuth/runtime_assets.json` 默认 legacy-13 清单，Asset-3.1 与显式清单共用同一注册表兼容解析；指定 compact/legacy 时仍校验显式文件身份；不自动搜索）。registry 模式显式传入绝对 `--project-root` 与 `--asset-registry`（项目内路径），可选 `--asset-registry-sha256`、`--source-root`、`--asset-lock`、`--run-id`；相对 `--destination`/`--asset-root`/`--asset-lock` 按项目根解析；`--asset-lock` 若指定必须在项目根内且推理前预检。禁止 `--asset-registry` 与 `--asset-manifest` 混用。
- 本入口不是正式默认；正式默认仍是历史 `outputs/training/combined_motion_study/predict.py`，直至单独授权切换。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`pipeline`（经 `run_expanded`）、标准库、PyTorch 线程设置；`azimuth` 包来源断言。
- 禁止：`training`、`experiments`、`research`、历史 `outputs`/旧 `code/azimuth`、评分标签/参考姿态；不实现算法/阈值/验收规则，不读取或写历史审计目录，不导入其他算法私有实现。

## 数据契约与不变量（Data Contract & Invariants）

- 输入/输出：案例目录（`cameras.json` + 三 RGB）、新增输出目录、只读资产根与显式 manifest（旧模式）或显式项目根/源根/资产注册表（Asset-2A 模式）；输出 `pose.npz`/`mesh.npz`/`checks.json` 与 stdout 有效结果行；Asset-2A 模式另生成项目内 `run_assets.lock.json`（显式 `--asset-lock` 时按该路径）。
- 单位/坐标：不引入新单位/变换；完全委托 pipeline/human/camera/verification 冻结约定。
- 不变量：包来源错误（旧 `azimuth` 遮蔽）必须显式失败；输出路径不得覆盖已有目录/逃逸 project root；CPU float32；`torch.set_num_threads(4)`、`torch.set_num_interop_threads(1)`；退出码 `seat_supported=false` 且 `collision_free=true` 仍为 0；不加载历史脚本/不经 `sys.path` 注入历史目录。
- 验收：R3-B/R3-C 现有 CLI 参数/错误测试保持通过；R3-C C0–C6/迁移路径 8/8 stdout/exit/中间/最终严格一致；旧包 `PYTHONPATH=code` 下直接运行新模块被拒绝、legacy 包装仍正确引导新包；安全回放入口拒绝已有/历史目录与路径逃逸。Asset-2A：新注册模式 8/8 固定输入输出/stdout/exit 与历史封存一致并生成完整锁定记录；旧 compact-10/legacy-13/legacy 包装各 8/8 保持；非法/缺失/篡改资产在模型推理前拒绝且不创建输出目录（失败锁在合法项目内父目录存在时记录缺失/失败项）。

## 关键取舍与已知边界（Decisions & Known Limits）

统一 `azimuth assets/...` 未来命令仍未实现，保留声明；R3-C/R3-D 只维护 expanded 独立入口与薄 legacy 包装（R3-D 已实际隔离运行两者 8/8），不切换默认入口；Asset-2A/2B 只增加显式注册模式与锁定记录、统一路径/源码身份与组合资产消费，不删除/改写既有资产、不改变默认入口或旧模式 stdout/exit；CP0076 Multi-HMR 必要迁回已 copy-only 完成，Asset-3 实际清理与 R4-C 未开始。后续阶段状态见 [当前状态](../../../docs/overview/current_status.md)。见 [ADR-004](../../../docs/decisions/ADR-004-project-asset-registry.md)、[ADR-005](../../../docs/decisions/ADR-005-asset-bundles-boundaries-migration.md)、[R3 计划](../../../docs/migration/r3_runtime_extraction.md)、[R3-D 记录](../../../docs/migration/r3d_history_classification.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。
