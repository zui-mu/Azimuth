---
id: azimuth/adapters
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/adapters/, src/azimuth/adapters/README.md, src/azimuth/adapters/SPEC.md]
---

# `adapters` 模块规范（R3-C / R4-B / R4-B.1）

父级导航见 [src/azimuth SPEC](../SPEC.md)；资产/实验身份契约见 [实验契约](../../../docs/contracts/experiment.md) 与 [资产准备指南](../../../docs/guides/asset_preparation.md)。

**R4-B / R4-B.1 Blender 人体适配**

- `azimuth.adapters.blender_human`：`validate_binding`/`binding_matches`、`validate_bound_manifest`（兼容 schema `1.0`/`1.1`；`1.1` 要求非空 `asset_lineage`）、`verify_manifest_assets(..., stage="complete"|"inputs")`、`edited_pose`/`edited_pose_for_bone`、`forward_expected`、`expected_geometry`、`export_posed_body`、`verify_posed_body`、`verify_pose_edits`；显式调用外部 `scripts/blender_human_worker.py` 进程完成绑定人体姿态写出和独立重开回读（55 骨/10475 顶点/20908 面/绑定签名/左肘与登记手指编辑恢复）。
- 资产身份：模板、源绑定人体、源姿态、目标姿态、CAD、输出人体各有明确 SHA-256 语义；`export_posed_body` 在创建输出目录/参数/请求及启动 Blender 前验证 expected 模板 hash、可选源体 hash、非空完整绑定、姿态/平移有限性与路径安全（链接/junction 输出祖先、相对/绝对/大小写别名、已有目标不覆盖）；`binding_matches({}, {})` 及不完整绑定返回 `False` 并拒绝；`verify_manifest_assets` 拒绝缺字段/空/缺必需资产/非法哈希/非法文件名/未知替换，输入阶段不要求尚未生成的输出，但完整阶段要求全部资产实际存在且 SHA 匹配；worker 在打开场景前校验必需字段/哈希/绑定与路径，二次校验驱动表达式和编辑规格，在保存前验证绑定不变并拒绝覆盖。
- 动态 corrective 通用化：按 `dynamic_corrective_bones` 为登记的非根可编辑骨骼生成对应 9 个原生修形驱动键，保留 `elbow.L` 原前缀兼容；R4-B.1 验收的登记范围为 `elbow.L`、`index1.L`、`index3.L`、`index3.R`（实际独立 Blender 编辑恢复覆盖左肘 + 左/右 `index3`）；manifest 记录 `editable_rest_bases`、`dynamic_corrective_bones` 和每项资产/来源层身份；历史 E1 `source_reference_comparison` 仅作历史证据引用，新相等性声明由实际数组/文件计算。
- 运行时禁止在 `human` 导入 `bpy`；`adapters.blender_human` 本身仅使用 subprocess/json/hashlib/NumPy/Torch 与 `human` 公共接口，不直接 import bpy。负控包括错误模板/源体/目标姿态/哈希、空/缺/部分资产清单、非法 schema、空/错误绑定、输入/输出路径别名与已有目标不覆盖、worker 直接非法请求，以及 Blender 故障注入（double-root、swap-axes、unit-multiplier、missing-armature、stale-corrective）。

## 职责（Responsibility）

提供显式、fail-closed 的运行时资产解析：`RuntimeAssets` 按显式 manifest 文件身份、逻辑资产 ID 与受保护相对路径校验并返回只读路径；支持且严格区分两套清单：旧 R3-A/B 13 项 `legacy-13`（字节/SHA-256 不变）与 R3-C `compact-10` 10 项 `azimuth.expanded.compact` v1（新逻辑 ID/相对布局）。不自动搜索、不按 mtime 选权重、不静默回退旧路径。

## 对外公开入口（Public Surface）

- `azimuth.adapters.assets.RuntimeAssets(asset_root, manifest_path=None)`：`path(logical_id)`、`path_role(role)`、`read_json_role(role)`、`digest(logical_id)`、`as_manifest()`；属性 `variant`/`manifest_id`/`manifest_version`/`entry_count`/`manifest_sha256`。
- `parse_runtime_manifest(manifest_path)` 与常量 `EXPECTED_MANIFEST_SHA256`（旧 `d164d601…14aec`）、`EXPECTED_COMPACT_MANIFEST_SHA256`（`53fda25c…9241`）、`ROLE_MAP`。
- 语义角色：`neutral_template`、`chair`、`upper_encoder`、`lower_encoder`、`expanded_weights`、`expanded_outcome`、`expanded_decision`、`expanded_training`、`geometry_decision`、`geometry_training`；旧清单额外保留 `legacy_upper_landmark`、`legacy_stage4`、`legacy_geometry_weights` 兼容角色。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：标准库；不依赖业务模块、网络、环境变量搜索或当前工作目录。路径由调用方显式传入。
- 禁止：`perception`、`reconstruction`、`refinement`、`verification`、`pipeline`、`training`、`experiments`、历史 `outputs` 代码；不得读参考姿态/标签/黄金输出，不得构造软/硬链接伪装资产或自动搜索历史目录。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：只读 `asset_root` 目录、显式 `manifest_path`、显式相对路径；manifest 必须是旧/新两套既定 SHA-256 之一，其他字节一律 `ValueError("Runtime asset manifest identity changed…")`。
- 输出：解析后的绝对文件路径（校验后仍限定在 asset_root 内）、逻辑 ID→SHA-256 映射、manifest 元数据。
- 不变量：manifest 逻辑 ID 与路径唯一；相对路径禁止绝对/`..`/反斜杠逃逸；compact 必须匹配固定新 schema/id/version/stage/10 项/路径/role/source id；旧清单 ID 不得混入 compact；所有 asset 必须存在且实际 SHA-256 等于 expected；compact 布局无 `outputs/training`/研究名/本机绝对路径，且不含 3 个废止模型。
- 验收：旧 13 项清单与 packaged 副本字节/SHA 不变；compact 包 10 项全部与旧源字节一致；缺权重/篡改权重/交换 encoder/篡改或混合 manifest/路径逃逸/错误工作树布局均被拒绝（`negative_cases.json` 21/21）；R4-B.1 `tests/contracts/test_human_r4b1.py` 6 项与 `asset_identity_negative_controls.json` 覆盖原子拒绝无副作用、worker 直接拒绝、阶段区分与来源清单计算。

## 关键取舍与已知边界（Decisions & Known Limits）

旧清单兼容保留以支持显式旧模式核对，但最终 C5/C6 计算复用同一 `RuntimeAssets`/同一 pipeline，不复制重建程序；compact 包资产本体仅生成于本轮本地审计目录，源码仓库只保存清单定义、工具和测试。R6 全项目资产注册表不在本轮设计。见 [R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。
