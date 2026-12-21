---
id: azimuth/adapters
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/adapters/, src/azimuth/adapters/README.md, src/azimuth/adapters/SPEC.md]
---

# `adapters` 模块规范（R3-C / R4-B / R4-B.1 / Asset-2A / Asset-2B）

父级导航见 [src/azimuth SPEC](../SPEC.md)；资产/实验身份契约见 [实验契约](../../../docs/contracts/experiment.md) 与 [资产准备指南](../../../docs/guides/asset_preparation.md)。

**R4-B / R4-B.1 Blender 人体适配**

- `azimuth.adapters.blender_human`：`validate_binding`/`binding_matches`、`validate_bound_manifest`（兼容 schema `1.0`/`1.1`；`1.1` 要求非空 `asset_lineage`）、`verify_manifest_assets(..., stage="complete"|"inputs")`、`edited_pose`/`edited_pose_for_bone`、`forward_expected`、`expected_geometry`、`export_posed_body`、`verify_posed_body`、`verify_pose_edits`；显式调用外部 `scripts/blender_human_worker.py` 进程完成绑定人体姿态写出和独立重开回读（55 骨/10475 顶点/20908 面/绑定签名/左肘与登记手指编辑恢复）。
- 资产身份：模板、源绑定人体、源姿态、目标姿态、CAD、输出人体各有明确 SHA-256 语义；`export_posed_body` 在创建输出目录/参数/请求及启动 Blender 前验证 expected 模板 hash、可选源体 hash、非空完整绑定、姿态/平移有限性与路径安全（链接/junction 输出祖先、相对/绝对/大小写别名、已有目标不覆盖）；`binding_matches({}, {})` 及不完整绑定返回 `False` 并拒绝；`verify_manifest_assets` 拒绝缺字段/空/缺必需资产/非法哈希/非法文件名/未知替换，输入阶段不要求尚未生成的输出，但完整阶段要求全部资产实际存在且 SHA 匹配；worker 在打开场景前校验必需字段/哈希/绑定与路径，二次校验驱动表达式和编辑规格，在保存前验证绑定不变并拒绝覆盖。
- 动态 corrective 通用化：按 `dynamic_corrective_bones` 为登记的非根可编辑骨骼生成对应 9 个原生修形驱动键，保留 `elbow.L` 原前缀兼容；R4-B.1 验收的登记范围为 `elbow.L`、`index1.L`、`index3.L`、`index3.R`（实际独立 Blender 编辑恢复覆盖左肘 + 左/右 `index3`）；manifest 记录 `editable_rest_bases`、`dynamic_corrective_bones` 和每项资产/来源层身份；历史 E1 `source_reference_comparison` 仅作历史证据引用，新相等性声明由实际数组/文件计算。
- 运行时禁止在 `human` 导入 `bpy`；`adapters.blender_human` 本身仅使用 subprocess/json/hashlib/NumPy/Torch 与 `human` 公共接口，不直接 import bpy。负控包括错误模板/源体/目标姿态/哈希、空/缺/部分资产清单、非法 schema、空/错误绑定、输入/输出路径别名与已有目标不覆盖、worker 直接非法请求，以及 Blender 故障注入（double-root、swap-axes、unit-multiplier、missing-armature、stale-corrective）。

## 职责（Responsibility）

提供显式、fail-closed 的运行时资产解析：`RuntimeAssets` 按默认（省略 manifest 时为包内 `runtime_assets.json`）或显式 manifest 文件身份、逻辑资产 ID 与受保护相对路径校验并返回只读路径；支持且严格区分两套清单：旧 R3-A/B 13 项 `legacy-13`（字节/SHA-256 不变）与 R3-C `compact-10` 10 项 `azimuth.expanded.compact` v1（新逻辑 ID/相对布局）。不自动搜索、不按 mtime 选权重、不静默回退旧路径；默认/显式清单使用同一注册表别名兼容解析，`path_source` 按实际选中相对路径与解析分支区分 `legacy_manifest_path`/`canonical_alias`（不按根目录是否相同判断），`as_manifest()` 记录实际相对路径；`AssetResolver` 访问记录区分 `registry_asset`/`bundle_member`。Asset-2A/2B/3 在同一模块提供项目内统一资产接口：`ProjectContext`/`resolve_project_context` 区分受信任 `ProjectRoot`、`SourceRoot`、`AssetRoot`、`RunRoot`；`AssetRef`/`AssetManifest`/`AssetResolver` 从显式 `configs/assets/project_assets_v1.json`（schema 3 / `Asset-3-v1`）按逻辑 ID、显式业务别名或消费角色解析单文件资产与 `AssetBundle` 组合资产，分离内容身份与磁盘位置；构造只校验结构/ID/版本/别名/角色/类型与成员引用，正式运行前按任务依赖做内容校验，独立授权 `audit_integrity` 做全库内容审计；按任务访问策略在读取前校验类型/可见性/许可/生命周期。支持 legacy-13、compact-10、model catalogue 与 Unified v1 别名兼容；长期规范实体位于项目根 `assets/`（受版本控制 `.gitignore` `/assets/*`），受保护历史默认入口所需的 11 项经不复制/不建链接可逆布局保留在历史 `outputs/training/` 权威路径并由统一注册表共享（`historical_default_entry_path_required`）；`legacy_relative_paths` 与 bundle 历史别名路径只作来源/映射而不要求第二份物理文件；封存资产只登记受限身份。`RuntimeAssets` 可选 `path_aliases`/`alias_root` 在旧物理路径缺失时按逻辑 ID 兼容映射到规范路径并校验哈希；`AssetResolver.resolve_asset_json_members()`/`resolve_catalogue()` 统一适配历史 model 相对业务成员引用与哈希绑定、保留 provenance、跳过封存证据，不修改已认证原文件。具体算法/模型选择、物理认证与晋升不属于本模块。

## 对外公开入口（Public Surface）

- `RuntimeAssets`、`parse_runtime_manifest`、常量 `EXPECTED_MANIFEST_SHA256`、`EXPECTED_COMPACT_MANIFEST_SHA256`、`ROLE_MAP`（既有 legacy-13/compact-10 行为不变）。
- Asset-2A/2B：`ProjectContext`、`resolve_project_context(project_root, source_root=None, asset_root=None, run_root=None)`、`resolve_project_target(context, target, label=..., must_not_exist=False, allow_missing_parent=False)`、`verify_loaded_source_root(context)`、`AssetRef`、`ResolvedAsset`、`BundleMember`、`AssetBundle`、`ResolvedBundleMember`、`ResolvedBundle`、`AssetManifest.from_file(path, expected_sha256=None)`、`AssetResolver(manifest, context, verify_content=True, access_policy="runtime_inference")`、`AssetResolver.from_registry_file(registry_path, project_root=..., source_root=..., asset_root=..., run_root=..., expected_registry_sha256=..., verify_content=..., access_policy=...)`；方法 `resolve`/`resolve_role`/`validate_roles`/`validate_assets`/`role_id`/`role_version`/`role_digest`/`path`/`path_role`/`digest`/`read_json`/`read_json_role`/`resolve_bundle`/`resolve_bundle_role`/`validate_bundles`/`validate_bundle_roles`/`bundle_role_id`/`bundle_role_version`/`bundle_role_digest`/`asset_states`/`bundle_states`/`verified_assets`/`verified_bundles`/`access_records`/`bundle_access_records`/`audit_integrity`/`as_manifest`/`manifest`/`context`。
- 语义角色：`neutral_template`、`chair`、`upper_encoder`、`lower_encoder`、`expanded_weights`、`expanded_outcome`、`expanded_decision`、`expanded_training`、`geometry_decision`、`geometry_training`；旧清单额外保留 `legacy_upper_landmark`、`legacy_stage4`、`legacy_geometry_weights` 兼容角色；组合角色 `character.smplx_neutral`、`furniture.legacy_hard_chair`、`pose.seated_wave` 等；统一注册表同时提供 legacy/compact/Unified/catalogue 显式别名与版本字段。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：标准库；不依赖业务模块、网络或当前工作目录；受信任根、资产与清单路径由调用方显式传入（`AZIMUTH_ASSET_ROOT` 若使用须在 `ProjectRoot` 内验证最终位置）。
- 禁止：`perception`、`reconstruction`、`refinement`、`verification`、`pipeline`、`training`、`experiments`、历史 `outputs` 代码；不得读参考姿态/标签/黄金输出，不得构造软/硬链接伪装资产或自动搜索历史目录。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：只读 `asset_root` 目录、显式 `manifest_path`、显式相对路径；manifest 必须是旧/新两套既定 SHA-256 之一，其他字节一律 `ValueError("Runtime asset manifest identity changed…")`。
- 输出：解析后的绝对文件路径（校验后仍限定在 asset_root 内）、逻辑 ID→SHA-256 映射、manifest 元数据。
- Asset-2A/2B/3 输入：显式绝对 `ProjectRoot`（含 `.git/`、`AGENTS.md`、`SPEC.md`、`architecture.md` 身份标记）、项目内 `SourceRoot`（正式运行时须与已加载源码一致）、项目内 `AssetRoot` 与新 `RunRoot`；显式 `configs/assets/project_assets_v1.json`（`schema_version=3`、`registry_id=azimuth.project_assets`、`registry_version=Asset-3-v1`，不允许声明 `project_root`/`asset_root`/`root`）；每个 `AssetRef` 必填 `logical_id/version/asset_kind/relative_path/sha256/bytes/source/license/visibility/lifecycle_status/compatibility/consumer_roles/aliases`（可选 `legacy_relative_paths` 只作来源/兼容映射，不要求物理文件），SHA-256 必须为 64 位小写十六进制、`bytes` 为实际非负整数，类型限定 `human_template`/`human_asset`/`furniture_asset`/`model_weights`/`model_metadata`/`model_config`/`pretrained_model`（另为受限登记支持 `training_dataset`/`supervision_asset`/`scoring_asset`/`reference_pose`/`sealed_evidence`/`research_artifact`）；`visibility`/`license`/`lifecycle_status` 必须为明确枚举值，不是任意非空字符串；`bundles` 条目必须有 `logical_id/version/bundle_kind/source/license/visibility/lifecycle_status/compatibility/consumer_roles/aliases/members/depends_on`，成员以 `asset_id`（可选历史别名 `relative_path/sha256/bytes` 仅作来源/映射，读取规范资产，不要求别名文件存在）或内联 `relative_path/sha256/bytes` 表达；除 `sealed_bundle` + `sealed_audit` 受限身份外成员非空。当前登记 74 项单文件资产、13 项组合资产、296 条成员关系；长期规范实体位于项目根 `assets/`。
- Asset-2A/2B/3 输出/不变量：`ResolvedAsset` 返回已校验路径、匹配方式、项目身份摘要、manifest 摘要与真实 `content_verified`/`verification_state`；`ResolvedBundle` 返回成员解析路径/哈希/字节、确定性 bundle digest 与验证状态（引用 `asset_id` 的成员始终解析规范路径）。`verified_assets()`/`verified_bundles()` 仅返回实际内容验证通过项，`asset_states()`/`bundle_states()` 返回全部声明/路径/验证/失败状态，`access_records()`/`bundle_access_records()` 合并实际解析/角色/成员访问记录；路径必须为项目根内普通文件且逐级无 symlink/junction/reparse，内容 SHA-256/字节数必须与登记一致；重复逻辑 ID、别名/角色冲突、版本/类型/角色不匹配、成员缺失/哈希变化、清单身份或 schema/id/version 不一致、路径穿越/绝对/反斜杠/跨项目/项目外均 fail-closed；未执行内容验证不得报告为已验证；`path/digest/read_json/path_role/read_json_role/role_digest` 强制内容校验；`audit_integrity` 未显式授权拒绝，授权后对全库与组合做内容审计；访问策略拒绝受限制内容并先于文件读取；不按 mtime 选择、不自动搜索或回退；旧/新清单共用同一计算逻辑（`pipeline`）；`RuntimeAssets` 的 `path_aliases` 只允许显式 legacy 逻辑 ID→规范相对路径兼容；compact 清单不含 `outputs/training` 目录层级、研究名或本机绝对路径。
- 验收：旧 13 项清单与 packaged 副本字节/SHA 不变；compact 包 10 项全部与旧源字节一致；缺权重/篡改权重/交换 encoder/篡改或混合 manifest/路径逃逸/错误工作树布局均被拒绝（`negative_cases.json` 21/21）；R4-B.1 `tests/contracts/test_human_r4b1.py` 6 项与 `asset_identity_negative_controls.json` 覆盖原子拒绝无副作用、worker 直接拒绝、阶段区分与来源清单计算；Asset-2B 新增 `tests/contracts/test_project_assets_asset2b.py` 覆盖懒依赖校验、验证状态真实性、策略准入、多版本角色、bundle 缺成员/哈希变化、同哈希复用不复制、封存身份、cwd 独立目标、源码根失配与实际失败锁；Asset-3 新增 `tests/contracts/test_project_assets_asset3.py` 覆盖 schema 3/资产根/legacy 映射、别名缺文件解析、`check_asset_governance` 增量守卫正负控；模拟项目外 junction 路径被 `_assert_no_link_components` 拒绝。

## 关键取舍与已知边界（Decisions & Known Limits）

旧清单兼容保留以支持显式旧模式核对，但最终 C5/C6 计算复用同一 `RuntimeAssets`/同一 pipeline，不复制重建程序；compact 包资产本体仅生成于本轮本地审计目录，源码仓库只保存清单定义、工具和测试。统一注册表登记项目根内既有资产与组合（72 单文件 + 13 组合），并以策略隔离运行时/训练/评分/审计/封存访问；CP0076 Multi-HMR 因旧 `model/multi_hmr`/`data/runtime_models/multi_hmr` 是外部 junction，已 copy-only 迁入项目内真实忽略目录 `data/runtime_models/multi_hmr_v1/`，旧 junction/外部树未改，不删除既有资产；Asset-3 去重清理待另行授权。统一解析器不承担算法选择、物理认证或模型晋升；见 [ADR-004](../../../docs/decisions/ADR-004-project-asset-registry.md)、[ADR-005](../../../docs/decisions/ADR-005-asset-bundles-boundaries-migration.md)、[R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。

AssetResolver 以 _check_access 为唯一任务策略检查，覆盖 ID、角色、成员、兼容路径和缓存，先检查再访问路径或哈希。完整业务元数据与未登记旧成员限 asset_audit，封存证据不打开。见[资产契约](../../../docs/guides/asset_preparation.md)。

### R4-D.2

replay_assets 使用 runtime_inference 注册表解析模板与已登记 CAD。仅对显式历史回放开放外部 CAD 目录和固定 CP2 manifest，内容按摘要校验。没有新增发布资产。

### 候选权限

candidate_replay 仅允许注册的模板、硬椅几何、编码器和三个候选权重。Control 的研究专用权重和训练摘要保持原位，训练摘要仅供冻结审计。正式 runtime_inference 不开放 research_artifact。见[决策](../../../docs/decisions/ADR-010-prediction-seal.md)。
