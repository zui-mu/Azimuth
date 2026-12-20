# `adapters` 目标模块

> 状态：R3-C / R4-B / Asset-2A / Asset-2B / Asset-3（模块 SPEC：[SPEC.md](SPEC.md)）。`assets.py` 提供旧 13 项/compact 10 项显式只读资产解析（`RuntimeAssets`，支持显式 `path_aliases` 兼容旧 manifest），以及 Asset-2A/2B/3 项目内统一资产注册/解析（`ProjectContext`、`AssetRef`、`AssetManifest`、`AssetResolver`、`AssetBundle`/`BundleMember`/`ResolvedBundle`；注册表 `configs/assets/project_assets_v1.json` 为 schema 3 / `Asset-3-v1`，72 项单文件资产、13 项组合、296 成员，`legacy_relative_paths` 只作历史映射；构造只校验结构冲突、正式运行前只校验必要依赖、独立授权全库审计、任务策略隔离访问）；长期规范资产位于项目根 `assets/`（受版本控制 `.gitignore` `/assets/*`），受保护历史默认入口的 11 项经不复制可逆布局共享于历史 `outputs/training/` 权威路径；历史别名不强制额外物理文件；Asset-3.1 补充默认/显式清单解析、实际路径来源记录与 asset.json/catalogue 统一读取适配。R4-B 新增 `blender_human.py` 无头 Blender 人体姿态写出与独立进程回读适配。

## 职责

显式只读运行时资产解析（`RuntimeAssets` 与项目内统一 `AssetResolver`、受信任根语义、内容/路径/链接校验与实际访问记录）；无头 Blender 绑定人体姿态写出/独立重开回读与身份校验（`blender_human`）；其余 Blender/视频/外部系统适配留后续阶段。

## 不负责

不拥有 SMPL-X 模板/前向（`human`）、不实现核心算法、不读评分标签、不把 Blender 作为正式运行时必需依赖；统一资产解析器不承担算法选择、物理认证或模型晋升。

## 数据与接口

- `assets.py`：`RuntimeAssets`、`parse_runtime_manifest`、旧 13 项/compact 10 项身份与 fail-closed 路径/哈希校验；Asset-2A/2B `ProjectContext`/`resolve_project_context`/`resolve_project_target`/`verify_loaded_source_root`、`AssetRef`/`ResolvedAsset`、`BundleMember`/`AssetBundle`/`ResolvedBundleMember`/`ResolvedBundle`、`AssetManifest`、`AssetResolver`（`from_registry_file`、`resolve`/`resolve_role`/`validate_roles`/`validate_assets`、`path*`/`digest`/`read_json*`、`resolve_bundle*`/`validate_bundle*`、状态与访问记录、`audit_integrity`、`as_manifest`）。解析器构造只校验结构/ID/版本/别名/角色/成员引用；正式运行前只校验本任务依赖并进行内容哈希验证；真实区分声明/路径/内容/失败/受限身份状态；按运行时/训练/评分/审计策略在读取前准入；缺成员、成员哈希变化、路径/链接/越界、重复/冲突与清单身份变化 fail-closed；`AssetRoot` 当前为项目根保留既有相对路径，CP0076 Multi-HMR 已迁入真实忽略目录。
- `blender_human.py`：`validate_bound_manifest`、`verify_manifest_assets`、`edited_pose`、`forward_expected`、`expected_geometry`、`export_posed_body`、`verify_posed_body`；通过独立子进程调用 `scripts/blender_human_worker.py`；负控含身份/schema/模板/CAD 错误与故障注入。E1 历史基准与 R4-B 新 `posed_body.blend` 回读证据在 R4-B 本地审计 `blender_roundtrip/`。

## 依赖边界

- 允许：`core`、`camera`、`furniture`、`human`、标准库、NumPy、Torch；`bpy` 仅允许在外部 worker 进程脚本中。
- 禁止：`perception`、`reconstruction`、`interaction`、`refinement`、`verification`、`generation`、`training`、`experiments`、`outputs`、评分标签；`blender_human.py` 不直接 import `bpy`。

## 归属记录

机器可读定义位于 [modules.json](../../../configs/architecture/modules.json)。

资产访问按当前任务检查登记成员及所属组合。缓存与免哈希模式不改变权限，完整 asset.json、catalogue 和未登记的 model 旧成员仅限 asset_audit。封存证据仅保留身份。
