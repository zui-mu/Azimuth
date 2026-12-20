# ADR-005：资产解析边界、组合资产与 Asset-2B 迁回边界

## 状态

已在本轮 Asset-2B 开发工作树（分支 `refactor/project-asset-resolver`，基于 `origin/main`）实施并验证；未提交、未推送、未合并。未进入 Asset-3 实际去重删除、R4-C 或后续阶段。Asset-2A 的历史决策与审计保持只读，参见 [ADR-004](ADR-004-project-asset-registry.md) 与 [当前状态](../overview/current_status.md)。后续的 Asset-3 统一物理资产库、实际删除与长期治理由 [ADR-006](ADR-006-asset-3-unified-storage-governance.md) 扩展，本 ADR 保留 Asset-2B 历史决策口径。

## 背景

Asset-2A 已在 `src/azimuth/adapters/assets.py` 建立统一逻辑登记和公共解析器，并把 `run_expanded` 接入为候选真实消费者；其审核后的已知边界包括：构造解析器时遍历全部登记文件、`verify_content=False` 时验证状态表达不真实、运行路径与项目锁路径对相对路径解释可能不一致、`SourceRoot` 仅验证根包含而未核对实际加载源码、可见性/许可/生命周期仅做非空检查、多版本角色与摘要丢失版本、以及项目根和旧资产之间仍存在未登记的 junction 路径。Asset-1 的 151 条规划中前 70 条标准 SHA-256、79 条占位、2 条容器比较，不得直接作为复制或删除计划。

## 决策

1. **按实际依赖校验**：`AssetResolver` 构造只做注册表结构、schema、ID、版本、别名、角色与 bundle 引用校验，不读取文件内容；`validate_roles` / `validate_assets` / `validate_bundle_roles` / `validate_bundles` 在正式推理前只校验本任务依赖集合；`audit_integrity(authorized=True, access_policy="asset_audit")` 是独立、显式授权的全库完整性审计。禁用自动搜索、跨目录回退、按文件名猜测版本或按 mtime 选择。
2. **真实验证状态**：解析器区分 `declared`、`path_checked`、`content_verified`、`path_failed`/`size_mismatch`/`content_mismatch` 与 `restricted_identity_only`。未实际计算 SHA-256 不能标记为已验证；`verify_content=False` 的跳过路径只记录结构状态且不进入 `verified_assets()`；正式路径消费方法强制内容校验。运行锁同时保存声明状态、实际校验项、实际消费访问记录与 bundle 访问记录。
3. **访问边界不只看字符串**：注册表解析时限制合法的资产/组合类型、可见性、许可与生命周期枚举；任务声明策略 `runtime_inference` / `training` / `scoring` / `asset_audit` 在读取内容前按类型、可见性、许可与生命周期判定准入。运行时推理拒绝 `training_supervision`、`sealed_audit`、`historical_*` 等监督/封存/历史类别；封存沙发只登记 `sealed_bundle` 受限身份（`sealed_audit` + `sealed_evidence`），成员为空且不访问私有内容；`restricted_license` 的 V02_05 也可由训练/审计策略显式访问但不被运行时推理隐式消费。
4. **路径、锁与源码身份**：统一用 `resolve_project_target` 对项目内 `RunRoot` 与 `AssetLock` 做词法边界、逐级链接拒绝、已有目标拒绝与父目录可写预检；CLI 的 registry 模式要求显式绝对 `--project-root`，相对 `--destination` / `--asset-root` / `--asset-lock` 均相对项目根解释，不依赖当前工作目录；Python API 使用同一已校验绝对目标。`verify_loaded_source_root` 将声明的 `SourceRoot` 与实际加载的 `azimuth` 包源码根核对，不信任调用方声明。锁路径在推理前预检；失败时不覆盖已有成功锁、不创建非法输出目录；失败锁写入错误不静默吞掉。
5. **组合资产与成员身份**：`AssetBundle` / `BundleMember` / `ResolvedBundle` 表达组合资产，显式区分 `character_bundle`、`furniture_bundle`、`interaction_pose_bundle`、`model_bundle`、`library_bundle`、`sealed_bundle`。成员可以引用已有规范单文件 `asset_id`（可与同哈希物理别名路径配对并同时校验）、或使用内联 `relative_path/sha256/bytes` 文件成员；缺失必需成员或任一成员哈希变化均 fail-closed；bundle digest 由成员身份确定性计算；`depends_on` 显式记录组合依赖。同哈希内容复用已有规范条目，避免重复复制；`legacy_hard_chair` 复用 `chair_cad` / `chair_cad_mesh` 并把旧路径作为同哈希别名成员验证。多版本角色通过 `role_version` / `role_digest` / `resolve_role` 保留具体版本。
6. **统一登记表扩展**：保留单一权威文件 `configs/assets/project_assets_v1.json`（`schema_version=2`、`registry_id=azimuth.project_assets`、`registry_version=Asset-2B-v1`），登记 72 项单文件规范资产与 13 项组合资产、296 条成员关系；旧 23 项逻辑 ID/别名/版本保持。路径均为项目相对路径，不含本机绝对路径、占位哈希或目录名哈希；75 项单文件与 12 个组合经内容校验，封存沙发仅 1 个受限身份。
7. **必要的迁回与拒绝复制**：只读核对项目外资产目录（精确本机路径仅保存在本地审计记录）与项目根现有目录。发现 `model/multi_hmr` 和 `data/runtime_models/multi_hmr` 实际上是通向项目外 Multi-HMR 资产树的历史 junction，Multi-HMR 的物理文件并无项目内真实副本；因此仅将 CP0076 的 245 个非 `.git` 文件（159,253,124 B 逻辑、159,588,344 B 物理占用）copy-only 迁入项目根内被 `/data/` 忽略的真实目录 `data/runtime_models/multi_hmr_v1/`，逐文件 SHA-256 验证，并登记 `model.multi_hmr` bundle。原外部树与旧 junction 保持未改动；不创建、删除或改写任何链接。五个手工姿态外部 Blender 文件与项目内 pose bundle 成员逐字节相同，直接复用、不复制；V02_05 权重已在项目内 `data/runtime_models/vposer/`（`model/V02_05` 为内部 junction 兼容别名），登记受限组合而不复制；`human_body_prior` 为非商业研究许可的外部唯一代码仓库、无项目消费者且 V02_05 权重已在项目内，不迁入；缓存与 `tmp` 残留不迁入。实际迁移为 1 个组合资产（245 文件），无其它复制。
8. **Asset-3 清理白名单**：在本地审计交付 `asset3_cleanup_whitelist.csv`，按 `READY_FOR_DELETE`、`BLOCKED_BY_DEPENDENCY`、`BLOCKED_BY_FROZEN_EVIDENCE`、`UNIQUE_CONTENT`、`PENDING_VERIFICATION` 逐项列出原始路径、保留/再生依据、SHA-256、文件身份与硬链接关系、物理分配、消费者、依赖状态、替代读取验证、限制、推荐批次与阻断原因；按 Windows 文件身份去重，硬链接额外路径和稀疏逻辑长度不重复计空间。直接可清理项仅包含已验证可再生的下载分块/探测残留与无消费者的外部 conda 包缓存；历史审计/冻结副本、SDF 唯一内容、被旧 junction 或历史脚本引用的外部 Multi-HMR/手工姿态文件、受限许可仓库均保留并登记阻断原因。本轮不执行任何删除。
9. **非目标**：不修改正式默认入口、模型选择、权重内容、物理阈值、相机联合身份或人体姿态语义；不改冻结 Unified v1/Geometry Refiner/YOLOX/DWPOSE 源码或清单；不训练、不外部生图、不运行独立沙发评估；不进入 Asset-3 或 R4-C。

## 后果

- 更新 `src/azimuth/adapters/assets.py`（组合资产、懒校验、策略、路径/源码/锁辅助）、`src/azimuth/pipeline/expanded_inference.py`（预检必要角色与 bundle、统一绝对目标/锁预检、真实 bundle 消费、失败锁不静默）、`src/azimuth/pipeline/run_lock.py`（schema 2 声明/验证/消费/bundle 字段）、`src/azimuth/cli/expanded.py`（显式绝对项目根与项目相対路径解释），以及 `configs/assets/project_assets_v1.json`。
- 8 例黄金输入经统一解析模式 8/8 完成、128/128 数组及 checks/stdout/exit 与历史基线精确一致（unchanged 6/8、image_geometry_fit 2/8、collision_free 8/8、seat_supported 7/8）；legacy-13、compact-10、legacy 包装各 8/8 保持；Unified v1 `--verify-only` Verified 55 files；Geometry Refiner v2 冻结冒烟 11 数组有限、5 决策字段与 Asset-2A 同输入冒烟一致（不宣称 R3-A fresh_rest 逐字节等价）。新增/更新契约测试覆盖懒校验、验证状态、策略准入、角色多版本、bundle 成员缺失/篡改、同哈希复用、封存身份、路径 cwd 独立与 SourceRoot 失配、实际失败锁与结构门禁。
- 当前停在 Asset-2B：工程与安全门禁已通过，可供审核与 Asset-2 版本提交/合并前复核；未提交、未推送、未合并、未删除既有资产。
