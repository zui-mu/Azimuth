# ADR-004：项目内统一资产登记与公共解析器（Asset-2A）

## 状态

已在本轮 Asset-2A 开发工作树（分支 `refactor/project-asset-resolver`，基于 `origin/main`）实施并完成验证（2026-12-20）；未提交、未推送、未合入 main，未切换正式默认入口。Asset-2B 有效资产迁回/目录统一、Asset-3 实际去重与旧副本删除、R4-C 及后续阶段均未开始。实时进度见 [当前状态](../overview/current_status.md)。Asset-2A 的边界问题、组合资产、访问策略、懒校验和 CP0076 迁回扩展由 [ADR-005](ADR-005-asset-bundles-boundaries-migration.md) 记录；本决策中的 Asset-2A 历史记录保持只读口径。

## 背景

Asset-1 完成了项目内盘点修正、已授权缓存清理和项目文件存放边界规则。此前 expanded 运行时只通过 `RuntimeAssets` 按位固定的 legacy-13/compact-10 清单读取资产：清单解决了冻结字节和 fail-closed 访问，但尚未提供项目根/源根/资产根/运行根的统一语义、跨清单业务别名、内容身份与存放位置分离，以及覆盖实际消费资产的可追溯锁定记录。项目已有资产分散在 `model/`、`outputs/training/` 与 `research/unified_v1/assets/`，其中部分为历史兼容路径；不得为目录外观立即复制或搬迁，也不得创建 symlink、junction 或新增硬链接。

## 决策

1. **受信任根与边界**：新增 `ProjectContext` 与 `resolve_project_context(project_root, source_root, asset_root, run_root)`。`ProjectRoot` 必须由调用方显式指定为绝对路径，并以 `.git/`、`AGENTS.md`、`SPEC.md`、`architecture.md` 验证身份；`SourceRoot` 是项目内的当前开发/运行工作树，默认由包位置推导但须验证在项目根内；`AssetRoot` 为项目根内部权威资产位置（Asset-2A 使用项目根以兼容既有物理路径，Asset-2B 再收敛）；`RunRoot` 为项目内新运行输出位置。禁止依赖当前工作目录猜测根，显式 `AZIMUTH_ASSET_ROOT` 也必须解析在项目根内；注册表不得声明 `project_root`、`asset_root` 或 `root`，不可信清单不能改写可信根。
2. **资产登记与解析**：`src/azimuth/adapters/assets.py` 新增 `AssetRef`、`AssetManifest`、`AssetResolver`（及 `ProjectContext`、`ResolvedAsset`）。`AssetRef` 显式区分 `logical_id`/`version`/`asset_kind`/`relative_path`/`sha256`/`bytes` 与 `source`/`license`/`visibility`/`lifecycle_status`/`compatibility`/`consumer_roles`/`aliases`。`configs/assets/project_assets_v1.json` 登记 23 项已在项目根内实际校验的规范资产；所有资产必须具备完整 64 位 SHA-256 与字节数，禁止占位符或目录名字符串冒充内容身份。构造解析器时立即校验全部登记路径存在性、大小、内容哈希、根内 containment 与逐级 symlink/junction/reparse 拒绝；缺失、篡改、越界、别名冲突、重复 ID/角色、错误类型/版本和清单身份不一致均 fail-closed，不支持自动搜索、mtime 选择或静默回退。解析阶段按逻辑 ID、别名或消费角色返回已校验路径并记录访问。
3. **既有 ID 与别名兼容**：规范条目复用现有内容身份，legacy-13 逻辑 ID 与 compact-10 逻辑 ID、`model/.catalogue` 别名、Unified v1 manifest 路径/文件名作为显式别名保留（例如 `human.neutral_template`、`furniture.chair`、`smplx_neutral`、`legacy_hard_chair`、`weights.expanded`、`metadata.geometry_training`、`unified_v1/assets/decoder_30.pt`、`yolox_l.onnx`）。中性模板使用真实普通文件路径 `model/characters/smplx_neutral/SMPLX_NEUTRAL.npz`；旧 `model/smplx` 仅作为历史兼容入口保留在既有清单中。相同内容可通过别名共享同一规范条目，同 ID/版本的冲突被拒绝；不同权限/用途不静默合并注册表边界。冻结研究清单与已冻结 manifest 字节不改。
4. **业务边界**：`adapters.assets` 只负责文件身份、路径解析、内容校验与访问；人体模板结构/体型/骨架/蒙皮由 `human` 负责，家具 CAD/单位/地面语义由 `furniture` 负责，感知模型输入输出契约由 `perception` 负责，重建/精修的算法与权重兼容由 `reconstruction`/`refinement` 负责，独立评分与物理验收由 `verification` 负责，运行配置/实现选择和流程编排由 `pipeline`/`cli` 负责。解析器不承担算法选择、物理认证或模型晋升。
5. **运行时实际接入**：`src/azimuth/pipeline/expanded_inference.py` 的 `run_expanded` 增加可选 `asset_registry` 模式；`src/azimuth/cli/expanded.py` 新增 `--asset-registry`（可选身份钉住 `--asset-registry-sha256`、`--source-root`、`--asset-lock`、`--run-id`），要求显式 `--project-root`。新模式下推理管线实际通过 `AssetResolver` 解析并消费中性模板、椅子 CAD、upper/lower encoder、expanded 权重及 expanded/geometry selection、decision、training 元数据；不更改算法、模型参数、物理阈值、相机联合身份校验、人体姿态语义、冻结 manifest、默认入口、stdout 有效结果行或退出码语义。原有 legacy-13、compact-10、原参数 CLI 与 legacy 包装路径保持不变。
6. **运行资产锁定记录**：每次新解析器模式运行在项目内生成 `run_assets.lock.json`（可经 `--asset-lock` 指定独立位置），记录运行 ID、UTC、状态、Project/Source/Asset/RunRoot 身份、注册表版本与 SHA-256、所有已校验资产、**实际消费资产**（由解析器访问日志记录的角色、请求别名、规范逻辑 ID、版本、SHA-256、相对路径与实际解析路径、匹配方式）、输入相机/视图身份、运行配置与兼容模式、源码 bundle 与 Git HEAD/未提交差异身份、输出文件身份、成功/失败/缺失项。锁定记录不复制模型或模板作为证据，也不以声明配置代替实际消费。
7. **当前范围与后续**：Asset-2A 只完成逻辑登记、公共解析和运行接入；项目根内既有资产不复制、不搬迁、不删除，未自动导入 `corrected_asset_plan.csv` 全部 151 条（其中 70 条有正式 SHA-256、79 条待绑定占位、2 条为压缩包成员比较信息，均不能直接登记为正式资产）。Unified v1、Geometry Refiner v2、YOLOX 与 DWPose 的冻结源码不改，仅完成身份登记、真实内容校验与兼容性验证；Asset-2B 再制定并执行有效资产迁回/目录统一清单，Asset-3 再做实际去重。

## 后果

- 本轮新增 `configs/assets/project_assets_v1.json`、`src/azimuth/pipeline/run_lock.py`、`tests/contracts/test_project_assets_asset2a.py`，扩展 `src/azimuth/adapters/assets.py`、`pipeline/expanded_inference.py`、`cli/expanded.py` 及相应 SPEC/指南/契约/README/ADR。
- 验证结果：新解析模式 8/8 固定黄金输入完成，`pose.npz` 13 数组 + `mesh.npz` 3 数组共 128/128 数组逐字节/有限性/类型/shape 一致，`checks.json`、stdout 有效行、退出码一致；unchanged 6/8、image_geometry_fit 2/8、collision_free 8/8、seat_supported 7/8。legacy-13、compact-10、原参数 CLI 与 legacy 包装各自 8/8 保持 128/128 数组及输出一致。负控覆盖缺失/错误 SHA-256/错误字节数/版本冲突/重复 ID 或角色/别名冲突/错误类型/清单身份与根伪造/路径穿越/绝对路径/反斜杠/跨项目/ symlink 与 junction；资产失效在模型推理前拒绝。
- 遗留边界：AssetRoot 仍采用项目根兼容既有路径，尚未完成目标目录布局；历史 outputs 权重与 research 资产仍以相对路径登记并在运行时校验，未复制；`outputs/` 新产物按忽略规则管理；后续 Asset-2B/Asset-3 与物理资产迁移需单独授权。
