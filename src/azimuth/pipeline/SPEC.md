---
id: azimuth/pipeline
parent: azimuth/src-runtime
status: candidate
owns: [src/azimuth/pipeline/, src/azimuth/pipeline/README.md, src/azimuth/pipeline/SPEC.md]
---

# `pipeline` 模块规范（R3-C / R4-B.5 / R4-B.6.1 / Asset-2A / Asset-2B / Asset-3.1）

父级导航见 [src/azimuth SPEC](../SPEC.md)；流程/输出契约见 [实验契约](../../../docs/contracts/experiment.md) 与 [推理指南](../../../docs/guides/inference.md)。

## 职责（Responsibility）

编排 optimized expanded 运行：`expanded_selection.validate_decision_binding` 校验 outcome/decision 身份与 expanded 选择；`expanded_selection.load_model` 拒绝非 expanded 模式并调用严格 checkpoint loader；`expanded_inference._runtime/build_refiner/encode_tokens/predict_case/run_expanded` 构造 body/chair/upper_encoder、感知 tokens、整身解码、精修与输出；`output.export/write_json` 保持历史 `pose.npz`/`mesh.npz`/`checks.json` 格式。Asset-2A/2B `run_expanded` 的统一资产注册模式经 `adapters.assets.AssetResolver` 在正式推理前只校验必要角色与组合资产，实际由 `_runtime` 消费 `character.smplx_neutral`（模板成员）与 `furniture.legacy_hard_chair`（collision_contract 成员）并保留其他运行角色解析；CLI/pipeline 统一使用已校验的绝对 `RunRoot` 与 `AssetLock` 路径，核对实际加载源码根；`run_lock.py` schema 2 生成声明/实际验证/实际消费/组合访问、输入、源码/Git 身份、成功/失败/缺失项记录；新解析器不承担算法选择/物理认证。

## 对外公开入口（Public Surface）

- `azimuth.pipeline.expanded_selection`：`validate_decision_binding(assets)`、`load_model(name, assets)`。
- `azimuth.pipeline.expanded_inference`：`run_expanded(case, destination, asset_root=None, manifest_path=None, *, asset_registry=None, project_root=None, source_root=None, expected_registry_sha256=None, asset_lock_path=None, run_id=None)`（返回 `(checks, name)`；`asset_registry=None` 保持 legacy-13/compact-10 行为并支持 manifest 省略的默认包内清单；Asset-3.1 `_legacy_path_aliases(None)` 与显式 legacy-13 统一使用注册表别名兼容，指定 `asset_registry` 时使用统一解析器）、`encode_tokens`、`build_refiner`、`predict_case`、`_verification_contract`。
- `azimuth.pipeline.run_lock`：`collect_source_identity`、`collect_input_identity`、`collect_output_identity`、`build_run_assets_lock`、`write_run_assets_lock`；锁文件不得覆盖已有证据。
- `azimuth.pipeline.output`：`export(folder, body, q, t)`、`write_json(path, value)`。
- `cli` 是唯一命令行外壳；pipeline 接收显式案例/输出/资产/manifest 或注册表与受信任根参数。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 允许：`adapters`、`camera`、`furniture`、`human`、`perception`、`reconstruction`、`refinement`、`verification`（依 `modules.json` 允许边）；标准库、NumPy、PyTorch。
- 禁止：`training`、`experiments`、历史 `outputs`/旧 `code/azimuth`、评分标签/参考姿态/黄金输出；不重做训练或实验调度；不复制算法实现，不吞并 `verification` 判定。

## 数据契约与不变量（Data Contract & Invariants）

- 输入：三图案例目录、显式新输出目录、`asset_root` 与显式 manifest（旧模式），或显式 `project_root`/`source_root`/`asset_root` 与新资产注册表（registry 模式）；资产分别由 `RuntimeAssets` 或 `AssetResolver` fail-closed 解析；资产/输出路径分离，不读取当前工作目录猜测。registry 模式在模型/推理前校验注册表身份（可选 `expected_registry_sha256`）、`verify_loaded_source_root` 实际源码、必要角色（10 项）与必要组合（`character.smplx_neutral`、`furniture.legacy_hard_chair`）的路径/链接/字节数/内容哈希，不会因无关研究/家具资产缺失而阻塞；`destination` 与锁路径通过 `resolve_project_target` 统一为项目内已校验绝对目标，预检已有目标/链接/父目录可写；锁文件默认写入新输出目录的 `run_assets.lock.json`（或显式项目内 `asset_lock_path`），失败时仅在合法项目内且父目录存在时写失败锁，不能因失败创建输出目录、不能覆盖已有成功锁，也不静默吞掉失败锁写入异常。R4-A 相机读取/特征经 `camera.io`/`camera.calibration` 委托共享实现（legacy expanded 3 相机按 id 排序/16 维特征字节保持）。R4-B.6.1：expanded 相机输入必须为 loader 签发 `CalibratedViewSet`（三相机、唯一 ID/图像、按 id 排序、furniture、零畸变、联合身份一致）；`predict_case(case_bundle=...)`/`encode_tokens(images=...)` 只接受该类型，拒绝任意 tuple/list/伪造/旧新/跨案例混用；直接 records 路径先新建联合快照再受 expanded 约束验证。
- 输出：`pose.npz` 13 数组、`mesh.npz` 3 数组、`checks.json` 完整字段，返回 checks/name；退出码由 CLI 按 `collision_free` 产生（`0`/`2`），`seat_supported=false` 不单独改码。注册模式另生成 `run_assets.lock.json`；旧模式输出内容/文件集合/stdout/exit 不变。
- 不变量（最终 C5/C6）：每 run `torch.load` 恰为 3 次（expanded、upper_encoder、lower_encoder）；`FullBodyNet` 构造 1/forward 1；`UpperBodyNet` 构造 2/forward 2；`ArmPoseFusion` 构造 0/forward 0；`BodyModel` 1、`Refiner` 1；不保留实验开关/编号判断/重复重建实现；兼容旧 13 项与 compact 10 项 manifest 共用同一逻辑；R4-A 公共 camera/core 接入后最终与语义中间阶段仍与冻结 C0 `max_abs_diff=0`。
- 顺序：`run_expanded` 在资产/模型构建前先通过 `load_case_camera_bundle` 读取并验证 `CalibratedViewSet`（含联合身份与 expanded 集合契约），随后资产解析 → outcome/decision 绑定 → 模型/输入严格检查 → 运行时构建 → 感知 tokens（复用同一视图集合，每图只读/解码一次）→ 整身 forward/decode → refine → export/checks；`predict_case`/`encode_tokens`/`frames`/`observations` 在实际消费前验证联合身份/集合，非法输入在图片张量化/裁剪、locator forward、decode、refine、export 前拒绝且不产生输出；禁止提前读取黄金/参考输出，严格比较不改变 RNG/输出。`case_bundle=None` 时 loader 重新加载生成新快照；合法重标定经修改 `cameras.json` 后重新加载得到新集合身份，旧快照不可与新记录混用。
- 验收：C0–C6 及迁移路径 8/8 最终与语义中间阶段 `max_abs_diff=0`；C5 legacy 与 C6 compact 同时与旧历史 A 输出精确；`negative_cases` 覆盖联合身份/集合/清单/路径错误；`scripts/compare_expanded_r3b.py`/`compare_expanded_r3c.py` 比较字段与 `trace_expanded_src.py` 观测点保持。

## 关键取舍与已知边界（Decisions & Known Limits）

`source`/其他非 expanded 选择模式在本优化路径明确拒绝而非静默改道；默认正式入口仍是历史 `outputs/training/combined_motion_study/predict.py`，未切换。旧 13 项 manifest 兼容保留但最终计算只读显式清单，不依赖历史目录层级。Asset-2A/2B/3 注册模式只改变资产解析/身份记录，不改变模型、权重、阈值、相机约束、精修或输出字节；锁定记录反映声明资产状态、实际访问/内容校验/消费（含 `resolution_source`: `registry_asset`/`bundle_member`）与组合访问，不复制模板/模型。Asset-3.1 修复默认 manifest 别名路径与历史默认入口兼容；既有审计/历史证据不被覆盖；CP0076 Multi-HMR 迁回与 Asset-3 实际去重已按前序审计记录完成，本轮不再扩大删除。见 [ADR-004](../../../docs/decisions/ADR-004-project-asset-registry.md)、[ADR-005](../../../docs/decisions/ADR-005-asset-bundles-boundaries-migration.md)、[R3 计划](../../../docs/migration/r3_runtime_extraction.md) 与 [依赖规则](../../../docs/architecture/dependencies.md)。

### R4-C 家具边界

由 pipeline 从 adapters.assets 获取已授权、经内容验证的成员，将身份与路径传入 furniture。家具层仅依赖 core 与基础库，提供家具系米制几何，不裁决交互、静力或物理通过。expanded 在人体初始化前校验硬椅，保留原碰撞盒和座面算法。

### R4-D.1 诊断入口

observation_replay 接受三视 e3-body12/1 和独立图像摘要，严格校验后调用公共三角化并排他写入 JSON。不读取历史三维答案。见[观测契约](../../../docs/contracts/observation.md)。

### R4-D.2

独立研究命令 observation_source 编译可信归档输入，observation_replay 和 reconstruct_observations 必须接收独立来源摘要。后者只编排人体、家具、观测、拟合与落盘，使用 Pillow 读取封存掩码，OpenCV 与 PyTorch 均设为 2 线程。正式 CLI 仍是 expanded。

### R4-D.3

研究命令统一使用 observation_source.research_output 和 adapters.assets 的项目根与目标路径检查，输出仅限项目 outputs/local_audit 或 outputs/runs 下新运行，拒绝追加到历史归档。

### R4-E.1

`verify_pose.request_for` 注入项目内已登记人体和家具，Stage 2 只接受显式目录与独立锁定的两份摘要。`verify_pose.run` 写独立环境证书，检查和判决交给 verification。D.3 写入守卫提取为 `research_output.research_output`，原导入保持有效。CLI 契约见[验证契约](../../../docs/contracts/verification.md)。

### R4-E.2

`verify_pose --body-policy body/1` 通过现有资产解析器另绑定关节表，返回独立环境、人体及联合判决。未指定时保持 E.1。输入与新证书均沿用 D.3 项目内路径规则。

### E.3 联合证书

`verify_pose` 可显式追加交互策略及独立任务文件与 SHA-256。输入仍经项目路径校验。具体字段和退出语义见[验证契约](../../../docs/contracts/verification.md)。候选归档无权选择采样点或覆盖检查。

### R4-E.4 声明与判定边界

`request_for` 传递 `BoundIntent`，声明随模板和家具成员一起交由验证器复核。非法绑定按无效输入处理，命令退出码只代表策略结果。

### 独立预测

按[预测契约](../../../docs/contracts/prediction.md)，candidate_replay 编排显式候选，prediction 独占写入、封存与重载。初姿复制早于精修。失败、候选存在、精修接受和独立物理通过分开记录。默认 expanded_selection 保持原选择链。
