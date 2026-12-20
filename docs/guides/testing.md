# 测试与验证指南

本指南区分测试层级、固定命令与资产依赖边界。完整契约见 [实验契约](../contracts/experiment.md)，架构静态守卫见 [依赖规则](../architecture/dependencies.md)。测试等级（T0–T3）、问题严重程度（P0–P3）、最小充分验证、历史证据复用与审计停止条件以 [开发、验证与成果管理规则](development_rules.md) 第 10–15 节为唯一权威；本文只列测试层级、命令与验收状态登记边界。测试等级补充而非替代 `AGENTS.md` 强制门禁。

## 测试层级（目标）

| 目录 | 目的 | 资产要求 |
| --- | --- | --- |
| `tests/unit/` | 单元测试（数学、相机、人体、家具、I/O） | 无许可资产优先；小型夹具 |
| `tests/integration/` | 模块联调 | 小型固定夹具；必要只读资产隔离 |
| `tests/contracts/` | 输入输出契约、边界与架构守卫 | 无模型/许可资产；固定 schema/夹具 |
| `tests/regression/` | 历史回归与冻结基线 | 固定只读资产/结果（缺失时记录并跳过标记，不得伪造通过） |
| `tests/physics/` | 物理验收（碰撞/接触/自交/支撑/静力） | 小型几何；独立模式/静态夹具 |
| `tests/end_to_end/` | 完整流程 | 需授权环境与资产 |
| `tests/fixtures/` | 小型固定夹具 | 不存大文件 |

长期测试按实际功能、所属模块与契约组织；当前执行状态与最近收口见 [当前状态](../overview/current_status.md)。现有测试包括：`tests/contracts/test_architecture.py`（既有守卫单测）、`test_architecture_r3a.py`、`test_expanded_runtime.py`、`test_expanded_runtime_r3b.py`、`test_expanded_runtime_r3c.py`、`test_architecture_r3d.py`、`test_core_camera_r4a.py`（19 项 R4-A）、`test_camera_r4a1.py`（7 项 R4-A.1）、`test_camera_image_boundary_r4b5.py`（相机图片路径/身份/格式/尺寸/重复绑定负控，直接 `frames`/`observations`/记录变更/CLI/legacy 入口及正向三视角张量/16维特征/裁剪回归）、`test_camera_identity_binding_r4b61.py`（R4-B.6.1 相机-图像联合身份/视图集合/合法重新标定/伪造与跨案例混用/expanded 前置拒绝/读图复用/原八例）、`test_human_r4b.py`（7 项 R4-B 模板/骨架/姿态/序列化/区域/前向/批量/负控）、`test_human_r4b1.py`（6 项 R4-B.1 索引/有限性/末端皮肤/负控）、`test_human_gradient_r4b21.py`（R4-B.5 修订版：2 项公开夹具契约/负控、6 项公开合成姿态双精度/中心差分/末端皮肤/根平移/比较器与真实计算链负控（含 prediction detach 有限差分非零及与连通前向一致断言），以及需显式 `AZIMUTH_HUMAN_GRADIENT_REAL_MANIFEST` 的 2 项本地原始姿态补充回归；公共夹具契约测试不依赖许可模板）；R4-B.2.1 原始姿态夹具仅在本地受保护审计目录保留，R4-B.3 公开夹具为 `tests/fixtures/human_gradient_r4b21_poses.npz`（确定性合成姿态数组，无模板/网格/历史真实姿态，清单只使用逻辑 ID、仓库相对路径、版本、哈希与许可依据）。`tests/regression/test_expanded_equivalence.py`、`test_expanded_equivalence_r3b.py`、`test_expanded_r3c.py`、`test_r3d_replay_safety_and_portable.py`、`test_legacy_repro_losses.py`、`test_r4a_tools_metadata.py`。R4-B/R4-B.1/R4-B.2/R4-B.2.1/R4-B.3/R4-B.4/R4-B.5/R4-B.6/R4-B.6.1/R4-B.6.2 的独立等价/梯度/序列化/Blender 回读/审查证据在各自本地审计目录；历史收据与结果保持不变，新增补验只追加关联证据，公开合成姿态与本地原始姿态回归分别报告且不宣称等价。

## R3-A 可执行命令

```powershell
# 仓库根目录：规范图校验
& $env:AZIMUTH_PYTHON -B code/verify_specs.py

# 静态架构守卫（目标图 + 历史 403 债务 + 严格正式源码/运行时清单）
& $env:AZIMUTH_PYTHON -B scripts/check_architecture.py

# 契约/架构/运行时夹具与回归工具单测（不依赖许可资产）
$env:PYTHONPATH = (Join-Path (Get-Location) 'code')
& $env:AZIMUTH_PYTHON -B -m unittest discover -v -s tests/contracts -p "test_*.py"
& $env:AZIMUTH_PYTHON -B -m unittest discover -v -s tests/regression -p "test_*.py"

# main 既有核心测试（141 项；需 PyTorch 等依赖与显式只读本地资产配置）
& $env:AZIMUTH_PYTHON -B -m unittest discover -s code/tests -p "test_*.py"

# 冻结研究回归（从 research/ 目录执行）
& $env:AZIMUTH_PYTHON -B -m unified_v1 --verify-only
& $env:AZIMUTH_PYTHON -B -m geometry_refiner --views <read-only-views> --furniture <read-only-furniture.json> --output <new.npz> --trace <new.json>
```

- R3-A 资产准备/原入口回放/动态追踪/严格比较命令见 [推理指南](inference.md) 与 [资产准备](asset_preparation.md)；复跑时先冻结协议（输入、资产、源码哈希、版本、线程、比较规则、预算、保护清单）再执行正式推理。
- R3-B 契约/回归命令（无许可资产依赖）在仓库根目录执行：
  - `python -B -m unittest -v tests.contracts.test_expanded_runtime_r3b tests.regression.test_expanded_equivalence_r3b`（与既有 R3-A 测试一起运行）；严格比较器 `python -B scripts/compare_expanded_r3b.py --audit-dir <r3b-audit-dir> --r3a-dir <r3a-audit-dir>`；新环境构建/追踪命令见 [推理指南](inference.md)。
  - 覆盖：`azimuth.__file__` 真实来源、旧包抢占拒绝/legacy bootstrap、资产 resolver 拒绝、相机/验证/编解码数学边界、最终输出逐数组/容器分离、缺失中间字段在最终相等时仍拒绝、合成四分支/候选顺序/tie/预算边界、非法/已存在输出拒绝。真实模型 A/B/C/D/E 与合成新旧对照收据保存在 R3-B 本地审计目录。
- 负例夹具在隔离临时副本中验证：模板/权重缺失、权重哈希错误、decision/outcome 与资产身份不匹配（新准备工具前置拒绝）；图像缺失/尺寸不符、相机数/ID 错、非法或已存在输出路径、非零畸变（旧入口正确拒绝）；R3-B 扩展新运行时同组负例、decision 语义绑定、旧包抢占、旧训练/实验导入尝试、参考/标签读取及严格比较器缺中间字段拒绝。前置工具/新运行时拒绝不冒充旧入口能力，真实资产/结果不被修改。

## 可执行命令

```powershell
# 仓库根目录：规范图校验
& $env:AZIMUTH_PYTHON -B code/verify_specs.py

# R2/R3 架构守卫（目标图 + 历史 403 债务 + 严格正式源码 + R3-C/R3-D 登记/迁移/安全层）
& $env:AZIMUTH_PYTHON -B scripts/check_architecture.py

# 契约/架构/运行时夹具与回归工具单测（不依赖许可资产）
$env:PYTHONPATH = (Join-Path (Get-Location) 'code')
& $env:AZIMUTH_PYTHON -B -m unittest discover -v -s tests/contracts -p "test_*.py"
& $env:AZIMUTH_PYTHON -B -m unittest discover -v -s tests/regression -p "test_*.py"
# R3-D/R4-A 定向新增/负例、实验迁移与核心/相机测试（仓库根执行，无需 PYTHONPATH=code）
& $env:AZIMUTH_PYTHON -B -m unittest -v tests.contracts.test_architecture_r3d `
  tests.contracts.test_core_camera_r4a tests.regression.test_r4a_tools_metadata `
  tests.regression.test_r3d_replay_safety_and_portable tests.regression.test_legacy_repro_losses
# 旧端纯符号静态等价验证（只写全新审计 JSON；不导入历史模块）
& $env:AZIMUTH_PYTHON -B scripts/verify_migrated_legacy_symbols.py `
  --rules configs/architecture/outputs_python_rules.json --out <new-migration-equivalence.json>

# main 现有测试（需 PyTorch 等依赖；具体通过/缺失资产状态记录在本轮审计 test_results.json）
$env:PYTHONPATH = (Join-Path (Get-Location) 'code')
& $env:AZIMUTH_PYTHON -B -m unittest discover -s code/tests -v
```

## 冻结研究回归

- 从 `research/` 目录执行 `python -B -m unified_v1 --verify-only`（校验包清单与外部资产）。
- Geometry Refiner v2 冒烟：`research/` 下 `python -B -m geometry_refiner --views ... --furniture ... --output <新 .npz> --trace <新 .json>`；对照封存版本的 11 个数组与 5 个决策字段；需要外部 ONNX/许可模板，缺失时不得宣称通过。
- 只读许可资产优先通过显式配置/隔离测试环境复用；不得复制其他工作树全部运行产物制造“新工作树已独立运行”的假象；缺失资产记录具体缺失文件、影响范围与重试命令。
- 冻结组件回归必须在对应已提交版本的独立检出中执行，并核对 `unified_v1.__file__`/`geometry_refiner.__file__` 来源；仅在旧冻结环境运行只能证明冻结包本身，不能替代当前分支源码绑定。

## 验收状态汇总规则

- 源码保护、本地提交、普通远端推送、独立检出、适用测试实际执行、必要门禁通过、Draft PR 准备条件、正式合并条件、算法/模型发布条件必须分层登记，不得用一个 PASS 涵盖不同层级。交接报告按开发规则第 14 节明确区分本轮独立实测、已核验的历史引用、未执行、平台跳过、失败及阻断。
- 必检项通过才可获得对应层级完整 PASS；`BLOCKED`、`FAIL`、`SKIPPED`、`NOT_APPLICABLE` 分开记录，授权范围外的非适用项写明原因。
- 测试发现数、实际通过数、失败数、错误数与跳过数分开报告；`OK (skipped=N)` 不是全部实际通过。
- 研究结果未晋升不妨碍纯工程验收通过；普通推送成功不能替代测试门禁；工程可恢复性不等同物理正确性。
- 缺少本地许可资产时必须记录 `BLOCKED` 及缺失文件/重试命令，不得用其他分支的旧环境结果冒充本分支通过。
- 夹具在消费前先校验清单 schema、文件 SHA-256、案例身份、数组键全集、原始 shape/dtype、有限性、左右手与平移字段并禁止 pickle；不得先强制转换 dtype 或 reshape 再判断合法。有限差分新收据需记录名义步长与扰动前后实际存储值/有效步长/舍入或坍缩；向量指标必须来自同一个标量损失，不同标量函数的逐轴导数只能标为逐分量诊断。测试需保存并恢复 `sys.path`、项目 `azimuth*` 模块的 `sys.modules` 项、Torch `num_threads`（不强制重建 interop 线程以免触发已启动限制）与 NumPy 全局 RNG；第三方 Torch 懒加载模块可能留在 `sys.modules` 缓存，不能据此要求删除正常依赖模块，也不属于项目主动造成的污染。带模板与无模板环境的实际保证范围见 R4-B.4/R4-B.5 审计证据；既有双精度有限差分主判据与容差保持，不得通过修改准则放宽容差。

## 架构守卫检查内容

`scripts/check_architecture.py` 与单测覆盖：目标依赖图循环检测、职责/归属完整性、禁止依赖、新正式源码禁止引用 outputs/training/历史实验/训练/评分、严格 `src/azimuth/**` 绝对/相对/动态导入与包 `__init__.py` 初始化依赖、无新增 outputs Git 跟踪 Python（含删旧添新/内容变更识别）、403 历史 outputs Python 的路径+blob+内容精确基线、硬编码跨工作树绝对路径、文档本地链接与锚点、历史例外/受保护文件完整性、运行时资产清单哈希与资产/源码身份（受 Git 跟踪状态、哈希、Git blob、包初始化文件）、R3-C compact 10 项清单/旧 13 项兼容与安全工具、R3-D 403 逐文件登记（无重复/遗漏、分类/状态/目标目录、迁移符号归属与测试）、便携八例清单身份/相对路径/哈希、`experiments/legacy_repro` 无旧源码/IO/本机路径、通用安全层无阶段前缀白名单/删除原语及比较器写入保护，以及 Asset-3/3.1 增量 `check_asset_governance`（统一注册表 schema 3/ID/版本/别名/角色冲突、bundle 成员引用缺失/多版本歧义、运行角色不得依赖 `outputs/training`——仅允许带 `historical_default_entry_path_required` 标记且精确匹配 legacy-13 清单的受保护历史默认入口路径、受限制可见性/许可/生命周期、资产根路径越界、`assets/` 未登记公共副本、冻结包目录未登记文件、正式源码机器绝对路径/历史 outputs 依赖、resolver 不再强制物理别名、运行锁声明/验证/消费分离；完整内容哈希审计仍独立授权执行）。目标图、历史债务与运行时诊断分开报告，不通过总数上限或全局忽略 outputs 让检查失效。测试夹具覆盖合法/禁止/循环依赖、相对/动态导入、包初始化、新增历史输出源码、历史例外修改、错误文档链接、硬编码路径、篡改清单哈希、阶段前缀白名单回归、登记副本重复/缺失、封存审计与 junction/穿越/已有输出拒绝、便携输入额外参考文件/哈希篡改、比较器不覆盖已有记录与缺失资产前不创建运行根、Asset-3 别名无物理文件解析与未登记副本/重复 ID/bundle 缺引用/输出路径负控。
