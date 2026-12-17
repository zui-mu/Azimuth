# R3-D 历史源码分类、首批符号迁移与复跑通用化

本页记录 R3-D 的公开结论、登记边界与文档勘误。R3-D 只完成历史 outputs Python 分类治理、三个独立实验符号组的迁移、复跑安全层通用化、便携案例隔离回归与 R3 总验收；**不进入 R4、不切换正式默认入口、不修改权重/阈值/历史 403 个 outputs Python**。完整逐文件证据、冻结协议、保护清单与收据保存在本地忽略的 R3-D 审计目录（R2/R3-A/R3-B/R3-C 审计原件保持只读）。

## 1. 403 个历史 Python 的分类结果（分类 ≠ 全部迁移）

以 Git 实际跟踪的 `outputs/**/*.py` 共 403 个路径为唯一清单；R2 多分支矩阵按当前工作树与 main 基线去重。分类前先以 AST 静态检查全部 403 个文件，禁止批量 import、`unittest discover` 或 pytest 收集；R2 生命周期、R3-A 分类/动态证据、R3-B 符号迁移与动态文件分类、R3-C 运行时精简证据共同作为依据。

旧 R3-A 四桶统计：

| R3-A 分类 | 数量 |
| --- | ---: |
| 正式运行时静态依赖 | 15 |
| 独立实验/诊断/训练/评分/兼容 | 244 |
| 测试 | 56 |
| 待运行核验 | 88 |
| 合计 | 403 |

R3-D 九类逐文件登记结果（逐文件计数派生，不强行保持旧数）：

| R3-D 主分类 | 数量 | 说明 |
| --- | ---: | --- |
| `extracted_formal_runtime` | 8 | 已有 R3-B 符号抽取到 `src/azimuth`；其余 7 个静态闭包文件未迁移符号，分别进入评分/兼容/待核验 |
| `reproducible_experiment` | 164 | 值得保留的历史可复现实验脚本；本轮仅登记，不整文件迁移 |
| `training_research_implementation` | 24 | 训练/损失/模型研究实现；本轮仅其中 3 个文件的纯符号迁移 |
| `independent_scoring` | 21 | 独立评分/参考评估，必须留在评分侧 |
| `dev_or_diagnostic_tool` | 33 | 诊断/开发工具 |
| `unit_or_regression_test` | 57 | AST 检测 57 个含 `unittest.TestCase` 的文件；包含纠错加入的 2 个 check 文件，排除非测试的 `render_test.py` |
| `historical_compatibility` | 5 | 历史兼容/别名/静态导入链 |
| `one_off_audit_or_archive` | 39 | 一次性报告/发布/导入时副作用脚本，只读归档 |
| `pending_runtime_verification` | 52 | 静态无法确认行为或运行必要性，登记原因与后续安全核验方式 |
| 合计 | 403 | 全部登记，但不表示全部完成迁移 |

当前迁移状态：3 个源文件完成符号级迁移（5 个符号），3 个历史测试文件完成 7 项测试语义迁移，共 6 个历史源文件有等价迁移记录；其余 389 个历史源文件保留原位，未迁移。R3-B 已抽取的 8 个正式运行时历史文件另有既有 `extracted_r3b` 状态。旧 403 个历史原文件路径、Git blob、LF 规范化 SHA-256 与实际字节 SHA-256 逐项冻结并保持未变。

### 重点纠正

- `outputs/training/arm_local_image_study/render_test.py`：文件顶层修改 `sys.path` 并在导入时直接调用渲染器；AST 无 `unittest.TestCase`/test 方法，旧“测试”生命周期不正确。修正为可复现实验/导入时副作用登记，明确禁止自动导入或交给测试发现执行。
- `outputs/training/foot_gradient_study/check_gradient.py`、`outputs/training/support_margin_study/check_margin.py`：均含 `unittest.TestCase`（各 2 项测试），旧归为实验执行程序；修正为 `unit_or_regression_test` 并完成测试语义迁移。
- `outputs/training/support_vertical_study/vertical_loss.py`：仅依赖 `torch`/`torch.nn.functional` 的纯损失 `support_height_loss`，静态确认无导入副作用与隐藏 IO，可独立迁移为历史实验损失；不属于正式 `src/azimuth` 运行时。

机器可读分类规则/登记位于 [outputs_python_rules.json](../../configs/architecture/outputs_python_rules.json) 与 [outputs_python_registry.json](../../configs/architecture/outputs_python_registry.json)；公开配置只含仓库相对路径和逻辑身份。完整逐文件 AST/依赖/风险/待核验证据在本地审计 CSV/JSON。

## 2. 首批实验符号迁移与等价

新子包 [experiments/legacy_repro](../../experiments/legacy_repro/README.md) 只保存独立、无导入副作用、可静态核验的纯符号；不导入 `outputs/`、`research/`、旧 `code/azimuth` 或训练代码，不通过 `sys.path` 拼接旧目录，不启动优化器或训练。

| 实验 | 历史源文件（保留只读） | 迁移符号 | 目标模块 | 原测试来源/恢复数量 |
| --- | --- | --- | --- | --- |
| support_vertical_study | `outputs/training/support_vertical_study/vertical_loss.py` | `support_height_loss`（含 `HEIGHT_SCALE_M`） | `experiments/legacy_repro/support_vertical_study/vertical_loss.py` | `test_vertical_loss.py`：3 项 |
| foot_gradient_study | `outputs/training/foot_gradient_study/gradient_model.py` | `SplitLower`、`lifted_leg_only`（含 `LEGS`） | `experiments/legacy_repro/foot_gradient_study/gradient_components.py` | `check_gradient.py`：2 项 |
| support_margin_study | `outputs/training/support_margin_study/margin_model.py` | `margin_loss`、`planted_loss` | `experiments/legacy_repro/support_margin_study/margin_components.py` | `check_margin.py`：2 项 |

共迁移 3 个历史源文件的 5 个独立符号与 3 个历史测试文件的 7 项测试语义；[tests/regression/test_legacy_repro_losses.py](../../tests/regression/test_legacy_repro_losses.py) 另补充常数/边界、源依赖 AST 与隔离子进程导入测试，共 10 项测试。旧端对照不导入旧模块：只以 AST 静态抽取所选纯函数/类/常量到最小隔离命名空间，用固定种子合成张量比较数值、dtype/shape、原始字节、梯度与异常语义（`max_abs_diff=0` 证据保存在本地审计目录）。未迁移的历史训练循环、checkpoint 加载、兄弟模块/路径 IO 继续留在历史文件；后续迁移批次、依赖顺序与风险在机器规则 `followup_batches` 中列出，不在 R3-D 扩大范围。

### 历史兼容、独立实验复现与正式公共能力的边界

- **历史兼容**：403 个历史 outputs Python（含旧入口/历史工具）原位只读保留；分类登记为 `historical_compatibility` 或归档的文件只保留兼容语义，不成为新依赖；正式新源码仍禁止反向导入 outputs/research/training/experiments。
- **独立实验复现**：`experiments/legacy_repro/` 仅承载可独立验证的历史实验纯符号与对应测试；不得被 `src/azimuth/` 导入，不含训练循环或真实数据/权重读取。
- **正式公共能力**：`src/azimuth/` 的 core/camera/furniture/human/perception/reconstruction/refinement/verification/adapters/pipeline/cli 只承载已抽取的 expanded 运行时公共逻辑；R3-D 未向其中加入实验损失或训练模型。

## 3. 历史文件与待迁移状态的区别

“403 个文件已分类/登记”不等于“403 个文件全部迁移”。`outputs_python_registry.json` 每个文件登记 12 类最小字段（身份、实验/用途、旧新分类与证据、旧入口静态引用、动态证据、新运行时等价、直接/反向依赖、路径/导入/副作用风险、目标目录、迁移状态/阻断、新模块/符号/测试/等价证据）。其中：

- `symbols_migrated_r3d`：3 个源文件、5 个符号（本轮实际迁移）；
- `test_semantics_migrated_r3d`：3 个测试文件、7 项语义（本轮实际迁移）；
- `extracted_r3b` / `extracted_r3b_with_legacy_default_entry`：8 个文件（R3-B 已有正式运行时抽取，旧入口文件保留旧默认角色）；
- `pending_runtime_verification`：52 个文件，仅静态分析无法确认副作用安全/运行必要性，记录具体缺失证据和后续安全验证方式；待核验 ≠ 永久无用；
- 其余为原位登记、归档或历史兼容，保留历史原件。

## 4. 复跑安全层通用化与便携案例

- 通用拒绝/校验层集中在 [replay_safety.py](../../scripts/replay_safety.py)：不提供删除/覆盖/链接原语；无阶段名/路径前缀白名单。只有包含 `protocol_*.json` 且尚未写入 `handoff.json`/`verification.json` 的**活跃未封存审计根**可作为本轮/未来阶段新输出容器；任何已封存历史审计目录（R0–R3-C 及未来完成阶段）及其内部新子目录都被拒绝。`r3c_safety.py` 仅作向后兼容转发，既有 R3-C 命令参数仍可用。
- 新输出根必须全新独占；拒绝已存在目录/文件、`..` 穿越、缺失父目录、符号链接、Windows junction、符号链接/目录连接父路径，以及输入根/资产根/基线根/运行时源码根与输出根的危险覆盖。比较工具在创建任何输出前验证目标并拒绝覆盖已有 CSV/JSON，比较失败写新目录的 `first_difference.json`，不修改已有记录。
- 固定案例清单/输入根/资产根/源码根/基线根/输出根均由显式参数提供。便携清单 [expanded_portable_cases.json](../../configs/architecture/expanded_portable_cases.json) 仅含逻辑案例 ID、`cases/<id>` 相对路径、相机/图像哈希与动作谱系；保持原八例身份、顺序与哈希，不依赖历史 `outputs/training` 布局，也不含参考姿态/参考网格/答案/评分标签。校验器拒绝重复/漏例、预期集合/顺序不符、ID 路径逃逸、哈希不符、便携案例目录额外文件及禁止 token；`compare_expanded_r3c.py` 默认清单改为该公开便携配置，不再默认引用特定历史审计目录。
- 隔离运行时在推理输出封存（`sealed_outputs_receipt.json`）后才由独立评分比较器读取冻结黄金基线；推理进程/隔离环境不依赖历史 outputs/training、旧 `code/azimuth`、research/training/experiments 源码、其他工作树或历史黄金答案，也不依赖 compact 已移除的三个历史模型。

### R3-D 入口角色（实际执行）

- **历史正式默认入口**：`outputs/training/combined_motion_study/predict.py`，字节未变，仍绑定正式默认 `expanded` 选择；本轮未切换默认。
- **新独立入口**：`PYTHONPATH=src python -B -m azimuth.cli.expanded`（`src/azimuth/` 等价迁移候选，非正式默认）；R3-D A 组实际隔离运行 8 例。
- **legacy 兼容包装**：`legacy/expanded/predict.py`，薄包装调用 `azimuth.cli.expanded` 并校验新包来源；不是旧历史默认入口的副本。R3-D B 组通过执行该包装脚本实际运行 8 例，追踪确认包装入口参与执行。

### R3-D 隔离回放结果

- A（新 CLI，compact 10 项）与 B（legacy 包装实际执行，compact 10 项）均 8/8 完成，最终 `pose.npz` 13 数组、`mesh.npz` 3 数组、dtype/shape/有限性/原始字节、`checks.json` 全字段、stdout 有效结果与退出码严格一致，`max_abs_diff=0`；C（旧 13 项资产清单兼容路径，补充真实回归）同样 8/8 精确一致。A/B/C 语义中间阶段比较全部 PASS，无 FAIL/空 `intermediate_exact`。
- compact A/B 每 run 保持 3 次 `torch.load`（expanded、upper_encoder、lower_encoder），隔离源码仅来自隔离环境 `src/azimuth` 与（B）薄包装；A/B 不打开已移除的 geometry_weights/upper_landmark/stage4。真实 8 例保持 unchanged 6 / image_geometry_fit 2、collision_free 8/8、seat_supported 7/8，`seat_supported=false && collision_free=true` 退出码 0 语义保持；`vertical_clearance`/`unresolved` 仍仅由独立合成决策夹具覆盖，不计入真实 8 例。

## 5. 文档勘误与守卫

- **normal 原始字节勘误**：[R3 运行时抽取计划](r3_runtime_extraction.md) 中旧 R3-C 记录对 `normal` 的“非逐字节一致”表述为笔误。实际 geometry checkpoint 与 expanded checkpoint 的 `state` 10 个参数张量键名/shape/dtype 相同但数值全部不同；两份 `normal.fixed`/`normal.mean`/`normal.scale` 的原始数组字节与 SHA-256 **完全一致**且匹配预注册值：fixed `53042164…7c0c3e`（55×3）、mean `7aaa1a9d…d7b3f`（69）、scale `79d7d0f1…5bf082`（69），全为 CPU float32。
- **R3-C 36 项与 37 项关系**：`verification_checks.json` 保存 R3-C 阶段验收的 36 项检查；最终 `verification.json` 在其后追加第 37 项 `all_required_deliverables_present_and_hashed`（核对全部必需交付物存在并哈希）形成 37 项。两者不是矛盾或缩减：36 项在生成最终收据前执行，37 项是加上交付物封存检查后的最终集合，均 PASS。
- **文档边界**：历史 R3-A/R3-B/R3-C 审计报告原件保持只读；本页及当前文档给出必要勘误，不覆盖历史原件。

架构守卫 `scripts/check_architecture.py` 新增 R3-D 检查：403 登记与 Git/内容身份一致、无重复/遗漏、分类枚举/目标目录存在、迁移模块与测试归属、历史实验子包无旧源码/本机路径/IO 依赖、便携清单身份/路径/哈希与禁止输入、通用安全层无阶段前缀白名单/删除原语、比较器默认清单与写入保护、legacy 实际执行追踪支持；并保留既有基线/403/冻结资产/compact/old13 检查。新增契约/回归负例仅在隔离临时夹具运行，不触碰真实历史目录或冻结资产。
